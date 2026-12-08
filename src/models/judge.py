"""Evidence-gated judge for continual multi-label learning.

A frozen old system and a freely trained new model are mixed per (row, genus):

    p_final = a * p_new + (1 - a) * p_old,   a = gate(z)

where z holds 7 signals (FEATURE_NAMES). The gate is either learned (Judge) or a
fixed rule, selected by `mode`:

    "learned"  : a = Judge(z)                         (the proposed method)
    "half"     : a = 0.5                              (plain average)
    "evidence" : a = (n_now + 1) / (n_now + n_before + 2), per genus
    "new"      : a = 1                                (new model only = naive chain)
"""

import torch
from torch import nn

FEATURE_NAMES = (
    "p_old",
    "p_new",
    "abs_diff",
    "log_label_before",
    "log_species_before",
    "log_label_now",
    "log_species_now",
)
NUM_FEATURES = len(FEATURE_NAMES)
MODES = ("learned", "half", "evidence", "new")
EPS = 1e-6


def evidence_counts(y, sp_id, num_species):
    """Positive count per genus and row count per bee species, from training rows.

    Species id 0 means "unknown", so its count is zeroed: unknown rows are no
    evidence about any particular species.
    """
    label_counts = y.sum(dim=0).float().cpu()
    species_counts = torch.bincount(sp_id.cpu(), minlength=num_species).float()
    species_counts[0] = 0.0
    return label_counts, species_counts


def judge_features(p_old, p_new, sp_id, counts):
    """Build z with shape (rows, labels, 7), in the order of FEATURE_NAMES.

    counts: dict with "label_before", "label_now" (labels,) and
    "species_before", "species_now" (num_species,).
    """
    n, num_labels = p_old.shape

    def per_label(c):
        return torch.log1p(c.to(p_old))[None, :].expand(n, num_labels)

    def per_row(c):
        return torch.log1p(c.to(p_old.device)[sp_id].to(p_old))[:, None].expand(n, num_labels)

    return torch.stack(
        [
            p_old,
            p_new,
            (p_new - p_old).abs(),
            per_label(counts["label_before"]),
            per_row(counts["species_before"]),
            per_label(counts["label_now"]),
            per_row(counts["species_now"]),
        ],
        dim=-1,
    )


class Judge(nn.Module):
    """hidden = 0: logistic regression (main method); hidden > 0: small MLP (ablation)."""

    def __init__(self, hidden: int = 0):
        super().__init__()
        if hidden:
            self.net = nn.Sequential(
                nn.Linear(NUM_FEATURES, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )
        else:
            self.net = nn.Linear(NUM_FEATURES, 1)
        self.register_buffer("feat_mean", torch.zeros(NUM_FEATURES))
        self.register_buffer("feat_std", torch.ones(NUM_FEATURES))

    @torch.no_grad()
    def set_normalization(self, z):
        flat = z.reshape(-1, NUM_FEATURES)
        self.feat_mean.copy_(flat.mean(dim=0))
        self.feat_std.copy_(flat.std(dim=0).clamp_min(1e-6))

    def forward(self, z):
        """Return the trust a in (0, 1) placed on the new model, shape z.shape[:-1]."""
        z = (z - self.feat_mean) / self.feat_std
        return torch.sigmoid(self.net(z).squeeze(-1))


def gate_value(mode, p_old, p_new, sp_id, counts, judge=None):
    if mode == "new":
        return torch.ones_like(p_new)
    if mode == "half":
        return torch.full_like(p_new, 0.5)
    if mode == "evidence":
        n_now = counts["label_now"].to(p_new)
        n_before = counts["label_before"].to(p_new)
        a = (n_now + 1) / (n_now + n_before + 2)
        return a[None, :].expand_as(p_new)
    if mode == "learned":
        return judge(judge_features(p_old, p_new, sp_id, counts))
    raise ValueError(f"Unknown judge mode {mode!r}; expected one of {MODES}")


def train_judge(judge, p_old, p_new, sp_id, y, counts, pos_weight, steps=300, lr=0.05):
    """Fit only the judge; p_old and p_new come from frozen models.

    Loss: BCE on p_final with the same per-genus pos_weight as the main models.
    Returns the final training loss.
    """
    z = judge_features(p_old, p_new, sp_id, counts)
    judge.set_normalization(z)
    optimizer = torch.optim.Adam(judge.parameters(), lr=lr)
    judge.train()
    for _ in range(steps):
        optimizer.zero_grad()
        a = judge(z)
        p = (a * p_new + (1 - a) * p_old).clamp(EPS, 1 - EPS)
        loss = -(pos_weight * y * p.log() + (1 - y) * (1 - p).log()).mean()
        loss.backward()
        optimizer.step()
    judge.eval()
    for param in judge.parameters():
        param.requires_grad_(False)
    return loss.item()


def freeze(model):
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


class GatedSystem(nn.Module):
    """Chain of frozen stages. forward returns logits, so evaluate_on_batch works unchanged."""

    def __init__(self, base_model, chunk_size: int = 4096):
        super().__init__()
        self.base = freeze(base_model)
        self.models = nn.ModuleList()
        self.judges = nn.ModuleList()  # nn.Identity() stands in for rule-based stages
        self.modes = []
        self.counts = []
        self.chunk_size = chunk_size

    def add_stage(self, model, mode, counts, judge=None):
        if mode not in MODES:
            raise ValueError(f"Unknown judge mode {mode!r}")
        self.models.append(freeze(model))
        self.judges.append(freeze(judge) if judge is not None else nn.Identity())
        self.modes.append(mode)
        self.counts.append(counts)

    @property
    def num_models(self):
        return 1 + len(self.models)

    def _probs_chunk(self, sp_id, gen_id, fam_id, num_x):
        p = torch.sigmoid(self.base(sp_id, gen_id, fam_id, num_x))
        for model, judge, mode, counts in zip(self.models, self.judges, self.modes, self.counts):
            p_new = torch.sigmoid(model(sp_id, gen_id, fam_id, num_x))
            a = gate_value(mode, p, p_new, sp_id, counts, judge)
            p = a * p_new + (1 - a) * p
        return p

    def probs(self, sp_id, gen_id, fam_id, num_x):
        out = [
            self._probs_chunk(
                sp_id[i : i + self.chunk_size],
                gen_id[i : i + self.chunk_size],
                fam_id[i : i + self.chunk_size],
                num_x[i : i + self.chunk_size],
            )
            for i in range(0, len(sp_id), self.chunk_size)
        ]
        return torch.cat(out)

    def forward(self, sp_id, gen_id, fam_id, num_x):
        p = self.probs(sp_id, gen_id, fam_id, num_x).clamp(EPS, 1 - EPS)
        return p.log() - (-p).log1p()
