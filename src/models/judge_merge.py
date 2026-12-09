"""Evidence-gated weight merging: one model, no growth.

After each batch there are two models with the same architecture:
    old = the current merged model (everything learned so far)
    new = a copy of old, trained freely on the new batch
They are merged into ONE model, and both originals are discarded:

    output-layer row g (weights + bias):  a_g · new_g + (1 − a_g) · old_g     (per plant genus)
    every other parameter (body):         λ · new + (1 − λ) · old              (one shared value)

Per-genus trust a_g (`mode`):
    "evidence" : the counting rule, logit(a_g) = log(1 + n_now) − log(1 + n_before)
    "learned"  : logit(a_g) = c_now · log(1 + n_now) − c_before · log(1 + n_before) + b,
                 starting at the counting rule (c_now = c_before = 1, b = 0)
λ is learned in both modes. Mode "new" (no merge, a = λ = 1) is handled in the notebook.

Learned values (λ, and c_now, c_before, b in "learned" mode; at most 4 numbers) are fitted on the
judge's held-out practice rows with a softmax ranking loss over all genera. Prediction then costs
one ordinary forward pass, the same as naive fine-tuning.
"""

import copy

import torch
from torch import nn
from torch.func import functional_call

__all__ = ["MODES", "evidence_counts", "fit_merge", "freeze", "head_name"]

EPS = 1e-6
MODES = ("new", "evidence", "learned")
MERGE_CHECK_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def evidence_counts(y, sp_id, num_species):
    """Positive count per genus and row count per bee species, from training rows.

    Species id 0 means "unknown", so its count is zeroed: unknown rows are no
    evidence about any particular species.
    """
    label_counts = y.sum(dim=0).float().cpu()
    species_counts = torch.bincount(sp_id.cpu(), minlength=num_species).float()
    species_counts[0] = 0.0
    return label_counts, species_counts


def freeze(model):
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def head_name(model):
    """Name prefix of the last nn.Linear (the output layer, one row per genus)."""
    names = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    return names[-1]


def _blend(old_params, new_params, head, lam, a):
    out = {}
    for name, old in old_params.items():
        new = new_params[name]
        if name == f"{head}.weight":
            out[name] = a[:, None] * new + (1 - a[:, None]) * old
        elif name == f"{head}.bias":
            out[name] = a * new + (1 - a) * old
        else:
            out[name] = lam * new + (1 - lam) * old
    return out


def ranking_loss(logits, y):
    """Softmax cross-entropy over all genera, spread equally over each row's true genera."""
    log_share = torch.log_softmax(logits, dim=1)
    n_true = y.sum(dim=1)
    valid = n_true > 0
    per_row = -(y * log_share).sum(dim=1) / n_true.clamp_min(1)
    return per_row[valid].mean()


@torch.no_grad()
def hit_at_k(logits, y, k=5):
    top = logits.topk(k, dim=1).indices
    return (y.gather(1, top).sum(dim=1) > 0).float().mean().item()


def fit_merge(old, new, counts, inputs, y, *, learn_counts, steps=300, lr=0.05, top_k=5):
    """Fit λ (and the count coefficients if learn_counts) and return (merged model, info).

    `old` and `new` are left unchanged. The returned model is a new, frozen module.
    """
    old.eval()
    new.eval()
    device = y.device
    head = head_name(old)
    old_params = {n: p.detach() for n, p in old.named_parameters()}
    new_params = {n: p.detach() for n, p in new.named_parameters()}
    log_now = torch.log1p(counts["label_now"].to(device))
    log_before = torch.log1p(counts["label_before"].to(device))
    inputs = tuple(inputs)

    def logits_for(lam, a):
        return functional_call(old, _blend(old_params, new_params, head, lam, a), inputs)

    # Merge check: one fixed blend for every parameter. Smooth scores = merging is safe.
    with torch.no_grad():
        grid = {g: hit_at_k(logits_for(torch.tensor(g, device=device),
                                       torch.full_like(log_now, g)), y, top_k)
                for g in MERGE_CHECK_GRID}

    lam_logit = torch.zeros((), device=device, requires_grad=True)
    coef = torch.tensor([1.0, 1.0, 0.0], device=device, requires_grad=learn_counts)
    params = [lam_logit] + ([coef] if learn_counts else [])
    optimizer = torch.optim.Adam(params, lr=lr)

    def trust(c):
        return torch.sigmoid(c[0] * log_now - c[1] * log_before + c[2])

    for _ in range(steps):
        optimizer.zero_grad()
        loss = ranking_loss(logits_for(torch.sigmoid(lam_logit), trust(coef)), y)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        lam, a = torch.sigmoid(lam_logit), trust(coef)
        merged_state = _blend(old_params, new_params, head, lam, a)
        practice_hit = hit_at_k(functional_call(old, merged_state, inputs), y, top_k)
    merged = copy.deepcopy(old)
    merged.load_state_dict({k: v.clone() for k, v in merged_state.items()})
    freeze(merged)

    info = {
        "practice_rows": len(y),
        "lambda": lam.item(),
        "c_now": coef[0].item(),
        "c_before": coef[1].item(),
        "bias": coef[2].item(),
        "mean_a": a.mean().item(),
        "final_loss": loss.item(),
        f"practice_hit@{top_k}": practice_hit,
        **{f"check_hit@{top_k}_blend_{g}": v for g, v in grid.items()},
    }
    return merged, info
