import torch


class ReplayMemory:
    """Keep bounded history with stable random priorities and optional rarity weighting."""

    def __init__(self, capacity, rarity_aware):
        self.capacity = capacity
        self.rarity_aware = rarity_aware
        self.tensors = None
        self.priorities = torch.empty(0)

    def __len__(self):
        return len(self.priorities)

    def update(self, dataset, label_counts, generator):
        incoming = dataset.tensors
        candidates = incoming if self.tensors is None else tuple(
            torch.cat([old, new]) for old, new in zip(self.tensors, incoming)
        )
        priorities = torch.cat([
            self.priorities,
            torch.rand(len(dataset), generator=generator).clamp_min(1e-12).log(),
        ])
        scores = priorities
        if self.rarity_aware:
            # Max inverse square-root count, scaled and capped to bound preference
            rarity = (10 / (label_counts + 1)).sqrt().clamp(1, 3)
            weights = (candidates[-1] * rarity).amax(dim=1).clamp_min(1)
            scores = priorities / weights
        selected = scores.topk(min(self.capacity, len(scores))).indices
        self.priorities = priorities[selected]
        self.tensors = tuple(tensor[selected] for tensor in candidates)

    def sample(self, size, generator):
        indices = torch.randint(len(self.priorities), (size,), generator=generator)
        return tuple(tensor[indices] for tensor in self.tensors)

    def state_dict(self):
        return {"tensors": self.tensors, "priorities": self.priorities}

    def load_state_dict(self, state):
        self.tensors = state["tensors"]
        self.priorities = state["priorities"]
