import math

import torch
from torch.nn import functional as F


class EWC:
    """Online diagonal empirical Fisher for independent Bernoulli outputs."""

    def __init__(self, model, device=None, gamma=1.0):
        if not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
        self.model = model
        self.device = torch.device(device or next(model.parameters()).device)
        self.gamma = gamma
        self.fisher = {}
        self.optimal_params = {}

    def estimate_fisher(self, data_loader, *, max_samples=None):
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive")
        params = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        fisher = {name: torch.zeros_like(p) for name, p in params.items()}
        count = 0
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                for batch in data_loader:
                    # Also accept the original (features, targets) interface.
                    *inputs, targets = [tensor.to(self.device) for tensor in batch]
                    for row in range(len(targets)):
                        logits = self.model(*(x[row:row + 1] for x in inputs))
                        loss = F.binary_cross_entropy_with_logits(
                            logits, targets[row:row + 1].to(logits.dtype), reduction="sum"
                        )
                        grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
                        for name, grad in zip(params, grads):
                            if grad is not None:
                                fisher[name].add_(grad.detach().square())
                        count += 1
                        if count == max_samples:
                            break
                    if count == max_samples:
                        break
        finally:
            self.model.train(was_training)
            self.model.zero_grad(set_to_none=True)
        if count == 0:
            raise ValueError("Fisher estimation requires training examples")
        return {name: tensor / count for name, tensor in fisher.items()}

    def consolidate(self, data_loader, *, max_samples=None):
        current = self.estimate_fisher(data_loader, max_samples=max_samples)
        self.fisher = {
            name: importance + self.gamma * self.fisher[name]
            if name in self.fisher else importance
            for name, importance in current.items()
        }
        self.optimal_params = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters() if name in current
        }

    def penalty(self):
        penalty = next(self.model.parameters()).new_zeros(())
        for name, param in self.model.named_parameters():
            if name in self.fisher:
                penalty = penalty + (self.fisher[name] * (
                    param - self.optimal_params[name]
                ).square()).sum()
        return penalty * 0.5

    def state_dict(self):
        return {"fisher": self.fisher, "optimal_params": self.optimal_params}

    def load_state_dict(self, state):
        self.fisher = state["fisher"]
        self.optimal_params = state["optimal_params"]
