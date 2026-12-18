"""Epistemic extensions: MC Dropout and Deep Ensemble wrappers (doc §4.2).

Aggregate M stochastic forwards (or K ensemble members) into a
GazeDistribution with aleatoric/epistemic decomposition:
  total_cov = mean_i(cov_i) + Var_i(mu_i)
"""
from __future__ import annotations

import torch
import torch.nn as nn

from tugaze.core.distributions import GazeDistribution


def _stack_forwards(dists: list[GazeDistribution]) -> GazeDistribution:
    mu = torch.stack([d.mu for d in dists])                     # (M, B, 2)
    cov = torch.stack([d.cov() for d in dists])                 # (M, B, 2, 2)
    mean_mu = mu.mean(0)
    aleatoric = cov.mean(0)
    diff = mu - mean_mu
    epistemic = torch.einsum("mbi,mbj->bij", diff, diff) / max(len(dists) - 1, 1)
    total = aleatoric + epistemic
    eps = torch.finfo(total.dtype).eps * 10
    eye = torch.eye(2, device=total.device, dtype=total.dtype)
    chol = lambda m: torch.linalg.cholesky(m + eps * eye)
    return GazeDistribution(mu=mean_mu, cov_tril=chol(total),
                            aleatoric_cov_tril=chol(aleatoric),
                            epistemic_cov_tril=chol(epistemic))


class MCDropoutWrapper(nn.Module):
    """Runs the wrapped model M times with dropout enabled at inference."""
    def __init__(self, model: nn.Module, n_forward: int = 16):
        super().__init__()
        self.model, self.n_forward = model, n_forward

    def forward(self, *inputs) -> GazeDistribution:
        self.model.eval()
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
        with torch.no_grad():
            dists = [self.model(*inputs) for _ in range(self.n_forward)]
        return _stack_forwards([d[0] if isinstance(d, tuple) else d for d in dists])


class DeepEnsembleWrapper(nn.Module):
    """Aggregates K independently trained members (same architecture, different seeds)."""
    def __init__(self, members: list[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, *inputs) -> GazeDistribution:
        with torch.no_grad():
            dists = [m(*inputs) for m in self.members]
        return _stack_forwards([d[0] if isinstance(d, tuple) else d for d in dists])
