"""Stage 1 losses (framework doc §4.2).

Includes the TIP2024 PNMSE loss with the fix for the historical bug: the FULL
logvar_z (all D dims) must be passed, never truncated to the first 2 dims
(σ_g = mean over all latent variances, paper p.2860 §V-A-4).
"""
from __future__ import annotations

import torch

from tugaze.core.distributions import GazeDistribution
from tugaze.math.scoring_rules import beta_nll, energy_score, gaussian_2d_nll


def nll_loss(dist: GazeDistribution, y: torch.Tensor, beta: float = 0.0) -> torch.Tensor:
    """2D Gaussian NLL (beta>0 switches to beta-NLL)."""
    if beta > 0:
        return beta_nll(y, dist.mu, dist.cov_tril, beta).mean()
    return gaussian_2d_nll(y, dist.mu, dist.cov_tril).mean()


def particle_l2_loss(dist: GazeDistribution, y: torch.Tensor) -> torch.Tensor:
    """Mean particle-to-label L2 (TIP2024 L_task variant)."""
    return torch.linalg.norm(dist.particles - y.unsqueeze(-2), dim=-1).mean()


def energy_loss(dist: GazeDistribution, y: torch.Tensor) -> torch.Tensor:
    return energy_score(dist.particles, y).mean()


def ranking_loss(dist: GazeDistribution, y: torch.Tensor,
                 err_margin: float = 0.1, var_margin: float = 0.0) -> torch.Tensor:
    """Level-3 (Proposal §9.2): error-variance ranking regularizer.

    For pairs with clearly different errors (|e_i - e_j| > err_margin), require
    the predicted trace(Σ) ordering to match: relu(var_margin - (v_i - v_j) * sign(e_i - e_j)).
    Errors are detached — only the variance branch is shaped.
    """
    err = torch.linalg.norm(dist.mu - y, dim=-1).detach()      # (B,)
    var = dist.trace()                                          # (B,)
    dij = err.unsqueeze(0) - err.unsqueeze(1)                   # (B, B)
    vij = var.unsqueeze(0) - var.unsqueeze(1)
    mask = dij.abs() > err_margin
    viol = torch.relu(var_margin - vij * torch.sign(dij))
    return (viol * mask).sum() / mask.sum().clamp_min(1.0)


# ---------------- TIP2024 latent losses (ported, bug-fixed) ----------------

def prior_kl_loss(mu_z: torch.Tensor, logvar_z: torch.Tensor) -> torch.Tensor:
    """KL(q(z|I) || N(0, I)) for diagonal latent Gaussian."""
    mu_z, logvar_z = mu_z.float(), logvar_z.float()
    logvar_z = logvar_z.clamp(-20.0, 10.0)
    return 0.5 * (logvar_z.exp() + mu_z.pow(2) - 1.0 - logvar_z).sum(-1).mean()


def pnmse_loss(sample_preds: torch.Tensor, labels: torch.Tensor,
               logvar_z: torch.Tensor, sigma_a: float = 0.1,
               num_annotation_samples: int = 8) -> torch.Tensor:
    """Probabilistic-annotation NMSE. NOTE (bug fix): logvar_z is the FULL
    latent log-variance (B, D); sigma_g averages over ALL D dims.
    sample_preds: (B, N, 2) or (N, B, 2) particles."""
    sample_preds, labels, logvar_z = sample_preds.float(), labels.float(), logvar_z.float()
    if sample_preds.shape[0] != labels.shape[0]:
        sample_preds = sample_preds.permute(1, 0, 2)            # -> (B, N, 2)
    noise = torch.randn(num_annotation_samples, *labels.shape,
                        device=labels.device, dtype=labels.dtype) * sigma_a
    anns = labels.unsqueeze(0) + noise                          # (A, B, 2)
    sq = (sample_preds.unsqueeze(0) - anns.unsqueeze(2)).pow(2) # (A, B, N, 2)
    expected_sq = sq.sum(-1).mean(dim=(0, 2))                   # (B,)
    sigma_g = logvar_z.clamp(-20.0, 10.0).exp().mean(dim=-1).clamp_min(1e-8)  # (B,)
    return 0.5 * (expected_sq / sigma_g + sigma_g.log()).mean()


def _sym_kl(mu_a, lv_a, mu_b, lv_b):
    def kl(m1, l1, m2, l2):
        return 0.5 * (l2 - l1 + (l1.exp() + (m1 - m2).pow(2)) / l2.exp() - 1.0).sum(-1)
    return 0.5 * (kl(mu_a, lv_a, mu_b, lv_b) + kl(mu_b, lv_b, mu_a, lv_a))


def eds_triplet_loss(mu_z: torch.Tensor, logvar_z: torch.Tensor,
                     labels: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """EDS alignment: latent (sym-KL) distances must respect label distances.

    Vectorized mining: anchor i, random positive j, negative k = nearest to j
    among points farther from i than j is.
    """
    mu_z, logvar_z, labels = mu_z.float(), logvar_z.float(), labels.float()
    lv = logvar_z.clamp(-20.0, 10.0)
    B = labels.shape[0]
    if B < 3:
        return mu_z.sum() * 0.0
    dist = torch.cdist(labels, labels)                          # (B, B)
    idx = torch.arange(B, device=labels.device)
    j = (idx + torch.randint(1, B, (B,), device=labels.device)) % B  # random j != i
    d_ij = dist[idx, j]
    far = dist > d_ij.unsqueeze(1)                              # candidates k
    far[idx, j] = False
    d_jk = dist[j].where(far, torch.full_like(dist, float("inf")))
    k = d_jk.argmin(dim=1)
    has_k = d_jk[idx, k] < float("inf")
    d_ap = _sym_kl(mu_z, lv, mu_z[j], lv[j])
    d_an = _sym_kl(mu_z, lv, mu_z[k], lv[k])
    losses = torch.relu(d_ap - d_an + margin)
    return losses[has_k].mean() if has_k.any() else mu_z.sum() * 0.0
