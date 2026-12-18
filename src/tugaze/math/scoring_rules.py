"""Proper scoring rules for 2D gaze distributions (framework doc §5)."""
from __future__ import annotations

import torch

from tugaze.math import spd2d


def _f32(*tensors):
    """Upcast fp16/bf16 to fp32 (probability math must not run in half precision)."""
    return tuple(t.float() if t.dtype in (torch.float16, torch.bfloat16) else t for t in tensors)


def gaussian_2d_nll(y: torch.Tensor, mu: torch.Tensor, cov_tril: torch.Tensor) -> torch.Tensor:
    """Per-sample 2D Gaussian negative log-likelihood.

    y: (..., 2), mu: (..., 2), cov_tril: (..., 2, 2). Returns (...).
    """
    y, mu, cov_tril = _f32(y, mu, cov_tril)
    log_det = spd2d.log_det_from_cholesky(cov_tril)
    maha = spd2d.mahalanobis_sq(y - mu, cov_tril)
    return 0.5 * (spd2d.gaussian_log_det_const() + log_det + maha)


def beta_nll(y: torch.Tensor, mu: torch.Tensor, cov_tril: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """beta-NLL: NLL weighted by det(Sigma)^(beta/2) (Seitzer et al. 2022).

    Fixes gradient suppression of high-uncertainty samples. Weight is detached.
    The beta/2 exponent matches the 1D sigma^{2*beta} scaling in 2D
    (det ~ sigma^4), so beta keeps its 1D meaning.
    """
    nll = gaussian_2d_nll(y, mu, cov_tril)
    weight = torch.exp(spd2d.log_det_from_cholesky(_f32(cov_tril)[0])).pow(beta / 2).detach()
    return nll * weight


def energy_score(particles: torch.Tensor, y: torch.Tensor,
                 logw: torch.Tensor | None = None) -> torch.Tensor:
    """Energy Score for a particle cloud: E||p - y|| - 0.5 E||p - p'||.

    particles: (..., N, 2), y: (..., 2). Strictly proper; robust to multimodality.
    """
    if logw is None:
        w = torch.full_like(particles[..., 0], 1.0 / particles.shape[-2])
    else:
        w = torch.softmax(logw, dim=-1)
    term1 = (w * torch.linalg.norm(particles - y.unsqueeze(-2), dim=-1)).sum(-1)
    pair = torch.linalg.norm(
        particles.unsqueeze(-3) - particles.unsqueeze(-2), dim=-1
    )  # (..., N, N)
    term2 = 0.5 * torch.einsum("...n,...m,...nm->...", w, w, pair)
    return term1 - term2


def kde_nll(particles: torch.Tensor, y: torch.Tensor,
            logw: torch.Tensor | None = None, bandwidth: torch.Tensor | None = None) -> torch.Tensor:
    """KDE-NLL: -log of a Gaussian KDE over the particle cloud evaluated at y.

    Bandwidth defaults to Scott's rule with the cloud's mean marginal std:
    h = N^(-1/6) * sqrt(mean(sigma_x^2, sigma_y^2)) (2D => d+4 = 6).
    """
    n = particles.shape[-2]
    if logw is None:
        w = torch.full_like(particles[..., 0], 1.0 / n)
    else:
        w = torch.softmax(logw, dim=-1)
    if bandwidth is None:
        from tugaze.core.distributions import moments_from_particles
        _, cov_tril = moments_from_particles(particles, logw)
        mean_var = cov_tril.pow(2).sum(dim=(-2, -1)) / 2.0
        bandwidth = n ** (-1.0 / 6.0) * mean_var.clamp_min(1e-12).sqrt()
    h2 = bandwidth.pow(2).unsqueeze(-1)                      # (..., 1)
    logp = -0.5 * (particles - y.unsqueeze(-2)).pow(2).sum(-1) / h2 \
        - torch.log(2.0 * torch.pi * h2)                     # (..., N)
    logw_safe = torch.log(w.clamp_min(torch.finfo(logp.dtype).tiny))
    return -torch.logsumexp(logp + logw_safe, dim=-1)
