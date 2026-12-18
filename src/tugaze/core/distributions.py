"""Unified 2D probabilistic gaze distribution contract (framework doc §3.1).

The single first-class citizen passed between Stage 1-4 modules: a parametric
full-covariance 2D Gaussian (via Cholesky factor) plus optional MC particle cloud.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch

from tugaze.math import spd2d


@dataclass
class GazeDistribution:
    # Required: parametric 2D moments. Units given by coord_space.
    mu: torch.Tensor                        # (..., 2)
    cov_tril: torch.Tensor                  # (..., 2, 2) lower-triangular L, Sigma = L L^T
    coord_space: str = "pog_cm"             # "pog_cm" | "pog_norm" | "angle_deg"

    # Optional particle cloud (Stage 1 TIP2024 head, Stage 2 set encoders, Energy Score)
    particles: Optional[torch.Tensor] = None       # (..., N, 2)
    particle_logw: Optional[torch.Tensor] = None   # (..., N) normalized log-weights

    # Optional uncertainty decomposition / mixture extension
    aleatoric_cov_tril: Optional[torch.Tensor] = None  # (..., 2, 2)
    epistemic_cov_tril: Optional[torch.Tensor] = None  # (..., 2, 2)
    mix_logits: Optional[torch.Tensor] = None          # (..., K)
    mix_mu: Optional[torch.Tensor] = None              # (..., K, 2)
    mix_cov_tril: Optional[torch.Tensor] = None        # (..., K, 2, 2)

    # State markers
    dt: Optional[torch.Tensor] = None                # (...) seconds between frames
    valid_mask: Optional[torch.Tensor] = None        # (...) bool
    is_calibrated: bool = False

    # ---- derived quantities (all routed through math/spd2d.py) ----
    def cov(self) -> torch.Tensor:
        return spd2d.cov_from_cholesky(self.cov_tril)

    def precision(self) -> torch.Tensor:
        return spd2d.precision_from_cholesky(self.cov_tril)

    def log_det(self) -> torch.Tensor:
        return spd2d.log_det_from_cholesky(self.cov_tril)

    def trace(self) -> torch.Tensor:
        return self.cov_tril.pow(2).sum(dim=(-2, -1))

    def mahalanobis_sq(self, y: torch.Tensor) -> torch.Tensor:
        return spd2d.mahalanobis_sq(y - self.mu, self.cov_tril)

    def to_moment_vector(self, eps: float = 1e-6) -> torch.Tensor:
        """Scale-consistent 5D feature [mu_x, mu_y, log sigma_x, log sigma_y, atanh(rho)]."""
        cov = self.cov()
        sx = cov[..., 0, 0].clamp_min(eps).sqrt()
        sy = cov[..., 1, 1].clamp_min(eps).sqrt()
        rho = (cov[..., 1, 0] / (sx * sy)).clamp(-1.0 + eps, 1.0 - eps)
        return torch.stack(
            [self.mu[..., 0], self.mu[..., 1], sx.log(), sy.log(), torch.atanh(rho)], dim=-1
        )

    def sample_particles(self, n: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Draw n Gaussian particles (..., n, 2) from the parametric distribution."""
        eps = torch.randn(
            *self.mu.shape[:-1], n, 2, dtype=self.mu.dtype, device=self.mu.device,
            generator=generator,
        )
        return self.mu.unsqueeze(-2) + eps @ self.cov_tril.mT


def moments_from_particles(
    particles: torch.Tensor,
    logw: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted empirical mean (..., 2) and regularized covariance Cholesky (..., 2, 2).

    Covariance is regularized with eps * I before the Cholesky factorization.
    fp16 inputs are upcast: cuSOLVER has no fp16 Cholesky (AMP-safe).
    """
    # autocast would re-cast the covariance matmul back to fp16 (cuSOLVER has
    # no fp16 Cholesky), so compute moments with autocast explicitly disabled
    with torch.autocast(device_type=particles.device.type, enabled=False):
        particles = particles.float()
        logw = logw.float() if logw is not None else None
        if logw is None:
            w = torch.full_like(particles[..., 0], 1.0 / particles.shape[-2])
        else:
            w = torch.softmax(logw, dim=-1)
        mu = (w.unsqueeze(-1) * particles).sum(dim=-2)
        diff = particles - mu.unsqueeze(-2)
        cov = (w.unsqueeze(-1) * diff).transpose(-1, -2) @ diff
        eye = torch.eye(2, dtype=cov.dtype, device=cov.device)
        cov = cov + eps * eye
        return mu, torch.linalg.cholesky(cov)


def replace_moments(dist: GazeDistribution, mu: torch.Tensor, cov_tril: torch.Tensor) -> GazeDistribution:
    """Return a copy with new parametric moments (used by calibrators)."""
    return replace(dist, mu=mu, cov_tril=cov_tril)
