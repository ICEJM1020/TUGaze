"""Stage 1 probabilistic output heads (framework doc §4.2)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from tugaze.core.distributions import GazeDistribution, moments_from_particles
from tugaze.math.spd2d import raw_to_cholesky


class BaseProbHead(nn.Module):
    def forward(self, h: torch.Tensor, num_particles: int | None = None) -> GazeDistribution:
        raise NotImplementedError


class DeterministicHead(BaseProbHead):
    """S1-Det: plain 2D regression (mu only, unit covariance placeholder)."""
    def __init__(self, feat_dim: int, out_scale: float = 1.0):
        super().__init__()
        self.out_scale = out_scale
        self.regressor = nn.Sequential(
            nn.Linear(feat_dim, feat_dim), nn.ReLU(inplace=True), nn.Linear(feat_dim, 2))

    def forward(self, h, num_particles=None):
        mu = self.regressor(h) * self.out_scale
        eye = torch.eye(2, device=h.device, dtype=h.dtype).expand(h.shape[0], 2, 2)
        return GazeDistribution(mu=mu, cov_tril=eye.clone())


class HeteroscedasticGaussian2DHead(BaseProbHead):
    """S1-Gauss: mu + full 2x2 Cholesky via raw_to_cholesky (bounded std)."""
    def __init__(self, feat_dim: int, out_scale: float = 1.0,
                 min_std: float = 0.05, max_std: float = 30.0):
        super().__init__()
        self.out_scale = out_scale
        self.min_std, self.max_std = min_std, max_std
        self.mu_head = nn.Linear(feat_dim, 2)
        self.cov_head = nn.Linear(feat_dim, 3)

    def forward(self, h, num_particles=None):
        mu = self.mu_head(h) * self.out_scale
        raw = self.cov_head(h)
        # clamp raw so softplus(a)+min_std lands in [min_std, max_std]; bound L_10 too
        a_max = math.log(math.expm1(self.max_std - self.min_std))
        raw = torch.stack([
            raw[..., 0].clamp(max=a_max),
            raw[..., 1].clamp(-self.max_std, self.max_std),
            raw[..., 2].clamp(max=a_max),
        ], dim=-1)
        L = raw_to_cholesky(raw, min_std=self.min_std)
        return GazeDistribution(mu=mu, cov_tril=L)


class TIP2024LatentParticleHead(BaseProbHead):
    """S1-TIP24: latent-space MC particle head (Zhong et al., TIP 2024).

    h -> (z_mu, z_logvar) in R^D; N reparameterized samples decoded by a
    nonlinear MLP to 2D gaze particles; moments from the particle cloud.
    """
    def __init__(self, feat_dim: int, latent_dim: int = 64, out_scale: float = 1.0):
        super().__init__()
        self.latent_dim, self.out_scale = latent_dim, out_scale
        self.z_mu = nn.Linear(feat_dim, latent_dim)
        self.z_logvar = nn.Linear(feat_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.ReLU(inplace=True),
            nn.Linear(latent_dim, latent_dim), nn.ReLU(inplace=True),
            nn.Linear(latent_dim, 2),
        )

    def encode(self, h):
        mu_z = self.z_mu(h)
        logvar_z = self.z_logvar(h).clamp(-20.0, 10.0)
        return mu_z, logvar_z

    def forward_latent(self, h, num_particles: int = 32):
        """Returns (GazeDistribution, mu_z, logvar_z); latent params feed KL/EDS losses."""
        mu_z, logvar_z = self.encode(h)
        std = torch.exp(0.5 * logvar_z)
        eps = torch.randn(num_particles, *mu_z.shape, device=h.device, dtype=h.dtype)
        z = mu_z.unsqueeze(0) + eps * std.unsqueeze(0)          # (N, B, D)
        particles = self.decoder(z) * self.out_scale            # (N, B, 2)
        particles = particles.permute(1, 0, 2)                  # (B, N, 2)
        mu, cov_tril = moments_from_particles(particles)
        dist = GazeDistribution(mu=mu, cov_tril=cov_tril, particles=particles)
        return dist, mu_z, logvar_z

    def forward(self, h, num_particles: int = 32):
        return self.forward_latent(h, num_particles)[0]
