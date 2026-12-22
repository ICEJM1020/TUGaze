"""Stage 1 model composition: backbone + probabilistic head."""
from __future__ import annotations

import torch.nn as nn

from tugaze.stage1.backbones import DualStreamEyeFaceBackbone
from tugaze.stage1.heads import (DeterministicHead, HeteroscedasticGaussian2DHead,
                                 TIP2024LatentParticleHead)

HEADS = {
    "det": DeterministicHead,
    "gaussian_2d": HeteroscedasticGaussian2DHead,
    "tip2024_particles": TIP2024LatentParticleHead,
}


class Stage1Model(nn.Module):
    def __init__(self, head: str = "gaussian_2d", feat_dim: int = 256, pretrained: bool = True,
                 head_geom_dim: int = 12, dropout: float = 0.0, backbone: str = "resnet18",
                 head_kwargs: dict | None = None, num_particles: int = 32):
        super().__init__()
        self.backbone = DualStreamEyeFaceBackbone(feat_dim=feat_dim, pretrained=pretrained,
                                                  head_geom_dim=head_geom_dim, dropout=dropout,
                                                  arch=backbone)
        self.head = HEADS[head](feat_dim=feat_dim, **(head_kwargs or {}))
        self.head_name = head
        self.num_particles = num_particles

    def forward(self, left_eye, right_eye, face, head_geom=None, num_particles=None):
        h = self.backbone(left_eye, right_eye, face, head_geom)
        n = num_particles or self.num_particles
        if isinstance(self.head, TIP2024LatentParticleHead):
            return self.head.forward_latent(h, n)               # (dist, mu_z, logvar_z)
        return self.head(h)
