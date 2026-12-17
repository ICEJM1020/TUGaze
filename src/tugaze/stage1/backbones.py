"""Stage 1 dual-stream backbone (framework doc §4.2).

Eyes (112x112) share one encoder; face (224x224) has its own; optional
normalized geometry features are fused via MLP to h_t in R^feat_dim.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _resnet18_encoder(feat_dim: int, pretrained: bool) -> nn.Module:
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    in_f = net.fc.in_features
    net.fc = nn.Linear(in_f, feat_dim)
    return net


class DualStreamEyeFaceBackbone(nn.Module):
    def __init__(self, feat_dim: int = 512, pretrained: bool = True,
                 head_geom_dim: int = 12, dropout: float = 0.0):
        super().__init__()
        self.eye_encoder = _resnet18_encoder(feat_dim // 2, pretrained)   # shared by both eyes
        self.face_encoder = _resnet18_encoder(feat_dim // 2, pretrained)
        self.head_geom_dim = head_geom_dim
        fusion_in = 3 * (feat_dim // 2) + (64 if head_geom_dim else 0)
        layers = [nn.Linear(fusion_in, feat_dim), nn.LayerNorm(feat_dim), nn.ReLU(inplace=True)]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.fusion = nn.Sequential(*layers)
        self.geom_encoder = (
            nn.Sequential(nn.Linear(head_geom_dim, 64), nn.ReLU(inplace=True))
            if head_geom_dim else None
        )
        self.feat_dim = feat_dim

    def forward(self, left_eye, right_eye, face, head_geom=None):
        l = self.eye_encoder(left_eye)
        r = self.eye_encoder(right_eye)
        f = self.face_encoder(face)
        parts = [l, r, f]
        if self.geom_encoder is not None:
            parts.append(self.geom_encoder(head_geom))
        return self.fusion(torch.cat(parts, dim=1))
