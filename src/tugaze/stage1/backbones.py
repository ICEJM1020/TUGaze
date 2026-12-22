"""Stage 1 dual-stream backbone (framework doc §4.2).

Eyes (112x112) share one encoder; face (224x224) has its own; optional
normalized geometry features are fused via MLP to h_t in R^feat_dim.

Backbone ablation (Phase 1.3): arch in {resnet18, convnext_tiny, vit_b_16}
(torchvision has no ViT-Small; vit_b_16 is the closest stock option).
For ViT, eye inputs at 112x112 use interpolated positional embeddings.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class _VitEncoder(nn.Module):
    """ViT-B/16 wrapper with positional-embedding interpolation for any input size."""
    def __init__(self, feat_dim: int, pretrained: bool):
        super().__init__()
        self.net = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.heads = nn.Linear(self.net.hidden_dim, feat_dim)

    def forward(self, x):
        enc = self.net.encoder
        pos0 = enc.pos_embedding
        gs = int((pos0.shape[1] - 1) ** 0.5)
        gh, gw = x.shape[2] // 16, x.shape[3] // 16
        img_size0 = self.net.image_size
        self.net.image_size = x.shape[2]      # bypass torchvision's fixed-size assert
        if (gh, gw) != (gs, gs):
            grid = pos0[:, 1:].reshape(1, gs, gs, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(grid, size=(gh, gw), mode="bicubic", align_corners=False)
            enc.pos_embedding = nn.Parameter(
                torch.cat([pos0[:, :1], grid.flatten(2).transpose(1, 2)], dim=1), requires_grad=False)
        out = self.net(x)
        enc.pos_embedding = pos0
        self.net.image_size = img_size0
        return out


def _make_encoder(arch: str, feat_dim: int, pretrained: bool) -> nn.Module:
    if arch == "resnet18":
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, feat_dim)
        return net
    if arch == "convnext_tiny":
        net = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, feat_dim)
        return net
    if arch == "vit_b_16":
        return _VitEncoder(feat_dim, pretrained)
    raise ValueError(f"unknown backbone arch {arch!r}")


class DualStreamEyeFaceBackbone(nn.Module):
    def __init__(self, feat_dim: int = 256, pretrained: bool = True,
                 head_geom_dim: int = 12, dropout: float = 0.0, arch: str = "resnet18"):
        super().__init__()
        self.eye_encoder = _make_encoder(arch, feat_dim // 2, pretrained)   # shared by both eyes
        self.face_encoder = _make_encoder(arch, feat_dim // 2, pretrained)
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
