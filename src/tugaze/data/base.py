"""Batch container definitions (framework doc §2 data/base.py)."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DualStreamFrameBatch:
    """One batch of dual-stream frames for Stage 1."""
    left_eye: torch.Tensor      # (B, 3, 112, 112)
    right_eye: torch.Tensor     # (B, 3, 112, 112)
    face: torch.Tensor          # (B, 3, 224, 224)
    pog_cm: torch.Tensor        # (B, 2) GT screen PoG, origin at screen center
    head_geom: torch.Tensor | None = None   # (B, d_g) head pose / normalized eye-box features
    subject: tuple | None = None
    frame_idx: torch.Tensor | None = None
    valid_mask: torch.Tensor | None = None

    def to(self, device):
        return DualStreamFrameBatch(
            left_eye=self.left_eye.to(device), right_eye=self.right_eye.to(device),
            face=self.face.to(device), pog_cm=self.pog_cm.to(device),
            head_geom=None if self.head_geom is None else self.head_geom.to(device),
            subject=self.subject, frame_idx=self.frame_idx, valid_mask=self.valid_mask,
        )


@dataclass
class SequenceBatch:
    """One batch of cached sequences for Stage 2-4 (from HDF5 cache)."""
    mu: torch.Tensor            # (B, T, 2)
    cov_tril: torch.Tensor      # (B, T, 2, 2)
    pog_cm: torch.Tensor        # (B, T, 2)
    regime_id: torch.Tensor     # (B, T)
    valid_mask: torch.Tensor    # (B, T)
    particles: torch.Tensor | None = None   # (B, T, N, 2)
    subject: tuple | None = None
