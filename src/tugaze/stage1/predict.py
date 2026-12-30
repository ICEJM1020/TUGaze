"""Shared Stage 1 model construction and batch prediction (eval/calibration/export)."""
from __future__ import annotations

import numpy as np
import torch

from tugaze.stage1.model import Stage1Model


def build_model(cfg_model: dict, dropout: float | None = None) -> Stage1Model:
    return Stage1Model(
        head=cfg_model["head"], feat_dim=cfg_model.get("feat_dim", 256),
        pretrained=False,
        head_geom_dim=cfg_model.get("head_geom_dim", 12),
        dropout=cfg_model.get("dropout", 0.0) if dropout is None else dropout,
        backbone=cfg_model.get("backbone", "resnet18"),
        head_kwargs=cfg_model.get("head_kwargs"),
        num_particles=cfg_model.get("num_particles_cache", 64))


def load_model(cfg_model: dict, ckpt_path: str, device: str = "cuda",
               dropout: float | None = None) -> Stage1Model:
    model = build_model(cfg_model, dropout=dropout)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def predict(model, loader, device, keep_particles: bool = False):
    outs = {"mu": [], "cov_tril": [], "aleatoric": [], "epistemic": [],
            "pog_cm": [], "angle_deg": [], "regime": [], "subject": []}
    if keep_particles:
        outs["particles"] = []
    with torch.no_grad():
        for batch in loader:
            inputs = (batch["left_eye"].to(device), batch["right_eye"].to(device),
                      batch["face"].to(device),
                      batch["head_geom"].to(device) if "head_geom" in batch else None)
            out = model(*inputs)
            dist = out[0] if isinstance(out, tuple) else out
            outs["mu"].append(dist.mu.cpu().numpy())
            outs["cov_tril"].append(dist.cov_tril.cpu().numpy())
            if dist.aleatoric_cov_tril is not None:
                outs["aleatoric"].append(dist.aleatoric_cov_tril.cpu().numpy())
                outs["epistemic"].append(dist.epistemic_cov_tril.cpu().numpy())
            if keep_particles and dist.particles is not None:
                outs["particles"].append(dist.particles.cpu().numpy())
            outs["pog_cm"].append(batch["pog_cm"].numpy())
            outs["angle_deg"].append(batch["angle_deg"].numpy())
            outs["regime"].append(batch["regime_id"].numpy())
            outs["subject"] += list(batch["subject"])
    return {k: (np.concatenate(v) if v and k != "subject" else v) for k, v in outs.items()}
