"""Stage 1 -> Stage 2-4 offline sequence cache exporter (framework doc §3.2).

Reads the processed frame cache, runs the trained model per sequence, and
writes the golden-interface HDF5 files (gt/*, obs_raw/* incl. N=64 particles,
obs_cal/{cal_id}/*, degradation/meta).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from tugaze.core import cache_io
from tugaze.stage1.calibrators import IsotonicCDFCalibrator

CAM_ID = {"eyediap": "default", "eve": "basler"}


def ckpt_hash(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:8]


def _decode_batch(h, keys, idx):
    out = {k: np.stack([cv2.imdecode(np.asarray(h[f"imgs/{k}"][t]), cv2.IMREAD_COLOR)
                        for t in idx]) for k in keys}
    return out


def _predict_sequence(model, h, device, batch_size, n_particles, rng):
    """Predict over one processed-cache file (order preserved, T labels -> T rows).

    Only valid frames are decoded and run through the model: EYEDIAP has a few
    frames (all valid_mask=False) with no image data, which cannot be decoded.
    Invalid frames keep zero-filled observations; downstream filters on gt/valid_mask.
    """
    T = h["labels/pog_cm"].shape[0]
    has_geom = "head_geom" in h["labels"]
    valid_idx = np.flatnonzero(np.asarray(h["labels/valid_mask"], bool))
    mus, trils, parts = [], [], []
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    with torch.no_grad():
        for s in range(0, len(valid_idx), batch_size):
            idx = valid_idx[s: s + batch_size]
            imgs = _decode_batch(h, ("left_eye", "right_eye", "face"), idx)
            tensors = []
            for k in ("left_eye", "right_eye", "face"):
                x = imgs[k][..., ::-1].astype(np.float32) / 255.0
                x = (x - mean) / std
                tensors.append(torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device))
            geom = torch.from_numpy(np.asarray(h["labels/head_geom"][idx], np.float32)).to(device) \
                if has_geom else None
            out = model(*tensors, geom)
            dist = out[0] if isinstance(out, tuple) else out
            mu = dist.mu.cpu().numpy()
            L = dist.cov_tril.cpu().numpy()
            if dist.particles is not None and dist.particles.shape[1] >= n_particles:
                p = dist.particles[:, :n_particles].cpu().numpy()
            else:                                        # sample from the Gaussian
                eps = rng.normal(0, 1, (len(idx), n_particles, 2)).astype(np.float32)
                p = mu[:, None, :] + np.einsum("nki,nij->nkj", eps, L)
            mus.append(mu); trils.append(L); parts.append(p)
    mu = np.zeros((T, 2), np.float32)
    L = np.zeros((T, 2, 2), np.float32)
    p = np.zeros((T, n_particles, 2), np.float32)
    if valid_idx.size:
        mu[valid_idx], L[valid_idx], p[valid_idx] = (np.concatenate(mus),
                                                     np.concatenate(trils),
                                                     np.concatenate(parts))
    return mu, L, p


def export_file(model, src_path, out_root, *, dataset, stage1_exp_id, degradation_tag,
                split_tag, oof_fold_id, ckpt, calibrator=None, device="cuda",
                batch_size=128, n_particles=64, seed=0):
    """Export one sequence; returns the written path."""
    rng = np.random.default_rng(seed)
    with h5py.File(src_path, "r") as h:
        mu, L, parts = _predict_sequence(model, h, device, batch_size, n_particles, rng)
        labels = {k: np.asarray(h[f"labels/{k}"]) for k in
                  ("pog_cm", "angle_deg", "regime_id", "valid_mask", "frame_idx")}
        a = h.attrs
        attrs = dict(dataset=dataset, subject_id=str(a["subject"]),
                     cam_id=str(a.get("camera", CAM_ID[dataset])),
                     seq_id=str(a["session"]), degradation_tag=degradation_tag,
                     fps=float(a["fps"]),
                     screen_w_cm=float(a["screen_w_cm"]), screen_h_cm=float(a["screen_h_cm"]),
                     screen_w_px=float(a["screen_w_px"]), screen_h_px=float(a["screen_h_px"]),
                     view_dist_cm=float(a.get("view_dist_cm", 65.0)),
                     stage1_ckpt_hash=ckpt_hash(ckpt), oof_fold_id=int(oof_fold_id))
    out_path = cache_io.sequence_path(out_root, dataset, stage1_exp_id, degradation_tag,
                                      split_tag, attrs["subject_id"], attrs["cam_id"],
                                      attrs["seq_id"])
    T = len(mu)
    cache_io.write_sequence(
        out_path, attrs=attrs,
        gt_pog_cm=labels["pog_cm"], gt_angle_deg=labels["angle_deg"],
        gt_valid_mask=labels["valid_mask"], gt_regime_id=labels["regime_id"],
        obs_mu=mu, obs_cov_tril=L, obs_particles=parts,
        degradation_meta=np.zeros((T, 3), np.int16))          # clean export
    if calibrator is not None:
        y = labels["pog_cm"].astype(np.float32)
        if isinstance(calibrator, IsotonicCDFCalibrator):
            L_cal, f = calibrator.transform_cov_d2(L, mu, y)
            p_cal = calibrator.transform_particles_d2(parts, mu, f)
        else:
            L_cal = calibrator.transform_cov(L).astype(np.float32)
            p_cal = calibrator.transform_particles(parts, mu).astype(np.float32)
        cache_io.append_calibrated(out_path, calibrator.cal_id, mu, L_cal, p_cal)
    return out_path
