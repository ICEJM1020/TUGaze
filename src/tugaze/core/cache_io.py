"""HDF5 offline sequence cache reader/writer (framework doc §3.2 schema).

Golden interface from Stage 1 to Stage 2-4. One file per sequence:
  cache/{dataset}/{stage1_exp_id}/{degradation_tag}/{split_tag}/subj_{id}/cam_{cam}_seq_{seq}.h5
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

REQUIRED_ATTRS = [
    "dataset", "subject_id", "cam_id", "seq_id", "degradation_tag", "fps",
    "screen_w_cm", "screen_h_cm", "screen_w_px", "screen_h_px", "view_dist_cm",
    "stage1_ckpt_hash", "oof_fold_id",
]


def sequence_path(root, dataset, stage1_exp_id, degradation_tag, split_tag,
                  subject_id, cam_id="default", seq_id=0) -> Path:
    return (Path(root) / dataset / stage1_exp_id / degradation_tag / split_tag
            / f"subj_{subject_id}" / f"cam_{cam_id}_seq_{seq_id}.h5")


def write_sequence(path, *, attrs: dict, gt_pog_cm, obs_mu, obs_cov_tril,
                   gt_angle_deg=None, gt_valid_mask=None, gt_regime_id=None,
                   obs_particles=None, obs_aleatoric_tril=None, obs_epistemic_tril=None,
                   degradation_meta=None) -> Path:
    """Write one sequence file conforming to the §3.2 schema."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    missing = [k for k in REQUIRED_ATTRS if k not in attrs]
    if missing:
        raise ValueError(f"missing required attrs: {missing}")
    T = len(gt_pog_cm)
    with h5py.File(path, "w") as f:
        for k, v in attrs.items():
            f.attrs[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
        gt = f.create_group("gt")
        gt.create_dataset("pog_cm", data=np.asarray(gt_pog_cm, np.float32))
        if gt_angle_deg is not None:
            gt.create_dataset("angle_deg", data=np.asarray(gt_angle_deg, np.float32))
        gt.create_dataset("valid_mask",
                          data=np.ones(T, bool) if gt_valid_mask is None else np.asarray(gt_valid_mask, bool))
        if gt_regime_id is not None:
            gt.create_dataset("regime_id", data=np.asarray(gt_regime_id, np.uint8))
        raw = f.create_group("obs_raw")
        raw.create_dataset("mu", data=np.asarray(obs_mu, np.float32))
        raw.create_dataset("cov_tril", data=np.asarray(obs_cov_tril, np.float32))
        if obs_particles is not None:
            raw.create_dataset("particles", data=np.asarray(obs_particles, np.float32))
        if obs_aleatoric_tril is not None:
            raw.create_dataset("aleatoric_tril", data=np.asarray(obs_aleatoric_tril, np.float32))
        if obs_epistemic_tril is not None:
            raw.create_dataset("epistemic_tril", data=np.asarray(obs_epistemic_tril, np.float32))
        if degradation_meta is not None:
            f.create_dataset("degradation/meta", data=np.asarray(degradation_meta, np.int16))
    return path


def append_calibrated(path, cal_id: str, mu, cov_tril, particles=None) -> None:
    """Append a calibrated observation version under obs_cal/{cal_id}/ (multi-version coexistence)."""
    with h5py.File(path, "a") as f:
        if f"obs_cal/{cal_id}" in f:
            raise ValueError(f"cal_id {cal_id!r} already exists in {path}")
        g = f.create_group(f"obs_cal/{cal_id}")
        g.create_dataset("mu", data=np.asarray(mu, np.float32))
        g.create_dataset("cov_tril", data=np.asarray(cov_tril, np.float32))
        if particles is not None:
            g.create_dataset("particles", data=np.asarray(particles, np.float32))


def read_sequence(path) -> dict:
    """Read a sequence file back into nested dicts of numpy arrays (+ parsed attrs)."""
    def _read_group(g):
        return {k: np.asarray(g[k]) for k in g.keys()}

    out = {"attrs": {}, "gt": {}, "obs_raw": {}, "obs_cal": {}, "degradation_meta": None}
    with h5py.File(path, "r") as f:
        for k, v in f.attrs.items():
            if isinstance(v, bytes):
                v = v.decode()
            if isinstance(v, str) and v[:1] in "[{":
                v = json.loads(v)
            out["attrs"][k] = v
        out["gt"] = _read_group(f["gt"])
        out["obs_raw"] = _read_group(f["obs_raw"])
        if "obs_cal" in f:
            out["obs_cal"] = {cid: _read_group(f[f"obs_cal/{cid}"]) for cid in f["obs_cal"].keys()}
        if "degradation/meta" in f:
            out["degradation_meta"] = np.asarray(f["degradation/meta"])
    return out
