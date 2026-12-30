"""Frame-level Dataset over the preprocessed dual-stream HDF5 cache.

Cache layout per sequence file:
  imgs/{left_eye,right_eye,face} : vlen uint8 JPEG per frame
  labels/{pog_cm,angle_deg,head_geom,regime_id,valid_mask,frame_idx}
  attrs: dataset, subject, session, fps, screen params, fold_id
"""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from tugaze.data.degradations import DegradationConfig, apply_degradation

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _decode(jpeg: np.ndarray) -> np.ndarray:
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


class FrameCacheDataset(Dataset):
    """Random access over preprocessed frames across many sequence files."""

    def __init__(self, files: list[str | Path], augment: bool = False, seed: int = 0,
                 max_open: int = 32, frame_stride: int = 0, degrade_prob: float = 0.0):
        self.files = [str(f) for f in files]
        self.augment = augment
        self.degrade_prob = degrade_prob
        self._deg_cfg = DegradationConfig()
        self._rng = np.random.default_rng(seed)
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()
        self._max_open = max_open
        self.index = []                     # (file_id, frame_idx)
        for fid, f in enumerate(self.files):
            with h5py.File(f, "r") as h:
                n = h["labels/pog_cm"].shape[0]
                valid = np.asarray(h["labels/valid_mask"])
            idx = np.flatnonzero(valid)
            if frame_stride > 0:            # temporal downsampling (training only)
                idx = idx[::frame_stride]
            for t in idx:
                self.index.append((fid, int(t)))

    def __len__(self):
        return len(self.index)

    def _h(self, fid: int) -> h5py.File:
        f = self.files[fid]
        if f in self._handles:
            self._handles.move_to_end(f)
        else:
            self._handles[f] = h5py.File(f, "r")
            if len(self._handles) > self._max_open:      # LRU evict (EVE: thousands of shards)
                _, old = self._handles.popitem(last=False)
                old.close()
        return self._handles[f]

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        """Label-preserving photometric jitter only (NO flips — see historical bug 2)."""
        gamma = float(self._rng.uniform(0.8, 1.25))
        gain = float(self._rng.uniform(0.85, 1.15))
        lut = np.clip((np.linspace(0, 1, 256) ** gamma) * gain * 255, 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)

    def _shift_scale(self, img: np.ndarray) -> np.ndarray:
        """Light scale/translate jitter (suppresses identity/position memorization)."""
        h, w = img.shape[:2]
        s = float(self._rng.uniform(0.9, 1.1))
        dx, dy = self._rng.uniform(-0.05, 0.05, 2) * np.array([w, h])
        M = np.array([[s, 0, dx + w * (1 - s) / 2], [0, s, dy + h * (1 - s) / 2]],
                     dtype=np.float32)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    def __getitem__(self, i: int) -> dict:
        fid, t = self.index[i]
        h = self._h(fid)
        imgs = {k: _decode(np.asarray(h[f"imgs/{k}"][t]))
                for k in ("left_eye", "right_eye", "face")}
        synth_regime = None
        if self.degrade_prob > 0 and self._rng.random() < self.degrade_prob:
            # Level-2 (Proposal §9.2): label-preserving degradation, blink-calibrated;
            # 75% occlusion / 25% illumination (strong-occlusion tilt)
            deg_type = 1 if self._rng.random() < 0.75 else 2
            severity = int(self._rng.integers(1, 4))
            imgs = apply_degradation(imgs, deg_type, severity, self._rng, self._deg_cfg)
            synth_regime = 6 if deg_type == 1 else 7
        out = {}
        for k, img in imgs.items():
            if self.augment:
                img = self._shift_scale(img)
                img = self._photometric(img)
            img = img[..., ::-1].astype(np.float32) / 255.0     # BGR->RGB
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
            out[k] = torch.from_numpy(img.transpose(2, 0, 1))
        labels = h["labels"]
        out["pog_cm"] = torch.from_numpy(np.asarray(labels["pog_cm"][t], np.float32))
        out["angle_deg"] = torch.from_numpy(np.asarray(labels["angle_deg"][t], np.float32))
        if "head_geom" in labels:
            out["head_geom"] = torch.from_numpy(np.asarray(labels["head_geom"][t], np.float32))
        if "regime_id" in labels:
            out["regime_id"] = synth_regime if synth_regime is not None \
                else int(labels["regime_id"][t])
        out["subject"] = str(h.attrs["subject"])
        out["frame_idx"] = int(labels["frame_idx"][t])
        out["file"] = self.files[fid]
        return out


def files_for_subjects(cache_root: str | Path, subjects: list[str]) -> list[Path]:
    root = Path(cache_root)
    files = []
    for s in subjects:
        files.extend(sorted((root / s).glob("*.h5")))
    return files


def load_splits(name: str) -> dict:
    path = Path(__file__).resolve().parents[3] / "splits" / f"{name}_splits.json"
    return json.loads(path.read_text())
