"""Frame-level Dataset over the preprocessed dual-stream HDF5 cache.

Cache layout per sequence file:
  imgs/{left_eye,right_eye,face} : vlen uint8 JPEG per frame
  labels/{pog_cm,angle_deg,head_geom,regime_id,valid_mask,frame_idx}
  attrs: dataset, subject, session, fps, screen params, fold_id
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _decode(jpeg: np.ndarray) -> np.ndarray:
    return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)


class FrameCacheDataset(Dataset):
    """Random access over preprocessed frames across many sequence files."""

    def __init__(self, files: list[str | Path], augment: bool = False, seed: int = 0):
        self.files = [str(f) for f in files]
        self.augment = augment
        self._rng = np.random.default_rng(seed)
        self._handles: dict[str, h5py.File] = {}
        self.index = []                     # (file_id, frame_idx)
        for fid, f in enumerate(self.files):
            with h5py.File(f, "r") as h:
                n = h["labels/pog_cm"].shape[0]
                valid = np.asarray(h["labels/valid_mask"])
            for t in np.flatnonzero(valid):
                self.index.append((fid, int(t)))

    def __len__(self):
        return len(self.index)

    def _h(self, fid: int) -> h5py.File:
        f = self.files[fid]
        if f not in self._handles:
            self._handles[f] = h5py.File(f, "r")
        return self._handles[f]

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        """Label-preserving photometric jitter only (NO flips — see historical bug 2)."""
        gamma = float(self._rng.uniform(0.8, 1.25))
        gain = float(self._rng.uniform(0.85, 1.15))
        lut = np.clip((np.linspace(0, 1, 256) ** gamma) * gain * 255, 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)

    def __getitem__(self, i: int) -> dict:
        fid, t = self.index[i]
        h = self._h(fid)
        out = {}
        for k in ("left_eye", "right_eye", "face"):
            img = _decode(np.asarray(h[f"imgs/{k}"][t]))
            if self.augment:
                img = self._photometric(img)
            img = img[..., ::-1].astype(np.float32) / 255.0     # BGR->RGB
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
            out[k] = torch.from_numpy(img.transpose(2, 0, 1))
        labels = h["labels"]
        out["pog_cm"] = torch.from_numpy(np.asarray(labels["pog_cm"][t], np.float32))
        out["angle_deg"] = torch.from_numpy(np.asarray(labels["angle_deg"][t], np.float32))
        if "head_geom" in labels:
            out["head_geom"] = torch.from_numpy(np.asarray(labels["head_geom"][t], np.float32))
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
