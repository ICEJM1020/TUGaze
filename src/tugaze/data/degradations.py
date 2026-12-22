"""Label-preserving synthetic degradations (framework doc §2 data/degradations.py).

Episode-based degradation of the *images only* (labels never change), with
episode lengths and strengths calibrated to EVE real-blink statistics
(Proposal §9.1). deg_type codes recorded in degradation/meta[:, 0]:
  0 none, 1 occlusion (eye mask / motion blur), 2 illumination shift
severity levels recorded in meta[:, 1]; frames_since_onset in meta[:, 2].
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Filled from EVE blink statistics (scripts/01b_blink_stats_eve.py); fall back
# to the literature range 150-300 ms @ 30-60 fps.
DEFAULT_EPISODE_LEN = (5, 18)


@dataclass
class DegradationConfig:
    occ_rate: float = 1 / 90            # per-frame occlusion episode onset prob
    illum_rate: float = 1 / 120         # per-frame illumination episode onset prob
    episode_len: tuple = DEFAULT_EPISODE_LEN
    single_eye_prob: float = 0.2        # else both eyes (stronger signal loss)
    blur_prob: float = 0.3              # motion blur instead of mask
    blur_kernel: tuple = (5, 15)
    occ_scale: tuple = (0.5, 0.9)       # mask size as fraction of eye crop
    face_eye_band: tuple = (0.25, 0.55)  # eye band in normalized face crop (fraction of H)
    gamma_range: tuple = (0.6, 1.4)
    gain_range: tuple = (0.8, 1.2)


def blink_episode_stats(valid_masks: list[np.ndarray], fps: float) -> dict:
    """Episode-length stats of invalid (blink) runs; calibration input."""
    lens = []
    for m in valid_masks:
        blink = ~np.asarray(m, dtype=bool)
        d = np.diff(np.concatenate(([0], blink.astype(np.int8), [0])))
        lens.extend((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).tolist())
    lens = np.asarray(lens, dtype=float) if lens else np.zeros(1)
    return {
        "n_episodes": int(len(lens)),
        "len_median_frames": float(np.median(lens)),
        "len_p05": float(np.percentile(lens, 5)),
        "len_p95": float(np.percentile(lens, 95)),
        "len_median_ms": float(np.median(lens) / fps * 1000.0),
        "suggested_episode_len": [int(np.percentile(lens, 5)), int(np.percentile(lens, 95))],
    }


class DegradationEpisodeScheduler:
    """Stateful per-sequence scheduler: emits (deg_type, severity, frames_since_onset) per frame."""

    def __init__(self, cfg: DegradationConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.reset()

    def reset(self):
        self.remaining = 0
        self.deg_type = 0
        self.severity = 0
        self.since = 0

    def step(self) -> tuple[int, int, int]:
        if self.remaining == 0:
            r = self.rng.random()
            if r < self.cfg.occ_rate:
                self._start(1)
            elif r < self.cfg.occ_rate + self.cfg.illum_rate:
                self._start(2)
        if self.remaining > 0:
            self.remaining -= 1
            meta = (self.deg_type, self.severity, self.since)
            self.since += 1
            return meta
        return (0, 0, 0)

    def _start(self, deg_type: int):
        lo, hi = self.cfg.episode_len
        self.remaining = int(self.rng.integers(lo, hi + 1))
        self.deg_type = deg_type
        self.severity = int(self.rng.integers(1, 4))
        self.since = 0


def apply_occlusion(imgs: dict, rng: np.random.Generator, cfg: DegradationConfig,
                    severity: int) -> dict:
    """Mask one/both eye crops (or motion-blur them), AND the matching eye band
    in the face crop — occluding only the eye crops leaks the cue through the
    face stream. Labels untouched."""
    out = dict(imgs)
    eyes = ["left_eye", "right_eye"]
    if rng.random() < cfg.single_eye_prob:
        eyes = [eyes[rng.integers(0, 2)]]
    # in the face crop the subject faces the camera: subject-left eye is on image right
    band_x = {"left_eye": (0.5, 1.0), "right_eye": (0.0, 0.5)}
    for k in eyes:
        img = out[k].copy()
        use_blur = rng.random() < cfg.blur_prob
        if use_blur:
            ksize = int(rng.integers(cfg.blur_kernel[0], cfg.blur_kernel[1] + 1)) | 1
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)
        else:
            h, w = img.shape[:2]
            s = rng.uniform(*cfg.occ_scale) * (0.6 + 0.2 * severity)
            mh, mw = int(h * s), int(w * s)
            y, x = int(rng.uniform(0, max(1, h - mh))), int(rng.uniform(0, max(1, w - mw)))
            img[y:y + mh, x:x + mw] = np.uint8(rng.integers(0, 40))  # dark patch
        out[k] = img

    face = out["face"].copy()
    fh, fw = face.shape[:2]
    y0, y1 = int(cfg.face_eye_band[0] * fh), int(cfg.face_eye_band[1] * fh)
    for k in eyes:
        xa, xb = band_x[k]
        x0, x1 = int(xa * fw), int(xb * fw)
        if use_blur:
            face[y0:y1, x0:x1] = cv2.GaussianBlur(face[y0:y1, x0:x1], (15, 15), 0)
        else:
            face[y0:y1, x0:x1] = np.uint8(rng.integers(0, 40))
    out["face"] = face
    return out


def apply_illumination(imgs: dict, rng: np.random.Generator, cfg: DegradationConfig,
                       severity: int) -> dict:
    """Gamma + gain shift on all three crops; labels untouched."""
    gamma = float(np.clip(rng.normal(1.0, 0.15 * severity), *cfg.gamma_range))
    gain = float(np.clip(rng.normal(1.0, 0.06 * severity), *cfg.gain_range))
    lut = np.clip((np.linspace(0, 1, 256) ** gamma) * gain * 255.0, 0, 255).astype(np.uint8)
    return {k: cv2.LUT(v, lut) for k, v in imgs.items()}


def apply_degradation(imgs: dict, deg_type: int, severity: int,
                      rng: np.random.Generator, cfg: DegradationConfig) -> dict:
    if deg_type == 1:
        return apply_occlusion(imgs, rng, cfg, severity)
    if deg_type == 2:
        return apply_illumination(imgs, rng, cfg, severity)
    return imgs
