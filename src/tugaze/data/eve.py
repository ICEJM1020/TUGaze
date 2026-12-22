"""EVE adapter: official pre-normalized dual-stream videos + h5 annotations.

EVE ships per-step normalized videos ({camera}_eyes.mp4: left|right 128x128
side-by-side as 256x128; {camera}_face.mp4: 256x256) plus {camera}.h5 with
gaze/PoG/head-pose labels and per-modality validity. We read frames on demand
(sequential decode within a step, random access across steps) and convert PoG
to cm (screen-center origin).

PoG note: *_PoG_tobii are in screen PIXELS (1920x1080, top-left origin),
verified from value ranges; converted here to cm, screen-center origin, y up.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import h5py
import numpy as np

from tugaze.core.paths import data_path

CAMERAS = ("basler", "webcam_c", "webcam_l", "webcam_r")
FPS = {"basler": 60.0, "webcam_c": 30.0, "webcam_l": 30.0, "webcam_r": 30.0}
# EVE screen: 1920x1080 px, 24" 16:9 (~53.1x29.9 cm). Raw *_PoG_tobii are in
# screen PIXELS with top-left origin (verified from value ranges across steps).
SCREEN_W_CM, SCREEN_H_CM = 53.1, 29.9
SCREEN_W_PX, SCREEN_H_PX = 1920, 1080


def list_steps(subject: str, root: Path | None = None) -> list[Path]:
    root = root or data_path("eve_raw")
    return sorted(d for d in (root / subject).iterdir() if d.is_dir())


def load_step_annotations(step_dir: Path, camera: str = "basler") -> dict:
    """Labels for one step/camera. PoG mm -> cm; validity flags kept."""
    with h5py.File(step_dir / f"{camera}.h5", "r") as f:
        def get(name):
            return np.asarray(f[f"{name}/data"]), np.asarray(f[f"{name}/validity"])
        pog, pog_v = get("face_PoG_tobii")
        lg, lg_v = get("left_g_tobii")
        rg, rg_v = get("right_g_tobii")
        lp, lp_v = get("left_p")
        rp, rp_v = get("right_p")
        hr, hr_v = get("head_rvec")
        ht, _ = get("head_tvec")
        lo, _ = get("left_o")
        ro, _ = get("right_o")
    cm_per_px = np.array([SCREEN_W_CM / SCREEN_W_PX, SCREEN_H_CM / SCREEN_H_PX])
    center_px = np.array([SCREEN_W_PX / 2, SCREEN_H_PX / 2])
    # 12-dim geometry: [head_rvec(3), head_tvec(3), left_o(3), right_o(3)]
    head_geom = np.concatenate([hr.reshape(-1, 3), ht.reshape(-1, 3), lo, ro], axis=1)
    out = {
        "pog_cm": ((pog - center_px) * cm_per_px * [1.0, -1.0]).astype(np.float32),
        # *_g_tobii: 2D gaze angles (rad) per eye; store binocular mean as (pitch, yaw) deg
        "angle_deg": np.degrees(0.5 * (lg + rg)).astype(np.float32),
        "valid_mask": pog_v & lg_v & rg_v,
        "blink_mask": ~(lp_v & rp_v),                   # pupil lost on both eyes
        "head_geom": head_geom.astype(np.float32),
        "fps": FPS[camera],
    }
    return out


class EveStepReader:
    """Sequential video reader for one step: yields per-frame dual-stream crops.

    eyes video: 256x128 (left|right side by side); face video: 256x256.
    Eyes resized to 112x112, face to 224x224.
    """

    def __init__(self, step_dir: Path, camera: str = "basler"):
        self.eyes = cv2.VideoCapture(str(step_dir / f"{camera}_eyes.mp4"))
        self.face = cv2.VideoCapture(str(step_dir / f"{camera}_face.mp4"))

    def read(self):
        ok_e, eyes = self.eyes.read()
        ok_f, face = self.face.read()
        if not (ok_e and ok_f):
            return None
        left, right = eyes[:, :128], eyes[:, 128:]
        return {
            "left_eye": cv2.resize(left, (112, 112)),
            "right_eye": cv2.resize(right, (112, 112)),
            "face": cv2.resize(face, (224, 224)),
        }

    def release(self):
        self.eyes.release()
        self.face.release()


def parse_subject_step(name: str) -> tuple[str, str]:
    m = re.match(r"(step\d+)_(.+)", name)
    return (m.group(1), m.group(2)) if m else (name, "")
