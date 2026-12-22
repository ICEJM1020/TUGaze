"""EYEDIAP adapter: session discovery, annotation parsing, GazeHub-style
perspective normalization, and GT conversion to 2D screen PoG (cm) + angle (deg).

Conventions follow the GazeHub rectification (Zhang et al. virtual-camera
normalization, focal 960, distance 600 mm), matching the user's existing
GazeEsti pipeline. Eyes are cropped 45 mm square around the 3D eyeball center
and resized to 112x112; face is cropped 200 mm square around the head center
and resized to 224x224.

File formats (EYEDIAP documentation):
  eye_tracking.txt     frame; RGB eye 2D (xl,yl,xr,yr); depth 2D x4; HD 2D x4;
                       3D eyeball centers (xl,yl,zl,xr,yr,zr) [m, camera frame]
  head_pose.txt        frame; R row-major x9; t x3 [m]
  screen_coordinates.txt  frame; target 2D (x,y) [screen px]; target 3D (x,y,z) [m]
  rgb_vga_calibration.txt  640x480 intrinsics
  Annotations/GazeStateExport/Data/{session}/gaze_state.txt  frame OK/BK/NL (CS & FT only)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tugaze.core.paths import data_path


def _data_root() -> Path:          # lazy: configs/config.yaml -> paths
    return data_path("eyediap_raw")


def _gazestate_root() -> Path:
    return data_path("eyediap_gazestate")

VGA_FPS = 25.0
NEW_FOCAL, NEW_DISTANCE = 960.0, 600.0     # GazeHub virtual camera (mm)
FACE_CROP_MM, EYE_CROP_MM = 200.0, 45.0
FACE_OUT, EYE_OUT = 224, 112
CANVAS = 896                                # normalized canvas (px), head maps to center


# ---------------- annotation parsing ----------------

def _load_semicolon(path: Path) -> np.ndarray:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or not re.match(r"^\d+;", line):
                continue
            rows.append([float(v) for v in line.split(";")])
    width = max(len(r) for r in rows)
    # pad tracking-lost rows (fewer columns, zeros) up to full width
    rows = [r + [0.0] * (width - len(r)) for r in rows]
    return np.asarray(rows)


def load_calibration(path: Path) -> np.ndarray:
    txt = path.read_text().split("[intrinsics]")[1].split("[R]")[0]
    rows = [[float(v) for v in line.split(";")] for line in txt.strip().splitlines()]
    return np.asarray(rows)


def load_extrinsics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Depth-camera -> RGB-camera transform: p_rgb = R_ext @ p_depth + T_ext."""
    txt = path.read_text()
    R = np.asarray([[float(v) for v in l.split(";")]
                    for l in txt.split("[R]")[1].split("[T]")[0].strip().splitlines()])
    T = np.asarray([float(l) for l in txt.split("[T]")[1].strip().splitlines()])
    return R, T


def load_session_annotations(session_dir: Path) -> dict:
    eye = _load_semicolon(session_dir / "eye_tracking.txt")
    head = _load_semicolon(session_dir / "head_pose.txt")
    tgt = _load_semicolon(session_dir / "screen_coordinates.txt")
    K = load_calibration(session_dir / "rgb_vga_calibration.txt")
    R_ext, T_ext = load_extrinsics(session_dir / "rgb_vga_calibration.txt")
    # transform all 3D quantities from the depth-camera frame into the RGB frame
    eye_3d_rgb = eye[:, 13:19].copy()
    nz = np.abs(eye_3d_rgb).sum(axis=1) > 1e-6
    eye_3d_rgb[nz, 0:3] = (R_ext @ eye_3d_rgb[nz, 0:3].T).T + T_ext
    eye_3d_rgb[nz, 3:6] = (R_ext @ eye_3d_rgb[nz, 3:6].T).T + T_ext
    head_t_rgb = (R_ext @ head[:, 10:13].T).T + T_ext
    # change of basis for the head orientation (head->camera map): R' = R_ext @ R
    head_R_rgb = np.matmul(R_ext, head[:, 1:10].reshape(-1, 3, 3))
    target_3d_rgb = (R_ext @ tgt[:, 3:6].T).T + T_ext
    gs_path = _gazestate_root() / session_dir.name / "gaze_state.txt"
    gaze_state = None
    if gs_path.exists():
        rows = [l.split() for l in gs_path.read_text().splitlines() if l.split()]
        gaze_state = {int(r[0]): r[1] for r in rows}
    return {
        "eye_2d": eye[:, 1:5],                          # (T, 4) xl,yl,xr,yr in RGB image
        "eye_3d": eye_3d_rgb,                           # (T, 6) meters, RGB camera frame
        "head_R": head_R_rgb,
        "head_t": head_t_rgb,
        "target_2d": tgt[:, 1:3],
        "target_3d": target_3d_rgb,
        "K": K,
        "R_ext": R_ext,
        "T_ext": T_ext,
        "gaze_state": gaze_state,
    }


def list_sessions(subject: str, targets=("CS", "DS")) -> list[Path]:
    """subject like 'p1' -> session dirs for the given target types (excl. FT)."""
    pid = int(subject.lstrip("p"))
    out = []
    for d in sorted(_data_root().glob(f"{pid}_*")):
        if any(f"_{t}_" in d.name for t in targets):
            out.append(d)
    return out


# ---------------- screen plane / GT conversion ----------------

SCREEN_PX = (1680, 1050)                   # session target coords space (view_session.py)


def load_screen_calibration(path: Path | None = None) -> dict:
    """Official screen calibration: metric pixel size (m/px) + screen pose in
    camera frame. Screen point: P = R @ [px*kx, py*ky, 0] + T."""
    path = path or (_data_root().parent / "Metadata" / "ScreenCalibration" / "screen_calibration.txt")
    txt = path.read_text()
    kx = float(txt.split("[k_x]")[1].split("[k_y]")[0])
    ky = float(txt.split("[k_y]")[1].split("[R]")[0])
    R = np.asarray([[float(v) for v in l.split(";")]
                    for l in txt.split("[R]")[1].split("[T]")[0].strip().splitlines()])
    T = np.asarray([float(l) for l in txt.split("[T]")[1].strip().splitlines()])
    return {"kx": kx, "ky": ky, "R": R, "T": T}


def pog_cm_and_angle(eye_3d: np.ndarray, target_3d: np.ndarray,
                     screen: dict) -> tuple[np.ndarray, np.ndarray]:
    """PoG (cm, screen-center origin, y up) and gaze angle (deg: pitch, yaw).

    PoG: project target onto the calibrated screen plane, back out screen px,
    then to cm relative to screen center. Angle: on the eye-midpoint -> target
    vector in the RGB camera frame (gaze points +z): yaw = atan2(-gx, gz),
    pitch = asin(gy); pitch > 0 = looking down, yaw > 0 = looking left.
    """
    rel = target_3d - screen["T"]
    px = rel @ screen["R"][:, 0] / screen["kx"]
    py = rel @ screen["R"][:, 1] / screen["ky"]
    cm_x = (px - SCREEN_PX[0] / 2) * screen["kx"] * 100.0
    cm_y = -(py - SCREEN_PX[1] / 2) * screen["ky"] * 100.0     # y up
    pog_cm = np.stack([cm_x, cm_y], axis=1).astype(np.float32)

    mid = 0.5 * (eye_3d[:, 0:3] + eye_3d[:, 3:6])
    gaze = target_3d - mid
    gaze = gaze / np.linalg.norm(gaze, axis=1, keepdims=True)
    yaw = np.degrees(np.arctan2(-gaze[:, 0], gaze[:, 2]))
    pitch = np.degrees(np.arcsin(np.clip(gaze[:, 1], -1, 1)))
    angle = np.stack([pitch, yaw], axis=1).astype(np.float32)
    return pog_cm, angle


# ---------------- GazeHub-style normalization ----------------

class Normalizer:
    """Virtual-camera perspective normalization (replicates GazeHub norm class)."""

    def __init__(self, center, head_rot, K, canvas=CANVAS):
        self.center = np.asarray(center, np.float64)
        R = np.asarray(head_rot, np.float64)
        dc = np.linalg.norm(self.center)
        S = np.diag([1.0, 1.0, NEW_DISTANCE / dc])
        xaxis = R[:, 0]
        z = self.center / dc
        y = np.cross(z, xaxis); y /= np.linalg.norm(y)
        x = np.cross(y, z); x /= np.linalg.norm(x)
        self.R = np.array([x, y, z])
        self.M = S @ self.R
        self.Cn = np.array([[NEW_FOCAL, 0, canvas / 2], [0, NEW_FOCAL, canvas / 2], [0, 0, 1]])
        self.W = self.Cn @ self.M @ np.linalg.inv(K)
        self.canvas = canvas

    def warp(self, img):
        return cv2.warpPerspective(img, self.W, (self.canvas, self.canvas))

    def project_3d(self, p3):
        p = self.Cn @ (self.M @ np.asarray(p3, np.float64))
        return p[:2] / p[2]


def crop_square(img, center, side_px, out_size):
    x1 = int(round(center[0] - side_px / 2)); y1 = int(round(center[1] - side_px / 2))
    x1 = max(0, min(x1, img.shape[1] - int(side_px)))
    y1 = max(0, min(y1, img.shape[0] - int(side_px)))
    patch = img[y1:y1 + int(side_px), x1:x1 + int(side_px)]
    if patch.size == 0:
        return None
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def px_per_mm() -> float:
    return NEW_FOCAL / NEW_DISTANCE          # 1.6


def normalize_frame(bgr, head_t, head_R, eye_3d, K):
    """Returns dict(left_eye, right_eye, face) or None if crops fall off-canvas
    or the 3D eye positions are tracking-lost (zero / non-finite).

    EYEDIAP 3D annotations are in METERS; the GazeHub virtual camera is in MM,
    so all 3D inputs are scaled by 1000 here.
    """
    if not np.isfinite(eye_3d).all() or np.abs(eye_3d).sum() < 1e-6:
        return None
    norm = Normalizer(np.asarray(head_t) * 1000.0, head_R, K)
    im = norm.warp(bgr)
    c = CANVAS / 2.0
    face = crop_square(im, (c, c), FACE_CROP_MM * px_per_mm(), FACE_OUT)
    side = EYE_CROP_MM * px_per_mm()
    left = crop_square(im, norm.project_3d(np.asarray(eye_3d[0:3]) * 1000.0), side, EYE_OUT)
    right = crop_square(im, norm.project_3d(np.asarray(eye_3d[3:6]) * 1000.0), side, EYE_OUT)
    if face is None or left is None or right is None:
        return None
    return {"left_eye": left, "right_eye": right, "face": face}
