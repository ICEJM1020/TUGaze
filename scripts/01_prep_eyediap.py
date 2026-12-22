"""Preprocess EYEDIAP into the dual-stream frame cache (GazeHub normalization).

Output: {out_root}/{subject}/{session}.h5
  imgs/{left_eye,right_eye,face}: vlen uint8 JPEG per frame
  labels/{pog_cm,angle_deg,head_geom,regime_id,valid_mask,frame_idx}
  attrs: dataset/subject/session/fps/screen params/coord_space

Usage:
  python scripts/01_prep_eyediap.py [--subjects p1 p2 ...] [--workers 16]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tugaze.core.paths import data_path
from tugaze.core.regimes import annotate_regimes
from tugaze.data import eyediap as ed

OUT_ROOT = data_path("processed_root") / "eyediap"
JPEG_Q = 95


def process_session(args):
    session_dir, out_root = Path(args[0]), Path(args[1])
    out_path = out_root / f"p{session_dir.name.split('_')[0]}" / f"{session_dir.name}.h5"
    if out_path.exists():
        return str(out_path), -1
    try:
        ann = ed.load_session_annotations(session_dir)
    except Exception as e:
        return str(session_dir), f"parse error: {e}"
    vid_path = session_dir / "rgb_vga.mov"
    if not vid_path.exists():
        return str(session_dir), "no rgb_vga.mov (skipped: HD-only session)"

    screen = ed.load_screen_calibration()
    # screen calibration lives in the depth-camera frame; move it to the RGB frame
    screen = {"kx": screen["kx"], "ky": screen["ky"],
              "R": ann["R_ext"] @ screen["R"],
              "T": ann["R_ext"] @ screen["T"] + ann["T_ext"]}
    pog_cm, angle = ed.pog_cm_and_angle(ann["eye_3d"], ann["target_3d"], screen)
    # QC: reprojected screen px must match the recorded 2D target coords
    rel = ann["target_3d"] - screen["T"]
    px_rep = np.stack([rel @ screen["R"][:, 0] / screen["kx"],
                       rel @ screen["R"][:, 1] / screen["ky"]], axis=1)
    reproj_err = float(np.median(np.abs(px_rep - ann["target_2d"]).max(axis=1)))
    T = min(len(pog_cm), len(ann["head_t"]))
    gs = ann["gaze_state"]
    state = np.array([gs.get(t, "OK") if gs is not None else "OK" for t in range(T)])
    eye_ok = np.isfinite(ann["eye_3d"][:T]).all(axis=1) & (np.abs(ann["eye_3d"][:T]).sum(1) > 1e-6)
    valid = eye_ok & (state != "NL") & np.isfinite(pog_cm[:T]).all(axis=1)
    blink = state == "BK"
    regime = annotate_regimes(angle[:T], ed.VGA_FPS, valid & ~blink,
                              native_blink_mask=blink)

    cap = cv2.VideoCapture(str(vid_path))
    imgs = {"left_eye": [], "right_eye": [], "face": []}
    kept_img_ok = np.ones(T, bool)
    head_geom = np.zeros((T, 12), np.float32)
    t = 0
    while t < T:
        ok, frame = cap.read()
        if not ok:
            kept_img_ok[t:] = False
            break
        rvec = cv2.Rodrigues(ann["head_R"][t])[0].flatten()
        crops = ed.normalize_frame(frame, ann["head_t"][t], ann["head_R"][t],
                                   ann["eye_3d"][t], ann["K"])
        if crops is None:
            kept_img_ok[t] = False
            for k in imgs:
                imgs[k].append(np.zeros(1, np.uint8))
        else:
            for k in imgs:
                imgs[k].append(np.frombuffer(
                    cv2.imencode(".jpg", crops[k], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1],
                    np.uint8))
        eye2d = ann["eye_2d"][t] / np.array([640, 480, 640, 480])
        head_geom[t] = np.concatenate([
            eye2d, rvec, ann["head_t"][t],
            (np.linalg.norm(ann["eye_3d"][t, 0:3]), np.linalg.norm(ann["eye_3d"][t, 3:6]))])
        t += 1
    cap.release()
    while t < T:                                        # video shorter than annotations
        for k in imgs:
            imgs[k].append(np.zeros(1, np.uint8))
        t += 1
    kept_img_ok &= eye_ok
    valid &= kept_img_ok

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(out_path, "w") as f:
        f.attrs.update(dataset="eyediap", subject=f"p{session_dir.name.split('_')[0]}",
                       session=session_dir.name, fps=ed.VGA_FPS,
                       cam_K=ann["K"].flatten(), coord_space="pog_cm",
                       reproj_err_px=reproj_err,
                       screen_w_cm=float(ed.SCREEN_PX[0] * screen["kx"] * 100),
                       screen_h_cm=float(ed.SCREEN_PX[1] * screen["ky"] * 100),
                       screen_w_px=ed.SCREEN_PX[0], screen_h_px=ed.SCREEN_PX[1],
                       view_dist_cm=float(np.median(np.linalg.norm(ann["eye_3d"][:, 3:6], axis=1)) * 100))
        g = f.create_group("imgs")
        for k in imgs:
            d = g.create_dataset(k, (T,), dtype=vlen)
            d[:] = imgs[k]
        lb = f.create_group("labels")
        lb.create_dataset("pog_cm", data=pog_cm[:T])
        lb.create_dataset("angle_deg", data=angle[:T])
        lb.create_dataset("head_geom", data=head_geom)
        lb.create_dataset("regime_id", data=regime.astype(np.uint8))
        lb.create_dataset("valid_mask", data=valid)
        lb.create_dataset("frame_idx", data=np.arange(T))
    return str(out_path), int(valid.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    splits = json.loads((Path(__file__).resolve().parent.parent
                         / "splits" / "eyediap_splits.json").read_text())
    subjects = args.subjects or splits["subjects"]
    jobs = [(str(d), args.out_root) for s in subjects for d in ed.list_sessions(s)]
    print(f"{len(jobs)} sessions to process")
    with Pool(args.workers) as pool:
        for path, n in pool.imap_unordered(process_session, jobs):
            print(f"  {path}: {n}", flush=True)


if __name__ == "__main__":
    main()
