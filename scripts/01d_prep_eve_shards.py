"""Dump EVE steps into the same preprocessed frame-cache schema as EYEDIAP
(pre-decoded shards, avoiding repeated video decode at training time).

Output: {out_root}/{subject}/{step}_{camera}.h5

Usage: python scripts/01d_prep_eve_shards.py --subjects train01 train02 --camera basler
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from tugaze.core.paths import data_path
from tugaze.core.regimes import annotate_regimes
from tugaze.data import eve as ev

OUT_ROOT = data_path("processed_root") / "eve"
JPEG_Q = 95
import cv2


def dump_step(step_dir: Path, subject: str, camera: str, out_root: Path) -> str:
    out_path = out_root / subject / f"{step_dir.name}_{camera}.h5"
    if out_path.exists():
        return f"exists: {out_path}"
    ann = ev.load_step_annotations(step_dir, camera)
    T = len(ann["pog_cm"])
    regime = annotate_regimes(ann["angle_deg"], ann["fps"], ann["valid_mask"],
                              native_blink_mask=ann["blink_mask"])
    reader = ev.EveStepReader(step_dir, camera)
    imgs = {"left_eye": [], "right_eye": [], "face": []}
    t = 0
    while t < T:
        frame = reader.read()
        if frame is None:
            break
        for k in imgs:
            imgs[k].append(np.frombuffer(
                cv2.imencode(".jpg", frame[k], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1], np.uint8))
        t += 1
    reader.release()
    if t < T:
        return f"short video ({t}/{T}): {step_dir.name}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(out_path, "w") as f:
        f.attrs.update(dataset="eve", subject=subject, session=step_dir.name,
                       camera=camera, fps=ann["fps"], coord_space="pog_cm",
                       screen_w_cm=ev.SCREEN_W_CM, screen_h_cm=ev.SCREEN_H_CM,
                       screen_w_px=ev.SCREEN_W_PX, screen_h_px=ev.SCREEN_H_PX)
        g = f.create_group("imgs")
        for k in imgs:
            d = g.create_dataset(k, (T,), dtype=vlen)
            d[:] = imgs[k]
        lb = f.create_group("labels")
        lb.create_dataset("pog_cm", data=ann["pog_cm"])
        lb.create_dataset("angle_deg", data=ann["angle_deg"])
        lb.create_dataset("head_geom", data=ann["head_geom"])
        lb.create_dataset("regime_id", data=regime.astype(np.uint8))
        lb.create_dataset("valid_mask", data=ann["valid_mask"])
        lb.create_dataset("frame_idx", data=np.arange(T))
    return f"wrote {out_path} ({int(ann['valid_mask'].sum())}/{T} valid)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--camera", default="basler", choices=list(ev.CAMERAS))
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args()
    for s in args.subjects:
        steps = ev.list_steps(s)
        if args.max_steps:
            steps = steps[: args.max_steps]
        for st in steps:
            print(dump_step(st, s, args.camera, Path(args.out_root)), flush=True)


if __name__ == "__main__":
    main()
