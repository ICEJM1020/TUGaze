"""Phase 1.1 data statistics report + dual-stream / degradation QC grids.

Outputs to runs/data_report/:
  data_report.json        per-fold subject/frame counts, regime shares
  qc_grid_crops.png       sampled left/right/face crops with GT overlay
  qc_grid_degradation.png label-preserving degradation examples

Usage: python scripts/01c_data_report.py [--cache-root ...]
"""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tugaze.core.paths import data_path
from tugaze.core.regimes import REGIME_NAMES
from tugaze.data import degradations as dg

ROOT = Path(__file__).resolve().parent.parent
REGIME_COLOR = "#2f6fb2"          # single-hue bars (magnitude job)


def decode(h, group, t):
    return cv2.imdecode(np.asarray(h[f"imgs/{group}"][t]), cv2.IMREAD_COLOR)


def collect_stats(cache_root: Path) -> dict:
    splits = json.loads((ROOT / "splits" / "eyediap_splits.json").read_text())
    per_fold = []
    totals = {"frames": 0, "valid": 0, "regimes": np.zeros(8, int)}
    for fold in splits["folds"]:
        row = {"fold_id": fold["fold_id"]}
        for key in ("train_subjects", "test_subjects"):
            n_frames = n_valid = 0
            for s in fold[key]:
                for f in sorted((cache_root / s).glob("*.h5")):
                    with h5py.File(f, "r") as h:
                        vm = np.asarray(h["labels/valid_mask"])
                        reg = np.asarray(h["labels/regime_id"])
                    n_frames += len(vm)
                    n_valid += int(vm.sum())
                    if key == "test_subjects":
                        totals["regimes"] += np.bincount(reg[vm], minlength=8)
            row[key] = {"subjects": len(fold[key]), "frames": n_frames, "valid": n_valid}
            totals["frames"] += n_frames
        per_fold.append(row)
    regime_share = {REGIME_NAMES[r]: int(v) for r, v in enumerate(totals["regimes"])}
    return {"per_fold": per_fold, "totals": {"frames": totals["frames"]},
            "regime_counts_test_subjects": regime_share}


def qc_crops(cache_root: Path, out_png: Path, n_rows: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    files = sorted(cache_root.glob("p*/*.h5"))
    picks = rng.choice(len(files), size=min(n_rows, len(files)), replace=False)
    fig, axes = plt.subplots(len(picks), 3, figsize=(8, 2.6 * len(picks)))
    for i, fi in enumerate(picks):
        with h5py.File(files[fi], "r") as h:
            vm = np.asarray(h["labels/valid_mask"])
            t = int(rng.choice(np.flatnonzero(vm)))
            imgs = [decode(h, k, t) for k in ("left_eye", "right_eye", "face")]
            pog = np.asarray(h["labels/pog_cm"][t])
            ang = np.asarray(h["labels/angle_deg"][t])
            reg = int(np.asarray(h["labels/regime_id"][t]))
            subj, sess = h.attrs["subject"], h.attrs["session"]
        for j, im in enumerate(imgs):
            axes[i, j].imshow(im[..., ::-1])
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(f"{subj}/{sess}\nf{t}", fontsize=8)
        axes[i, 2].set_title(f"PoG ({pog[0]:.1f}, {pog[1]:.1f}) cm  "
                             f"pitch/yaw ({ang[0]:.1f}, {ang[1]:.1f}) deg  {REGIME_NAMES[reg]}",
                             fontsize=8, loc="left")
    for j, name in enumerate(("left_eye", "right_eye", "face")):
        axes[0, j].set_xlabel(name, fontsize=9)
    fig.suptitle("Dual-stream crop QC (random valid frames)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def qc_degradation(cache_root: Path, out_png: Path, n_rows: int = 6, seed: int = 1):
    rng = np.random.default_rng(seed)
    cfg = dg.DegradationConfig()
    files = sorted(cache_root.glob("p*/*.h5"))
    fig, axes = plt.subplots(n_rows, 4, figsize=(9, 2.3 * n_rows))
    for i in range(n_rows):
        with h5py.File(files[rng.integers(len(files))], "r") as h:
            vm = np.asarray(h["labels/valid_mask"])
            t = int(rng.choice(np.flatnonzero(vm)))
            imgs = {k: decode(h, k, t) for k in ("left_eye", "right_eye", "face")}
        variants = [("clean L", imgs["left_eye"]),
                    ("occlusion L", dg.apply_degradation(imgs, 1, 2, rng, cfg)["left_eye"]),
                    ("illumination L", dg.apply_degradation(imgs, 2, 2, rng, cfg)["left_eye"]),
                    ("occlusion R", dg.apply_degradation(imgs, 1, 3, rng, cfg)["right_eye"])]
        for j, (name, im) in enumerate(variants):
            axes[i, j].imshow(im[..., ::-1])
            axes[i, j].set_title(name, fontsize=8)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.suptitle("Label-preserving degradation QC (eye crops)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def regime_bar(stats: dict, out_png: Path):
    counts = stats["regime_counts_test_subjects"]
    names = list(counts.keys())
    vals = np.array([counts[n] for n in names], dtype=float)
    share = vals / vals.sum() * 100
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(np.arange(len(names)), share, color=REGIME_COLOR, width=0.7)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("share of valid frames (%)")
    ax.set_title("EYEDIAP regime distribution (held-out subjects)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(share):
        if v > 2:
            ax.text(i, v + 0.5, f"{v:.0f}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(data_path("processed_root") / "eyediap"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs" / "data_report"))
    args = ap.parse_args()
    cache_root, out_dir = Path(args.cache_root), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = collect_stats(cache_root)
    (out_dir / "data_report.json").write_text(json.dumps(stats, indent=2))
    qc_crops(cache_root, out_dir / "qc_grid_crops.png")
    qc_degradation(cache_root, out_dir / "qc_grid_degradation.png")
    regime_bar(stats, out_dir / "regime_distribution.png")
    print(json.dumps(stats, indent=2))
    print(f"report written to {out_dir}")


if __name__ == "__main__":
    main()
