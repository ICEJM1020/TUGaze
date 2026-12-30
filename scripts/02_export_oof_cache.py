"""Phase 1.5: export subject-disjoint OOF / official split sequence caches.

EYEDIAP (folds protocol): each fold's model (trained on the other K-1 folds)
exports that fold's held-out subjects with split_tag "oof".
EVE (official protocol): the main model exports val/test subjects; with --oof,
per-fold models (runs/<exp>/oof{k}) export the oof_folds held-out train subjects.

Also writes cache_stats.json (marginal prior p0 and shared subject bias Sigma_b)
at the cache root of the oof split.

Usage:
  python scripts/02_export_oof_cache.py --config configs/experiments/s1_gauss.yaml \
      --calibrator temp2d_v1 --exp-id s1_gauss_v1
"""
import argparse
import glob
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml

from tugaze.data.cached_frames_ds import files_for_subjects
from tugaze.stage1.calibrators import CALIBRATORS
from tugaze.stage1.exporter import export_file
from tugaze.stage1.predict import load_model, predict
from tugaze.data.cached_frames_ds import FrameCacheDataset
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = Path("cache")


def _fit_calibrator(cal_id, model, cfg, val_subj, device):
    if cal_id == "none":
        return None
    ds = FrameCacheDataset(files_for_subjects(cfg["dataset"]["cache_root"], val_subj))
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=8)
    p = predict(model, loader, device)
    return CALIBRATORS[cal_id]().fit(p["cov_tril"], p["mu"], p["pog_cm"])


def _export_subjects(model, cfg, subjects, out_root, exp_id, tag, fold_id, ckpt,
                     calibrator, device):
    paths = []
    for f in files_for_subjects(cfg["dataset"]["cache_root"], subjects):
        paths.append(str(export_file(model, f, out_root, dataset=cfg["dataset"]["name"],
                                     stage1_exp_id=exp_id, degradation_tag="clean",
                                     split_tag=tag, oof_fold_id=fold_id, ckpt=ckpt,
                                     calibrator=calibrator, device=device)))
        print(f"  exported {paths[-1]}", flush=True)
    return paths


def _cache_stats(oof_glob: str, out_path: Path):
    """p0(g) marginal Gaussian + shared subject bias Sigma_b from OOF caches."""
    pogs, per_subj_res = [], {}
    for f in glob.glob(str(oof_glob), recursive=True):
        with h5py.File(f, "r") as h:
            vm = np.asarray(h["gt/valid_mask"])
            y = np.asarray(h["gt/pog_cm"])[vm]
            mu = np.asarray(h["obs_raw/mu"])[vm]
            pogs.append(y)
            s = str(h.attrs["subject_id"])
            per_subj_res.setdefault(s, []).append((mu - y))
    pogs = np.concatenate(pogs)
    p0 = {"mean": pogs.mean(0).tolist(), "cov": np.cov(pogs.T).tolist()}
    subj_means = np.array([np.concatenate(v).mean(0) for v in per_subj_res.values()])
    sigma_b = np.cov(subj_means.T) if len(subj_means) > 1 else np.zeros((2, 2))
    stats = {"p0_gaussian": p0, "sigma_b": sigma_b.tolist(),
             "n_frames": int(len(pogs)), "n_subjects": int(len(per_subj_res)),
             "subjects": sorted(per_subj_res)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2))
    print(f"cache stats -> {out_path}: Sigma_b = {sigma_b.round(3).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--exp-id", required=True, help="stage1_exp_id in the cache path")
    ap.add_argument("--calibrator", default="temp2d_v1",
                    choices=list(CALIBRATORS) + ["none"])
    ap.add_argument("--folds", default=None, help="fold ids; default = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="override cfg run_dir (e.g. runs/s1_gauss_r2)")
    ap.add_argument("--oof", action="store_true", help="EVE: export OOF train-pool caches "
                    "(expects ckpts at <run_dir>/oof{k}/seed{s}/ckpt/best.pt)")
    ap.add_argument("--out-root", default=str(CACHE_ROOT))
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_dir:
        cfg["run_dir"] = args.run_dir
    name = cfg["dataset"]["name"]
    splits = json.loads((ROOT / "splits" / f"{name}_splits.json").read_text())
    device = "cuda"
    out_root = Path(args.out_root)

    jobs = []    # (ckpt, subjects, split_tag, oof_fold_id, val_subj_for_calibrator)
    if "folds" in splits:
        fold_ids = [int(x) for x in args.folds.split()] if args.folds else range(len(splits["folds"]))
        for f in fold_ids:
            fold = splits["folds"][f]
            ckpt = str(Path(cfg["run_dir"]) / f"fold{f}" / f"seed{args.seed}" / "ckpt" / "best.pt")
            jobs.append((ckpt, fold["test_subjects"], "oof", f, [fold["train_subjects"][-1]]))
    elif args.oof:
        for f in splits["oof_folds"]:
            k = f["fold_id"]
            ckpt = str(Path(cfg["run_dir"]) / f"oof{k}" / f"seed{args.seed}" / "ckpt" / "best.pt")
            jobs.append((ckpt, f["test_subjects"], "oof", k, [f["train_subjects"][-1]]))
    else:
        ckpt = str(Path(cfg["run_dir"]) / f"fold0" / f"seed{args.seed}" / "ckpt" / "best.pt")
        jobs.append((ckpt, splits["splits"]["val"], "val", -1, splits["splits"]["val"]))
        jobs.append((ckpt, splits["splits"]["test"], "test", -1, splits["splits"]["val"]))

    for ckpt, subjects, tag, fold_id, cal_subj in jobs:
        print(f"export {tag} fold {fold_id}: {len(subjects)} subjects with {ckpt}")
        model = load_model(cfg["model"], ckpt, device)
        calibrator = _fit_calibrator(args.calibrator, model, cfg, cal_subj, device)
        _export_subjects(model, cfg, subjects, out_root, args.exp_id, tag, fold_id,
                         ckpt, calibrator, device)

    oof_files = out_root / name / args.exp_id / "clean" / "oof" / "subj_*" / "*.h5"
    _cache_stats(str(oof_files), out_root / name / args.exp_id / "cache_stats.json")


if __name__ == "__main__":
    main()
