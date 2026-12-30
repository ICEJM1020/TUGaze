"""Phase 1.4: particle-count convergence + non-Gaussianity diagnostics for S1-TIP24.

Usage: python scripts/08_nongaussian.py --config configs/experiments/s1_tip24.yaml --fold 0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from tugaze.data.cached_frames_ds import FrameCacheDataset, files_for_subjects
from tugaze.diagnostics.stage1_nongaussian import REGIME_GROUPS, decision, diagnose
from tugaze.math.scoring_rules import kde_nll
from tugaze.stage1.predict import load_model, predict

ROOT = Path(__file__).resolve().parent.parent
NS = [16, 32, 64]
RESAMPLES = 8
MAX_FRAMES_PER_REGIME = 300


def kde_fn(particles, y):
    p = torch.from_numpy(particles).float()
    yt = torch.from_numpy(y).float()
    return float(kde_nll(p, yt).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="override cfg run_dir (e.g. runs/s1_tip24_r2)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_dir:
        cfg["run_dir"] = args.run_dir
    assert cfg["model"]["head"] == "tip2024_particles", "diagnostics need the particle head"
    splits = json.loads((ROOT / "splits" / f"{cfg['dataset']['name']}_splits.json").read_text())
    test_subj = splits["folds"][args.fold]["test_subjects"]
    ckpt = Path(cfg["run_dir"]) / f"fold{args.fold}" / f"seed{args.seed}" / "ckpt" / "best.pt"

    ds = FrameCacheDataset(files_for_subjects(cfg["dataset"]["cache_root"], test_subj))
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=8, pin_memory=True)

    diag_by_n = {}
    for N in NS:
        torch.manual_seed(args.seed)
        model = load_model(cfg["model"], str(ckpt), "cuda")
        # moment stability across R resamples
        mus = []
        for r in range(RESAMPLES):
            model.num_particles = N
            pr = predict(model, loader, "cuda", keep_particles=(r == 0))
            mus.append(pr["mu"])
            if r == 0:
                base = pr
        mus = np.stack(mus)                                   # (R, T, 2)
        moment_var = float(np.trace(np.cov(mus.transpose(1, 2, 0).reshape(-1, RESAMPLES).T)) / 2)

        regime, y = base["regime"], base["pog_cm"]
        keep = np.zeros(len(y), bool)
        rng = np.random.default_rng(0)
        for ids in REGIME_GROUPS.values():
            idx = np.flatnonzero(np.isin(regime, ids))
            if len(idx) > MAX_FRAMES_PER_REGIME:
                idx = rng.choice(idx, MAX_FRAMES_PER_REGIME, replace=False)
            keep[idx] = True
        d = diagnose(base["particles"][keep], regime[keep], y[keep], kde_fn, seed=args.seed)
        d["moment_est_var"] = moment_var
        diag_by_n[N] = d
        print(f"N={N}: {json.dumps(d, default=float)}", flush=True)

    conclusion = decision(diag_by_n)
    print("\n" + conclusion)
    out = Path(args.out or Path(cfg["run_dir"]) / f"nongaussian_fold{args.fold}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"by_n": diag_by_n, "conclusion": conclusion},
                              indent=2, default=float))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
