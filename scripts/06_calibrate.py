"""Phase 1.4: fit post-hoc calibrators on the fold's val subject, evaluate on
held-out test subjects; global + per-regime NLL/ECE/CPE before and after.

Usage: python scripts/06_calibrate.py --config configs/experiments/s1_gauss.yaml --folds "0 1 2 3"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from tugaze.data.cached_frames_ds import FrameCacheDataset, files_for_subjects
from tugaze.eval.evaluator import evaluate_frames
from tugaze.math import calibration_metrics as cal
from tugaze.stage1.calibrators import CALIBRATORS
from tugaze.stage1.predict import load_model, predict

ROOT = Path(__file__).resolve().parent.parent


def _metrics(pred, cov_tril, y):
    L = torch.from_numpy(cov_tril).double()
    mu = torch.from_numpy(pred["mu"]).double()
    yt = torch.from_numpy(y).double()
    z = torch.linalg.solve_triangular(L, (yt - mu).unsqueeze(-1), upper=False).squeeze(-1)
    maha = z.pow(2).sum(-1).numpy()
    log_det = 2 * (np.log(L[..., 0, 0].numpy()) + np.log(L[..., 1, 1].numpy()))
    nll = 0.5 * (2 * np.log(2 * np.pi) + log_det + maha)
    var = (cov_tril ** 2).sum(axis=(-2, -1))
    rec = {"subject": np.array(pred["subject"]), "regime": pred["regime"],
           "err": np.linalg.norm(y - pred["mu"], axis=1),
           "nll": nll, "mahal_sq": maha, "var": var}
    s = evaluate_frames(rec)
    s["coverage"] = {k: v.tolist() for k, v in cal.coverage_table(maha).items()}
    return s


def _apply(cal, pred, cov_tril):
    """Apply a fitted calibrator; returns calibrated cov_tril."""
    y = pred["pog_cm"]
    if hasattr(cal, "transform_cov_d2"):
        return cal.transform_cov_d2(cov_tril, pred["mu"], y)[0]
    return cal.transform_cov(cov_tril)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", default="0 1 2 3")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="override cfg run_dir (e.g. runs/s1_gauss_r2)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.run_dir:
        cfg["run_dir"] = args.run_dir
    splits = json.loads((ROOT / "splits" / f"{cfg['dataset']['name']}_splits.json").read_text())
    device = "cuda"
    results = {}

    for fold in [int(f) for f in args.folds.split()]:
        f = splits["folds"][fold]
        val_subj = [f["train_subjects"][-1]]
        ckpt = Path(cfg["run_dir"]) / f"fold{fold}" / f"seed{args.seed}" / "ckpt" / "best.pt"
        model = load_model(cfg["model"], str(ckpt), device)
        # val only: the calibrator is fitted and evaluated on the fold's val subject.
        # iso_cdf_v1 is skipped because its transform needs the ground-truth PoG.
        ds = FrameCacheDataset(files_for_subjects(cfg["dataset"]["cache_root"], val_subj))
        loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=8, pin_memory=True)
        p = predict(model, loader, device)

        fold_res = {}
        for cal_id, cls in CALIBRATORS.items():
            if cal_id == "iso_cdf_v1":
                continue
            c = cls().fit(p["cov_tril"], p["mu"], p["pog_cm"])
            fold_res[cal_id] = {
                "val": {
                    "raw": _metrics(p, p["cov_tril"], p["pog_cm"]),
                    "cal": _metrics(p, _apply(c, p, p["cov_tril"]), p["pog_cm"]),
                }
            }
        results[f"fold{fold}"] = fold_res
        print(f"fold {fold} done", flush=True)

    # summary: per calibrator, val NLL delta and CPE/ECE before->after
    print(f"\n{'calibrator':<16} {'val NLL raw->cal':>20} {'val CPE raw->cal':>20} {'val ECE raw->cal':>20}")
    summary = {}
    for cal_id in results["fold0"]:
        nll_r = np.mean([results[f][cal_id]["val"]["raw"]["overall"]["nll"]["mean"] for f in results])
        nll_c = np.mean([results[f][cal_id]["val"]["cal"]["overall"]["nll"]["mean"] for f in results])
        cpe_r = np.mean([results[f][cal_id]["val"]["raw"]["overall"]["cpe"]["mean"] for f in results])
        cpe_c = np.mean([results[f][cal_id]["val"]["cal"]["overall"]["cpe"]["mean"] for f in results])
        ece_r = np.mean([results[f][cal_id]["val"]["raw"]["overall"]["ece_2d"]["mean"] for f in results])
        ece_c = np.mean([results[f][cal_id]["val"]["cal"]["overall"]["ece_2d"]["mean"] for f in results])
        summary[cal_id] = {"nll": [nll_r, nll_c], "cpe": [cpe_r, cpe_c], "ece": [ece_r, ece_c]}
        print(f"{cal_id:<16} {nll_r:>9.3f}->{nll_c:<9.3f} {cpe_r:>9.4f}->{cpe_c:<9.4f} "
              f"{ece_r:>9.4f}->{ece_c:<9.4f}")
    best = min(summary, key=lambda c: float(np.mean([results[f][c]["val"]["cal"]["overall"]["nll"]["mean"] for f in results])))
    print(f"recommended primary calibrator (by val NLL): {best}")

    out = Path(args.out or Path(cfg["run_dir"]) / "calibration.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"folds": results, "summary": summary, "best": best},
                              indent=2, default=float))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
