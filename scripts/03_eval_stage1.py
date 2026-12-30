"""Stage 1 evaluation: MAE/NLL/CPE/AUSE/Spearman per fold on held-out subjects,
stratified by the precomputed regime_id labels.

Usage:
  python scripts/03_eval_stage1.py --config configs/experiments/s1_gauss.yaml --fold 0
  python scripts/03_eval_stage1.py --config configs/experiments/s1_epi_mcdropout.yaml --fold 0 \
      --mcdropout-of runs/s1_epi/fold0/seed0/ckpt/best.pt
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
from tugaze.stage1.predict import build_model, predict
from tugaze.stage1.uncertainty_wrappers import MCDropoutWrapper

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--mcdropout-of", default=None,
                    help="wrap the given ckpt with MC Dropout (M=16, dropout=0.1)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--degrade-eval", action="store_true",
                    help="inject synthetic occlusion/illumination on every frame "
                         "(regime 6/7) for the G2 degradation gate")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda"
    splits = json.loads((ROOT / "splits" / f"{cfg['dataset']['name']}_splits.json").read_text())
    if "folds" in splits:
        test_subj = splits["folds"][args.fold]["test_subjects"]
        ckpt_fold = args.fold
    else:                                                    # EVE official protocol
        test_subj = splits["splits"]["val"] if args.fold == -1 else splits["splits"]["test"]
        ckpt_fold = 0                                        # single main model
    ds = FrameCacheDataset(files_for_subjects(cfg["dataset"]["cache_root"], test_subj),
                           degrade_prob=1.0 if args.degrade_eval else 0.0,
                           seed=args.seed)
    loader = DataLoader(ds, batch_size=128, shuffle=False,
                        num_workers=8, pin_memory=True)

    if args.mcdropout_of:
        base = build_model(cfg["model"], dropout=0.1)
        state = torch.load(args.mcdropout_of, map_location="cpu", weights_only=False)
        base.load_state_dict(state["model"])
        model = MCDropoutWrapper(base, n_forward=16).to(device)
    else:
        model = build_model(cfg["model"])
        ckpt = args.ckpt or str(Path(cfg["run_dir"]) / f"fold{ckpt_fold}" / f"seed{args.seed}"
                                  / "ckpt" / "best.pt")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        model = model.to(device).eval()

    pred = predict(model, loader, device)
    L = torch.from_numpy(pred["cov_tril"]).double()
    mu = torch.from_numpy(pred["mu"]).double()
    y = torch.from_numpy(pred["pog_cm"]).double()
    z = torch.linalg.solve_triangular(L, (y - mu).unsqueeze(-1), upper=False).squeeze(-1)
    maha_sq = z.pow(2).sum(-1).numpy()
    log_det = 2 * (np.log(L[..., 0, 0].numpy()) + np.log(L[..., 1, 1].numpy()))
    nll = 0.5 * (2 * np.log(2 * np.pi) + log_det + maha_sq)
    err_cm = np.linalg.norm(pred["pog_cm"] - pred["mu"], axis=1)
    var_tr = (pred["cov_tril"] ** 2).sum(axis=(-2, -1))      # tr(Sigma), cm^2

    records = {"subject": np.array(pred["subject"]), "regime": pred["regime"],
               "err": err_cm, "nll": nll, "mahal_sq": maha_sq, "var": var_tr}
    summary = evaluate_frames(records)
    summary["ause"] = cal.ause(err_cm, var_tr)
    summary["spearman"] = cal.spearman_rho(err_cm, var_tr)
    if len(pred["aleatoric"]):
        ale, epi = pred["aleatoric"], pred["epistemic"]
        ale_var = (ale ** 2).sum(axis=(-2, -1))
        epi_var = (epi ** 2).sum(axis=(-2, -1))
        summary["decomposition"] = {
            "aleatoric": {"spearman": cal.spearman_rho(err_cm, ale_var), "ause": cal.ause(err_cm, ale_var)},
            "epistemic": {"spearman": cal.spearman_rho(err_cm, epi_var), "ause": cal.ause(err_cm, epi_var)},
        }
    if args.degrade_eval:
        pr = summary["per_regime"]
        occ = pr.get("occlusion_synth") or pr.get("illum_synth")
        fix = pr.get("fixation")
        if occ and fix and fix.get("var_mean"):
            summary["g2_var_ratio"] = occ["var_mean"] / fix["var_mean"]
            print(f"G2 tr(Sigma) degraded/fixation = {summary['g2_var_ratio']:.2f} "
                  f"(gate: >= 2.0)")
    suffix = "_degraded" if args.degrade_eval else ""
    out_path = Path(args.out or Path(cfg["run_dir"]) / f"eval_fold{args.fold}{suffix}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({"overall": summary["overall"], "ause": summary["ause"],
                      "spearman": summary["spearman"]}, indent=2))


if __name__ == "__main__":
    main()
