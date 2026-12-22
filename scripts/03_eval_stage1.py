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
from tugaze.stage1.model import Stage1Model
from tugaze.stage1.uncertainty_wrappers import MCDropoutWrapper

ROOT = Path(__file__).resolve().parent.parent


def build_model(cfg_model: dict, dropout: float | None = None) -> Stage1Model:
    return Stage1Model(
        head=cfg_model["head"], feat_dim=cfg_model.get("feat_dim", 256),
        pretrained=False,
        head_geom_dim=cfg_model.get("head_geom_dim", 12),
        dropout=cfg_model.get("dropout", 0.0) if dropout is None else dropout,
        backbone=cfg_model.get("backbone", "resnet18"),
        head_kwargs=cfg_model.get("head_kwargs"),
        num_particles=cfg_model.get("num_particles_cache", 64))


def predict(model, loader, device):
    outs = {"mu": [], "cov_tril": [], "aleatoric": [], "epistemic": [],
            "pog_cm": [], "angle_deg": [], "regime": [], "subject": []}
    with torch.no_grad():
        for batch in loader:
            inputs = (batch["left_eye"].to(device), batch["right_eye"].to(device),
                      batch["face"].to(device),
                      batch["head_geom"].to(device) if "head_geom" in batch else None)
            out = model(*inputs)
            dist = out[0] if isinstance(out, tuple) else out
            outs["mu"].append(dist.mu.cpu().numpy())
            outs["cov_tril"].append(dist.cov_tril.cpu().numpy())
            if dist.aleatoric_cov_tril is not None:
                outs["aleatoric"].append(dist.aleatoric_cov_tril.cpu().numpy())
                outs["epistemic"].append(dist.epistemic_cov_tril.cpu().numpy())
            outs["pog_cm"].append(batch["pog_cm"].numpy())
            outs["angle_deg"].append(batch["angle_deg"].numpy())
            outs["regime"].append(batch["regime_id"].numpy())
            outs["subject"] += list(batch["subject"])
    return {k: (np.concatenate(v) if v and k != "subject" else v) for k, v in outs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--mcdropout-of", default=None,
                    help="wrap the given ckpt with MC Dropout (M=16, dropout=0.1)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg = yaml.safe_load(Path(args.config).read_text())
    device = "cuda"
    splits = json.loads((ROOT / "splits" / f"{cfg['dataset']['name']}_splits.json").read_text())
    if "folds" in splits:
        test_subj = splits["folds"][args.fold]["test_subjects"]
    else:                                                    # EVE official protocol
        test_subj = splits["splits"]["val"] if args.fold == -1 else splits["splits"]["test"]
    ds = FrameCacheDataset(files_for_subjects(cfg["dataset"]["cache_root"], test_subj))
    loader = DataLoader(ds, batch_size=128, shuffle=False,
                        num_workers=8, pin_memory=True)

    if args.mcdropout_of:
        base = build_model(cfg["model"], dropout=0.1)
        state = torch.load(args.mcdropout_of, map_location="cpu", weights_only=False)
        base.load_state_dict(state["model"])
        model = MCDropoutWrapper(base, n_forward=16).to(device)
    else:
        model = build_model(cfg["model"])
        ckpt = args.ckpt or str(Path(cfg["run_dir"]) / f"fold{args.fold}" / f"seed{args.seed}"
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
    out_path = Path(args.out or Path(cfg["run_dir"]) / f"eval_fold{args.fold}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({"overall": summary["overall"], "ause": summary["ause"],
                      "spearman": summary["spearman"]}, indent=2))


if __name__ == "__main__":
    main()
