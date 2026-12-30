"""Phase 1.3 gate checks (Proposal §9.2): decide which upgrade level to trigger.

Reads eval_fold*.json under the given run dirs and prints PASS/TRIGGER per gate:
  L1: pooled MAE of the probabilistic anchor (s1_gauss) > 3% worse than s1_det
      -> switch loss.beta to 0.5 (beta-NLL) or lengthen cov warm-up
  L2: tr(Sigma)_degraded / tr(Sigma)_fixation < 2.0 (blink_natural regime)
      -> set train.degrade_prob to 0.15-0.25
  L3: pooled Spearman rho < 0.30
      -> set loss.ranking_lambda > 0 or train a 3-5 member ensemble

Usage: python scripts/05_gate_checks.py [--det runs/s1_det] [--gauss runs/s1_gauss]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def pool(d: str) -> dict:
    merged = {}
    for e in sorted(x for x in Path(d).glob("eval_fold*.json") if "degraded" not in x.name):
        for s, m in json.loads(e.read_text())["per_subject"].items():
            merged[s] = m
    return merged


def pooled_mean(subjects: dict, key: str) -> float:
    vals = [m[key] for m in subjects.values() if key in m and np.isfinite(m[key])]
    return float(np.mean(vals)) if vals else float("nan")


def pooled_regime_var(run_dir: str, regime: str) -> float:
    """Mean tr(Sigma) over all frames of a regime, pooled across folds."""
    tot_v, tot_n = 0.0, 0
    for e in sorted(x for x in Path(run_dir).glob("eval_fold*.json") if "degraded" not in x.name):
        m = json.loads(e.read_text())["per_regime"].get(regime)
        if m and "var_mean" in m:
            tot_v += m["var_mean"] * m["n"]; tot_n += m["n"]
    return tot_v / tot_n if tot_n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="runs/s1_det")
    ap.add_argument("--gauss", default="runs/s1_gauss")
    args = ap.parse_args()

    det, gauss = pool(args.det), pool(args.gauss)
    if not det or not gauss:
        raise SystemExit(f"eval jsons missing (det={len(det)}, gauss={len(gauss)}); run 03_eval first")

    mae_d, mae_g = pooled_mean(det, "mae"), pooled_mean(gauss, "mae")
    rho_g = pooled_mean(gauss, "spearman")
    var_fix = pooled_regime_var(args.gauss, "fixation")
    var_blk = pooled_regime_var(args.gauss, "blink_natural")
    ratio = var_blk / var_fix if var_fix > 0 else float("nan")

    print("=== Phase 1.3 gate checks (Proposal 9.2) ===")
    g1 = mae_g > 1.03 * mae_d
    print(f"L1 gradient balance : MAE det={mae_d:.3f} vs gauss={mae_g:.3f} "
          f"({(mae_g / mae_d - 1) * 100:+.1f}%) -> {'TRIGGER: loss.beta=0.5' if g1 else 'PASS'}")
    g2 = ratio < 2.0
    print(f"L2 degradation-aware: tr(Sigma) blink/fixation = {ratio:.2f} "
          f"({var_blk:.3f}/{var_fix:.3f}) -> {'TRIGGER: train.degrade_prob=0.2' if g2 else 'PASS'}")
    g3 = rho_g < 0.30
    print(f"L3 ranking          : pooled Spearman rho = {rho_g:.3f} "
          f"-> {'TRIGGER: loss.ranking_lambda=0.1 (or 3-5 member ensemble)' if g3 else 'PASS'}")
    triggered = [i + 1 for i, g in enumerate((g1, g2, g3)) if g]
    print(f"verdict: stay at Level 0" if not triggered
          else f"verdict: upgrade to Level {min(triggered)}" + (" (also consider L2/L3)" if len(triggered) > 1 else ""))


if __name__ == "__main__":
    main()
