"""Aggregate Stage 1 eval JSONs into the Phase 1.2 comparison table.

Usage: python scripts/04_compare_stage1.py --eval-dirs runs/s1_det runs/s1_gauss runs/s1_tip24 runs/s1_epi
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for d in args.eval_dirs:
        evals = sorted(Path(d).glob("eval_fold*.json"))
        if not evals:
            print(f"skip {d}: no eval_fold*.json")
            continue
        mae = [json.loads(e.read_text())["overall"]["mae"]["mean"] for e in evals]
        nll = [json.loads(e.read_text()).get("overall", {}).get("nll", {}).get("mean", np.nan)
               for e in evals]
        cov90 = [json.loads(e.read_text())["overall"]["cov90"]["mean"] for e in evals]
        spe = [json.loads(e.read_text()).get("spearman", {}).get("rho", np.nan) for e in evals]
        ause = [json.loads(e.read_text()).get("ause", {}).get("ause", np.nan) for e in evals]
        rows.append({"experiment": Path(d).name, "n_folds": len(evals),
                     "MAE_cm": f"{np.mean(mae):.3f}±{np.std(mae):.3f}",
                     "NLL": f"{np.mean(nll):.3f}±{np.std(nll):.3f}",
                     "cov90": f"{np.nanmean(cov90):.3f}",
                     "spearman_rho": f"{np.nanmean(spe):.3f}",
                     "AUSE": f"{np.nanmean(ause):.4f}"})
    header = f"{'experiment':<16} {'folds':>5} {'MAE_cm':>14} {'NLL':>14} {'cov90':>7} {'rho':>7} {'AUSE':>9}"
    print(header)
    for r in rows:
        print(f"{r['experiment']:<16} {r['n_folds']:>5} {r['MAE_cm']:>14} {r['NLL']:>14} "
              f"{r['cov90']:>7} {r['spearman_rho']:>7} {r['AUSE']:>9}")
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
