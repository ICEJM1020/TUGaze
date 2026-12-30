"""Aggregate Stage 1 eval JSONs into the Phase 1.2 comparison table.

Pools per_subject metrics across ALL folds (each subject appears in exactly one
fold's test set -> pooling weights every subject equally, per Proposal §7.2),
instead of averaging fold means (folds are 4/4/3/3 subjects).

Usage: python scripts/04_compare_stage1.py --eval-dirs runs/s1_det runs/s1_gauss runs/s1_tip24 runs/s1_epi
"""
import argparse
import json
from pathlib import Path

import numpy as np

COLS = [("mae", "MAE_cm"), ("nll", "NLL"), ("cov90", "cov90"),
        ("cpe", "CPE"), ("ece_2d", "ECE"), ("spearman", "rho")]


def pool_subjects(eval_dir: Path) -> dict:
    """subject -> per-subject metric dict, merged across folds."""
    merged = {}
    for e in sorted(x for x in eval_dir.glob("eval_fold*.json") if "degraded" not in x.name):
        for subj, m in json.loads(e.read_text())["per_subject"].items():
            merged[subj] = m
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for d in args.eval_dirs:
        merged = pool_subjects(Path(d))
        if not merged:
            print(f"skip {d}: no eval_fold*.json")
            continue
        row = {"experiment": Path(d).name, "n_subjects": len(merged)}
        for k, _ in COLS:
            vals = np.array([m[k] for m in merged.values() if k in m], float)
            vals = vals[np.isfinite(vals)]
            row[k] = {"mean": float(vals.mean()),
                      "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        rows.append(row)

    print(f"{'experiment':<16} {'subj':>4} " + " ".join(f"{n:>16}" for _, n in COLS))
    for r in rows:
        cells = [f"{r[k]['mean']:.3f}±{r[k]['sd']:.3f}" for k, _ in COLS]
        print(f"{r['experiment']:<16} {r['n_subjects']:>4} " + " ".join(f"{c:>16}" for c in cells))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
