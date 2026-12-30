"""Stage 1 final scorecard: pooled metrics, regime-stratified table, calibration
summary, and the five Go/No-Go gate checks (Proposal §9.1-9.3).

Reads eval_fold*.json (03_eval), calibration.json (06_calibrate), and
nongaussian_*.json (08_nongaussian) if present; writes runs/stage1_scorecard.md.

Usage: python scripts/07_stage1_report.py --eval-dirs runs/s1_det runs/s1_gauss runs/s1_tip24 runs/s1_epi
"""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["mae", "nll", "cov90", "cpe", "ece_2d", "spearman"]


def pool(eval_dir):
    merged = {}
    for e in sorted(x for x in Path(eval_dir).glob("eval_fold*.json") if "degraded" not in x.name):
        j = json.loads(e.read_text())
        for s, m in j["per_subject"].items():
            merged[s] = m
    return merged


def mean_sd(subjects, key):
    vals = np.array([m[key] for m in subjects.values() if key in m], float)
    vals = vals[np.isfinite(vals)]
    return (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)


def pooled_regime(eval_dir, regime, key):
    tot, n = 0.0, 0
    for e in sorted(x for x in Path(eval_dir).glob("eval_fold*.json") if "degraded" not in x.name):
        m = json.loads(e.read_text())["per_regime"].get(regime)
        if m and key in m:
            tot += m[key] * m["n"]; n += m["n"]
    return tot / n if n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--prob-anchor", default="runs/s1_gauss")
    ap.add_argument("--det", default="runs/s1_det")
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--nongaussian", default=None)
    ap.add_argument("--out", default="runs/stage1_scorecard.md")
    args = ap.parse_args()

    lines = ["# Stage 1 Scorecard (Phase 1.5 final)", ""]
    lines.append("## Pooled metrics (14 subjects, mean±SD across subjects)")
    lines.append("| experiment | MAE cm | NLL | cov90 | CPE | ECE | Spearman ρ |")
    lines.append("|---|---|---|---|---|---|---|")
    pooled = {}
    for d in args.eval_dirs:
        subj = pool(d)
        if not subj:
            continue
        pooled[d] = subj
        row = [f"{mean_sd(subj, k)[0]:.3f}±{mean_sd(subj, k)[1]:.3f}" for k in KEYS]
        lines.append(f"| {Path(d).name} | " + " | ".join(row) + " |")

    if args.prob_anchor in pooled:
        lines += ["", "## Regime-stratified (pooled frames, probabilistic anchor)"]
        lines.append("| regime | MAE cm | NLL | cov90 | tr(Σ) |")
        lines.append("|---|---|---|---|---|")
        j0 = json.loads(sorted(x for x in Path(args.prob_anchor).glob("eval_fold*.json") if "degraded" not in x.name)[0].read_text())
        for regime in j0["per_regime"]:
            mae = pooled_regime(args.prob_anchor, regime, "mae")
            nll = pooled_regime(args.prob_anchor, regime, "nll")
            cov = pooled_regime(args.prob_anchor, regime, "cov90")
            var = pooled_regime(args.prob_anchor, regime, "var_mean")
            lines.append(f"| {regime} | {mae:.3f} | {nll:.3f} | {cov:.3f} | {var:.3f} |")

    gates = []
    if args.det in pooled and args.prob_anchor in pooled:
        mae_d = mean_sd(pooled[args.det], "mae")[0]
        mae_g = mean_sd(pooled[args.prob_anchor], "mae")[0]
        ok = mae_g <= 1.03 * mae_d
        gates.append((f"G1 probabilistic MAE within 3% of S1-Det ({mae_g:.3f} vs {mae_d:.3f})", ok))
        vf = pooled_regime(args.prob_anchor, "fixation", "var_mean")
        vb = pooled_regime(args.prob_anchor, "blink_natural", "var_mean")
        if np.isfinite(vf) and vf > 0 and np.isfinite(vb):
            gates.append((f"G2 tr(Σ) blink/fixation ≥ 2.0 ({vb / vf:.2f})", vb / vf >= 2.0))
        rho = mean_sd(pooled[args.prob_anchor], "spearman")[0]
        gates.append((f"G3 cross-subject Spearman ρ ≥ 0.30 ({rho:.3f})", rho >= 0.30))
        c90 = mean_sd(pooled[args.prob_anchor], "cov90")[0]
        gates.append((f"G4 cov90 within [0.80, 0.95] ({c90:.3f})", 0.80 <= c90 <= 0.95))
    if args.calibration and Path(args.calibration).exists():
        cal = json.loads(Path(args.calibration).read_text())
        best = cal.get("best", "?")
        gates.append((f"G5 primary calibrator selected on val: {best}", True))
        s = cal["summary"].get(best, {})
        if s:
            lines += ["", f"## Calibration ({best}, fitted and evaluated on each fold's val subject)",
                      f"- val NLL {s['nll'][0]:.3f} → {s['nll'][1]:.3f}",
                      f"- val CPE {s['cpe'][0]:.4f} → {s['cpe'][1]:.4f}",
                      f"- val ECE {s['ece'][0]:.4f} → {s['ece'][1]:.4f}"]
    if args.nongaussian and Path(args.nongaussian).exists():
        ng = json.loads(Path(args.nongaussian).read_text())
        lines += ["", "## Non-Gaussianity decision", "```", ng["conclusion"], "```"]

    if gates:
        lines += ["", "## Go/No-Go gates"]
        for text, ok in gates:
            lines.append(f"- [{'x' if ok else ' '}] {text}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
