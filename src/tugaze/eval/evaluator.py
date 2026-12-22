"""Unified stratified evaluation aggregator (framework doc §5).

Consumes per-frame records, reports regime-stratified metrics, aggregates to
subject level first (per doc: per-subject means, then cross-subject Mean ± SD),
and runs paired cross-subject significance tests between methods.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from tugaze.core.regimes import REGIME_NAMES
from tugaze.math import calibration_metrics as cal


def _group_metrics(rec: dict, sel: np.ndarray) -> dict:
    """Metric bundle for one subset of frames."""
    err, nll, maha, var = (np.asarray(rec[k], dtype=np.float64)[sel]
                           for k in ("err", "nll", "mahal_sq", "var"))
    n = len(err)
    if n == 0:
        return {"n": 0}
    out = {
        "n": n,
        "mae": float(err.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "nll": float(nll.mean()),
        "var_mean": float(var.mean()),      # mean tr(Sigma); Gate-2 uses blink/fixation ratio
        "cov90": float((maha <= cal.chi2.ppf(0.9, df=2)).mean()),
        "cpe": cal.cpe(maha) if n >= 20 else float("nan"),
        "ece_2d": cal.ece_2d(maha) if n >= 20 else float("nan"),
    }
    if n >= 10:
        out["spearman"] = cal.spearman_rho(err, var)["rho"]
    return out


def evaluate_frames(records: dict) -> dict:
    """Full evaluation: overall (subject-level Mean +- SD), per-regime, per-subject.

    records: dict of 1D arrays with keys
      subject (hashable), regime (int), err, nll, mahal_sq, var
    """
    subjects = np.asarray(records["subject"])
    regimes = np.asarray(records["regime"])
    per_subject = {s: _group_metrics(records, subjects == s) for s in np.unique(subjects)}

    def _sd_over_subjects(key):
        vals = np.array([m[key] for m in per_subject.values()
                         if m.get("n", 0) > 0 and key in m], dtype=float)
        vals = vals[np.isfinite(vals)]
        return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "n_subjects": len(vals)}

    overall = {k: _sd_over_subjects(k)
               for k in ("mae", "rmse", "nll", "cov90", "cpe", "ece_2d", "spearman")}
    per_regime = {}
    for r in np.unique(regimes):
        name = REGIME_NAMES[r] if 0 <= r < len(REGIME_NAMES) else f"regime_{r}"
        per_regime[name] = _group_metrics(records, regimes == r)
    return {"overall": overall, "per_regime": per_regime, "per_subject": per_subject}


def _per_subject_metric(records: dict, metric: str) -> dict:
    subjects = np.asarray(records["subject"])
    arr = np.asarray(records[metric], dtype=np.float64)
    return {s: float(arr[subjects == s].mean()) for s in np.unique(subjects)}


def paired_test(rec_a: dict, rec_b: dict, metric: str = "err", test: str = "wilcoxon") -> dict:
    """Cross-subject paired significance test between two methods.

    Pairs per-subject mean of `metric` over the shared subjects.
    test: "wilcoxon" (default) or "ttest".
    """
    ma, mb = _per_subject_metric(rec_a, metric), _per_subject_metric(rec_b, metric)
    common = sorted(set(ma) & set(mb))
    if len(common) < 2:
        raise ValueError("paired test needs >= 2 shared subjects")
    a = np.array([ma[s] for s in common])
    b = np.array([mb[s] for s in common])
    if test == "wilcoxon":
        res = stats.wilcoxon(a, b)
    elif test == "ttest":
        res = stats.ttest_rel(a, b)
    else:
        raise ValueError(f"unknown test {test!r}")
    return {"test": test, "statistic": float(res.statistic), "pvalue": float(res.pvalue),
            "n_subjects": len(common), "mean_diff_a_minus_b": float((a - b).mean())}
