"""Calibration and uncertainty-quality metrics (framework doc §5).

All operate on per-frame squared Mahalanobis distances under the chi2(df=2)
reference, or on paired (error, variance) arrays. Pure numpy/scipy.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, spearmanr

DEFAULT_LEVELS = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05 .. 0.95


def coverage_table(mahal_sq: np.ndarray, levels=DEFAULT_LEVELS) -> dict:
    """Empirical coverage of 2D chi2 ellipses at multiple confidence levels (CPE data)."""
    mahal_sq = np.asarray(mahal_sq, dtype=np.float64)
    thresholds = chi2.ppf(np.asarray(levels), df=2)
    empirical = (mahal_sq[None, :] <= thresholds[:, None]).mean(axis=1)
    return {"levels": np.asarray(levels), "empirical": empirical}


def cpe(mahal_sq: np.ndarray, levels=DEFAULT_LEVELS) -> float:
    """Coverage Probability Error: mean |empirical - expected| over levels."""
    tab = coverage_table(mahal_sq, levels)
    return float(np.abs(tab["empirical"] - tab["levels"]).mean())


def ece_2d(mahal_sq: np.ndarray, n_bins: int = 19) -> float:
    """2D regression ECE via PIT histogram: mean |freq(bin) - 1/n_bins|.

    Under perfect calibration u = F_chi2(d^2) ~ Uniform[0, 1].
    """
    u = chi2.cdf(np.asarray(mahal_sq, dtype=np.float64), df=2)
    freq, _ = np.histogram(u, bins=n_bins, range=(0.0, 1.0))
    return float(np.abs(freq / len(u) - 1.0 / n_bins).mean())


def ause(errors: np.ndarray, variances: np.ndarray, n_points: int = 50) -> dict:
    """AUSE: area under the sparsification-error curve (uncertainty ranking quality).

    Removes samples in order of decreasing predicted variance and tracks RMSE of
    the retained set; AUSE is the area between this curve and the oracle curve
    (removal by true error). Lower is better; 0 = perfect ranking.
    """
    errors = np.asarray(errors, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)
    fracs = np.linspace(0.0, 0.9, n_points)  # never evaluate an empty retained set

    def curve(order):
        out = []
        for f in fracs:
            keep = order[int(f * len(order)):]
            out.append(np.sqrt(np.mean(errors[keep] ** 2)))
        return np.asarray(out)

    by_var = np.argsort(-variances)
    oracle = np.argsort(-errors)
    area = lambda c: float(np.trapezoid(c, fracs))
    sparse_area, oracle_area = area(curve(by_var)), area(curve(oracle))
    return {"ause": sparse_area - oracle_area,
            "sparsification_area": sparse_area, "oracle_area": oracle_area}


def spearman_rho(errors: np.ndarray, variances: np.ndarray) -> dict:
    """Error-variance rank correlation (Spearman rho + p-value)."""
    rho, p = spearmanr(np.asarray(errors, dtype=np.float64),
                       np.asarray(variances, dtype=np.float64))
    return {"rho": float(rho), "pvalue": float(p)}
