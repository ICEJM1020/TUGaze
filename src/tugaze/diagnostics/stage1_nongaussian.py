"""Stage 1 particle-cloud diagnostics (Proposal §9.3 / §9.5).

- particle-count convergence: moment stability + KDE-NLL across N in {16, 32, 64}
- non-Gaussianity per regime: Mardia skewness/kurtosis + Energy Distance to the
  moment-matched Gaussian, stratified by regime (fixation / saccade / blink)
- decision output: MomentKinematicEncoder vs SetTransformer priority
"""
from __future__ import annotations

import numpy as np

REGIME_GROUPS = {
    "fixation": [0],
    "saccade": [1, 2, 3],
    "blink_occ": [5, 6, 7],
}


def mardia_stats(particles: np.ndarray) -> dict:
    """Mardia multivariate skewness b1 and kurtosis b2 of a particle cloud.

    particles (T, N, 2). b1 = mean over pairs (d_i' S^-1 d_j)^3 (expect 0 for Gaussian);
    b2 = mean (d_i' S^-1 d_i)^2 (expect d(d+2)=8 for 2D Gaussian).
    """
    T, N, _ = particles.shape
    b1s, b2s = np.empty(T), np.empty(T)
    for t in range(T):
        X = particles[t] - particles[t].mean(0)
        if N < 3 or np.allclose(X, 0):
            b1s[t], b2s[t] = 0.0, 8.0
            continue
        S = np.cov(X.T) + 1e-9 * np.eye(2)
        d = X @ np.linalg.inv(S)                    # whitened coords
        g = (d * X).sum(1)                          # d_i' S^-1 d_j matrix via outer below
        G = d @ X.T                                 # (N, N) pairwise Mahalanobis inner
        b1s[t] = (G ** 3).mean()
        b2s[t] = (np.diag(G) ** 2).mean()
    return {"mardia_b1": b1s, "mardia_b2": b2s}


def energy_distance_to_gaussian(particles: np.ndarray, rng: np.random.Generator,
                                n_ref: int = 256) -> np.ndarray:
    """Energy distance between each cloud and its moment-matched 2D Gaussian."""
    T, N, _ = particles.shape
    out = np.empty(T)
    for t in range(T):
        X = particles[t]
        mu = X.mean(0)
        S = np.cov(X.T) + 1e-9 * np.eye(2)
        Y = rng.multivariate_normal(mu, S, size=n_ref)
        a = np.linalg.norm(X[:, None] - Y[None], axis=-1).mean()
        b = np.linalg.norm(Y[:, None] - Y[None], axis=-1).mean()
        c = np.linalg.norm(X[:, None] - X[None], axis=-1).mean()
        out[t] = 2 * a - b - c
    return out


def diagnose(particles: np.ndarray, regime: np.ndarray, y: np.ndarray,
             kde_nll_fn, seed: int = 0) -> dict:
    """Full per-regime diagnostic bundle for one N."""
    rng = np.random.default_rng(seed)
    mardia = mardia_stats(particles)
    ed = energy_distance_to_gaussian(particles, rng)
    out = {"kde_nll": float(kde_nll_fn(particles, y))}
    for name, ids in REGIME_GROUPS.items():
        m = np.isin(regime, ids)
        if m.sum() < 20:
            continue
        out[name] = {
            "n": int(m.sum()),
            "mardia_b1_mean": float(mardia["mardia_b1"][m].mean()),
            "mardia_b2_mean": float(mardia["mardia_b2"][m].mean()),
            "energy_dist_mean": float(ed[m].mean()),
            "energy_dist_p90": float(np.percentile(ed[m], 90)),
        }
    return out


def decision(diag_by_n: dict) -> str:
    """Heuristic decision text from the diagnostic table."""
    ref = diag_by_n[max(diag_by_n)]
    occ = ref.get("blink_occ", {})
    fix = ref.get("fixation", {})
    lines = []
    if occ and fix:
        b2_gain = occ["mardia_b2_mean"] / max(fix["mardia_b2_mean"], 1e-9)
        ed_gain = occ["energy_dist_mean"] / max(fix["energy_dist_mean"], 1e-9)
        lines.append(f"blink/occ vs fixation: kurtosis x{b2_gain:.2f}, energy-dist x{ed_gain:.2f}")
        if b2_gain > 1.5 or occ["energy_dist_mean"] > 2 * fix["energy_dist_mean"]:
            lines.append("DECISION: degraded frames are significantly non-Gaussian -> "
                         "prioritize SetTransformer (particle-set encoder) in Stage 2 (RQ3).")
        else:
            lines.append("DECISION: no strong non-Gaussianity -> MomentKinematicEncoder suffices "
                         "as the Stage 2 workhorse; SetTransformer optional.")
    nlls = {n: d["kde_nll"] for n, d in diag_by_n.items()}
    lines.append(f"KDE-NLL by N: {nlls} -> pick smallest N within ~1% of best.")
    return "\n".join(lines)
