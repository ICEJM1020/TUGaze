"""Stage 1.5 post-hoc calibrators (framework doc §4.2 / Phase 1.4).

All calibrators fit on OOF / independent calibration folds only, and transform
covariances (and particle clouds) without touching mu.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression, minimize
from scipy.stats import chi2


class BaseCalibrator:
    cal_id = "base"

    def fit(self, cov_tril: np.ndarray, mu: np.ndarray, y: np.ndarray) -> "BaseCalibrator":
        raise NotImplementedError

    def scale(self, cov_tril: np.ndarray) -> np.ndarray:
        """Per-sample (N, 2, 2) left-multiplier A s.t. L_cal = A @ L."""
        raise NotImplementedError

    def transform_cov(self, cov_tril: np.ndarray) -> np.ndarray:
        return self.scale(cov_tril) @ cov_tril

    def transform_particles(self, particles: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """particles (N, K, 2), mu (N, 2): scale the cloud about mu."""
        a = self.scale(None)
        diff = particles - mu[:, None, :]
        return mu[:, None, :] + np.einsum("ij,nkj->nki", a, diff)


def _mahal_sq(y, mu, cov_tril):
    """numpy Mahalanobis via per-sample 2x2 triangular solve."""
    z0 = (y[..., 0] - mu[..., 0]) / cov_tril[..., 0, 0]
    z1 = (y[..., 1] - mu[..., 1] - cov_tril[..., 1, 0] * z0) / cov_tril[..., 1, 1]
    return z0 ** 2 + z1 ** 2


class TemperatureScaling2D(BaseCalibrator):
    """Global scalar tau: Sigma_cal = tau^2 Sigma. Closed-form optimum."""
    cal_id = "temp2d_v1"

    def fit(self, cov_tril, mu, y):
        d2 = _mahal_sq(y, mu, cov_tril)
        self.tau_ = float(np.sqrt(max(d2.mean() / 2.0, 1e-8)))
        return self

    def scale(self, cov_tril):
        return np.eye(2) * self.tau_


class CholeskyAffineScaling(BaseCalibrator):
    """Per-axis scaling D = diag(d1, d2): Sigma_cal = D Sigma D (anisotropic bias)."""
    cal_id = "chol_affine_v1"

    def fit(self, cov_tril, mu, y):
        cov = np.einsum("nij,nkj->nik", cov_tril, cov_tril)
        e = y - mu

        def nll(log_d):
            d = np.exp(log_d)
            c = np.einsum("i,nij,j->nij", d, cov, d)
            det = c[:, 0, 0] * c[:, 1, 1] - c[:, 0, 1] ** 2
            maha = (c[:, 1, 1] * e[:, 0] ** 2 - 2 * c[:, 0, 1] * e[:, 0] * e[:, 1]
                    + c[:, 0, 0] * e[:, 1] ** 2) / det
            return 0.5 * (np.log(det) + maha).mean()

        res = minimize(nll, np.zeros(2), method="Nelder-Mead")
        self.d_ = np.exp(res.x)
        return self

    def scale(self, cov_tril):
        return np.diag(self.d_)


class IsotonicCDFCalibrator(BaseCalibrator):
    """PIT/quantile calibration via isotonic regression (Zheng et al. CVPR 2026).

    Fit g: predicted PIT alpha -> observed coverage on the fit set.
    Transform: per-sample scale s = chi2_ppf(g(p)) / d^2, L_cal = sqrt(s) L.
    """
    cal_id = "iso_cdf_v1"

    N_GRID = 50

    def fit(self, cov_tril, mu, y):
        d2 = _mahal_sq(y, mu, cov_tril)
        p = chi2.cdf(d2, df=2)
        # quantile map: g(p) = empirical CDF of the fit-set PIT values (monotone
        # by construction; isotonic pass is a no-op smoother for duplicates).
        # Covers the full [0, 1] range — no grid truncation in the tails.
        self.grid_ = np.sort(p)
        ranks = (np.arange(len(p)) + 0.5) / len(p)
        self.fitted_ = isotonic_regression(ranks, increasing=True).x
        return self

    def _g(self, p):
        return np.clip(np.interp(p, self.grid_, self.fitted_), 1e-6, 1 - 1e-6)

    def fit_transform_factors(self, cov_tril, mu, y):
        """Per-sample Cholesky scale f: L_cal = f * L (f > 1 widens, f < 1 shrinks).

        Rank-preserving map d_cal^2 = chi2_ppf(g(F(d^2))); f = sqrt(d^2 / d_cal^2).
        """
        d2 = _mahal_sq(y, mu, cov_tril)
        p = chi2.cdf(d2, df=2)
        d_cal2 = chi2.ppf(self._g(p), df=2)
        return np.sqrt(np.maximum(d2, 1e-12) / np.maximum(d_cal2, 1e-12))

    def transform_cov_d2(self, cov_tril, mu, y):
        f = self.fit_transform_factors(cov_tril, mu, y)
        return cov_tril * f[:, None, None], f

    def transform_particles_d2(self, particles, mu, f):
        return mu[:, None, :] + (particles - mu[:, None, :]) * f[:, None, None]


CALIBRATORS = {c.cal_id: c for c in
               (TemperatureScaling2D, CholeskyAffineScaling, IsotonicCDFCalibrator)}
