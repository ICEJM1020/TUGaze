"""Calibrator tests: recovery of known miscalibration, PIT uniformity after iso-fit."""
import numpy as np
import torch
from scipy.stats import chi2

from tugaze.stage1.calibrators import (CALIBRATORS, CholeskyAffineScaling,
                                       IsotonicCDFCalibrator, TemperatureScaling2D,
                                       _mahal_sq)


def _gen(n=4000, true_scale=(1.0, 1.0), seed=0):
    """y ~ N(0, diag(true_scale^2)); model reports unit cov -> miscalibrated by true_scale."""
    rng = np.random.default_rng(seed)
    y = rng.normal(0, true_scale, (n, 2))
    mu = np.zeros((n, 2))
    L = np.broadcast_to(np.eye(2), (n, 2, 2)).copy()
    return L, mu, y


def test_temperature_recovers_tau():
    L, mu, y = _gen(true_scale=(2.0, 2.0))
    cal = TemperatureScaling2D().fit(L, mu, y)
    assert abs(cal.tau_ - 2.0) < 0.1


def test_cholesky_affine_recovers_axes():
    L, mu, y = _gen(true_scale=(2.0, 0.5))
    cal = CholeskyAffineScaling().fit(L, mu, y)
    assert abs(cal.d_[0] - 2.0) < 0.2 and abs(cal.d_[1] - 0.5) < 0.1


def test_isotonic_pit_uniform_after_transform():
    L, mu, y = _gen(true_scale=(1.8, 1.8), seed=1)
    cal = IsotonicCDFCalibrator().fit(L, mu, y)
    L_cal, s = cal.transform_cov_d2(L, mu, y)
    d2 = _mahal_sq(y, mu, L_cal)
    pit = chi2.cdf(d2, df=2)
    # calibrated PIT should be ~uniform: mean near 0.5, KS-ish spread check
    assert abs(pit.mean() - 0.5) < 0.03
    assert abs(np.percentile(pit, 90) - 0.9) < 0.05


def test_particle_transform_scales_about_mu():
    L, mu, y = _gen(n=10)
    cal = TemperatureScaling2D().fit(L, mu, y)
    cal.tau_ = 2.0
    rng = np.random.default_rng(2)
    parts = mu[:, None, :] + rng.normal(0, 1, (10, 8, 2))
    out = cal.transform_particles(parts, mu)
    diff_in = (parts - mu[:, None, :]).std()
    diff_out = (out - mu[:, None, :]).std()
    assert abs(diff_out / diff_in - 2.0) < 0.15


def test_registry():
    assert set(CALIBRATORS) == {"temp2d_v1", "chol_affine_v1", "iso_cdf_v1"}
