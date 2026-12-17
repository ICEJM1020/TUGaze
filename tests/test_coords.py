"""Coordinate round-trip consistency tests (framework doc §7, < 1e-4)."""
import numpy as np

from tugaze.core.coords import ScreenGeometry

GEOM = ScreenGeometry(screen_w_cm=47.4, screen_h_cm=29.7,
                      screen_w_px=1680, screen_h_px=1050, view_dist_cm=65.0)


def _rand(n, scale_xy):
    rng = np.random.default_rng(0)
    return rng.uniform(-1, 1, (n, 2)) * np.array(scale_xy)


def test_cm_norm_roundtrip():
    cm = _rand(1000, (20.0, 12.0))
    assert np.abs(GEOM.norm_to_cm(GEOM.cm_to_norm(cm)) - cm).max() < 1e-4


def test_norm_px_roundtrip():
    norm = _rand(1000, (0.4, 0.4)) + 0.5
    assert np.abs(GEOM.px_to_norm(GEOM.norm_to_px(norm)) - norm).max() < 1e-7


def test_cm_px_roundtrip():
    cm = _rand(1000, (20.0, 12.0))
    assert np.abs(GEOM.px_to_cm(GEOM.cm_to_px(cm)) - cm).max() < 1e-4


def test_cm_angle_roundtrip():
    cm = _rand(1000, (20.0, 12.0))
    assert np.abs(GEOM.angle_deg_to_cm(GEOM.cm_to_angle_deg(cm)) - cm).max() < 1e-8


def test_known_values():
    # screen center maps to norm (0.5, 0.5) and pixel center; zero angle maps to origin
    assert np.allclose(GEOM.cm_to_norm([0.0, 0.0]), [0.5, 0.5])
    assert np.allclose(GEOM.cm_to_px([0.0, 0.0]), [GEOM.screen_w_px / 2, GEOM.screen_h_px / 2])
    assert np.allclose(GEOM.angle_deg_to_cm([0.0, 0.0]), [0.0, 0.0])
    # 1 deg of yaw at 65 cm view distance
    assert np.isclose(GEOM.angle_deg_to_cm([[0.0, 1.0]])[0, 1], 65.0 * np.tan(np.radians(1.0)))
