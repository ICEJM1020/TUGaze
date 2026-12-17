"""Regime annotation tests: I-VT event structure, boundary handling, post-degradation mask."""
import numpy as np

from tugaze.core.regimes import Regime, annotate_regimes, post_degradation_mask


def _trajectory():
    """Synthetic 30 Hz gaze: fixation -> saccade -> fixation, with a blink."""
    fps = 30.0
    T = 90
    ang = np.zeros((T, 2))
    ang[20:23, 1] = np.linspace(0, 15, 3)        # fast jump = saccade (15 deg in 3 frames)
    ang[23:] = [0, 15]
    valid = np.ones(T, bool)
    valid[50:55] = False                          # blink gap
    return ang, valid, fps


def test_onset_ongoing_landing_structure():
    ang, valid, fps = _trajectory()
    reg = annotate_regimes(ang, fps, valid)
    # jump edges (20,21),(21,22) at 7.5 deg/frame -> 225 deg/s on frames 21,22
    assert reg[21] == Regime.SACCADE_ONSET
    assert reg[22] in (Regime.SACCADE_ONSET, Regime.SACCADE_ONGOING)
    assert (reg[23:26] == Regime.SACCADE_LANDING).all()
    assert reg[20] == Regime.FIXATION
    assert reg[40] == Regime.FIXATION
    assert (reg[50:55] == Regime.BLINK_NATURAL).all()


def test_invalid_boundary_breaks_differencing():
    """A jump across the invalid gap must NOT be labelled a saccade."""
    ang, valid, fps = _trajectory()
    ang[55:] += [0, 10]                            # hidden jump inside the gap
    reg = annotate_regimes(ang, fps, valid)
    assert reg[55] != Regime.SACCADE_ONSET
    assert reg[56] == Regime.FIXATION


def test_pursuit_and_synth_override():
    fps = 30.0
    T = 60
    ang = np.zeros((T, 2))
    ang[:, 1] = np.linspace(0, 2, T)               # ~1 deg/s drift -> below pursuit floor
    reg = annotate_regimes(ang, fps, np.ones(T, bool), pursuit_min_dur_s=0.2)
    assert (reg == Regime.FIXATION).all()
    ang[:, 1] = np.linspace(0, 60, T)              # 60 deg/s sustained
    reg = annotate_regimes(ang, fps, np.ones(T, bool), vel_thresh=100.0,
                           pursuit_min_dur_s=0.2)
    assert (reg == Regime.SMOOTH_PURSUIT).all()
    dt = np.zeros(T, int); dt[10:14] = 1; dt[20:22] = 2
    reg = annotate_regimes(ang, fps, np.ones(T, bool), synth_deg_type=dt)
    assert (reg[10:14] == Regime.OCCLUSION_SYNTH).all()
    assert (reg[20:22] == Regime.ILLUM_SYNTH).all()


def test_post_degradation_mask():
    deg = np.zeros(30, bool); deg[5:9] = True; deg[20:25] = True
    m = post_degradation_mask(deg, window=3)
    assert m[9:12].all() and m[25:28].all()
    assert not m[8] and not m[24] and not m[12]
