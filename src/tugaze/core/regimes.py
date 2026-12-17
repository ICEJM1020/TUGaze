"""Frame-level eye-movement regime annotation (framework doc §3.2 / §5).

regime_id ∈ {0..7}:
  0 FIXATION, 1 SACCADE_ONSET (first 1-3 frames), 2 SACCADE_ONGOING,
  3 SACCADE_LANDING (3 frames after offset), 4 SMOOTH_PURSUIT,
  5 BLINK_NATURAL, 6 OCCLUSION_SYNTH, 7 ILLUM_SYNTH

I-VT on 2D gaze-angle velocity (deg/s); differencing is broken at
valid_mask=False boundaries to avoid blink-edge false saccades.
Post_Degradation recovery masks are derived separately at eval time.
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np


class Regime(IntEnum):
    FIXATION = 0
    SACCADE_ONSET = 1
    SACCADE_ONGOING = 2
    SACCADE_LANDING = 3
    SMOOTH_PURSUIT = 4
    BLINK_NATURAL = 5
    OCCLUSION_SYNTH = 6
    ILLUM_SYNTH = 7


REGIME_NAMES = [r.name.lower() for r in Regime]


def angular_speed(angle_deg: np.ndarray, fps: float, valid_mask: np.ndarray) -> np.ndarray:
    """Per-sample 2D angular speed (deg/s); 0 at invalid/broken edges (no evidence,
    so gap-crossing jumps are never mislabelled as saccades)."""
    angle_deg = np.asarray(angle_deg, dtype=np.float64)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    T = len(angle_deg)
    speed = np.zeros(T)
    if T < 2:
        return speed
    d = np.linalg.norm(np.diff(angle_deg, axis=0), axis=1) * fps
    both = valid_mask[:-1] & valid_mask[1:]
    speed[1:][both] = d[both]
    speed[0] = speed[1]
    speed[~valid_mask] = 0.0
    return speed


def _segments(mask: np.ndarray):
    """Yield (start, end_exclusive) of True runs."""
    idx = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False]))))
    yield from zip(idx[0::2], idx[1::2])


def annotate_regimes(angle_deg: np.ndarray, fps: float,
                     valid_mask: np.ndarray | None = None,
                     vel_thresh: float = 30.0,
                     pursuit_min_dur_s: float = 0.1,
                     onset_max_frames: int = 3,
                     landing_frames: int = 3,
                     native_blink_mask: np.ndarray | None = None,
                     synth_deg_type: np.ndarray | None = None) -> np.ndarray:
    """Annotate regime_id per frame.

    angle_deg: (T, 2) pitch/yaw in degrees. valid_mask: valid GT frames.
    native_blink_mask: dataset-provided blink/invalid-vision frames (merged into
    BLINK_NATURAL). synth_deg_type: (T,) int from degradation/meta[:, 0]
    (1=occlusion, 2=illumination) — overrides labels on those frames.

    Saccade segments (speed > vel_thresh): the first up to `onset_max_frames`
    frames become SACCADE_ONSET, the rest SACCADE_ONGOING, and the
    `landing_frames` frames after offset become SACCADE_LANDING.
    Valid, non-saccade runs with mean speed in [2, vel_thresh] lasting >=
    pursuit_min_dur_s are labelled SMOOTH_PURSUIT.
    """
    angle_deg = np.asarray(angle_deg, dtype=np.float64)
    T = len(angle_deg)
    if valid_mask is None:
        valid_mask = np.ones(T, bool)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if native_blink_mask is None:
        native_blink_mask = ~valid_mask
    blink = np.asarray(native_blink_mask, dtype=bool) | ~valid_mask

    out = np.full(T, Regime.FIXATION, dtype=np.uint8)
    speed = angular_speed(angle_deg, fps, valid_mask & ~blink)
    sacc = (speed > vel_thresh) & ~blink

    for s, e in _segments(sacc):
        onset_end = min(s + max(1, min(onset_max_frames, e - s)), e)
        out[s:onset_end] = Regime.SACCADE_ONSET
        out[onset_end:e] = Regime.SACCADE_ONGOING
        land = slice(e, min(e + landing_frames, T))
        out[land] = np.where(out[land] == Regime.FIXATION, Regime.SACCADE_LANDING, out[land])

    # smooth pursuit: sustained moderate-speed runs among remaining valid frames
    cand = ~blink & (out == Regime.FIXATION) & (speed >= 2.0)
    min_len = max(2, int(round(pursuit_min_dur_s * fps)))
    for s, e in _segments(cand):
        if e - s >= min_len:
            out[s:e] = Regime.SMOOTH_PURSUIT

    out[blink] = Regime.BLINK_NATURAL
    if synth_deg_type is not None:
        dt = np.asarray(synth_deg_type)
        out[dt == 1] = Regime.OCCLUSION_SYNTH
        out[dt == 2] = Regime.ILLUM_SYNTH
    return out


def post_degradation_mask(degraded_mask: np.ndarray, window: int = 4) -> np.ndarray:
    """Recovery window of `window` frames after each degraded -> clean transition."""
    degraded_mask = np.asarray(degraded_mask, dtype=bool)
    out = np.zeros(len(degraded_mask), bool)
    ends = np.flatnonzero(degraded_mask[:-1] & ~degraded_mask[1:]) + 1
    for e in ends:
        out[e:e + window] = True
    return out & ~degraded_mask


# Backward-compatible minimal labeller (kept for earlier callers/tests).
def ivt_label(angle_deg, fps, valid_mask=None, vel_thresh=30.0):
    angle_deg = np.asarray(angle_deg, dtype=np.float64)
    T = len(angle_deg)
    if valid_mask is None:
        valid_mask = np.ones(T, dtype=bool)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    speed = angular_speed(angle_deg, fps, valid_mask)
    out = np.where(speed > vel_thresh, int(Regime.SACCADE_ONGOING), int(Regime.FIXATION)).astype(np.uint8)
    out[~valid_mask] = int(Regime.BLINK_NATURAL)
    return out
