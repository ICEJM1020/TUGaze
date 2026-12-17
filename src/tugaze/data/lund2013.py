"""Lund2013 dataset adapter (framework doc §4, data/lund2013.py).

Ground-truth trajectories from Lund2013 (Andersson et al. 2017): 500 Hz SMI,
hand-labelled fixation / saccade / PSO / smooth pursuit / blink, resampled to
60 Hz (EVE-like). Also provides the simulated discriminative observation model
used by the Lund2013 pilot probe (porbes/lund_learned_prior.py): a per-frame
Gaussian posterior q = N(f, Q) under a training prior p0, with per-recording
bias, clear-frame noise, real blinks as uninformative frames, plus synthetic
occlusion episodes.

This pilot operates on the horizontal axis only (1D), matching the probe.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import scipy.io as sio

FPS = 60          # resample target (EVE-like)
SIG_B = 2.5       # per-recording bias sd (deg)
SIG_E = 1.5       # per-frame clear-frame noise sd (deg)
SIG_OCC = 40.0    # noise sd on uninformative (blink/occluded) frames

# regime ids used by the pilot probe (NOT the framework Regime enum)
REG_FIX, REG_SACC, REG_PURSUIT, REG_INVALID = 0, 1, 2, 3


def load_recording(path: str, fps: int = FPS):
    """Load one Lund2013 *_RA.mat recording; return (g, reg) at `fps` Hz.

    g: horizontal gaze angle (deg); blink gaps interpolated for continuity.
    reg: per-frame regime at target rate: 0 fix, 1 saccade/PSO, 2 pursuit,
    3 blink/invalid (any invalid sample in the bin).
    """
    et = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["ETdata"]
    p = et.pos
    px_per_m = et.screenRes[0] / et.screenDim[0]
    x_m = (p[:, 3] - et.screenRes[0] / 2) / px_per_m
    x = np.degrees(np.arctan2(x_m, et.viewDist))
    lab = p[:, 5].astype(int)
    bad = ~np.isfinite(p[:, 3]) | (p[:, 3] == 0) | (lab == 5) | (lab == 6)
    t500 = np.arange(len(p)) / et.sampFreq
    t60 = np.arange(0, t500[-1], 1 / fps)
    j = np.clip(np.round(t60 * et.sampFreq).astype(int), 0, len(p) - 1)
    good = ~bad
    xg = np.interp(t500, t500[good], x[good])                  # fill blink gaps for continuity
    g = np.interp(t60, t500, xg)
    reg = np.zeros(len(t60), int)
    for i, c in enumerate(j):
        lo, hi = max(c - 4, 0), min(c + 5, len(p))
        L = lab[lo:hi]
        if bad[lo:hi].any():
            reg[i] = REG_INVALID
        elif ((L == 2) | (L == 3)).any():
            reg[i] = REG_SACC
        elif (L == 4).mean() > 0.5:
            reg[i] = REG_PURSUIT
    return g, reg


def load_recordings(root: str, min_len: int, fps: int = FPS) -> list[dict]:
    """Load all recordings under the Lund2013 'originally uploaded data' tree."""
    files = sorted(glob.glob(os.path.join(root, "originally uploaded data", "*", "*_RA.mat")))
    recs = []
    for fpath in files:
        subj = os.path.basename(fpath).split("_")[0]
        g, reg = load_recording(fpath, fps)
        if len(g) > min_len:
            recs.append(dict(subj=subj, g=g, reg=reg))
    return recs


def observe(rec: dict, rng: np.random.Generator, mu0: float, s: float,
            sig_b: float = SIG_B, sig_e: float = SIG_E, sig_occ: float = SIG_OCC,
            occ_rate: float = 1 / 90) -> dict:
    """Simulate per-frame discriminative observations q = N(f, Q) for one recording.

    Real blinks become uninformative frames; synthetic occlusion episodes are
    added on valid frames. Returns rec dict extended with f, Q, occ, T.
    """
    T = len(rec["g"])
    sd = np.full(T, sig_e)
    occ = rec["reg"] == REG_INVALID                            # real blinks: uninformative image
    sd[occ] = sig_occ
    t = 0
    while t < T:                                               # synthetic occlusion on valid frames
        if rng.random() < occ_rate:
            L = rng.integers(3, 13)
            seg = slice(t, min(t + L, T))
            sd[seg] = np.maximum(sd[seg], rng.choice([8.0, sig_occ]))
            occ[seg] = True
            t += L
        t += 1
    b = rng.normal(0, sig_b)
    y = rec["g"] + b + rng.normal(0, 1, T) * sd
    R = sd ** 2 + sig_b ** 2
    Q = 1 / (1 / s + 1 / R)
    f = Q * (mu0 / s + y / R)
    return dict(rec, f=f, Q=Q, occ=occ, T=T)
