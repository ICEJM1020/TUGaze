"""Canonical 2D screen PoG coordinate conversions (framework doc §3.2 attrs).

Spaces:
  pog_cm   : physical cm on screen, origin at screen center
  pog_norm : normalized [0, 1], origin at screen bottom-left, y up
  pog_px   : pixels, origin at top-left, y down (image convention)
  angle_deg: (pitch, yaw) visual angles in degrees, via view distance
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScreenGeometry:
    screen_w_cm: float
    screen_h_cm: float
    screen_w_px: float
    screen_h_px: float
    view_dist_cm: float

    # ---- pog_cm <-> pog_norm ----
    def cm_to_norm(self, pog_cm):
        pog_cm = np.asarray(pog_cm, dtype=np.float64)
        return pog_cm / np.array([self.screen_w_cm, self.screen_h_cm]) + 0.5

    def norm_to_cm(self, pog_norm):
        pog_norm = np.asarray(pog_norm, dtype=np.float64)
        return (pog_norm - 0.5) * np.array([self.screen_w_cm, self.screen_h_cm])

    # ---- pog_norm <-> pog_px (y flipped) ----
    def norm_to_px(self, pog_norm):
        pog_norm = np.asarray(pog_norm, dtype=np.float64)
        res = np.array([self.screen_w_px, self.screen_h_px])
        return pog_norm * res * np.array([1.0, -1.0]) + np.array([0.0, self.screen_h_px])

    def px_to_norm(self, pog_px):
        pog_px = np.asarray(pog_px, dtype=np.float64)
        res = np.array([self.screen_w_px, self.screen_h_px])
        norm = (pog_px - np.array([0.0, self.screen_h_px])) / res
        return norm * np.array([1.0, -1.0])

    # ---- pog_cm <-> pog_px ----
    def cm_to_px(self, pog_cm):
        return self.norm_to_px(self.cm_to_norm(pog_cm))

    def px_to_cm(self, pog_px):
        return self.norm_to_cm(self.px_to_norm(pog_px))

    # ---- pog_cm <-> angle_deg: cm = view_dist * tan(angle) ----
    def cm_to_angle_deg(self, pog_cm):
        pog_cm = np.asarray(pog_cm, dtype=np.float64)
        return np.degrees(np.arctan2(pog_cm, self.view_dist_cm))

    def angle_deg_to_cm(self, angle_deg):
        angle_deg = np.asarray(angle_deg, dtype=np.float64)
        return self.view_dist_cm * np.tan(np.radians(angle_deg))
