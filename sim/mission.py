"""Smooth Bandung closed-loop flight mission profile (105 s total, 102 s GPS-denied):
1. t=0..3s:   Takeoff south Jl. Kepatihan (2 m, GPS ON)
2. t=3..22s:  Low-alt cruise north along Jl. Kepatihan (8..24 m AGL, Low-VIO)
3. t=22..32s: LiDAR handoff climb (24 -> 85 m AGL, crossing 35 m OF & 40 m LiDAR dropout)
4. t=32..52s: High-alt nadir survey (85 -> 115 m, gimbal -90 deg) over Masjid Raya / Alun-Alun
5. t=52..68s: Gimbal tilt sweep (-90 -> -45 deg, 115 -> 132 m) heading SSW toward Tegallega
6. t=68..105s: Tegallega oblique + nadir loop (132 -> 95 m) covering Taman Tegallega & return east
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy.interpolate import CubicSpline

import config
from sim.renderer_25d import BandungRenderer25D


class BandungMission:
    """Smooth C2 spline mission generator in local ENU coordinates."""

    def __init__(self, renderer: BandungRenderer25D) -> None:
        self.renderer = renderer
        # Waypoints: (time_s, lat, lon, agl_m, gimbal_pitch_deg, regime_name)
        raw_wps = [
            (0.0,   -6.9248, 107.6058,   1.8, -90.0, "takeoff_gps"),
            (3.0,   -6.9247, 107.6058,   3.0, -90.0, "low_vio"),
            (11.0,  -6.9240, 107.6057,  12.0, -90.0, "low_vio"),     # Yogya Kepatihan
            (19.0,  -6.9231, 107.6053,  21.0, -90.0, "low_vio"),     # The Kings
            (23.0,  -6.9227, 107.6056,  27.0, -90.0, "handoff"),
            (28.0,  -6.9222, 107.6059,  54.0, -90.0, "handoff"),     # crosses 35m & 40m
            (33.0,  -6.9219, 107.6062,  86.0, -90.0, "high_nadir"),  # Masjid Raya
            (41.0,  -6.9217, 107.6068, 102.0, -90.0, "high_nadir"),  # Alun-Alun center
            (49.0,  -6.9220, 107.6074, 114.0, -90.0, "high_nadir"),  # East Alun-Alun
            (55.0,  -6.9232, 107.6069, 120.0, -75.0, "gimbal_sweep"),
            (61.0,  -6.9255, 107.6058, 128.0, -45.0, "high_oblique"),
            (69.0,  -6.9288, 107.6042, 134.0, -45.0, "high_oblique"),
            (77.0,  -6.9324, 107.6026, 126.0, -45.0, "high_oblique"),
            (85.0,  -6.9352, 107.6019, 116.0, -45.0, "high_oblique"),  # Taman Tegallega
            (93.0,  -6.9346, 107.6040, 108.0, -90.0, "high_nadir"),
            (99.0,  -6.9320, 107.6052, 102.0, -90.0, "high_nadir"),
            (105.0, -6.9296, 107.6056,  98.0, -90.0, "high_nadir"),
        ]

        ts = np.array([w[0] for w in raw_wps], dtype=np.float64)
        pts = np.zeros((len(raw_wps), 3), dtype=np.float64)
        gimbal = np.array([w[4] for w in raw_wps], dtype=np.float64)
        for i, (_, lat, lon, agl, _, _) in enumerate(raw_wps):
            en = config.latlon_to_enu(lat, lon)
            z_dem = self.renderer.sample_dem_enu(float(en[0]), float(en[1]))
            pts[i] = [float(en[0]), float(en[1]), z_dem + agl]

        self.t_total = float(ts[-1])
        self._wp_times = ts
        self._wp_regimes = [w[5] for w in raw_wps]
        self._cs_p = CubicSpline(ts, pts, bc_type="clamped")
        self._cs_v = self._cs_p.derivative(1)
        self._cs_a = self._cs_p.derivative(2)
        self._cs_g = CubicSpline(ts, gimbal, bc_type="clamped")

    def sample(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, str]:
        """Return (p_ref, v_ref, a_ref, yaw_ref, gimbal_pitch_deg, regime_name)."""
        tc = float(np.clip(t, 0.0, self.t_total))
        p = self._cs_p(tc)
        v = self._cs_v(tc)
        a = self._cs_a(tc)
        # Keep yaw smoothly aligned with velocity vector when moving fast enough
        spd = math.hypot(float(v[0]), float(v[1]))
        if spd > 1.2:
            yaw = math.atan2(float(v[1]), float(v[0]))
        else:
            yaw = math.pi / 2.0  # North along Jl. Kepatihan
        gimbal_deg = float(np.clip(self._cs_g(tc), -90.0, -45.0))
        regime = self.regime_at(tc, gimbal_deg)
        return p, v, a, yaw, gimbal_deg, regime

    def regime_at(self, t: float, gimbal_deg: float) -> str:
        if t < 3.0:
            return "takeoff_gps"
        if t < 22.0:
            return "low_vio"
        if t < 32.0:
            return "handoff"
        if abs(gimbal_deg + 90.0) > 15.0:
            return "high_oblique"
        return "high_nadir"
