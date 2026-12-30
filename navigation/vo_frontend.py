"""Real image-based KLT visual odometry frontend for both:
- Low altitude (<35 m): forward camera (-15 deg) + downward optical flow
- High altitude (>=35 m): downward/gimbal camera (-90..-45 deg) scaled by
  bias-anchored barometer AGL (shared identically by VIO-Only and VIO+AVL ESKF).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np


class VisualOdometryFrontend:
    """Gyro-compensated KLT planar visual odometry estimator."""

    def __init__(self, max_corners: int = 180) -> None:
        self.max_corners = int(max_corners)
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_t: float = 0.0
        self._prev_R_wc: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_t = 0.0
        self._prev_R_wc = None

    def estimate_velocity_world_xy(
        self,
        t: float,
        rgb: np.ndarray,
        R_wc: np.ndarray,
        K: np.ndarray,
        agl_m: float,
        camera_pitch_deg: float = -90.0,
    ) -> Tuple[Optional[Tuple[float, float]], int, float]:
        """Estimate world ENU horizontal velocity (vx_w, vy_w) between consecutive frames.

        Projects matched KLT keypoints through R_wc onto a local flat ground plane
        at distance `agl_m` below the camera (bias-anchored barometer at >=35 m,
        LiDAR at <35 m), yielding true metric horizontal velocity independent of
        ground-truth state.
        """
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if (
            self._prev_gray is None
            or self._prev_R_wc is None
            or t <= self._prev_t
            or (t - self._prev_t) > 1.2
            or agl_m < 1.0
            or not math.isfinite(agl_m)
        ):
            self._prev_gray = gray
            self._prev_t = t
            self._prev_R_wc = R_wc.copy()
            return None, 0, float("inf")

        dt = t - self._prev_t
        prev_gray = self._prev_gray
        R_prev = self._prev_R_wc

        self._prev_gray = gray
        self._prev_t = t
        self._prev_R_wc = R_wc.copy()

        # Ignore sky / horizon region on tilted/forward views
        mask = np.full(prev_gray.shape, 255, dtype=np.uint8)
        if camera_pitch_deg > -60.0:
            mask[: int(prev_gray.shape[0] * 0.35), :] = 0

        pts0 = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.015,
            minDistance=14,
            mask=mask,
        )
        if pts0 is None or len(pts0) < 10:
            return None, 0, float("inf")

        pts1, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, pts0, None, winSize=(21, 21), maxLevel=3
        )
        if pts1 is None or status is None:
            return None, 0, float("inf")

        ok = status.ravel() == 1
        if int(ok.sum()) < 8:
            return None, 0, float("inf")

        p0 = pts0[ok].reshape(-1, 2).astype(np.float64)
        p1 = pts1[ok].reshape(-1, 2).astype(np.float64)

        # Back-project rays in world ENU and intersect with local ground plane z = -agl_m
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        r0_c = np.column_stack([(p0[:, 0] - cx) / fx, (p0[:, 1] - cy) / fy, np.ones(len(p0))])
        r1_c = np.column_stack([(p1[:, 0] - cx) / fx, (p1[:, 1] - cy) / fy, np.ones(len(p1))])
        d0_w = r0_c @ R_prev.T
        d1_w = r1_c @ R_wc.T

        # Only keep rays pointing clearly downward onto ground plane
        good_ray = (d0_w[:, 2] < -0.18) & (d1_w[:, 2] < -0.18)
        if int(good_ray.sum()) < 6:
            return None, 0, float("inf")

        d0 = d0_w[good_ray]
        d1 = d1_w[good_ray]
        # Ground offset relative to camera: g = -agl * (dx/dz, dy/dz)
        g0 = -agl_m * d0[:, :2] / d0[:, 2:3]
        g1 = -agl_m * d1[:, :2] / d1[:, 2:3]
        # Camera moved by (g0 - g1) over dt
        dp = g0 - g1
        if len(dp) < 6:
            return None, 0, float("inf")

        med_dp = np.median(dp, axis=0)
        mad = float(np.median(np.linalg.norm(dp - med_dp, axis=1)))
        v_est = med_dp / dt
        if float(np.linalg.norm(v_est)) > 35.0:
            return None, int(len(dp)), float("inf")

        sigma_v = float(np.clip(0.35 + 0.008 * agl_m + 0.8 * (mad / dt), 0.35, 3.0))
        return (float(v_est[0]), float(v_est[1])), int(len(dp)), sigma_v
