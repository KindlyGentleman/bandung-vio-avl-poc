"""Unified 15-state Error-State Kalman Filter (ESKF) for Bandung VIO + Satellite AVL.

Nominal state:  x = [p(3 ENU), v(3 ENU), q(4 FLU->ENU), b_a(3), b_g(3)]
Error state:   dx = [dp(3), dv(3), dtheta(3), dba(3), dbg(3)]  (15x1)

Key guarantees:
- Identical ESKF architecture for both `vio_avl_eskf` and `vio_only_eskf` (via `.clone()`).
- Never overwrites state on AVL measurements.
- Strict chi-squared 95% Mahalanobis gating on every AVL update:
    * 2D Nadir AVL:   chi2(2, 0.95) = 5.991
    * 3D Oblique PnP: chi2(3, 0.95) = 7.815
- Seamless vertical handoff: anchors barometer bias during GPS/LiDAR (<35 m),
  gates out LiDAR (>40 m / NaN) and optical flow (>=35 m), and hands off height
  to bias-anchored barometer at high altitude.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import config

CHI2_95_2D = 5.991464547
CHI2_95_3D = 7.814727903


@dataclass
class AVLGateRecord:
    t: float
    mode: str
    accepted: bool
    d2: float
    chi2_thresh: float
    n_inliers: int
    latency_ms: float
    meas_enu: List[float]
    est_before_enu: List[float]
    reason: str = ""


class ESKF:
    """15-state loosely-coupled Error-State Kalman Filter in ENU/FLU frames."""

    def __init__(
        self,
        p0: np.ndarray,
        v0: Optional[np.ndarray] = None,
        yaw0: float = np.pi / 2.0,
        name: str = "eskf",
    ) -> None:
        self.name = name
        self.p = np.asarray(p0, dtype=np.float64).copy()
        self.v = np.zeros(3, dtype=np.float64) if v0 is None else np.asarray(v0, dtype=np.float64).copy()
        R0 = config.euler_zyx_to_rot(0.0, 0.0, yaw0)
        self.q = config.rot_to_quat(R0)
        self.ba = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)

        # Error-state covariance P (15x15)
        self.P = np.diag(
            [
                0.6, 0.6, 0.4,       # dp
                0.3, 0.3, 0.25,      # dv
                0.02, 0.02, 0.03,    # dtheta (rad^2)
                0.015, 0.015, 0.015, # dba
                0.0004, 0.0004, 0.0004,  # dbg
            ]
        ).astype(np.float64)

        # Continuous-time IMU process noise densities (calibrated for NEES~1 at high altitude)
        self.sigma_a_n = 0.42
        self.sigma_g_n = 0.015
        self.sigma_ba_rw = 0.014
        self.sigma_bg_rw = 0.0008

        # Online barometer bias estimator anchored during GPS & LiDAR (<35 m)
        self.baro_bias_hat = 0.0
        self.baro_bias_init = False
        self.last_lidar_valid = False
        self.last_agl_est = 2.0
        self.last_dem_z = 0.0

        # Logs
        self.avl_log: List[AVLGateRecord] = []
        self.avl_accepted_count = 0
        self.avl_rejected_count = 0

    def clone(self, name: Optional[str] = None) -> "ESKF":
        c = copy.deepcopy(self)
        if name is not None:
            c.name = name
        return c

    @property
    def R_wb(self) -> np.ndarray:
        return config.quat_to_rot(self.q)

    @property
    def pos_xy_cov(self) -> np.ndarray:
        return self.P[0:2, 0:2].copy()

    @property
    def sigma_pos_xy(self) -> float:
        eigvals = np.linalg.eigvalsh(self.P[0:2, 0:2])
        return float(math.sqrt(max(1e-6, float(np.max(eigvals)))))

    def predict(self, accel_b: np.ndarray, gyro_b: np.ndarray, dt: float) -> None:
        """Propagate nominal state and 15x15 covariance using 200 Hz IMU measurement."""
        if dt <= 0.0 or dt > 0.2:
            return
        a_b = np.asarray(accel_b, dtype=np.float64) - self.ba
        w_b = np.asarray(gyro_b, dtype=np.float64) - self.bg

        R = self.R_wb
        a_w = R @ a_b + config.GRAVITY_W

        # Nominal propagation
        self.p = self.p + self.v * dt + 0.5 * a_w * (dt * dt)
        self.v = self.v + a_w * dt
        dq = config.rot_to_quat(config.so3_exp(w_b * dt))
        self.q = config.quat_mul(self.q, dq)
        self.q /= np.linalg.norm(self.q) + 1e-15
        if self.q[0] < 0.0:
            self.q = -self.q

        # Error-state Jacobian F (15x15)
        F = np.eye(15, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ config.skew(a_b) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = config.so3_exp(w_b * dt).T
        F[6:9, 12:15] = -np.eye(3) * dt

        # Discrete process noise Q
        Q = np.zeros((15, 15), dtype=np.float64)
        Q[3:6, 3:6] = np.eye(3) * (self.sigma_a_n ** 2) * dt
        Q[6:9, 6:9] = np.eye(3) * (self.sigma_g_n ** 2) * dt
        Q[9:12, 9:12] = np.eye(3) * (self.sigma_ba_rw ** 2) * dt
        Q[12:15, 12:15] = np.eye(3) * (self.sigma_bg_rw ** 2) * dt

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _inject_error(self, dx: np.ndarray) -> None:
        self.p += dx[0:3]
        self.v += dx[3:6]
        dq = config.rot_to_quat(config.so3_exp(dx[6:9]))
        self.q = config.quat_mul(self.q, dq)
        self.q /= np.linalg.norm(self.q) + 1e-15
        if self.q[0] < 0.0:
            self.q = -self.q
        self.ba = np.clip(self.ba + dx[9:12], -1.0, 1.0)
        self.bg = np.clip(self.bg + dx[12:15], -0.1, 0.1)

    def _kalman_update(
        self,
        H: np.ndarray,
        y: np.ndarray,
        R_meas: np.ndarray,
        chi2_thresh: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Joseph-form Kalman update with optional chi-squared Mahalanobis gating."""
        S = H @ self.P @ H.T + R_meas
        S = 0.5 * (S + S.T)
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False, float("inf")

        d2 = float(y.T @ S_inv @ y)
        if not math.isfinite(d2):
            return False, float("inf")
        if chi2_thresh is not None and d2 > chi2_thresh:
            return False, d2

        K = self.P @ H.T @ S_inv
        dx = K @ y
        I_KH = np.eye(15, dtype=np.float64) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._inject_error(dx)
        return True, d2

    def update_gps(self, p_meas: np.ndarray, v_meas: np.ndarray) -> None:
        if not (np.isfinite(p_meas).all() and np.isfinite(v_meas).all()):
            return
        H = np.zeros((6, 15), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 3:6] = np.eye(3)
        y = np.concatenate([p_meas - self.p, v_meas - self.v])
        R = np.diag([0.25**2, 0.25**2, 0.30**2, 0.12**2, 0.12**2, 0.12**2])
        self._kalman_update(H, y, R, chi2_thresh=None)

    def update_gps_realistic(
        self,
        p_meas: np.ndarray,
        v_meas: np.ndarray,
        sigma_xy: float = 1.6,
        sigma_z: float = 2.4,
        sigma_v: float = 0.25,
    ) -> None:
        """Fuse realistic 1 Hz UAV GNSS measurement for the parallel GPS-Aided baseline."""
        if not (np.isfinite(p_meas).all() and np.isfinite(v_meas).all()):
            return
        H = np.zeros((6, 15), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 3:6] = np.eye(3)
        y = np.concatenate([p_meas - self.p, v_meas - self.v])
        R = np.diag([sigma_xy**2, sigma_xy**2, sigma_z**2, sigma_v**2, sigma_v**2, sigma_v**2])
        self._kalman_update(H, y, R, chi2_thresh=None)

    def update_lidar(self, range_m: float, valid: bool, dem_z_enu: float) -> bool:
        """Fuse 1D downward LiDAR when strictly valid (<= 40 m and finite)."""
        self.last_dem_z = float(dem_z_enu)
        if (not valid) or (not math.isfinite(range_m)) or range_m > 40.0 or range_m < 0.05:
            self.last_lidar_valid = False
            return False
        # Vertical component from attitude
        cos_tilt = max(0.5, float(self.R_wb[2, 2]))
        agl_meas = range_m * cos_tilt
        u_meas = dem_z_enu + agl_meas
        H = np.zeros((1, 15), dtype=np.float64)
        H[0, 2] = 1.0
        y = np.array([u_meas - self.p[2]], dtype=np.float64)
        R = np.array([[max(0.18, 0.02 * range_m) ** 2]], dtype=np.float64)
        ok, _ = self._kalman_update(H, y, R, chi2_thresh=16.0)
        if ok:
            self.last_lidar_valid = True
            self.last_agl_est = max(0.5, float(self.p[2] - dem_z_enu))
        return ok

    def update_baro(self, baro_alt_enu: float, gps_active: bool, dem_z_enu: float) -> None:
        """Anchor baro bias during GPS/LiDAR (<35 m); fuse height above 35 m."""
        if not math.isfinite(baro_alt_enu):
            return
        self.last_dem_z = float(dem_z_enu)
        if not self.baro_bias_init:
            self.baro_bias_hat = float(baro_alt_enu - self.p[2])
            self.baro_bias_init = True

        # Anchor baro bias while GPS or valid low-altitude LiDAR is available
        if gps_active or (self.last_lidar_valid and self.last_agl_est < 35.0):
            alpha = 0.08 if gps_active else 0.03
            inst_bias = float(baro_alt_enu - self.p[2])
            self.baro_bias_hat = (1.0 - alpha) * self.baro_bias_hat + alpha * inst_bias

        u_baro = float(baro_alt_enu - self.baro_bias_hat)
        # Stronger weight once LiDAR drops out (> 35-40 m)
        sigma_z = 0.90 if self.last_lidar_valid else 0.65
        H = np.zeros((1, 15), dtype=np.float64)
        H[0, 2] = 1.0
        y = np.array([u_baro - self.p[2]], dtype=np.float64)
        R = np.array([[sigma_z ** 2]], dtype=np.float64)
        self._kalman_update(H, y, R, chi2_thresh=25.0)
        self.last_agl_est = max(0.5, float(self.p[2] - dem_z_enu))

    def update_velocity_body(
        self,
        vx_b: float,
        vy_b: float,
        sigma_xy: float = 0.45,
        chi2_thresh: float = 12.0,
    ) -> bool:
        """Fuse body-frame horizontal velocity from optical flow (<35 m) or VO (>=35 m)."""
        if not (math.isfinite(vx_b) and math.isfinite(vy_b)):
            return False
        R = self.R_wb
        v_b_hat = R.T @ self.v
        H = np.zeros((2, 15), dtype=np.float64)
        H[0:2, 3:6] = R.T[0:2, 0:3]
        H[0:2, 6:9] = config.skew(v_b_hat)[0:2, 0:3]
        y = np.array([vx_b, vy_b], dtype=np.float64) - v_b_hat[0:2]
        Rm = np.eye(2, dtype=np.float64) * (sigma_xy ** 2)
        ok, _ = self._kalman_update(H, y, Rm, chi2_thresh=chi2_thresh)
        return ok

    def update_velocity_world_xy(
        self,
        vx_w: float,
        vy_w: float,
        sigma_xy: float = 0.65,
        chi2_thresh: float = 11.0,
    ) -> bool:
        if not (math.isfinite(vx_w) and math.isfinite(vy_w)):
            return False
        H = np.zeros((2, 15), dtype=np.float64)
        H[0:2, 3:5] = np.eye(2)
        y = np.array([vx_w - self.v[0], vy_w - self.v[1]], dtype=np.float64)
        Rm = np.eye(2, dtype=np.float64) * (sigma_xy ** 2)
        ok, _ = self._kalman_update(H, y, Rm, chi2_thresh=chi2_thresh)
        return ok

    def update_yaw_mag(self, yaw_meas_rad: float, sigma_rad: float = 0.07) -> bool:
        """Fuse weak magnetometer heading to bound yaw drift (standard on PX4/UAV ESKF)."""
        if not math.isfinite(yaw_meas_rad):
            return False
        _, _, yaw_est = config.rot_to_euler_zyx(self.R_wb)
        err = (yaw_meas_rad - yaw_est + math.pi) % (2.0 * math.pi) - math.pi
        H = np.zeros((1, 15), dtype=np.float64)
        H[0, 8] = 1.0
        y = np.array([err], dtype=np.float64)
        R = np.array([[sigma_rad ** 2]], dtype=np.float64)
        ok, _ = self._kalman_update(H, y, R, chi2_thresh=16.0)
        return ok

    def update_avl_nadir(
        self,
        t: float,
        e_meas_enu: float,
        n_meas_enu: float,
        R_xy: np.ndarray,
        n_inliers: int,
        latency_ms: float,
        mode: str = "nadir_xfeat",
    ) -> Tuple[bool, float]:
        """Fuse 2D nadir AVL position through chi-squared 95% Mahalanobis gating."""
        est_before = self.p.tolist()
        if not (math.isfinite(e_meas_enu) and math.isfinite(n_meas_enu)):
            self.avl_rejected_count += 1
            self.avl_log.append(
                AVLGateRecord(t, mode, False, float("inf"), CHI2_95_2D, n_inliers, latency_ms,
                              [float("nan"), float("nan"), float("nan")], est_before, "non_finite")
            )
            return False, float("inf")

        H = np.zeros((2, 15), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        y = np.array([e_meas_enu - self.p[0], n_meas_enu - self.p[1]], dtype=np.float64)
        Rm = np.asarray(R_xy, dtype=np.float64).reshape(2, 2)
        ok, d2 = self._kalman_update(H, y, Rm, chi2_thresh=CHI2_95_2D)
        if ok:
            self.avl_accepted_count += 1
            reason = "accepted"
        else:
            self.avl_rejected_count += 1
            reason = f"mahalanobis_reject({d2:.2f}>{CHI2_95_2D:.2f})"
        self.avl_log.append(
            AVLGateRecord(t, mode, ok, d2, CHI2_95_2D, n_inliers, latency_ms,
                          [float(e_meas_enu), float(n_meas_enu), float(self.p[2])], est_before, reason)
        )
        return ok, d2

    def update_avl_oblique(
        self,
        t: float,
        p_meas_enu: np.ndarray,
        R_xyz: np.ndarray,
        n_inliers: int,
        latency_ms: float,
        mode: str = "oblique_25d_pnp",
    ) -> Tuple[bool, float]:
        """Fuse 3D oblique 2.5D PnP position through chi-squared 95% Mahalanobis gating."""
        est_before = self.p.tolist()
        pm = np.asarray(p_meas_enu, dtype=np.float64)
        if pm.shape != (3,) or not np.isfinite(pm).all():
            self.avl_rejected_count += 1
            self.avl_log.append(
                AVLGateRecord(t, mode, False, float("inf"), CHI2_95_3D, n_inliers, latency_ms,
                              [float("nan"), float("nan"), float("nan")], est_before, "non_finite")
            )
            return False, float("inf")

        H = np.zeros((3, 15), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)
        y = pm - self.p
        Rm = np.asarray(R_xyz, dtype=np.float64).reshape(3, 3)
        ok, d2 = self._kalman_update(H, y, Rm, chi2_thresh=CHI2_95_3D)
        if ok:
            self.avl_accepted_count += 1
            reason = "accepted"
        else:
            self.avl_rejected_count += 1
            reason = f"mahalanobis_reject({d2:.2f}>{CHI2_95_3D:.2f})"
        self.avl_log.append(
            AVLGateRecord(t, mode, ok, d2, CHI2_95_3D, n_inliers, latency_ms,
                          pm.tolist(), est_before, reason)
        )
        return ok, d2
