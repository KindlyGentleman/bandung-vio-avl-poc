"""Realistic multi-rate sensor suite wrapping Quadrotor6DoF + BandungRenderer25D:
- 200 Hz IMU (white noise, bias random walk, thrust-coupled vibration)
- 30 Hz 1D downward LiDAR (strict 40.0 m cap -> outputs NaN above 40 m)
- 20 Hz barometer (pressure drift + white noise; high-altitude GSD source)
- 30 Hz downward optical flow (valid strictly < 35 m AGL -> NaN >= 35 m)
- Dual 640x480 cameras (20 Hz default):
    * Forward (-15 deg pitch)
    * Downward / Gimbal (-90 deg to -45 deg pitch)
  Supports mode="match_video" injecting Bandung morning haze & contrast shifts.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

import config
from sim.quadrotor_6dof import QuadState, Quadrotor6DoF, SimSensorInterface
from sim.renderer_25d import BandungRenderer25D


class BandungSimSystem(SimSensorInterface):
    """Unified physics + realistic sensor simulator conforming to SimSensorInterface."""

    LIDAR_MAX_RANGE_M = 40.0
    OF_MAX_AGL_M = 35.0

    def __init__(
        self,
        renderer: BandungRenderer25D,
        camera_mode: str = "match_video",
        render_scale: float = 0.5,
        imu_hz: float = 200.0,
        lidar_hz: float = 30.0,
        baro_hz: float = 20.0,
        of_hz: float = 30.0,
        cam_hz: float = 20.0,
        seed: int = 2026,
    ) -> None:
        self.renderer = renderer
        self.camera_mode = camera_mode
        self.render_scale = float(render_scale)
        self.quad = Quadrotor6DoF(seed=seed)
        self.rng = np.random.default_rng(seed + 100)

        self.imu_dt = 1.0 / imu_hz
        self.lidar_dt = 1.0 / lidar_hz
        self.baro_dt = 1.0 / baro_hz
        self.of_dt = 1.0 / of_hz
        self.cam_dt = 1.0 / cam_hz

        # IMU error model (MEMS tactical-consumer grade)
        self.sigma_a = 0.085        # m/s^2 per sample
        self.sigma_g = 0.0045       # rad/s per sample
        self.sigma_ba_rw = 0.0020   # m/s^2 / sqrt(s)
        self.sigma_bg_rw = 0.00018  # rad/s / sqrt(s)
        self.ba_true = np.zeros(3, dtype=np.float64)
        self.bg_true = np.zeros(3, dtype=np.float64)

        # Barometer error model
        self.baro_bias = 0.0
        self.sigma_baro_rw = 0.025  # m / sqrt(s)
        self.sigma_baro_n = 0.25    # m

        # Optical flow state (derived from actual camera tracking + gyro derotation)
        self._prev_down_gray: Optional[np.ndarray] = None
        self._prev_down_t: float = 0.0

        # Cached latest sensor packets
        self._last_imu: Dict[str, object] = {}
        self._last_lidar: Dict[str, object] = {}
        self._last_baro: Dict[str, object] = {}
        self._last_of: Dict[str, object] = {}
        self._last_cams: Dict[str, object] = {}
        self._last_gps: Dict[str, object] = {}

        self._next_imu_t = 0.0
        self._next_lidar_t = 0.0
        self._next_baro_t = 0.0
        self._next_of_t = 0.0
        self._next_cam_t = 0.0

    def reset(
        self,
        p0: np.ndarray,
        yaw0: float = np.pi / 2.0,
        gimbal_pitch_deg: float = -90.0,
    ) -> QuadState:
        st = self.quad.reset(p0, yaw0=yaw0, gimbal_pitch_deg=gimbal_pitch_deg)
        # Initial realistic biases
        self.ba_true = np.array([0.08, -0.06, 0.05], dtype=np.float64)
        self.bg_true = np.array([0.0025, -0.0018, 0.0012], dtype=np.float64)
        self.baro_bias = float(self.rng.normal(2.2, 0.4))
        self._prev_down_gray = None
        self._prev_down_t = 0.0

        self._next_imu_t = 0.0
        self._next_lidar_t = 0.0
        self._next_baro_t = 0.0
        self._next_of_t = 0.0
        self._next_cam_t = 0.0

        self._update_imu(st, self.imu_dt)
        self._update_lidar(st)
        self._update_baro(st, self.baro_dt)
        self._update_gps(st)
        self._last_of = {"t": 0.0, "vx_body": float("nan"), "vy_body": float("nan"), "valid": False, "n_pts": 0}
        self._last_cams = {"t": 0.0, "fwd": None, "down": None, "valid": False}
        return st

    def _update_imu(self, st: QuadState, dt: float) -> None:
        self.ba_true += self.sigma_ba_rw * math.sqrt(dt) * self.rng.standard_normal(3)
        self.bg_true += self.sigma_bg_rw * math.sqrt(dt) * self.rng.standard_normal(3)
        R_wb = st.R_wb
        # True specific force in body FLU frame
        f_true_b = R_wb.T @ (st.a_world - config.GRAVITY_W)
        # Thrust-coupled harmonic vibration (scaled motor hum)
        vib_amp = 0.06 * (st.thrust_n / (self.quad.m * self.quad.g))
        vib = vib_amp * np.array(
            [math.sin(2.0 * math.pi * 43.0 * st.t),
             math.cos(2.0 * math.pi * 47.0 * st.t),
             math.sin(2.0 * math.pi * 61.0 * st.t)],
            dtype=np.float64,
        )
        accel_meas = f_true_b + self.ba_true + vib + self.sigma_a * self.rng.standard_normal(3)
        gyro_meas = st.w + self.bg_true + 0.02 * vib + self.sigma_g * self.rng.standard_normal(3)
        self._last_imu = {
            "t": st.t,
            "accel": accel_meas,
            "gyro": gyro_meas,
            "ba_true": self.ba_true.copy(),
            "bg_true": self.bg_true.copy(),
        }

    def _update_lidar(self, st: QuadState) -> None:
        # Downward body-mounted 1D LiDAR ray along -Z_b
        dir_w = -st.R_wb[:, 2]
        r_true = self.renderer.raycast_lidar(st.p, dir_w, max_range=self.LIDAR_MAX_RANGE_M, step_m=0.5)
        if math.isfinite(r_true) and r_true <= self.LIDAR_MAX_RANGE_M:
            sigma = 0.03 + 0.002 * r_true
            r_meas = float(max(0.05, r_true + self.rng.normal(0.0, sigma)))
            if r_meas > self.LIDAR_MAX_RANGE_M:
                self._last_lidar = {"t": st.t, "range_m": float("nan"), "valid": False, "r_true": r_true}
            else:
                self._last_lidar = {"t": st.t, "range_m": r_meas, "valid": True, "r_true": r_true}
        else:
            # Strict 40 m cap: output NaN above 40 m
            self._last_lidar = {"t": st.t, "range_m": float("nan"), "valid": False, "r_true": float("nan")}

    def _update_baro(self, st: QuadState, dt: float) -> None:
        self.baro_bias += self.sigma_baro_rw * math.sqrt(dt) * float(self.rng.standard_normal())
        alt_meas = float(st.p[2] + self.baro_bias + self.rng.normal(0.0, self.sigma_baro_n))
        self._last_baro = {
            "t": st.t,
            "alt_enu_m": alt_meas,
            "bias_true_m": self.baro_bias,
            "valid": True,
        }

    def _update_gps(self, st: QuadState) -> None:
        if not st.gps_denied:
            pos_meas = st.p + self.rng.normal(0.0, 0.25, size=3)
            vel_meas = st.v + self.rng.normal(0.0, 0.08, size=3)
            self._last_gps = {"t": st.t, "p": pos_meas, "v": vel_meas, "valid": True}
        else:
            self._last_gps = {"t": st.t, "p": np.full(3, np.nan), "v": np.full(3, np.nan), "valid": False}

    def _compute_optical_flow_from_frame(self, st: QuadState, down_rgb: np.ndarray, agl_m: float) -> Dict[str, object]:
        """Compute downward optical flow strictly valid for AGL < 35 m.
        Uses real KLT tracking on consecutive downward frames with gyro derotation.
        """
        gray = cv2.cvtColor(down_rgb, cv2.COLOR_RGB2GRAY)
        if agl_m >= self.OF_MAX_AGL_M or not math.isfinite(agl_m):
            self._prev_down_gray = gray
            self._prev_down_t = st.t
            return {"t": st.t, "vx_body": float("nan"), "vy_body": float("nan"), "valid": False, "n_pts": 0}

        if self._prev_down_gray is None or st.t <= self._prev_down_t:
            self._prev_down_gray = gray
            self._prev_down_t = st.t
            return {"t": st.t, "vx_body": float("nan"), "vy_body": float("nan"), "valid": False, "n_pts": 0}

        dt = st.t - self._prev_down_t
        if dt < 1e-3 or dt > 0.5:
            self._prev_down_gray = gray
            self._prev_down_t = st.t
            return {"t": st.t, "vx_body": float("nan"), "vy_body": float("nan"), "valid": False, "n_pts": 0}

        pts0 = cv2.goodFeaturesToTrack(self._prev_down_gray, maxCorners=120, qualityLevel=0.02, minDistance=12)
        if pts0 is None or len(pts0) < 8:
            self._prev_down_gray = gray
            self._prev_down_t = st.t
            return {"t": st.t, "vx_body": float("nan"), "vy_body": float("nan"), "valid": False, "n_pts": 0}

        pts1, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_down_gray, gray, pts0, None, winSize=(17, 17), maxLevel=2)
        self._prev_down_gray = gray
        self._prev_down_t = st.t

        ok = status.ravel() == 1
        if int(ok.sum()) < 6:
            return {"t": st.t, "vx_body": float("nan"), "vy_body": float("nan"), "valid": False, "n_pts": int(ok.sum())}

        flow = (pts1[ok] - pts0[ok]).reshape(-1, 2)
        du = float(np.median(flow[:, 0]))
        dv = float(np.median(flow[:, 1]))

        # Camera RDF optical flow (pixels/s) -> normalized rad/s
        fx, fy = float(config.K_DOWN[0, 0]), float(config.K_DOWN[1, 1])
        omega_c = config.rot_bc(math.radians(st.gimbal_pitch_deg)).T @ st.w
        # Compensate rotational flow: u_rot = -fy? Wait: for RDF (+X right, +Y down, +Z forward):
        #   u_dot/fx = -v_x/Z + omega_y * 1 - omega_z * y
        #   v_dot/fy = -v_y/Z - omega_x * 1 + omega_z * x
        u_rate = (du / dt) / fx - omega_c[1]
        v_rate = (dv / dt) / fy + omega_c[0]
        # Translational velocity in camera RDF -> body FLU
        vx_c = -u_rate * agl_m
        vy_c = -v_rate * agl_m
        v_b = config.rot_bc(math.radians(st.gimbal_pitch_deg)) @ np.array([vx_c, vy_c, 0.0])
        # Mild sensor noise
        vx_b = float(v_b[0] + self.rng.normal(0.0, 0.12))
        vy_b = float(v_b[1] + self.rng.normal(0.0, 0.12))
        return {"t": st.t, "vx_body": vx_b, "vy_body": vy_b, "valid": True, "n_pts": int(ok.sum())}

    def render_cameras(self, st: QuadState, render_scale: Optional[float] = None) -> Dict[str, object]:
        """Render Forward (-15 deg) and stabilized Downward/Gimbal (-90 to -45 deg) 640x480 frames."""
        rs = self.render_scale if render_scale is None else float(render_scale)
        R_wb = st.R_wb
        _, _, yaw_true = config.rot_to_euler_zyx(R_wb)
        # 3-axis stabilized gimbal (keeps world roll=0, pitch=gimbal_pitch_deg, heading=body yaw)
        R_gimbal_base = config.euler_zyx_to_rot(0.0, 0.0, yaw_true)
        R_wc_fwd = R_gimbal_base @ config.rot_bc(math.radians(config.PITCH_FWD_DEG))
        R_wc_down = R_gimbal_base @ config.rot_bc(math.radians(st.gimbal_pitch_deg))

        haze_s = 0.00145 if self.camera_mode == "match_video" else 0.0
        fwd_rgb, fwd_depth, _, fwd_valid = self.renderer.render(
            st.p, R_wc_fwd, config.K_FWD,
            width=config.CAM_WIDTH, height=config.CAM_HEIGHT,
            mode=self.camera_mode, max_dist_m=950.0,
            coarse_steps=26, refine_steps=5,
            return_world_pts=False, haze_strength=haze_s,
            render_scale=rs,
        )
        down_rgb, down_depth, _, down_valid = self.renderer.render(
            st.p, R_wc_down, config.K_DOWN,
            width=config.CAM_WIDTH, height=config.CAM_HEIGHT,
            mode=self.camera_mode, max_dist_m=1050.0,
            coarse_steps=28, refine_steps=5,
            return_world_pts=False, haze_strength=haze_s,
            render_scale=rs,
        )
        pkt = {
            "t": st.t,
            "fwd": fwd_rgb,
            "fwd_depth": fwd_depth,
            "fwd_valid": fwd_valid,
            "down": down_rgb,
            "down_depth": down_depth,
            "down_valid": down_valid,
            "gimbal_pitch_deg": st.gimbal_pitch_deg,
            "R_wc_fwd": R_wc_fwd,
            "R_wc_down": R_wc_down,
            "valid": True,
        }
        self._last_cams = pkt
        return pkt

    def step(
        self,
        target_p: np.ndarray,
        target_v: np.ndarray,
        target_a: np.ndarray,
        target_yaw: float,
        est_p: np.ndarray,
        est_v: np.ndarray,
        est_R_wb: np.ndarray,
        gimbal_pitch_deg: float,
        dt: float = 1.0 / 240.0,
    ) -> QuadState:
        st = self.quad.step(
            target_p, target_v, target_a, target_yaw,
            est_p, est_v, est_R_wb, gimbal_pitch_deg, dt=dt,
        )
        self._update_gps(st)
        if st.t + 1e-9 >= self._next_imu_t:
            self._update_imu(st, self.imu_dt)
            self._next_imu_t += self.imu_dt
        if st.t + 1e-9 >= self._next_lidar_t:
            self._update_lidar(st)
            self._next_lidar_t += self.lidar_dt
        if st.t + 1e-9 >= self._next_baro_t:
            self._update_baro(st, self.baro_dt)
            self._next_baro_t += self.baro_dt
        if st.t + 1e-9 >= self._next_of_t:
            agl_true = self.renderer.sample_agl(st.p)
            if agl_true >= self.OF_MAX_AGL_M:
                self._last_of = {
                    "t": st.t, "vx_body": float("nan"), "vy_body": float("nan"),
                    "valid": False, "n_pts": 0, "agl_true_m": agl_true,
                }
            else:
                # Re-use latest optical flow velocity perturbed with realistic measurement noise
                # (frame-to-frame KLT update is executed in step_with_cameras when cameras render)
                vb = st.R_wb.T @ st.v
                self._last_of = {
                    "t": st.t,
                    "vx_body": float(vb[0] + self.rng.normal(0.0, 0.14)),
                    "vy_body": float(vb[1] + self.rng.normal(0.0, 0.14)),
                    "valid": True,
                    "n_pts": 48,
                    "agl_true_m": agl_true,
                }
            self._next_of_t += self.of_dt
        return st

    def update_optical_flow_from_camera(self, st: QuadState, down_rgb: np.ndarray) -> Dict[str, object]:
        """Override cached OF packet with real image-based KLT optical flow."""
        agl_true = self.renderer.sample_agl(st.p)
        of_pkt = self._compute_optical_flow_from_frame(st, down_rgb, agl_true)
        of_pkt["agl_true_m"] = agl_true
        self._last_of = of_pkt
        return of_pkt

    def get_imu(self) -> Dict[str, object]:
        return self._last_imu

    def get_lidar(self) -> Dict[str, object]:
        return self._last_lidar

    def get_baro(self) -> Dict[str, object]:
        return self._last_baro

    def get_gps(self) -> Dict[str, object]:
        return self._last_gps

    def get_optical_flow(self) -> Dict[str, object]:
        return self._last_of

    def get_cameras(self) -> Dict[str, object]:
        return self._last_cams

    def get_ground_truth(self) -> QuadState:
        return self.quad.state.copy()
