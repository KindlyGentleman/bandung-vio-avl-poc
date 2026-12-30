"""Abstract SimSensorInterface and 240 Hz RK4 rigid-body quadrotor simulator
with cascaded PID / geometric SO(3) attitude control, Ornstein-Uhlenbeck wind
gusts, and strict GPS_DENIED=True enforcement at t >= 3.0 s.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

import config


@dataclass
class QuadState:
    t: float
    p: np.ndarray        # (3,) ENU position [m]
    v: np.ndarray        # (3,) ENU velocity [m/s]
    q: np.ndarray        # (4,) unit quaternion [qw, qx, qy, qz] R_wb (FLU -> ENU)
    w: np.ndarray        # (3,) body angular rate [rad/s]
    a_world: np.ndarray  # (3,) world linear acceleration [m/s^2]
    thrust_n: float      # total collective thrust [N]
    gps_denied: bool     # True strictly when t >= gps_deny_time_s
    gimbal_pitch_deg: float  # -90 (nadir) to -45 (oblique)

    @property
    def R_wb(self) -> np.ndarray:
        return config.quat_to_rot(self.q)

    def copy(self) -> "QuadState":
        return QuadState(
            t=self.t,
            p=self.p.copy(),
            v=self.v.copy(),
            q=self.q.copy(),
            w=self.w.copy(),
            a_world=self.a_world.copy(),
            thrust_n=self.thrust_n,
            gps_denied=self.gps_denied,
            gimbal_pitch_deg=self.gimbal_pitch_deg,
        )


class SimSensorInterface(ABC):
    """Abstract sensor/dynamics interface enabling drop-in replacement by PteroSim/PX4."""

    @abstractmethod
    def reset(self, p0: np.ndarray, yaw0: float = np.pi / 2.0) -> QuadState:
        ...

    @abstractmethod
    def step(self, target_p: np.ndarray, target_v: np.ndarray, target_a: np.ndarray,
             target_yaw: float, est_p: np.ndarray, est_v: np.ndarray, est_R_wb: np.ndarray,
             gimbal_pitch_deg: float, dt: float) -> QuadState:
        ...

    @abstractmethod
    def get_imu(self) -> Dict[str, object]:
        ...

    @abstractmethod
    def get_lidar(self) -> Dict[str, object]:
        ...

    @abstractmethod
    def get_baro(self) -> Dict[str, object]:
        ...

    @abstractmethod
    def get_optical_flow(self) -> Dict[str, object]:
        ...

    @abstractmethod
    def get_cameras(self) -> Dict[str, object]:
        ...

    @abstractmethod
    def get_ground_truth(self) -> QuadState:
        ...


class WindModel:
    """Ornstein-Uhlenbeck turbulence + smooth Bandung corridor gust pulses."""

    def __init__(self, seed: int = 7) -> None:
        self.rng = np.random.default_rng(seed)
        self.v_wind = np.zeros(3, dtype=np.float64)
        self.tau = 4.0
        self.sigma = np.array([1.1, 1.1, 0.35], dtype=np.float64)

    def reset(self) -> None:
        self.v_wind[:] = 0.0

    def step(self, t: float, dt: float) -> np.ndarray:
        drift = -self.v_wind / self.tau
        diff = self.sigma * np.sqrt(2.0 / self.tau)
        self.v_wind += drift * dt + diff * np.sqrt(dt) * self.rng.standard_normal(3)
        # Smooth prevailing breeze + two mild gust events
        gust_x = 1.6 * np.exp(-0.5 * ((t - 28.0) / 4.0) ** 2) - 1.8 * np.exp(-0.5 * ((t - 62.0) / 5.0) ** 2)
        gust_y = 1.2 * np.exp(-0.5 * ((t - 45.0) / 4.5) ** 2)
        base = np.array([0.8 + gust_x, 0.4 + gust_y, 0.0], dtype=np.float64)
        return base + self.v_wind


class Quadrotor6DoF:
    """240 Hz RK4 rigid-body quadrotor with cascaded position/velocity PID
    and geometric SO(3) attitude controller.
    """

    def __init__(
        self,
        mass_kg: float = 2.2,
        inertia_diag: Tuple[float, float, float] = (0.032, 0.032, 0.058),
        drag_coeff: Tuple[float, float, float] = (0.28, 0.28, 0.35),
        max_tilt_deg: float = 28.0,
        gps_deny_time_s: float = 3.0,
        dt_phys: float = 1.0 / 240.0,
        seed: int = 11,
    ) -> None:
        self.m = float(mass_kg)
        self.g = 9.80665
        self.J = np.diag(inertia_diag).astype(np.float64)
        self.J_inv = np.linalg.inv(self.J)
        self.drag = np.array(drag_coeff, dtype=np.float64)
        self.max_tilt_rad = float(np.radians(max_tilt_deg))
        self.gps_deny_time_s = float(gps_deny_time_s)
        self.dt_phys = float(dt_phys)
        self.wind = WindModel(seed=seed)

        # Cascaded PID gains (world position -> world velocity -> desired accel -> SO(3))
        self.kp_pos = np.array([1.8, 1.8, 2.4], dtype=np.float64)
        self.kp_vel = np.array([3.0, 3.0, 4.2], dtype=np.float64)
        self.ki_vel = np.array([0.25, 0.25, 0.65], dtype=np.float64)
        self.kr_att = np.array([6.5, 6.5, 2.8], dtype=np.float64)
        self.kw_att = np.array([1.4, 1.4, 0.85], dtype=np.float64)
        self.max_thrust = 2.6 * self.m * self.g
        self.min_thrust = 0.15 * self.m * self.g
        self.max_torque = np.array([1.8, 1.8, 0.9], dtype=np.float64)

        self.vel_int = np.zeros(3, dtype=np.float64)
        self.state = self.reset(np.zeros(3), yaw0=np.pi / 2.0)

    def reset(self, p0: np.ndarray, yaw0: float = np.pi / 2.0, gimbal_pitch_deg: float = -90.0) -> QuadState:
        self.wind.reset()
        self.vel_int[:] = 0.0
        R0 = config.euler_zyx_to_rot(0.0, 0.0, yaw0)
        q0 = config.rot_to_quat(R0)
        self.state = QuadState(
            t=0.0,
            p=np.asarray(p0, dtype=np.float64).copy(),
            v=np.zeros(3, dtype=np.float64),
            q=q0,
            w=np.zeros(3, dtype=np.float64),
            a_world=np.zeros(3, dtype=np.float64),
            thrust_n=self.m * self.g,
            gps_denied=False,
            gimbal_pitch_deg=float(gimbal_pitch_deg),
        )
        return self.state.copy()

    def _compute_control(
        self,
        target_p: np.ndarray,
        target_v: np.ndarray,
        target_a: np.ndarray,
        target_yaw: float,
        est_p: np.ndarray,
        est_v: np.ndarray,
        est_R_wb: np.ndarray,
        dt: float,
    ) -> Tuple[float, np.ndarray]:
        """Compute total thrust and body torque from ESTIMATED state (never GT)."""
        e_p = target_p - est_p
        v_cmd = target_v + np.clip(self.kp_pos * e_p, -14.0, 14.0)
        e_v = v_cmd - est_v
        self.vel_int = np.clip(self.vel_int + e_v * dt, -3.5, 3.5)

        a_des = target_a + self.kp_vel * e_v + self.ki_vel * self.vel_int
        f_des = self.m * (a_des - config.GRAVITY_W)
        # Clamp horizontal tilt so quadrotor stays within flight envelope
        fz = max(float(f_des[2]), 0.25 * self.m * self.g)
        f_horiz = np.hypot(f_des[0], f_des[1])
        max_horiz = fz * np.tan(self.max_tilt_rad)
        if f_horiz > max_horiz and f_horiz > 1e-6:
            scale = max_horiz / f_horiz
            f_des[0] *= scale
            f_des[1] *= scale
        f_des[2] = fz

        # Desired body Z axis along f_des
        b3_d = f_des / (np.linalg.norm(f_des) + 1e-12)
        c1_d = np.array([np.cos(target_yaw), np.sin(target_yaw), 0.0], dtype=np.float64)
        b2_d = np.cross(b3_d, c1_d)
        n_b2 = np.linalg.norm(b2_d)
        if n_b2 < 1e-6:
            b2_d = np.array([-np.sin(target_yaw), np.cos(target_yaw), 0.0], dtype=np.float64)
        else:
            b2_d /= n_b2
        b1_d = np.cross(b2_d, b3_d)
        R_d = np.column_stack([b1_d, b2_d, b3_d])

        # Collective thrust projection onto current body Z axis
        thrust = float(np.clip(np.dot(f_des, est_R_wb[:, 2]), self.min_thrust, self.max_thrust))

        # Geometric SO(3) attitude error
        R_err = R_d.T @ est_R_wb - est_R_wb.T @ R_d
        e_R = 0.5 * np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]], dtype=np.float64)
        e_w = self.state.w  # inner gyro rate damping
        tau = -self.kr_att * e_R - self.kw_att * e_w + np.cross(self.state.w, self.J @ self.state.w)
        tau = np.clip(tau, -self.max_torque, self.max_torque)
        return thrust, tau

    def _deriv(
        self,
        y: np.ndarray,
        thrust: float,
        tau: np.ndarray,
        v_wind: np.ndarray,
    ) -> np.ndarray:
        """Rigid-body state derivative for y = [p(3), v(3), q(4), w(3)]."""
        v = y[3:6]
        q = y[6:10]
        w = y[10:13]
        R = config.quat_to_rot(q)

        f_thrust_w = R[:, 2] * thrust
        v_rel = v - v_wind
        f_drag_w = -self.drag * v_rel
        a_w = (f_thrust_w + f_drag_w) / self.m + config.GRAVITY_W

        # Quaternion derivative q_dot = 0.5 * q (*) [0, w]
        q_dot = 0.5 * config.quat_mul(q, np.array([0.0, w[0], w[1], w[2]], dtype=np.float64))
        w_dot = self.J_inv @ (tau - np.cross(w, self.J @ w))

        dy = np.empty(13, dtype=np.float64)
        dy[0:3] = v
        dy[3:6] = a_w
        dy[6:10] = q_dot
        dy[10:13] = w_dot
        return dy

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
        dt: Optional[float] = None,
    ) -> QuadState:
        h = self.dt_phys if dt is None else float(dt)
        v_wind = self.wind.step(self.state.t, h)
        thrust, tau = self._compute_control(
            target_p, target_v, target_a, target_yaw, est_p, est_v, est_R_wb, h
        )

        y = np.concatenate([self.state.p, self.state.v, self.state.q, self.state.w])
        k1 = self._deriv(y, thrust, tau, v_wind)
        k2 = self._deriv(y + 0.5 * h * k1, thrust, tau, v_wind)
        k3 = self._deriv(y + 0.5 * h * k2, thrust, tau, v_wind)
        k4 = self._deriv(y + h * k3, thrust, tau, v_wind)
        y_next = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Normalize quaternion
        q_next = y_next[6:10]
        q_next /= np.linalg.norm(q_next) + 1e-15
        if q_next[0] < 0.0:
            q_next = -q_next

        a_world = self._deriv(y_next, thrust, tau, v_wind)[3:6]
        t_next = self.state.t + h
        self.state = QuadState(
            t=t_next,
            p=y_next[0:3],
            v=y_next[3:6],
            q=q_next,
            w=y_next[10:13],
            a_world=a_world,
            thrust_n=thrust,
            gps_denied=(t_next >= self.gps_deny_time_s),
            gimbal_pitch_deg=float(gimbal_pitch_deg),
        )
        return self.state.copy()
