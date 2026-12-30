"""PteroSim / PX4 / gRPC-compatible adapter stub implementing SimSensorInterface.

Enables swapping the built-in 240 Hz RK4 Bandung simulator with an external
PteroSim or PX4 SITL backend using the exact same navigation ESKF stack.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from sim.quadrotor_6dof import QuadState, SimSensorInterface


def enu_to_ned(v_enu: np.ndarray) -> np.ndarray:
    """Convert vector from ENU (E, N, U) to PX4 NED (N, E, -U)."""
    v = np.asarray(v_enu, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]], dtype=np.float64)


def ned_to_enu(v_ned: np.ndarray) -> np.ndarray:
    """Convert vector from PX4 NED (N, E, D) to ENU (E, N, -D)."""
    v = np.asarray(v_ned, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]], dtype=np.float64)


class PteroSimAdapter(SimSensorInterface):
    """PX4/MAVLink/gRPC adapter stub conforming to SimSensorInterface.

    Expected gRPC service messages:
      - VehicleOdometry (position_ned, velocity_ned, q_frd_to_ned)
      - SensorCombined  (gyro_rad, accelerometer_m_s2, timestamp_us)
      - DistanceSensor  (current_distance, max_distance=40.0, signal_quality)
      - VehicleAirData  (baro_alt_meter, baro_pressure_pa)
      - VehicleOpticalFlow (pixel_flow[2], delta_angle[3], distance_m)
    """

    def __init__(self, endpoint: str = "grpc://127.0.0.1:50051", timeout_s: float = 2.0) -> None:
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self._connected = False

    def connect(self) -> None:
        raise ConnectionError(
            f"No live PteroSim/PX4 gRPC server reachable at {self.endpoint} "
            f"(timeout={self.timeout_s:.1f}s). Use the built-in Quadrotor6DoF simulator "
            f"for standalone execution."
        )

    def _require_connection(self) -> None:
        if not self._connected:
            raise ConnectionError(f"PteroSimAdapter not connected to {self.endpoint}")

    def reset(self, p0: np.ndarray, yaw0: float = np.pi / 2.0) -> QuadState:
        self._require_connection()
        raise NotImplementedError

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
        dt: float,
    ) -> QuadState:
        self._require_connection()
        raise NotImplementedError

    def get_imu(self) -> Dict[str, object]:
        self._require_connection()
        raise NotImplementedError

    def get_lidar(self) -> Dict[str, object]:
        self._require_connection()
        raise NotImplementedError

    def get_baro(self) -> Dict[str, object]:
        self._require_connection()
        raise NotImplementedError

    def get_optical_flow(self) -> Dict[str, object]:
        self._require_connection()
        raise NotImplementedError

    def get_cameras(self) -> Dict[str, object]:
        self._require_connection()
        raise NotImplementedError

    def get_ground_truth(self) -> QuadState:
        self._require_connection()
        raise NotImplementedError
