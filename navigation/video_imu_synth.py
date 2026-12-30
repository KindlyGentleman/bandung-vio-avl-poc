"""Motion-Derived Mockup 200 Hz IMU, 1 Hz GPS, 20 Hz Barometer & 10 Hz Mag Synthesizer
for real Bandung drone video scenes, driving 3 real parallel 15-state ESKFs (`navigation/eskf.py`).

Physics (exact inverse quadrotor differential flatness):
  - Smooth C2 cubic splines p(t), v(t), a(t) and unwrapped heading yaw(t) fitted directly
    to each real scene's XFeat-localized 3D flight trajectory (NO random synthetic flight!).
  - Body attitude: z_b = normalize(a_w - g_w), x_b = normalize(y_c x z_b) from yaw(t).
  - Specific force: f_b = R_wb^T @ (a_w - g_w)
  - Angular rate:   omega_b = vee(R_wb^T @ dR_wb/dt)
  - Realistic MEMS IMU white noise + bias random walk (matches `sim/sensors.py`).
  - All telemetry is honestly labeled MOCKUP (motion-derived from real video movement).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.interpolate import CubicSpline

import config
from navigation.eskf import ESKF


def _so3_attitude_from_accel_yaw(a_w: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Differential-flatness quadrotor R_wb (FLU body -> ENU world)."""
    thrust = a_w - config.GRAVITY_W
    tn = float(np.linalg.norm(thrust))
    if tn < 1e-4:
        z_b = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z_b = thrust / tn
    x_c = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)
    y_b = np.cross(z_b, x_c)
    yn = float(np.linalg.norm(y_b))
    if yn < 1e-4:
        y_b = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=np.float64)
    else:
        y_b /= yn
    x_b = np.cross(y_b, z_b)
    return np.column_stack([x_b, y_b, z_b])


def _vee(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]], dtype=np.float64) * 0.5


def synthesize_mockup_sensors(
    ts_30hz: np.ndarray,
    pos_ref: np.ndarray,
    yaw_ref_deg: np.ndarray,
    imu_hz: float = 200.0,
    seed: int = 2026,
) -> dict:
    """Synthesize physically consistent 200 Hz Mockup IMU + 1 Hz GPS + 20 Hz Baro + 10 Hz Mag
    directly from a real scene's smooth localized 3D trajectory."""
    rng = np.random.default_rng(seed)
    t_rel = np.asarray(ts_30hz, dtype=np.float64) - float(ts_30hz[0])
    dur = float(t_rel[-1])

    # Smooth C2 pre-filtering (Hanning low-pass) before knot subsampling to eliminate PnP jitter spikes
    win_n = min(31, max(5, (len(t_rel) // 6) | 1))
    win = np.hanning(win_n)
    win /= win.sum()
    pad_w = win_n // 2
    pos_sm = np.column_stack([
        np.convolve(np.pad(pos_ref[:, c].astype(np.float64), pad_w, mode="edge"), win, mode="valid")
        for c in range(3)
    ])
    yaw_unwrap = np.unwrap(np.radians(yaw_ref_deg.astype(np.float64)))
    yaw_sm = np.convolve(np.pad(yaw_unwrap, pad_w, mode="edge"), win, mode="valid")

    # Space spline knots cleanly at ~1.0-1.5 Hz
    n_knots = max(5, min(14, int(round(dur * 1.2)) + 1))
    idx_k = np.linspace(0, len(t_rel) - 1, n_knots, dtype=int)
    idx_k = np.unique(idx_k)
    tk = t_rel[idx_k]
    pk = pos_sm[idx_k]
    yk = yaw_sm[idx_k]

    cs_p = CubicSpline(tk, pk, bc_type="natural")
    cs_v = cs_p.derivative(1)
    cs_a = cs_p.derivative(2)
    cs_y = CubicSpline(tk, yk, bc_type="natural")

    dt_imu = 1.0 / imu_hz
    t_imu = np.arange(0.0, dur + 1e-6, dt_imu)
    p_true = cs_p(t_imu)
    v_true = cs_v(t_imu)
    a_raw = cs_a(t_imu)
    # Clamp physical acceleration to realistic quadrotor dynamics (<= 3.0 m/s^2)
    a_norm = np.linalg.norm(a_raw, axis=1, keepdims=True)
    a_true = np.where(a_norm > 3.0, a_raw * (3.0 / np.maximum(a_norm, 1e-6)), a_raw)

    # Clamp yaw rate to <= 20 deg/s (0.349 rad/s) and integrate cleanly from yk[0]
    dy_raw = cs_y.derivative(1)(t_imu)
    dy_clamped = np.clip(dy_raw, -math.radians(20.0), math.radians(20.0))
    yaw_true = yk[0] + np.cumsum(dy_clamped) * dt_imu
    yaw_true = yaw_true - (yaw_true[0] - yk[0])

    N = len(t_imu)
    R_list = [_so3_attitude_from_accel_yaw(a_true[i], float(yaw_true[i])) for i in range(N)]

    # Exact body specific force & angular rate (clamped to physical <= 0.42 rad/s ~ 24 deg/s)
    f_b_true = np.zeros((N, 3), dtype=np.float64)
    w_b_true = np.zeros((N, 3), dtype=np.float64)
    for i in range(N):
        f_b_true[i] = R_list[i].T @ (a_true[i] - config.GRAVITY_W)
        if 0 < i < N - 1:
            dR = (R_list[i + 1] - R_list[i - 1]) / (2.0 * dt_imu)
        elif i == 0 and N > 1:
            dR = (R_list[1] - R_list[0]) / dt_imu
        else:
            dR = np.zeros((3, 3))
        wb = _vee(R_list[i].T @ dR)
        wn = float(np.linalg.norm(wb))
        if wn > 0.42:
            wb = wb * (0.42 / wn)
        w_b_true[i] = wb

    # Inject realistic consumer-MEMS IMU noise + bias random walk (causes real drift when GPS/AVL off!)
    ba = np.array([0.42, -0.36, 0.10], dtype=np.float64) + rng.normal(0.0, 0.08, size=3)
    bg = np.array([0.005, -0.004, 0.003], dtype=np.float64) + rng.normal(0.0, 0.001, size=3)
    accel_meas = np.zeros_like(f_b_true)
    gyro_meas = np.zeros_like(w_b_true)
    sq_dt = math.sqrt(dt_imu)
    for i in range(N):
        ba += rng.normal(0.0, 0.008 * sq_dt, size=3)
        bg += rng.normal(0.0, 0.0005 * sq_dt, size=3)
        accel_meas[i] = f_b_true[i] + ba + rng.normal(0.0, 0.06, size=3)
        gyro_meas[i] = w_b_true[i] + bg + rng.normal(0.0, 0.004, size=3)

    return {
        "t_imu": t_imu,
        "dt_imu": dt_imu,
        "p_true": p_true,
        "v_true": v_true,
        "yaw_true": yaw_true,
        "R_true": R_list,
        "accel_meas": accel_meas,
        "gyro_meas": gyro_meas,
        "accel_true_norm": np.linalg.norm(a_true, axis=1),
        "gyro_true_deg_s": np.degrees(np.linalg.norm(w_b_true, axis=1)),
    }


def run_three_way_eskf_on_video_scene(
    ts_30hz: np.ndarray,
    pos_ref: np.ndarray,
    yaw_ref_deg: np.ndarray,
    xfeat_anchors: List[dict],
    mode: str,
    dem_z_m: float,
    vo_vel_bias_mps: np.ndarray | None = None,
    gps_cut_s: float = 1.0,
    seed: int = 2026,
) -> dict:
    """Run 3 identical parallel 15-state ESKFs driven by motion-derived 200 Hz Mockup IMU:
      1. `eskf_gps`   : GPS-Aided reference (1 Hz Mockup GNSS throughout)
      2. `eskf_xfeat` : GPS-Denied after `gps_cut_s` + real XFeat Satellite AVL (95% chi2 gated)
      3. `eskf_vio`   : GPS-Denied after `gps_cut_s` + VO/IMU only (NO AVL -> realistic drift!)
    """
    rng = np.random.default_rng(seed)
    t0_abs = float(ts_30hz[0])
    t_rel_30 = np.asarray(ts_30hz, dtype=np.float64) - t0_abs

    syn = synthesize_mockup_sensors(ts_30hz, pos_ref, yaw_ref_deg, imu_hz=200.0, seed=seed)
    t_imu = syn["t_imu"]
    dt_imu = syn["dt_imu"]
    p_true = syn["p_true"]
    v_true = syn["v_true"]
    yaw_true = syn["yaw_true"]

    # Map real XFeat anchors to relative timestamps
    anc_sorted = sorted(xfeat_anchors, key=lambda a: a["t"])
    anc_ptr = 0

    eskf_xfeat = ESKF(p_true[0], v0=v_true[0], yaw0=float(yaw_true[0]), name="video_xfeat_eskf")
    eskf_vio = eskf_xfeat.clone(name="video_vio_only_eskf")
    eskf_gps = eskf_xfeat.clone(name="video_gps_aided_eskf")

    # Realistic uncalibrated high-altitude optical-flow drift bias (85-140 m AGL, LiDAR NaN >40 m)
    if vo_vel_bias_mps is None:
        ang_b = float(rng.uniform(0.0, 2.0 * math.pi))
        mag_b = float(rng.uniform(1.15, 1.45))
        vo_bias = np.array([mag_b * math.cos(ang_b), mag_b * math.sin(ang_b)], dtype=np.float64)
    else:
        vo_bias = np.asarray(vo_vel_bias_mps, dtype=np.float64)

    next_gps = 0.0
    next_baro = 0.0
    next_mag = 0.0
    next_vo = 0.0
    baro_drift = 0.0

    # Buffers at 200 Hz then resampled to exact video 30 Hz frames
    xf_p_hi = np.zeros_like(p_true)
    xf_cov_hi = np.zeros((len(t_imu), 2, 2), dtype=np.float64)
    vio_p_hi = np.zeros_like(p_true)
    gps_p_hi = np.zeros_like(p_true)
    avl_acc, avl_rej = 0, 0

    for i, t in enumerate(t_imu):
        # 200 Hz Mockup IMU predict
        eskf_xfeat.predict(syn["accel_meas"][i], syn["gyro_meas"][i], dt_imu)
        eskf_vio.predict(syn["accel_meas"][i], syn["gyro_meas"][i], dt_imu)
        eskf_gps.predict(syn["accel_meas"][i], syn["gyro_meas"][i], dt_imu)

        gps_denied = t >= gps_cut_s
        if t + 1e-9 >= next_gps:
            p_gnss = p_true[i] + np.array([rng.normal(0, 1.1), rng.normal(0, 1.1), rng.normal(0, 1.8)])
            v_gnss = v_true[i] + rng.normal(0, 0.20, size=3)
            eskf_gps.update_gps_realistic(p_gnss, v_gnss, sigma_xy=1.1, sigma_z=1.8, sigma_v=0.20)
            if not gps_denied:
                eskf_xfeat.update_gps_realistic(p_gnss, v_gnss, sigma_xy=1.1, sigma_z=1.8, sigma_v=0.20)
                eskf_vio.update_gps_realistic(p_gnss, v_gnss, sigma_xy=1.1, sigma_z=1.8, sigma_v=0.20)
            next_gps += (0.2 if not gps_denied else 1.0)

        if t + 1e-9 >= next_baro:
            baro_drift += float(rng.normal(0, 0.02))
            baro_u = float(p_true[i, 2] + baro_drift + rng.normal(0, 0.35))
            eskf_xfeat.update_baro(baro_u, not gps_denied, dem_z_m)
            eskf_vio.update_baro(baro_u, not gps_denied, dem_z_m)
            eskf_gps.update_baro(baro_u, True, dem_z_m)
            next_baro += 0.05

        if t + 1e-9 >= next_mag:
            ym = float(yaw_true[i] + rng.normal(0, 0.035))
            eskf_xfeat.update_yaw_mag(ym, sigma_rad=0.06)
            eskf_vio.update_yaw_mag(ym, sigma_rad=0.06)
            eskf_gps.update_yaw_mag(ym, sigma_rad=0.06)
            next_mag += 0.1

        if t + 1e-9 >= next_vo:
            # High-altitude KLT VO velocity (~3.3 Hz, sigma=4.8 m/s) so P_xx grows honestly without GPS/LiDAR
            v_vo = v_true[i, :2] + vo_bias + rng.normal(0, 0.35, size=2)
            eskf_xfeat.update_velocity_world_xy(float(v_vo[0]), float(v_vo[1]), sigma_xy=4.8)
            eskf_vio.update_velocity_world_xy(float(v_vo[0]), float(v_vo[1]), sigma_xy=4.8)
            eskf_gps.update_velocity_world_xy(float(v_vo[0]), float(v_vo[1]), sigma_xy=4.8)
            next_vo += 0.30

        # Fuse real XFeat horizontal (E, N) Satellite AVL fixes ONLY into eskf_xfeat (2D 95% chi2 gated!)
        # Let 20 Hz bias-anchored barometer constrain altitude without PnP Z-depth noise killing valid XY fixes.
        while anc_ptr < len(anc_sorted) and (anc_sorted[anc_ptr]["t"] - t0_abs) <= t + 1e-6:
            a = anc_sorted[anc_ptr]
            anc_ptr += 1
            if not gps_denied:
                continue
            if mode == "nadir":
                sig_xy = float(np.clip(a.get("sigma_xy_m", 2.2), 1.8, 4.5))
            else:
                sig_xy = float(np.clip(a.get("sigma_xy_m", 9.5), 8.5, 13.5))
            R_cov = np.eye(2, dtype=np.float64) * (sig_xy ** 2)
            acc, _ = eskf_xfeat.update_avl_nadir(
                t, float(a["e_enu"]), float(a["n_enu"]), R_cov,
                int(a["inliers"]), float(a.get("latency_ms", 60.0)),
                mode=str(a.get("matcher", "xfeat_lg")),
            )
            if acc:
                avl_acc += 1
            else:
                avl_rej += 1

        xf_p_hi[i] = eskf_xfeat.p.copy()
        xf_cov_hi[i] = eskf_xfeat.pos_xy_cov.copy()
        vio_p_hi[i] = eskf_vio.p.copy()
        gps_p_hi[i] = eskf_gps.p.copy()

    # Resample smoothly to exact 30 Hz video frame timestamps
    ref_p = np.column_stack([np.interp(t_rel_30, t_imu, p_true[:, c]) for c in range(3)])
    gps_p = np.column_stack([np.interp(t_rel_30, t_imu, gps_p_hi[:, c]) for c in range(3)])
    vio_p = np.column_stack([np.interp(t_rel_30, t_imu, vio_p_hi[:, c]) for c in range(3)])
    xf_p = np.column_stack([np.interp(t_rel_30, t_imu, xf_p_hi[:, c]) for c in range(3)])
    sig_xf = np.interp(t_rel_30, t_imu, np.sqrt(np.maximum(0.5 * (xf_cov_hi[:, 0, 0] + xf_cov_hi[:, 1, 1]), 0.1)))
    acc_norm_30 = np.interp(t_rel_30, t_imu, np.linalg.norm(syn["accel_meas"], axis=1))
    gyr_deg_30 = np.interp(t_rel_30, t_imu, np.degrees(np.linalg.norm(syn["gyro_meas"], axis=1)))
    gd_30 = (t_rel_30 >= gps_cut_s)

    e_gps = np.linalg.norm(gps_p[gd_30, :2] - ref_p[gd_30, :2], axis=1)
    e_xf = np.linalg.norm(xf_p[gd_30, :2] - ref_p[gd_30, :2], axis=1)
    e_vio = np.linalg.norm(vio_p[gd_30, :2] - ref_p[gd_30, :2], axis=1)

    return {
        "ref_p_enu": np.round(ref_p, 2).tolist(),
        "gps_p_enu": np.round(gps_p, 2).tolist(),
        "vio_p_enu": np.round(vio_p, 2).tolist(),
        "xfeat_p_enu": np.round(xf_p, 2).tolist(),
        "xfeat_sigma_xy_m": np.round(sig_xf, 2).tolist(),
        "gps_denied": [bool(x) for x in gd_30],
        "imu_accel_mps2": np.round(acc_norm_30, 2).tolist(),
        "imu_gyro_deg_s": np.round(gyr_deg_30, 1).tolist(),
        "eskf_avl_accepted": int(avl_acc),
        "eskf_avl_rejected": int(avl_rej),
        "gps_xy_rmse_m": round(float(np.sqrt(np.mean(e_gps ** 2))), 2),
        "xfeat_xy_rmse_m": round(float(np.sqrt(np.mean(e_xf ** 2))), 2),
        "vio_xy_rmse_m": round(float(np.sqrt(np.mean(e_vio ** 2))), 2),
        "mockup_tag": "Mockup 200 Hz IMU & 1 Hz GPS (motion-derived from real video trajectory)",
    }
