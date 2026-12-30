"""Full 105 s closed-loop Bandung 6-DoF VIO + Satellite AVL simulation runner.

Runs:
- `vio_avl_eskf`: drives the closed-loop 6-DoF quadrotor controller (GPS_DENIED=True at t>=3 s)
- `vio_only_eskf`: identical cloned ESKF consuming the exact same IMU/LiDAR/Baro/OF/VO stream
  without any AVL updates
- Low altitude (<35 m): Forward KLT VO + Downward optical flow + 1D LiDAR
- High altitude (>=35 m): LiDAR gated out (>40 m / NaN), baro height handoff, downward VO,
  and 2 Hz Satellite AVL (Nadir XFeat when |pitch+90|<=15 deg; 3-stage Oblique 2.5D PnP when >15 deg).

Saves:
- outputs/sim_run_log.npz (time series + covariances + sensor flags)
- outputs/sim_events.json (all AVL attempts, gate decisions, runtime config)
- outputs/sim_keyframes/ (compact JPEG frames & match pairs for showcase video Ch. 1)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from navigation.avl_nadir import NadirXFeatMatcher
from navigation.avl_oblique import Oblique25DPnPMatcher
from navigation.eskf import ESKF
from navigation.vo_frontend import VisualOdometryFrontend
from sim.mission import BandungMission
from sim.renderer_25d import BandungRenderer25D
from sim.sensors import BandungSimSystem


def run_simulation(
    camera_mode: str = "match_video",
    duration_s: float = 105.0,
    avl_hz: float = 2.0,
    vo_hz: float = 4.0,
    save_kf_hz: float = 1.0,
    seed: int = 2026,
) -> Dict[str, object]:
    t_wall0 = time.perf_counter()
    print(f"[sim] Loading Bandung 2.5D ortho+DSM renderer (camera_mode={camera_mode})...")
    renderer = BandungRenderer25D(work_downsample=1)
    mission = BandungMission(renderer)
    duration_s = min(float(duration_s), mission.t_total)

    sim = BandungSimSystem(
        renderer=renderer,
        camera_mode=camera_mode,
        render_scale=0.5,
        imu_hz=200.0,
        lidar_hz=30.0,
        baro_hz=20.0,
        of_hz=30.0,
        cam_hz=vo_hz,
        seed=seed,
    )

    print("[sim] Loading XFeat & DINOv2+GeM Oblique 2.5D Render-and-Compare matchers...")
    xfeat_nadir = NadirXFeatMatcher(top_k=2048, use_clahe=True)
    oblique_pnp = Oblique25DPnPMatcher(renderer=renderer, use_lighterglue=True)

    vo_fwd = VisualOdometryFrontend(max_corners=140)
    vo_down = VisualOdometryFrontend(max_corners=180)

    p0, _, _, yaw0, g0, _ = mission.sample(0.0)
    sim.reset(p0, yaw0=yaw0, gimbal_pitch_deg=g0)

    eskf_fused = ESKF(p0, v0=np.zeros(3), yaw0=yaw0, name="vio_avl_eskf")
    eskf_vio = eskf_fused.clone(name="vio_only_eskf")
    eskf_gps = eskf_fused.clone(name="gps_aided_eskf")

    dt_phys = 1.0 / 240.0
    n_steps = int(round(duration_s / dt_phys))

    # Timers
    imu_dt = 1.0 / 200.0
    lidar_dt = 1.0 / 30.0
    baro_dt = 1.0 / 20.0
    of_dt = 1.0 / 30.0
    gps_dt = 0.2
    gps_ref_dt = 1.0  # Realistic 1 Hz UAV GNSS for GPS-Aided reference baseline
    mag_dt = 0.1
    vo_dt = 1.0 / vo_hz
    avl_dt = 1.0 / avl_hz
    log_dt = 0.1  # 10 Hz synchronized trajectory/telemetry log
    kf_dt = 1.0 / save_kf_hz

    next_imu = 0.0
    next_lidar = 0.0
    next_baro = 0.0
    next_of = 0.0
    next_gps = 0.0
    next_gps_ref = 0.0
    next_mag = 0.0
    next_vo = 0.0
    next_avl = 0.0
    next_log = 0.0
    next_kf = 0.0
    mag_rng = np.random.default_rng(seed + 505)
    gnss_rng = np.random.default_rng(seed + 707)

    # Keyframe cache directory for showcase video Ch. 1
    kf_dir = config.OUTPUTS_DIR / "sim_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for old_f in kf_dir.glob("*.jpg"):
        old_f.unlink()
    kf_index: List[dict] = []

    # Time series buffers
    logs: Dict[str, List] = {
        "t": [], "gt_p": [], "gt_v": [], "gt_q": [],
        "gps_p": [], "gps_v": [], "gps_q": [], "gps_cov_xy": [],
        "vio_p": [], "vio_v": [], "vio_q": [], "vio_cov_xy": [],
        "fused_p": [], "fused_v": [], "fused_q": [], "fused_cov_xy": [], "fused_P_diag": [],
        "agl_true": [], "agl_est": [], "lidar_m": [], "lidar_valid": [],
        "baro_enu": [], "baro_bias_hat": [], "of_valid": [],
        "gps_denied": [], "gimbal_deg": [], "regime": [],
    }
    avl_events: List[dict] = []
    match_lines_log: List[dict] = []
    last_match_meta: Dict[str, object] = {}

    print(f"[sim] Running {duration_s:.1f} s closed-loop mission ({n_steps} RK4 steps @ 240 Hz, "
          f"VO={vo_hz:.1f} Hz, AVL={avl_hz:.1f} Hz)...")
    for step_i in tqdm(range(n_steps), desc="Closed-loop Sim", mininterval=1.0):
        t = step_i * dt_phys
        tp, tv, ta, tyaw, tgimbal, regime = mission.sample(t)

        # CLOSED-LOOP CONTROL uses ESTIMATED state from eskf_fused (never GT!)
        st = sim.step(
            tp, tv, ta, tyaw,
            eskf_fused.p, eskf_fused.v, eskf_fused.R_wb,
            tgimbal, dt=dt_phys,
        )

        # 200 Hz IMU propagation on all three ESKFs identically
        if t + 1e-9 >= next_imu:
            imu = sim.get_imu()
            eskf_fused.predict(imu["accel"], imu["gyro"], imu_dt)
            eskf_vio.predict(imu["accel"], imu["gyro"], imu_dt)
            eskf_gps.predict(imu["accel"], imu["gyro"], imu_dt)
            next_imu += imu_dt

        # GPS ON for all three ESKFs only for t < 3.0 s
        if (not st.gps_denied) and t + 1e-9 >= next_gps:
            gps = sim.get_gps()
            if gps["valid"]:
                eskf_fused.update_gps(gps["p"], gps["v"])
                eskf_vio.update_gps(gps["p"], gps["v"])
                eskf_gps.update_gps(gps["p"], gps["v"])
            next_gps += gps_dt

        # Parallel GPS-Aided baseline: realistic 1 Hz UAV GNSS throughout entire 105 s flight
        if st.gps_denied and t + 1e-9 >= next_gps_ref:
            p_gnss = st.p + np.array([
                gnss_rng.normal(0.0, 1.6),
                gnss_rng.normal(0.0, 1.6),
                gnss_rng.normal(0.0, 2.4),
            ], dtype=np.float64)
            v_gnss = st.v + gnss_rng.normal(0.0, 0.25, size=3)
            eskf_gps.update_gps_realistic(p_gnss, v_gnss, sigma_xy=1.6, sigma_z=2.4, sigma_v=0.25)
            next_gps_ref += gps_ref_dt

        # 30 Hz LiDAR (strictly gated out if NaN / > 40 m)
        if t + 1e-9 >= next_lidar:
            lid = sim.get_lidar()
            dem_z_f = renderer.sample_dem_enu(float(eskf_fused.p[0]), float(eskf_fused.p[1]))
            dem_z_v = renderer.sample_dem_enu(float(eskf_vio.p[0]), float(eskf_vio.p[1]))
            dem_z_g = renderer.sample_dem_enu(float(eskf_gps.p[0]), float(eskf_gps.p[1]))
            eskf_fused.update_lidar(float(lid["range_m"]), bool(lid["valid"]), dem_z_f)
            eskf_vio.update_lidar(float(lid["range_m"]), bool(lid["valid"]), dem_z_v)
            eskf_gps.update_lidar(float(lid["range_m"]), bool(lid["valid"]), dem_z_g)
            next_lidar += lidar_dt

        # 20 Hz Barometer (bias anchored while GPS/LiDAR active; height source above 35 m)
        if t + 1e-9 >= next_baro:
            baro = sim.get_baro()
            dem_z_f = renderer.sample_dem_enu(float(eskf_fused.p[0]), float(eskf_fused.p[1]))
            dem_z_v = renderer.sample_dem_enu(float(eskf_vio.p[0]), float(eskf_vio.p[1]))
            dem_z_g = renderer.sample_dem_enu(float(eskf_gps.p[0]), float(eskf_gps.p[1]))
            eskf_fused.update_baro(float(baro["alt_enu_m"]), not st.gps_denied, dem_z_f)
            eskf_vio.update_baro(float(baro["alt_enu_m"]), not st.gps_denied, dem_z_v)
            eskf_gps.update_baro(float(baro["alt_enu_m"]), True, dem_z_g)
            next_baro += baro_dt

        # 10 Hz magnetometer yaw aiding (identical on all three ESKFs)
        if t + 1e-9 >= next_mag:
            _, _, yaw_true = config.rot_to_euler_zyx(st.R_wb)
            yaw_mag = float(yaw_true + mag_rng.normal(0.0, 0.035))
            eskf_fused.update_yaw_mag(yaw_mag, sigma_rad=0.06)
            eskf_vio.update_yaw_mag(yaw_mag, sigma_rad=0.06)
            eskf_gps.update_yaw_mag(yaw_mag, sigma_rad=0.06)
            next_mag += mag_dt

        # 30 Hz downward optical flow (valid strictly < 35 m)
        if t + 1e-9 >= next_of:
            of = sim.get_optical_flow()
            if bool(of["valid"]):
                eskf_fused.update_velocity_body(float(of["vx_body"]), float(of["vy_body"]), sigma_xy=0.42)
                eskf_vio.update_velocity_body(float(of["vx_body"]), float(of["vy_body"]), sigma_xy=0.42)
                eskf_gps.update_velocity_body(float(of["vx_body"]), float(of["vy_body"]), sigma_xy=0.42)
            next_of += of_dt

        # Camera render + real image-based VO (shared identically by both ESKFs) + AVL
        need_vo = t + 1e-9 >= next_vo
        need_avl = st.gps_denied and eskf_fused.last_agl_est >= 35.0 and (t + 1e-9 >= next_avl)
        need_kf = t + 1e-9 >= next_kf

        if need_vo or need_avl or need_kf:
            # Render at higher quality when running AVL
            r_scale = 0.75 if need_avl else 0.5
            cams = sim.render_cameras(st, render_scale=r_scale)
            down_rgb = cams["down"]
            fwd_rgb = cams["fwd"]

            if need_vo:
                agl_f = max(1.5, eskf_fused.last_agl_est)
                _, _, yaw_est_f = config.rot_to_euler_zyx(eskf_fused.R_wb)
                R_gimbal_est = config.euler_zyx_to_rot(0.0, 0.0, yaw_est_f)
                R_wc_down_est = R_gimbal_est @ config.rot_bc(math.radians(st.gimbal_pitch_deg))
                R_wc_fwd_est = R_gimbal_est @ config.rot_bc(math.radians(config.PITCH_FWD_DEG))

                if agl_f < 35.0:
                    # Low altitude: forward KLT VO
                    v_est, n_pts, sig_v = vo_fwd.estimate_velocity_world_xy(
                        t, fwd_rgb, R_wc_fwd_est, config.K_FWD, agl_f, camera_pitch_deg=config.PITCH_FWD_DEG
                    )
                    if v_est is not None and n_pts >= 10:
                        eskf_fused.update_velocity_world_xy(v_est[0], v_est[1], sigma_xy=max(0.65, sig_v))
                        eskf_vio.update_velocity_world_xy(v_est[0], v_est[1], sigma_xy=max(0.65, sig_v))
                        eskf_gps.update_velocity_world_xy(v_est[0], v_est[1], sigma_xy=max(0.65, sig_v))
                else:
                    # High altitude (>=35 m): downward KLT VO scaled by bias-anchored barometer AGL
                    v_est, n_pts, sig_v = vo_down.estimate_velocity_world_xy(
                        t, down_rgb, R_wc_down_est, config.K_DOWN, agl_f, camera_pitch_deg=st.gimbal_pitch_deg
                    )
                    if v_est is not None and n_pts >= 10:
                        eskf_fused.update_velocity_world_xy(v_est[0], v_est[1], sigma_xy=max(2.2, sig_v))
                        eskf_vio.update_velocity_world_xy(v_est[0], v_est[1], sigma_xy=max(2.2, sig_v))
                        eskf_gps.update_velocity_world_xy(v_est[0], v_est[1], sigma_xy=max(2.2, sig_v))
                next_vo = t + vo_dt

            if need_avl:
                pitch_dev = abs(st.gimbal_pitch_deg + 90.0)
                agl_est = max(10.0, eskf_fused.last_agl_est)
                _, _, yaw_est_f = config.rot_to_euler_zyx(eskf_fused.R_wb)
                R_wc_est = config.euler_zyx_to_rot(0.0, 0.0, yaw_est_f) @ config.rot_bc(math.radians(st.gimbal_pitch_deg))

                if pitch_dev <= 15.0:
                    res = xfeat_nadir.localize(
                        renderer, down_rgb,
                        float(eskf_fused.p[0]), float(eskf_fused.p[1]),
                        R_wc_est, config.K_DOWN,
                        agl_m=agl_est,
                        sigma_pos_xy=eskf_fused.sigma_pos_xy,
                        out_gsd_m=None,
                        rect_size=None,
                        variant="auto",
                        min_inliers=12,
                    )
                    if res.valid:
                        accepted, d2 = eskf_fused.update_avl_nadir(
                            t, res.e_enu, res.n_enu, res.R_cov, res.n_inliers, res.latency_ms, mode=res.mode
                        )
                        err_xy = float(np.hypot(res.e_enu - st.p[0], res.n_enu - st.p[1]))
                    else:
                        accepted, d2, err_xy = False, float("inf"), float("nan")
                        eskf_fused.avl_rejected_count += 1
                    evt = {
                        "t": round(t, 3),
                        "regime": regime,
                        "mode": res.mode,
                        "gimbal_deg": round(st.gimbal_pitch_deg, 1),
                        "valid": bool(res.valid),
                        "accepted": bool(accepted),
                        "d2": None if not math.isfinite(d2) else round(float(d2), 3),
                        "chi2_thresh": 5.991,
                        "n_inliers": int(res.n_inliers),
                        "n_matches": int(res.n_matches),
                        "reproj_px": None if not math.isfinite(res.reproj_err_px) else round(float(res.reproj_err_px), 3),
                        "latency_ms": round(float(res.latency_ms), 2),
                        "meas_err_xy_m": None if not math.isfinite(err_xy) else round(err_xy, 3),
                        "search_radius_m": round(float(res.ortho_meta["width"] * res.ortho_meta["gsd_x_m"] * 0.5), 1) if res.ortho_meta else None,
                        "reason": res.reason if not res.valid else ("accepted" if accepted else "mahalanobis_reject"),
                    }
                    avl_events.append(evt)
                else:
                    res = oblique_pnp.localize(
                        down_rgb, config.K_DOWN,
                        prior_enu=eskf_fused.p,
                        geo_radius_m=450.0,
                        top_k=3,
                        min_inliers=14,
                        prior_R_wc=R_wc_est,
                        max_rot_err_deg=28.0,
                        use_render_refine=True,
                        try_prior_render_first=True,
                    )
                    if res.valid:
                        pm = np.array([res.e_enu, res.n_enu, res.u_enu], dtype=np.float64)
                        accepted, d2 = eskf_fused.update_avl_oblique(
                            t, pm, res.R_cov, res.n_inliers, res.latency_ms, mode=res.mode
                        )
                        err_xy = float(np.hypot(res.e_enu - st.p[0], res.n_enu - st.p[1]))
                    else:
                        accepted, d2, err_xy = False, float("inf"), float("nan")
                        eskf_fused.avl_rejected_count += 1
                    evt = {
                        "t": round(t, 3),
                        "regime": regime,
                        "mode": res.mode,
                        "gimbal_deg": round(st.gimbal_pitch_deg, 1),
                        "valid": bool(res.valid),
                        "accepted": bool(accepted),
                        "d2": None if not math.isfinite(d2) else round(float(d2), 3),
                        "chi2_thresh": 7.815,
                        "n_inliers": int(res.n_inliers),
                        "n_matches": int(res.n_matches),
                        "reproj_px": None if not math.isfinite(res.reproj_err_px) else round(float(res.reproj_err_px), 3),
                        "latency_ms": round(float(res.latency_ms), 2),
                        "meas_err_xy_m": None if not math.isfinite(err_xy) else round(err_xy, 3),
                        "search_radius_m": 450.0,
                        "reason": res.reason if not res.valid else ("accepted" if accepted else "mahalanobis_reject"),
                    }
                    avl_events.append(evt)

                def _pack_pairs(r_obj, max_n: int = 16):
                    m_meta = r_obj.ortho_meta or {}
                    qn = m_meta.get("inlier_pts_q_orig_norm")
                    en = m_meta.get("inlier_pts_enu")
                    if qn is None or en is None or len(qn) == 0 or len(en) == 0:
                        return []
                    n_p = min(len(qn), len(en))
                    idxs = np.linspace(0, n_p - 1, min(max_n, n_p), dtype=np.int32)
                    return [[round(float(qn[i, 0]), 4), round(float(qn[i, 1]), 4), round(float(en[i, 0]), 2), round(float(en[i, 1]), 2)] for i in idxs]

                match_lines_log.append({
                    "t": round(t, 3),
                    "gimbal_deg": round(st.gimbal_pitch_deg, 1),
                    "xfeat": {
                        "valid": bool(res.valid),
                        "accepted": bool(accepted),
                        "n_inliers": int(res.n_inliers),
                        "latency_ms": round(float(res.latency_ms), 2),
                        "mode": str(res.mode),
                        "pairs": _pack_pairs(res, 16) if res.valid else [],
                    },
                })

                # Cache compact visual correspondence snapshot for video rendering
                last_match_meta = {
                    "t": round(t, 2),
                    "mode": evt["mode"],
                    "accepted": evt["accepted"],
                    "valid": evt["valid"],
                    "n_inliers": evt["n_inliers"],
                    "search_radius_m": evt["search_radius_m"],
                    "rect_q": res.rect_query,
                    "ref_img": res.ortho_crop,
                    "pts_q": res.inlier_pts_q[:40] if res.inlier_pts_q is not None else None,
                    "pts_r": res.inlier_pts_ref[:40] if res.inlier_pts_ref is not None else None,
                }
                next_avl = t + avl_dt

            if need_kf:
                kf_id = len(kf_index)
                fwd_s = cv2.resize(fwd_rgb, (512, 384), interpolation=cv2.INTER_AREA)
                down_s = cv2.resize(down_rgb, (512, 384), interpolation=cv2.INTER_AREA)
                fwd_name = f"kf_{kf_id:04d}_fwd.jpg"
                down_name = f"kf_{kf_id:04d}_down.jpg"
                cv2.imwrite(str(kf_dir / fwd_name), cv2.cvtColor(fwd_s, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                cv2.imwrite(str(kf_dir / down_name), cv2.cvtColor(down_s, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

                rec = {
                    "t": round(t, 2),
                    "fwd": fwd_name,
                    "down": down_name,
                    "match_img": None,
                    "mode": last_match_meta.get("mode", "low_vio") if t >= 35.0 else "low_vio",
                    "n_inliers": int(last_match_meta.get("n_inliers", 0)) if t >= 35.0 else 0,
                    "accepted": bool(last_match_meta.get("accepted", False)) if t >= 35.0 else False,
                    "search_radius_m": last_match_meta.get("search_radius_m", 0.0),
                }
                if last_match_meta.get("rect_q") is not None and last_match_meta.get("ref_img") is not None:
                    # Render sharper side-by-side live match strip (640x240)
                    rq = cv2.resize(last_match_meta["rect_q"], (320, 240))
                    ri = cv2.resize(last_match_meta["ref_img"], (320, 240))
                    strip = np.hstack([rq, ri])
                    pq = last_match_meta.get("pts_q")
                    pr = last_match_meta.get("pts_r")
                    if pq is not None and pr is not None and len(pq) > 0:
                        sqx = 320.0 / last_match_meta["rect_q"].shape[1]
                        sqy = 240.0 / last_match_meta["rect_q"].shape[0]
                        srx = 320.0 / last_match_meta["ref_img"].shape[1]
                        sry = 240.0 / last_match_meta["ref_img"].shape[0]
                        col = (0, 158, 115) if last_match_meta["accepted"] else (213, 94, 0)
                        for p0m, p1m in zip(pq[:32], pr[:32]):
                            x0, y0 = int(p0m[0] * sqx), int(p0m[1] * sqy)
                            x1, y1 = int(p1m[0] * srx) + 320, int(p1m[1] * sry)
                            cv2.line(strip, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
                            cv2.circle(strip, (x0, y0), 3, col, -1, cv2.LINE_AA)
                            cv2.circle(strip, (x1, y1), 3, col, -1, cv2.LINE_AA)
                    mname = f"kf_{kf_id:04d}_match.jpg"
                    cv2.imwrite(str(kf_dir / mname), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    rec["match_img"] = mname
                kf_index.append(rec)
                next_kf += kf_dt

        # 10 Hz synchronized log
        if t + 1e-9 >= next_log:
            lid = sim.get_lidar()
            baro = sim.get_baro()
            of = sim.get_optical_flow()
            logs["t"].append(t)
            logs["gt_p"].append(st.p.copy())
            logs["gt_v"].append(st.v.copy())
            logs["gt_q"].append(st.q.copy())
            logs["gps_p"].append(eskf_gps.p.copy())
            logs["gps_v"].append(eskf_gps.v.copy())
            logs["gps_q"].append(eskf_gps.q.copy())
            logs["gps_cov_xy"].append(eskf_gps.pos_xy_cov)
            logs["vio_p"].append(eskf_vio.p.copy())
            logs["vio_v"].append(eskf_vio.v.copy())
            logs["vio_q"].append(eskf_vio.q.copy())
            logs["vio_cov_xy"].append(eskf_vio.pos_xy_cov)
            logs["fused_p"].append(eskf_fused.p.copy())
            logs["fused_v"].append(eskf_fused.v.copy())
            logs["fused_q"].append(eskf_fused.q.copy())
            logs["fused_cov_xy"].append(eskf_fused.pos_xy_cov)
            logs["fused_P_diag"].append(np.diag(eskf_fused.P).copy())
            logs["agl_true"].append(renderer.sample_agl(st.p))
            logs["agl_est"].append(eskf_fused.last_agl_est)
            logs["lidar_m"].append(float(lid["range_m"]))
            logs["lidar_valid"].append(bool(lid["valid"]))
            logs["baro_enu"].append(float(baro["alt_enu_m"]))
            logs["baro_bias_hat"].append(eskf_fused.baro_bias_hat)
            logs["of_valid"].append(bool(of["valid"]))
            logs["gps_denied"].append(bool(st.gps_denied))
            logs["gimbal_deg"].append(st.gimbal_pitch_deg)
            logs["regime"].append(regime)
            next_log += log_dt

    # Convert & save npz
    npz_path = config.OUTPUTS_DIR / "sim_run_log.npz"
    arrs = {k: np.asarray(v) for k, v in logs.items()}
    np.savez_compressed(npz_path, **arrs)

    # Compute immediate verification metrics
    t_arr = arrs["t"]
    gd = arrs["gps_denied"].astype(bool)
    err_gps_xy = np.linalg.norm(arrs["gps_p"][gd, :2] - arrs["gt_p"][gd, :2], axis=1)
    err_vio_xy = np.linalg.norm(arrs["vio_p"][gd, :2] - arrs["gt_p"][gd, :2], axis=1)
    err_fused_xy = np.linalg.norm(arrs["fused_p"][gd, :2] - arrs["gt_p"][gd, :2], axis=1)
    gps_rmse = float(np.sqrt(np.mean(err_gps_xy ** 2)))
    vio_rmse = float(np.sqrt(np.mean(err_vio_xy ** 2)))
    fused_rmse = float(np.sqrt(np.mean(err_fused_xy ** 2)))
    drift_red = 100.0 * (1.0 - fused_rmse / max(1e-6, vio_rmse))

    ml_path = config.OUTPUTS_DIR / "sim_match_lines.json"
    ml_path.write_text(json.dumps(match_lines_log))

    events_payload = {
        "camera_mode": camera_mode,
        "duration_s": duration_s,
        "gps_denied_duration_s": round(float(t_arr[gd][-1] - t_arr[gd][0]), 2),
        "avl_hz": avl_hz,
        "vo_hz": vo_hz,
        "wall_time_s": round(time.perf_counter() - t_wall0, 2),
        "oblique_fine_matcher": oblique_pnp.active_fine_matcher,
        "avl_total_attempts": len(avl_events),
        "avl_accepted": int(sum(1 for e in avl_events if e["accepted"])),
        "avl_rejected": int(sum(1 for e in avl_events if not e["accepted"])),
        "quick_summary": {
            "gps_aided_xy_rmse_m": round(gps_rmse, 3),
            "vio_only_xy_rmse_m": round(vio_rmse, 3),
            "vio_avl_xy_rmse_m": round(fused_rmse, 3),
            "drift_reduction_pct": round(drift_red, 2),
            "gps_aided_max_xy_m": round(float(np.max(err_gps_xy)), 3),
            "vio_only_max_xy_m": round(float(np.max(err_vio_xy)), 3),
            "vio_avl_max_xy_m": round(float(np.max(err_fused_xy)), 3),
            "lidar_nan_samples_above_40m": int((np.isnan(arrs["lidar_m"]) & (arrs["agl_true"] > 41.0)).sum()),
        },
        "events": avl_events,
        "keyframes": kf_index,
    }
    evt_path = config.OUTPUTS_DIR / "sim_events.json"
    evt_path.write_text(json.dumps(events_payload, indent=2))

    print(f"\n[sim] Completed in {events_payload['wall_time_s']:.1f} s -> {npz_path}")
    print(f"[sim] GPS-denied: {events_payload['gps_denied_duration_s']:.1f} s | "
          f"LiDAR NaN >40m: {events_payload['quick_summary']['lidar_nan_samples_above_40m']} samples")
    print(f"[sim] GPS-Aided XY RMSE: {gps_rmse:.2f} m (max {err_gps_xy.max():.2f} m)")
    print(f"[sim] VIO-Only  XY RMSE: {vio_rmse:.2f} m (max {err_vio_xy.max():.2f} m)")
    print(f"[sim] XFeat AVL XY RMSE: {fused_rmse:.2f} m (p95 {np.percentile(err_fused_xy, 95):.2f} m, max {err_fused_xy.max():.2f} m) | "
          f"Drift Reduction: {drift_red:.1f}%")
    print(f"[sim] Match lines saved: {ml_path} ({len(match_lines_log)} ticks)")
    print(f"[sim] AVL attempts={len(avl_events)}, accepted={events_payload['avl_accepted']}, "
          f"rejected={events_payload['avl_rejected']}")
    return events_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop Bandung 6-DoF VIO + Satellite AVL sim.")
    parser.add_argument("--mode", type=str, default="match_video", choices=["clean", "match_video"])
    parser.add_argument("--duration", type=float, default=105.0)
    parser.add_argument("--avl_hz", type=float, default=2.0)
    parser.add_argument("--vo_hz", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    run_simulation(
        camera_mode=args.mode,
        duration_s=args.duration,
        avl_hz=args.avl_hz,
        vo_hz=args.vo_hz,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
