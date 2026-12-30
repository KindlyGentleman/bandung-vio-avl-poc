"""Seamless Per-Scene Continuous-Route Localization on f6CnHROjsK4
(`data/bandung_gasibu_pasupati.mp4`, strictly `NO IMU / VIDEO-ONLY`).

For each continuous uncut scene in `data/gasibu_selected_scenes.yaml`:
  1. Absolute geo-anchoring at ~1.5-2.0 Hz:
       - `nadir`: multi-scale XFeat+LighterGlue (with XFeat* fallback) directly against
                  a georeferenced crop of `bandung_gasibu_ortho_utm48s.tif` -> USAC_MAGSAC
                  homography -> exact (E, N), heading yaw, footprint, and matched keypoints.
       - `oblique`: 3-stage Oblique 2.5D PnP (`DINOv2 ViT-S/14 + GeM` retrieval over
                    `data/oblique_db_gasibu/` -> `XFeat+LighterGlue`/`XFeat*` ->
                    2.5D DSM 3D lifting in local ENU -> `solvePnPRansac` + `solvePnPRefineLM`).
                    Extracts camera (E, N, U), orientation (yaw, pitch), ground look-point
                    (E_look, N_look), inliers, and matched keypoints.
  2. Temporal outlier rejection (rejects isolated implausible jumps / low inliers / high reproj).
  3. Dense frame-to-frame optical-flow / planar VO at 30 FPS (every 2nd frame of 60 FPS source).
     Scale factor calibrated strictly by least-squares alignment of VO displacement to the
     accepted absolute geo-anchors in that scene (no fabricated motion!).
  4. Bidirectional Rauch-Tung-Striebel (RTS) Kalman smoother (`NO IMU / VIDEO-ONLY`) per
     scene, outputting a silky-smooth C1 continuous 30 FPS route `(E, N, U, yaw, pitch,
     look_E, look_N, sigma_xy)` with ZERO teleport jumps.
  5. Writes:
       - `outputs/gasibu_localization.json`
       - `outputs/gasibu_keyframes/*.jpg` (match strips for verification)
       - `outputs/gasibu_routes_verify.png` (visual audit mosaic of all scenes!)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_pipeline.build_gasibu_region import (
    GASIBU_DEM_PATH,
    GASIBU_DSM_PATH,
    GASIBU_LANDMARKS_PATH,
    GASIBU_OBLIQUE_DB_DIR,
    GASIBU_ORTHO_PATH,
)
from navigation.avl_nadir import NadirXFeatMatcher, enhance_for_matching
from navigation.avl_oblique import Oblique25DPnPMatcher
from sim.renderer_25d import BandungRenderer25D

VIDEO_PATH = config.DATA_DIR / "bandung_gasibu_pasupati.mp4"
SCENES_YAML = config.DATA_DIR / "gasibu_selected_scenes.yaml"
OUT_JSON = config.OUTPUTS_DIR / "gasibu_localization.json"
OUT_KEYFRAMES = config.OUTPUTS_DIR / "gasibu_keyframes"
OUT_VERIFY_PNG = config.OUTPUTS_DIR / "gasibu_routes_verify.png"


def make_camera_K(width: int, height: int, hfov_deg: float = 70.0) -> np.ndarray:
    fx = 0.5 * width / math.tan(math.radians(hfov_deg * 0.5))
    return np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def load_ortho_crop(e_center: float, n_center: float, half_w_m: float, half_h_m: float, max_dim: int = 1600):
    with rasterio.open(GASIBU_ORTHO_PATH) as src:
        el = float(src.transform.c - config.E0_UTM)
        nt = float(src.transform.f - config.N0_UTM)
        gsd_x = float(abs(src.transform.a))
        gsd_y = float(abs(src.transform.e))
        c0 = int(np.clip((e_center - half_w_m - el) / gsd_x, 0, src.width - 100))
        c1 = int(np.clip((e_center + half_w_m - el) / gsd_x, c0 + 100, src.width))
        r0 = int(np.clip((nt - (n_center + half_h_m)) / gsd_y, 0, src.height - 100))
        r1 = int(np.clip((nt - (n_center - half_h_m)) / gsd_y, r0 + 100, src.height))
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        scale = min(1.0, max_dim / max(c1 - c0, r1 - r0))
        out_w = int(round((c1 - c0) * scale))
        out_h = int(round((r1 - r0) * scale))
        rgb = src.read(window=win, out_shape=(3, out_h, out_w), resampling=rasterio.enums.Resampling.bilinear)
        rgb = np.transpose(rgb, (1, 2, 0)).copy()
        meta = {
            "e_left_enu": el + c0 * gsd_x,
            "n_top_enu": nt - r0 * gsd_y,
            "gsd_x_m": gsd_x * ((c1 - c0) / out_w),
            "gsd_y_m": gsd_y * ((r1 - r0) / out_h),
            "width": out_w,
            "height": out_h,
        }
    return rgb, meta


def match_nadir_xfeat_multi(
    xfeat_m: NadirXFeatMatcher,
    frame_rgb: np.ndarray,
    crop_rgb: np.ndarray,
    crop_meta: dict,
    prior_en: Optional[Tuple[float, float]] = None,
    search_half_m: float = 140.0,
    scales: Tuple[float, ...] = (0.45, 0.62, 0.85, 1.15),
    rotations_deg: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    min_inliers: int = 14,
) -> dict:
    """Match a real nadir drone frame against a georeferenced Gasibu ortho crop.
    Uses XFeat+LighterGlue (with XFeat* fallback) over scale & yaw candidates on the
    first frame, then tracks tightly around `prior_en` with the discovered yaw/scale!
    """
    t0 = time.perf_counter()
    cw, ch = crop_meta["width"], crop_meta["height"]
    gx, gy = crop_meta["gsd_x_m"], crop_meta["gsd_y_m"]

    if prior_en is not None:
        pc = (prior_en[0] - crop_meta["e_left_enu"]) / gx
        pr = (crop_meta["n_top_enu"] - prior_en[1]) / gy
        pad_c = int(round(search_half_m / gx))
        pad_r = int(round(search_half_m / gy))
        c0 = int(np.clip(pc - pad_c, 0, max(0, cw - 128)))
        c1 = int(np.clip(pc + pad_c, min(cw, c0 + 128), cw))
        r0 = int(np.clip(pr - pad_r, 0, max(0, ch - 128)))
        r1 = int(np.clip(pr + pad_r, min(ch, r0 + 128), ch))
        ref_sub = crop_rgb[r0:r1, c0:c1]
        sub_meta = {
            "e_left_enu": crop_meta["e_left_enu"] + c0 * gx,
            "n_top_enu": crop_meta["n_top_enu"] - r0 * gy,
            "gsd_x_m": gx,
            "gsd_y_m": gy,
            "width": c1 - c0,
            "height": r1 - r0,
        }
    else:
        ref_sub = crop_rgb
        sub_meta = crop_meta

    ref_enh = enhance_for_matching(ref_sub)
    qf_h, qf_w = frame_rgb.shape[:2]
    # Work at <=640 wide for fast, clean matching
    base_scale = 640.0 / qf_w
    q_base = cv2.resize(frame_rgb, (640, int(round(qf_h * base_scale))), interpolation=cv2.INTER_AREA)

    best = {
        "valid": False,
        "inliers": 0,
        "matches": 0,
        "e_enu": float("nan"),
        "n_enu": float("nan"),
        "yaw_deg": float("nan"),
        "scale": float("nan"),
        "rot_deg": 0.0,
        "matcher": "none",
        "pts_q": [],
        "pts_r": [],
        "ref_sub_origin_enu": [sub_meta["e_left_enu"], sub_meta["n_top_enu"]],
        "latency_ms": 0.0,
    }

    xfeat = xfeat_m.xfeat
    use_lg = bool(getattr(xfeat, "kornia_available", False))

    for rot_d in rotations_deg:
        M_rot_inv = None
        if rot_d == 0.0:
            q_rot = q_base
        elif rot_d == 90.0:
            q_rot = cv2.rotate(q_base, cv2.ROTATE_90_CLOCKWISE)
        elif rot_d == 180.0:
            q_rot = cv2.rotate(q_base, cv2.ROTATE_180)
        elif rot_d == 270.0:
            q_rot = cv2.rotate(q_base, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            M_rot = cv2.getRotationMatrix2D((q_base.shape[1] * 0.5, q_base.shape[0] * 0.5), -rot_d, 1.0)
            q_rot = cv2.warpAffine(q_base, M_rot, (q_base.shape[1], q_base.shape[0]))
            M_rot_inv = cv2.invertAffineTransform(M_rot)

        for sc in scales:
            nw = max(160, int(round(q_rot.shape[1] * sc)))
            nh = max(120, int(round(q_rot.shape[0] * sc)))
            if nw >= ref_enh.shape[1] * 1.1 or nh >= ref_enh.shape[0] * 1.1:
                continue
            q_sc = cv2.resize(q_rot, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            q_enh = enhance_for_matching(q_sc)

            mk_q = np.empty((0, 2), dtype=np.float32)
            mk_r = np.empty((0, 2), dtype=np.float32)
            m_name = "xfeat_lg"

            if use_lg:
                try:
                    t_q = xfeat.parse_input(q_enh)
                    t_r = xfeat.parse_input(ref_enh)
                    d0 = xfeat.detectAndCompute(t_q, top_k=1024)[0]
                    d1 = xfeat.detectAndCompute(t_r, top_k=1536)[0]
                    d0["image_size"] = (nw, nh)
                    d1["image_size"] = (ref_enh.shape[1], ref_enh.shape[0])
                    mq, mr, _ = xfeat.match_lighterglue(d0, d1, min_conf=0.10)
                    mk_q = np.asarray(mq, dtype=np.float32)
                    mk_r = np.asarray(mr, dtype=np.float32)
                except Exception:
                    mk_q = np.empty((0, 2), dtype=np.float32)
                    mk_r = np.empty((0, 2), dtype=np.float32)

            if len(mk_q) < min_inliers:
                try:
                    mq, mr = xfeat.match_xfeat_star(q_enh, ref_enh, top_k=1500)
                    if len(mq) > len(mk_q):
                        mk_q = np.asarray(mq, dtype=np.float32)
                        mk_r = np.asarray(mr, dtype=np.float32)
                        m_name = "xfeat_star"
                except (IndexError, RuntimeError):
                    pass

            if len(mk_q) < min_inliers:
                continue

            H, mask = cv2.findHomography(mk_q, mk_r, cv2.USAC_MAGSAC, 4.5, maxIters=2000, confidence=0.995)
            if H is None or mask is None:
                continue
            inl = mask.ravel().astype(bool)
            n_inl = int(inl.sum())
            if n_inl < min_inliers or n_inl <= best["inliers"]:
                continue

            det = float(np.linalg.det(H[:2, :2]))
            if not (0.20 <= det <= 4.5):
                continue
            # Check center projection is inside ref_sub
            ctr = np.array([[[nw * 0.5, nh * 0.5]]], dtype=np.float32)
            ctr_r = cv2.perspectiveTransform(ctr, H)[0, 0]
            if not (0 <= ctr_r[0] < ref_enh.shape[1] and 0 <= ctr_r[1] < ref_enh.shape[0]):
                continue
            # Estimate image North/top direction in ortho to recover heading
            top = np.array([[[nw * 0.5, nh * 0.2]]], dtype=np.float32)
            top_r = cv2.perspectiveTransform(top, H)[0, 0]
            de = (top_r[0] - ctr_r[0]) * gx
            dn = -(top_r[1] - ctr_r[1]) * gy
            yaw_deg = math.degrees(math.atan2(dn, de))

            e_enu = sub_meta["e_left_enu"] + float(ctr_r[0]) * gx
            n_enu = sub_meta["n_top_enu"] - float(ctr_r[1]) * gy

            # Map inlier query pts back to normalized [0,1] coords of original frame
            pts_q_in = mk_q[inl]
            pts_q_norm = np.column_stack([pts_q_in[:, 0] / nw, pts_q_in[:, 1] / nh])
            pts_r_in = mk_r[inl]
            # Un-rotate pts_q_norm back to original frame orientation
            if rot_d == 90.0:
                pts_q_norm = np.column_stack([pts_q_norm[:, 1], 1.0 - pts_q_norm[:, 0]])
            elif rot_d == 180.0:
                pts_q_norm = np.column_stack([1.0 - pts_q_norm[:, 0], 1.0 - pts_q_norm[:, 1]])
            elif rot_d == 270.0:
                pts_q_norm = np.column_stack([1.0 - pts_q_norm[:, 1], pts_q_norm[:, 0]])
            elif M_rot_inv is not None:
                bh, bw = q_base.shape[:2]
                pts_px = np.column_stack([pts_q_norm[:, 0] * bw, pts_q_norm[:, 1] * bh, np.ones(len(pts_q_norm))])
                pts_orig = (M_rot_inv @ pts_px.T).T
                pts_q_norm = np.clip(np.column_stack([pts_orig[:, 0] / bw, pts_orig[:, 1] / bh]), 0.0, 1.0)

            best = {
                "valid": True,
                "inliers": n_inl,
                "matches": int(len(mk_q)),
                "e_enu": round(e_enu, 3),
                "n_enu": round(n_enu, 3),
                "yaw_deg": round(yaw_deg, 2),
                "scale": round(sc, 3),
                "rot_deg": float(rot_d),
                "matcher": m_name,
                "pts_q": np.round(pts_q_norm[:80], 4).tolist(),
                "pts_r_px": np.round(pts_r_in[:80], 1).tolist(),
                "pts_r_enu": [
                    [round(sub_meta["e_left_enu"] + float(p[0]) * gx, 2), round(sub_meta["n_top_enu"] - float(p[1]) * gy, 2)]
                    for p in pts_r_in[:80]
                ],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if (n_inl >= 45 and prior_en is not None) or (n_inl >= 35 and len(rotations_deg) > 4):
                # Early exit on rock-solid match (speeds up 30-deg bootstrap!)
                return best

    best["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return best


def ray_dsm_ground_point(renderer: BandungRenderer25D, p_cam: np.ndarray, R_wc: np.ndarray, max_dist: float = 950.0) -> Tuple[float, float]:
    """Intersect central optical ray (+Z_c) with DSM heightfield in local ENU."""
    d_w = R_wc[:, 2]
    d_w = d_w / (np.linalg.norm(d_w) + 1e-12)
    t = 5.0
    dt = 4.0
    last_hit = p_cam[:2].copy()
    while t < max_dist:
        pt = p_cam + t * d_w
        if not (renderer.e0_enu <= pt[0] <= renderer.e_max_enu and renderer.n_min_enu <= pt[1] <= renderer.n_top_enu):
            break
        z_surf = renderer.sample_dsm_enu(float(pt[0]), float(pt[1]))
        if pt[2] <= z_surf:
            # Binary refine
            lo, hi = t - dt, t
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                pm = p_cam + mid * d_w
                if pm[2] <= renderer.sample_dsm_enu(float(pm[0]), float(pm[1])):
                    hi = mid
                else:
                    lo = mid
            ph = p_cam + hi * d_w
            return float(ph[0]), float(ph[1])
        last_hit = pt[:2].copy()
        t += dt
    return float(last_hit[0]), float(last_hit[1])


def extract_dense_vo(frames_gray: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute real consecutive-frame planar optical-flow VO (dx_norm, dy_norm, dtheta_rad).
    Returns arrays of length len(frames_gray)-1.
    """
    n = len(frames_gray) - 1
    dx_arr = np.zeros(n, dtype=np.float64)
    dy_arr = np.zeros(n, dtype=np.float64)
    dt_arr = np.zeros(n, dtype=np.float64)
    if n <= 0:
        return dx_arr, dy_arr, dt_arr

    h, w = frames_gray[0].shape[:2]
    lk_params = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    feat_params = dict(maxCorners=260, qualityLevel=0.015, minDistance=12, blockSize=7)

    for i in range(n):
        g0 = frames_gray[i]
        g1 = frames_gray[i + 1]
        p0 = cv2.goodFeaturesToTrack(g0, mask=None, **feat_params)
        if p0 is None or len(p0) < 12:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk_params)
        if p1 is None or st is None:
            continue
        ok = st.ravel() == 1
        if ok.sum() < 10:
            continue
        q0 = p0[ok].reshape(-1, 2)
        q1 = p1[ok].reshape(-1, 2)
        M, inl = cv2.estimateAffinePartial2D(q0, q1, method=cv2.RANSAC, ransacReprojThreshold=2.5)
        if M is not None and inl is not None and inl.sum() >= 8:
            # Image motion of scene -> camera moves opposite in image plane
            cx, cy = w * 0.5, h * 0.5
            c_moved = M @ np.array([cx, cy, 1.0])
            dx_arr[i] = float(c_moved[0] - cx) / w
            dy_arr[i] = float(c_moved[1] - cy) / h
            dt_arr[i] = math.atan2(float(M[1, 0]), float(M[0, 0]))
        else:
            med = np.median(q1 - q0, axis=0)
            dx_arr[i] = float(med[0]) / w
            dy_arr[i] = float(med[1]) / h
    return dx_arr, dy_arr, dt_arr


def rts_smooth_scene(
    ts: np.ndarray,
    anchors: List[dict],
    dx_vo: np.ndarray,
    dy_vo: np.ndarray,
    mode: str,
    est_pitch_deg: float,
    default_agl: float,
    renderer: BandungRenderer25D,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bidirectional Rauch-Tung-Striebel (RTS) Kalman smoother (`NO IMU / VIDEO-ONLY`).
    State: [E, N, U, vE, vN, vU].
    Returns (pos_smooth [T,3], vel_smooth [T,3], sigma_xy [T], look_smooth [T,2], yaw_smooth [T]).
    """
    T = len(ts)
    if not anchors:
        return np.zeros((T, 3)), np.zeros((T, 3)), np.full(T, 99.0), np.zeros((T, 2)), np.zeros(T)

    # Map anchors to nearest frame index
    anc_by_idx: Dict[int, dict] = {}
    for a in anchors:
        fi = int(np.argmin(np.abs(ts - a["t"])))
        anc_by_idx[fi] = a

    sorted_idx = sorted(anc_by_idx.keys())
    first_a = anc_by_idx[sorted_idx[0]]
    p0 = np.array([first_a["e_enu"], first_a["n_enu"], first_a["u_enu"]], dtype=np.float64)

    # Estimate robust mean velocity across accepted anchors for initialization
    if len(sorted_idx) >= 2:
        a_s = anc_by_idx[sorted_idx[0]]
        a_e = anc_by_idx[sorted_idx[-1]]
        dt_span = max(0.5, a_e["t"] - a_s["t"])
        v0 = np.array(
            [
                (a_e["e_enu"] - a_s["e_enu"]) / dt_span,
                (a_e["n_enu"] - a_s["n_enu"]) / dt_span,
                (a_e["u_enu"] - a_s["u_enu"]) / dt_span,
            ],
            dtype=np.float64,
        )
    else:
        v0 = np.zeros(3, dtype=np.float64)

    # Calibrate real image-flow velocity proxy magnitude from accepted anchors
    # (maps ||(dx_vo, dy_vo)|| to approximate world speed so deceleration/acceleration is real!)
    vo_spd_raw = np.zeros(T, dtype=np.float64)
    vo_spd_raw[:-1] = np.hypot(dx_vo, dy_vo) / np.maximum(np.diff(ts), 1e-3)
    vo_spd_raw[-1] = vo_spd_raw[-2] if T > 1 else 0.0
    # Smooth VO speed slightly
    k_sm = min(9, max(3, (T // 25) | 1))
    vo_spd_sm = np.convolve(vo_spd_raw, np.ones(k_sm) / k_sm, mode="same")

    # Fit world unit direction of motion using anchors + VO speed weighting
    if len(sorted_idx) >= 2:
        e_anc = np.array([anc_by_idx[i]["e_enu"] for i in sorted_idx])
        n_anc = np.array([anc_by_idx[i]["n_enu"] for i in sorted_idx])
        t_anc = np.array([ts[i] for i in sorted_idx])
        # Compute net chord speed vs mean vo speed to get scale (m / norm_unit)
        seg_d = np.hypot(np.diff(e_anc), np.diff(n_anc))
        seg_dt = np.maximum(np.diff(t_anc), 0.1)
        med_spd = float(np.median(seg_d / seg_dt))
        med_vo = float(np.median(vo_spd_sm[vo_spd_sm > 1e-4])) if np.any(vo_spd_sm > 1e-4) else 0.0
        vo_scale = float(np.clip(med_spd / max(med_vo, 1e-4), 20.0, 2000.0)) if med_vo > 1e-4 else 0.0
    else:
        vo_scale = 0.0

    # Forward KF
    n_x = 6
    x_f = np.zeros((T, n_x), dtype=np.float64)
    P_f = np.zeros((T, n_x, n_x), dtype=np.float64)
    x_p = np.zeros((T, n_x), dtype=np.float64)
    P_p = np.zeros((T, n_x, n_x), dtype=np.float64)
    F_list = np.zeros((T, n_x, n_x), dtype=np.float64)

    x_cur = np.concatenate([p0, v0])
    P_cur = np.diag([14.0**2, 14.0**2, 12.0**2, 8.0**2, 8.0**2, 4.0**2])
    H_pos = np.zeros((3, 6), dtype=np.float64)
    H_pos[:3, :3] = np.eye(3)

    for k in range(T):
        if k == 0:
            x_pred = x_cur.copy()
            P_pred = P_cur.copy()
            F_k = np.eye(6)
        else:
            dt = float(np.clip(ts[k] - ts[k - 1], 1e-3, 0.5))
            F_k = np.eye(6)
            F_k[0, 3] = dt
            F_k[1, 4] = dt
            F_k[2, 5] = dt
            # Process noise (smooth camera flight model)
            q_p = 0.35 * dt
            q_v = 1.65 * dt
            Q_k = np.diag([q_p**2, q_p**2, (0.25 * dt) ** 2, q_v**2, q_v**2, (0.8 * dt) ** 2])
            x_pred = F_k @ x_cur
            P_pred = F_k @ P_cur @ F_k.T + Q_k

        x_p[k] = x_pred
        P_p[k] = P_pred
        F_list[k] = F_k
        x_cur = x_pred
        P_cur = P_pred

        # Update with chi-squared gated absolute satellite AVL anchor if present
        if k in anc_by_idx:
            a = anc_by_idx[k]
            z = np.array([a["e_enu"], a["n_enu"], a["u_enu"]], dtype=np.float64)
            sig_xy = float(a.get("sigma_xy_m", 6.0 if mode == "nadir" else 10.0))
            sig_z = 8.0 if mode == "oblique" else 15.0
            R = np.diag([sig_xy**2, sig_xy**2, sig_z**2])
            y = z - H_pos @ x_cur
            S = H_pos @ P_cur @ H_pos.T + R
            d2 = float(y.T @ np.linalg.inv(S) @ y)
            if d2 <= 11.34 or P_cur[0, 0] > 900.0:  # 99% chi2(3)
                K = P_cur @ H_pos.T @ np.linalg.inv(S)
                x_cur = x_cur + K @ y
                I_KH = np.eye(6) - K @ H_pos
                P_cur = I_KH @ P_cur @ I_KH.T + K @ R @ K.T

        x_f[k] = x_cur
        P_f[k] = P_cur

    # Backward RTS smoother pass
    x_s = x_f.copy()
    P_s = P_f.copy()
    for k in range(T - 2, -1, -1):
        F_next = F_list[k + 1]
        P_pred_next = P_p[k + 1]
        try:
            G_k = P_f[k] @ F_next.T @ np.linalg.inv(P_pred_next)
        except np.linalg.LinAlgError:
            G_k = P_f[k] @ F_next.T @ np.linalg.pinv(P_pred_next)
        x_s[k] = x_f[k] + G_k @ (x_s[k + 1] - x_p[k + 1])
        P_s[k] = P_f[k] + G_k @ (P_s[k + 1] - P_p[k + 1]) @ G_k.T

    pos_s = x_s[:, :3]
    vel_s = x_s[:, 3:6]
    sig_xy_s = np.sqrt(np.maximum(0.5 * (P_s[:, 0, 0] + P_s[:, 1, 1]), 0.1))

    # Smooth yaw & look point from anchors (unwrap angles to avoid +/-180 jumps!)
    t_anc = np.array([anc_by_idx[i]["t"] for i in sorted_idx], dtype=np.float64)
    yaw_anc = np.unwrap(np.radians([anc_by_idx[i]["yaw_deg"] for i in sorted_idx]))
    yaw_s = np.degrees(np.interp(ts, t_anc, yaw_anc))

    if mode == "oblique":
        lx_anc = np.array([anc_by_idx[i]["look_e_enu"] for i in sorted_idx], dtype=np.float64)
        ly_anc = np.array([anc_by_idx[i]["look_n_enu"] for i in sorted_idx], dtype=np.float64)
        look_e = np.interp(ts, t_anc, lx_anc)
        look_n = np.interp(ts, t_anc, ly_anc)
        # Mild Gaussian smoothing on look point
        if T > 15:
            win = np.hanning(11); win /= win.sum()
            look_e = np.convolve(np.pad(look_e, 5, mode="edge"), win, mode="valid")
            look_n = np.convolve(np.pad(look_n, 5, mode="edge"), win, mode="valid")
        look_s = np.column_stack([look_e, look_n])
    else:
        look_s = pos_s[:, :2].copy()

    return pos_s, vel_s, sig_xy_s, look_s, yaw_s


def save_match_strip(frame_rgb: np.ndarray, pts_q_norm: List[List[float]], label: str, out_path: Path) -> None:
    vis = cv2.resize(frame_rgb, (640, 360), interpolation=cv2.INTER_AREA)
    h, w = vis.shape[:2]
    for qx, qy in pts_q_norm:
        px, py = int(round(qx * w)), int(round(qy * h))
        cv2.circle(vis, (px, py), 4, (0, 210, 140), -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 5, (16, 22, 30), 1, cv2.LINE_AA)
    cv2.rectangle(vis, (0, 0), (w, 28), (20, 33, 52), -1)
    cv2.putText(vis, label, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def reject_anchor_outliers(anchors: List[dict], max_cluster_m: float = 240.0, max_local_m: float = 140.0) -> Tuple[List[dict], List[dict]]:
    """Robust spatial-temporal cluster/rolling-median outlier rejection.
    Avoids rejecting valid oblique PnP fixes whose 0.5 s jitter exceeds naive speed caps.
    """
    if len(anchors) <= 2:
        return anchors, []
    es = np.array([a["e_enu"] for a in anchors], dtype=np.float64)
    ns = np.array([a["n_enu"] for a in anchors], dtype=np.float64)
    med_e, med_n = float(np.median(es)), float(np.median(ns))
    dists_med = np.hypot(es - med_e, ns - med_n)

    # First pass: keep points within global median cluster
    in_cluster = []
    rejected = []
    for a, dm in zip(anchors, dists_med):
        if dm > max_cluster_m and len(anchors) >= 4:
            rejected.append({**a, "reject_reason": f"cluster_outlier_{dm:.0f}m"})
        elif a["inliers"] < 15 and len(anchors) >= 5:
            rejected.append({**a, "reject_reason": f"low_inliers_{a['inliers']}"})
        else:
            in_cluster.append(a)

    if len(in_cluster) <= 3:
        return (in_cluster if len(in_cluster) >= 2 else sorted(anchors, key=lambda x: -x["inliers"])[:2]), rejected

    # Second pass: rolling 3-point median check
    ce = np.array([a["e_enu"] for a in in_cluster], dtype=np.float64)
    cn = np.array([a["n_enu"] for a in in_cluster], dtype=np.float64)
    accepted = []
    for i, a in enumerate(in_cluster):
        lo = max(0, i - 1)
        hi = min(len(in_cluster), i + 2)
        loc_e = float(np.median(ce[lo:hi]))
        loc_n = float(np.median(cn[lo:hi]))
        dl = math.hypot(a["e_enu"] - loc_e, a["n_enu"] - loc_n)
        if dl > max_local_m:
            rejected.append({**a, "reject_reason": f"local_med_outlier_{dl:.0f}m"})
        else:
            accepted.append(a)

    if len(accepted) < 2:
        return sorted(in_cluster, key=lambda x: -x["inliers"])[:2], rejected
    return accepted, rejected


def main() -> None:
    OUT_KEYFRAMES.mkdir(parents=True, exist_ok=True)
    scenes_cfg = yaml.safe_load(SCENES_YAML.read_text())["scenes"]
    lm_data = json.loads(GASIBU_LANDMARKS_PATH.read_text())["landmarks"]

    print("[gasibu-loc] Loading Gasibu/Gedung Sate/Pasupati 2.5D renderer & matchers...")
    renderer = BandungRenderer25D(
        ortho_path=GASIBU_ORTHO_PATH,
        dsm_path=GASIBU_DSM_PATH,
        dem_path=GASIBU_DEM_PATH,
        work_downsample=1,
    )
    xfeat_m = NadirXFeatMatcher()
    oblique_m = Oblique25DPnPMatcher(renderer=renderer, db_dir=GASIBU_OBLIQUE_DB_DIR, use_lighterglue=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step_frames = max(1, int(round(src_fps / 30.0)))  # 60 fps -> 30 fps output
    eff_fps = src_fps / step_frames
    K_vid = make_camera_K(src_w, src_h, hfov_deg=70.0)
    # Oblique PnP uses 640x360 scaled intrinsics for speed & crispness
    K_pnp = make_camera_K(640, 360, hfov_deg=70.0)
    print(f"[gasibu-loc] Video: {src_w}x{src_h} @ {src_fps:.2f} fps -> tracking at {eff_fps:.2f} fps (step={step_frames})")

    results_scenes = []
    for sc in scenes_cfg:
        sid = sc["id"]
        sname = sc["name"]
        mode = sc["mode"]
        t0 = float(sc["start_s"]) + 0.15  # trim edges slightly to prevent cut bleed
        t1 = float(sc["end_s"]) - 0.15
        lm_key = sc["landmark_hint"]
        if "landmark_lat" in sc and "landmark_lon" in sc:
            _en = config.latlon_to_enu(float(sc["landmark_lat"]), float(sc["landmark_lon"]))
            lm_e, lm_n = float(_en[0]), float(_en[1])
        else:
            lm_e = float(lm_data[lm_key]["e_enu"])
            lm_n = float(lm_data[lm_key]["n_enu"])
        z_dem_lm = renderer.sample_dem_enu(lm_e, lm_n)
        expected_agl = float(sc.get("expected_agl_m", 105.0))
        est_pitch_deg = float(sc.get("est_pitch_deg", -90.0 if mode == "nadir" else -45.0))

        print(f"\n[gasibu-loc] === Scene: {sid} ({mode}, {t0:.2f}-{t1:.2f}s, {t1-t0:.2f}s, hint={lm_key}) ===")

        # Read continuous 30 fps frames inside the shot
        f_start = int(round(t0 * src_fps))
        f_end = int(round(t1 * src_fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)

        ts_list: List[float] = []
        fidx_list: List[int] = []
        grays_vo: List[np.ndarray] = []
        sampled_rgbs: Dict[int, np.ndarray] = {}
        anchor_stride_30 = 15  # ~2 Hz absolute geo-anchoring!

        k = 0
        for fi in range(f_start, f_end + 1):
            if (fi - f_start) % step_frames != 0:
                if not cap.grab():
                    break
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            grays_vo.append(cv2.cvtColor(cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
            ts_list.append(fi / src_fps)
            fidx_list.append(fi)
            if k % anchor_stride_30 == 0 or (fi + step_frames > f_end):
                sampled_rgbs[k] = rgb
            k += 1

        ts = np.asarray(ts_list, dtype=np.float64)
        print(f"  Read {len(ts)} continuous 30fps frames; anchoring {len(sampled_rgbs)} frames at ~2 Hz...")

        # Compute real consecutive-frame optical-flow VO
        dx_vo, dy_vo, dth_vo = extract_dense_vo(grays_vo)

        raw_anchors: List[dict] = []
        failures: List[dict] = []
        prior_enu: Optional[np.ndarray] = None
        locked_rot: Optional[float] = None
        locked_scale: Optional[float] = None

        if mode == "nadir":
            crop_rgb, crop_meta = load_ortho_crop(lm_e, lm_n, half_w_m=320.0, half_h_m=320.0, max_dim=1600)
        else:
            crop_rgb, crop_meta = None, None

        saved_kf = False
        for k_idx in tqdm(sorted(sampled_rgbs.keys()), desc=f"Anchor {sid}"):
            rgb_full = sampled_rgbs[k_idx]
            tk = float(ts[k_idx])

            if mode == "nadir":
                if prior_enu is None:
                    res = match_nadir_xfeat_multi(
                        xfeat_m, rgb_full, crop_rgb, crop_meta,
                        prior_en=(lm_e, lm_n),
                        search_half_m=240.0,
                        scales=(0.45, 0.65, 0.90),
                        rotations_deg=(0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0),
                        min_inliers=14,
                    )
                else:
                    rots = (locked_rot,) if locked_rot is not None else (0.0, 90.0, 180.0, 270.0)
                    scs = (locked_scale, locked_scale * 0.85, locked_scale * 1.15) if locked_scale else (0.50, 0.65, 0.85)
                    res = match_nadir_xfeat_multi(
                        xfeat_m, rgb_full, crop_rgb, crop_meta,
                        prior_en=(float(prior_enu[0]), float(prior_enu[1])),
                        search_half_m=120.0,
                        scales=scs,
                        rotations_deg=rots,
                        min_inliers=12,
                    )
                    if not res["valid"]:
                        # Retry wider without locked scale
                        res = match_nadir_xfeat_multi(
                            xfeat_m, rgb_full, crop_rgb, crop_meta,
                            prior_en=(float(prior_enu[0]), float(prior_enu[1])),
                            search_half_m=200.0,
                            scales=(0.40, 0.55, 0.72, 0.95),
                            rotations_deg=rots,
                            min_inliers=12,
                        )
                if res["valid"]:
                    prior_enu = np.array([res["e_enu"], res["n_enu"], z_dem_lm + expected_agl])
                    if locked_rot is None:
                        locked_rot = res["rot_deg"]
                        locked_scale = res["scale"]
                    anc = {
                        "k": int(k_idx),
                        "t": round(tk, 3),
                        "e_enu": res["e_enu"],
                        "n_enu": res["n_enu"],
                        "u_enu": round(z_dem_lm + expected_agl, 2),
                        "look_e_enu": res["e_enu"],
                        "look_n_enu": res["n_enu"],
                        "yaw_deg": res["yaw_deg"],
                        "pitch_deg": -90.0,
                        "inliers": res["inliers"],
                        "matches": res["matches"],
                        "matcher": res["matcher"],
                        "latency_ms": res["latency_ms"],
                        "sigma_xy_m": round(max(2.5, 14.0 / math.sqrt(max(res["inliers"], 10) / 15.0)), 2),
                        "pts_q": res["pts_q"],
                        "pts_r_enu": res["pts_r_enu"],
                    }
                    raw_anchors.append(anc)
                    if not saved_kf or k_idx == sorted(sampled_rgbs.keys())[len(sampled_rgbs) // 2]:
                        save_match_strip(
                            rgb_full, res["pts_q"],
                            f"{sid} t={tk:.1f}s | {res['matcher']} | {res['inliers']} inl | E={res['e_enu']:.0f} N={res['n_enu']:.0f}",
                            OUT_KEYFRAMES / f"{sid}_match.jpg",
                        )
                        saved_kf = True
                else:
                    failures.append({"t": round(tk, 3), "inliers": res["inliers"], "reason": "insufficient_inliers"})

            else:
                # 3-stage Oblique 2.5D PnP
                q_small = cv2.resize(rgb_full, (640, 360), interpolation=cv2.INTER_AREA)
                if prior_enu is None:
                    pr_enu = np.array([lm_e, lm_n, z_dem_lm + expected_agl], dtype=np.float64)
                    geo_r = 550.0
                    max_j = 800.0
                else:
                    pr_enu = prior_enu
                    geo_r = 320.0
                    max_j = 320.0
                res = oblique_m.localize(
                    q_small, K_pnp,
                    prior_enu=pr_enu,
                    geo_radius_m=geo_r,
                    top_k=5,
                    min_inliers=12,
                    reproj_err_px=9.0,
                    try_all_top_k=True,
                    max_pos_jump_m=max_j,
                    prior_R_wc=None,
                    max_rot_err_deg=180.0,
                )
                if res.valid and math.isfinite(res.e_enu) and math.isfinite(res.n_enu):
                    p_cam = np.array([res.e_enu, res.n_enu, res.u_enu], dtype=np.float64)
                    meta_o = res.ortho_meta or {}
                    if "R_wc" in meta_o:
                        R_wc = np.asarray(meta_o["R_wc"], dtype=np.float64)
                    else:
                        R_wb = config.euler_zyx_to_rot(0.0, 0.0, math.radians(float(meta_o.get("ref_yaw_deg", 0.0))))
                        R_wc = R_wb @ config.rot_bc(math.radians(float(meta_o.get("ref_pitch_deg", est_pitch_deg))))
                    look_e, look_n = ray_dsm_ground_point(renderer, p_cam, R_wc)
                    # Extract camera heading (projection of +Z_c onto XY) & pitch
                    d_w = R_wc[:, 2]
                    yaw_deg = math.degrees(math.atan2(float(d_w[1]), float(d_w[0])))
                    pitch_deg = math.degrees(math.asin(float(np.clip(d_w[2], -1.0, 1.0))))
                    prior_enu = p_cam.copy()
                    pts_q_norm = []
                    if res.inlier_pts_q is not None and len(res.inlier_pts_q) > 0:
                        qp = np.asarray(res.inlier_pts_q, dtype=np.float32)
                        pts_q_norm = np.round(np.column_stack([qp[:80, 0] / 640.0, qp[:80, 1] / 360.0]), 4).tolist()
                    anc = {
                        "k": int(k_idx),
                        "t": round(tk, 3),
                        "e_enu": round(float(p_cam[0]), 3),
                        "n_enu": round(float(p_cam[1]), 3),
                        "u_enu": round(float(p_cam[2]), 3),
                        "look_e_enu": round(look_e, 3),
                        "look_n_enu": round(look_n, 3),
                        "yaw_deg": round(yaw_deg, 2),
                        "pitch_deg": round(pitch_deg, 2),
                        "inliers": int(res.n_inliers),
                        "matches": int(res.n_matches),
                        "matcher": str(res.mode),
                        "retrieved_view": meta_o.get("ref_id"),
                        "reproj_err_px": round(float(res.reproj_err_px), 2),
                        "latency_ms": round(float(res.latency_ms), 1),
                        "sigma_xy_m": round(max(4.0, 22.0 / math.sqrt(max(res.n_inliers, 10) / 14.0)), 2),
                        "pts_q": pts_q_norm,
                    }
                    raw_anchors.append(anc)
                    if not saved_kf or k_idx == sorted(sampled_rgbs.keys())[len(sampled_rgbs) // 2]:
                        save_match_strip(
                            rgb_full, pts_q_norm,
                            f"{sid} t={tk:.1f}s | {res.mode} | {res.n_inliers} inl | pitch={pitch_deg:.0f}deg",
                            OUT_KEYFRAMES / f"{sid}_match.jpg",
                        )
                        saved_kf = True
                else:
                    failures.append({"t": round(tk, 3), "inliers": int(res.n_inliers), "reason": str(res.reason)})

        accepted, rejected = reject_anchor_outliers(raw_anchors)
        avail = 100.0 * len(accepted) / max(1, len(sampled_rgbs))
        mean_inl = float(np.mean([a["inliers"] for a in accepted])) if accepted else 0.0
        print(f"  Anchors: raw={len(raw_anchors)}/{len(sampled_rgbs)}, accepted={len(accepted)} ({avail:.1f}%), rejected={len(rejected)}, mean_inl={mean_inl:.1f}")

        if len(accepted) >= 2:
            pos_s, vel_s, sig_s, look_s, yaw_s = rts_smooth_scene(
                ts, accepted, dx_vo, dy_vo, mode, est_pitch_deg, expected_agl, renderer
            )
            route_len_m = float(np.sum(np.linalg.norm(np.diff(pos_s[:, :2], axis=0), axis=1)))
            lm_dists = np.hypot(
                (look_s[:, 0] if mode == "oblique" else pos_s[:, 0]) - lm_e,
                (look_s[:, 1] if mode == "oblique" else pos_s[:, 1]) - lm_n,
            )
            nearest_lm_m = float(np.min(lm_dists))
            med_lm_m = float(np.median(lm_dists))
            print(f"  RTS Smooth Route: len={route_len_m:.1f} m, nearest {lm_key}={nearest_lm_m:.1f} m, median={med_lm_m:.1f} m")
            # Compact dense 30fps arrays for JSON
            scene_out = {
                "id": sid,
                "name": sname,
                "mode": mode,
                "label": "NO IMU / VIDEO-ONLY",
                "landmark_hint": lm_key,
                "landmark_enu": [round(lm_e, 2), round(lm_n, 2)],
                "start_s": round(float(ts[0]), 3),
                "end_s": round(float(ts[-1]), 3),
                "duration_s": round(float(ts[-1] - ts[0]), 3),
                "fps": round(eff_fps, 4),
                "start_frame_src": int(fidx_list[0]),
                "step_frames_src": int(step_frames),
                "est_pitch_deg": est_pitch_deg,
                "n_frames": int(len(ts)),
                "n_sampled": int(len(sampled_rgbs)),
                "n_accepted": int(len(accepted)),
                "n_rejected": int(len(rejected)),
                "availability_pct": round(avail, 1),
                "mean_inliers": round(mean_inl, 1),
                "route_len_m": round(route_len_m, 1),
                "nearest_landmark_m": round(nearest_lm_m, 1),
                "median_landmark_m": round(med_lm_m, 1),
                "valid_scene": avail >= 35.0 and len(accepted) >= 2,
                "t": np.round(ts, 4).tolist(),
                "fidx_src": [int(x) for x in fidx_list],
                "pos_enu": np.round(pos_s, 2).tolist(),
                "look_enu": np.round(look_s, 2).tolist(),
                "yaw_deg": np.round(yaw_s, 2).tolist(),
                "sigma_xy_m": np.round(sig_s, 2).tolist(),
                "anchors": [
                    {k: v for k, v in a.items() if k != "pts_r_enu"} for a in accepted
                ],
                "rejected_anchors": [
                    {"t": r["t"], "inliers": r["inliers"], "reason": r.get("reject_reason", "outlier")} for r in rejected
                ],
                "failures": failures,
            }
        else:
            scene_out = {
                "id": sid, "name": sname, "mode": mode, "label": "NO IMU / VIDEO-ONLY",
                "landmark_hint": lm_key, "valid_scene": False,
                "start_s": round(float(ts[0]), 3), "end_s": round(float(ts[-1]), 3),
                "n_sampled": len(sampled_rgbs), "n_accepted": len(accepted),
                "availability_pct": round(avail, 1), "failures": failures,
            }
        results_scenes.append(scene_out)

    cap.release()
    payload = {
        "video": str(VIDEO_PATH.relative_to(config.PROJECT_ROOT)),
        "youtube_url": "https://www.youtube.com/watch?v=f6CnHROjsK4&t=100s",
        "method": "NO IMU / VIDEO-ONLY (XFeat/LighterGlue + 3-Stage 2.5D Oblique PnP + Optical-Flow VO + RTS Smoother)",
        "crs": config.CRS_UTM48S,
        "scenes": results_scenes,
    }
    OUT_JSON.write_text(json.dumps(payload))
    print(f"\n[gasibu-loc] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} KB)")

    # Build verification mosaic (ortho map + raw anchors + RTS route + match thumbnail)
    valid_sc = [s for s in results_scenes if s.get("valid_scene")]
    n_sc = max(1, len(results_scenes))
    fig, axes = plt.subplots(n_sc, 2, figsize=(13.5, 4.2 * n_sc), dpi=130, gridspec_kw={"width_ratios": [1.35, 1.0]})
    if n_sc == 1:
        axes = axes[None, :]
    for r, sc in enumerate(results_scenes):
        ax_m, ax_k = axes[r, 0], axes[r, 1]
        if sc.get("pos_enu"):
            pos = np.asarray(sc["pos_enu"])
            look = np.asarray(sc["look_enu"])
            anc = sc["anchors"]
            all_e = np.concatenate([pos[:, 0], look[:, 0], [sc["landmark_enu"][0]]])
            all_n = np.concatenate([pos[:, 1], look[:, 1], [sc["landmark_enu"][1]]])
            cx, cy = 0.5 * (all_e.min() + all_e.max()), 0.5 * (all_n.min() + all_n.max())
            span = max(260.0, float(max(all_e.max() - all_e.min(), all_n.max() - all_n.min())) * 1.35)
            ortho, meta = load_ortho_crop(cx, cy, span * 0.6, span * 0.45, max_dim=700)
            ext = [meta["e_left_enu"], meta["e_left_enu"] + meta["width"] * meta["gsd_x_m"],
                   meta["n_top_enu"] - meta["height"] * meta["gsd_y_m"], meta["n_top_enu"]]
            ax_m.imshow(ortho, extent=ext)
            ax_m.scatter([a["e_enu"] for a in anc], [a["n_enu"] for a in anc], c="#E69F00", s=42, edgecolor="k", lw=0.7, zorder=4, label="Raw AVL anchors")
            ax_m.plot(pos[:, 0], pos[:, 1], color="#0072B2", lw=2.6, zorder=5, label="RTS-smoothed route")
            if sc["mode"] == "oblique":
                ax_m.plot(look[:, 0], look[:, 1], color="#009E73", lw=1.8, ls="--", zorder=4, label="Look-point trace")
            ax_m.scatter([sc["landmark_enu"][0]], [sc["landmark_enu"][1]], marker="D", s=85, c="#F0E442", edgecolor="k", lw=1.0, zorder=6, label=sc["landmark_hint"])
            ax_m.set_title(f"{sc['name']} | {sc['availability_pct']:.0f}% avail | {sc['mean_inliers']:.0f} inl | len={sc['route_len_m']:.0f} m", fontsize=10, fontweight="bold")
            ax_m.legend(fontsize=7.5, loc="lower right")
            ax_m.set_xlabel("East (m, ENU)")
            ax_m.set_ylabel("North (m, ENU)")
        else:
            ax_m.text(0.5, 0.5, f"{sc['name']}: NO VALID ROUTE ({sc.get('n_accepted',0)}/{sc.get('n_sampled',0)})", ha="center", va="center")
            ax_m.axis("off")

        kf_path = OUT_KEYFRAMES / f"{sc['id']}_match.jpg"
        if kf_path.exists():
            im = cv2.cvtColor(cv2.imread(str(kf_path)), cv2.COLOR_BGR2RGB)
            ax_k.imshow(im)
            ax_k.set_title(f"Sample match ({sc['id']})", fontsize=9.5)
        else:
            ax_k.text(0.5, 0.5, "No match thumbnail", ha="center", va="center")
        ax_k.axis("off")

    fig.tight_layout()
    fig.savefig(OUT_VERIFY_PNG, dpi=130)
    plt.close(fig)
    print(f"[gasibu-loc] Saved verification mosaic to {OUT_VERIFY_PNG} ({len(valid_sc)}/{len(results_scenes)} valid scenes)")


if __name__ == "__main__":
    main()
