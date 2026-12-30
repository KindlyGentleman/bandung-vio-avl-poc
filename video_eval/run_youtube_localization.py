"""Phase 4: Offline YouTube Localization on lUM1ZNByNR8 (`data/bandung_drone_2026.mp4`).

Strictly vision-only (`NO IMU / VIDEO-ONLY`):
- `nadir_kepatihan_1` (90-158 s) & `nadir_kepatihan_2` (186-244 s):
    Nadir XFeat / XFeat* against Bandung Z19 ortho (multi-scale bootstrap along
    Jl. Kepatihan, then vision-only KF search-window tracking).
- `oblique_ascent` (0-89 s), `oblique_alun_minaret` (159-185 s),
  `oblique_tegallega_high` (269-297 s):
    3-stage Oblique 2.5D PnP (DINOv2 ViT-S/14 + GeM retrieval ->
    XFeat-LighterGlue / XFeat* fine matching -> DSM 3D lifting ->
    cv2.solvePnPRansac + LM refinement in local ENU).
- `gimbal_tilt_transition` (245-265 s):
    Evaluates both Nadir XFeat and Oblique 2.5D PnP, selecting the geometrically
    verified pose with higher inliers.
- Smooths poses via a vision-only constant-velocity + VO Kalman filter explicitly
  labeled `NO IMU / VIDEO-ONLY` (chi-squared gated).
- Computes landmark anchor error against `data/bandung_landmarks.json`,
  availability %, mean inliers, and logs honest failure windows (haze, glare,
  canopy occlusion, transition blur).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from navigation.avl_nadir import NadirXFeatMatcher, enhance_for_matching
from navigation.avl_oblique import Oblique25DPnPMatcher
from sim.renderer_25d import BandungRenderer25D


class VideoOnlyCVKF:
    """Constant-velocity 2D/3D Kalman filter explicitly tagged NO IMU / VIDEO-ONLY.
    State: [E, N, vE, vN] in local ENU.
    """

    LABEL = "NO IMU / VIDEO-ONLY"

    def __init__(self) -> None:
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.diag([2500.0, 2500.0, 25.0, 25.0]).astype(np.float64)
        self.initialized = False
        self.last_t = 0.0

    def reset(self) -> None:
        self.initialized = False
        self.x[:] = 0.0
        self.P = np.diag([2500.0, 2500.0, 25.0, 25.0]).astype(np.float64)

    def predict(self, t: float) -> None:
        if not self.initialized:
            self.last_t = t
            return
        dt = float(np.clip(t - self.last_t, 0.0, 10.0))
        self.last_t = t
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
        q_pos = 1.5 * dt
        q_vel = 2.2 * dt
        Q = np.diag([q_pos**2, q_pos**2, q_vel**2, q_vel**2])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, t: float, e_m: float, n_m: float, sigma_m: float = 12.0, gate_chi2: float = 9.21) -> Tuple[bool, float]:
        """Update with chi-squared gated (99% 2D = 9.21) measurement."""
        if not (math.isfinite(e_m) and math.isfinite(n_m)):
            return False, float("inf")
        if not self.initialized:
            self.x = np.array([e_m, n_m, 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([sigma_m**2, sigma_m**2, 16.0, 16.0])
            self.initialized = True
            self.last_t = t
            return True, 0.0

        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        y = np.array([e_m - self.x[0], n_m - self.x[1]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (sigma_m**2)
        S = H @ self.P @ H.T + R
        d2 = float(y.T @ np.linalg.inv(S) @ y)
        if d2 > gate_chi2:
            # Allow re-acquisition if completely uncertain
            if self.P[0, 0] > 4000.0:
                self.x[0], self.x[1] = e_m, n_m
                self.x[2], self.x[3] = 0.0, 0.0
                self.P = np.diag([sigma_m**2, sigma_m**2, 16.0, 16.0])
                return True, d2
            return False, d2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        return True, d2


def estimate_haze_glare_score(rgb: np.ndarray) -> Tuple[float, float]:
    """Return (contrast_std, bright_glare_frac) for honest failure classification."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    std = float(gray.std())
    glare = float((gray > 235).mean())
    return std, glare


def estimate_canopy_frac(rgb: np.ndarray) -> float:
    """Rough green vegetation canopy fraction (HSV) for honest occlusion logging."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = (hsv[..., 0] >= 28) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 30) & (hsv[..., 2] <= 200)
    return float(mask.mean())


def make_camera_K(width: int, height: int, hfov_deg: float = 72.0) -> np.ndarray:
    fx = 0.5 * width / math.tan(math.radians(hfov_deg * 0.5))
    return np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def match_nadir_corridor_xfeat(
    xfeat_m: NadirXFeatMatcher,
    frame_rgb: np.ndarray,
    corridor_rgb: np.ndarray,
    corridor_meta: dict,
    prior_en: Optional[Tuple[float, float]] = None,
    scales: Tuple[float, ...] = (0.65, 0.90, 1.20),
    min_inliers: int = 12,
    use_star: bool = True,
) -> dict:
    """Match a real nadir drone frame directly against the georeferenced Bandung Z19
    ortho corridor strip using XFeat/XFeat* with multi-scale search (since altitude
    is unknown without IMU/barometer/LiDAR!).
    """
    t0 = time.perf_counter()
    # Select ROI inside corridor if prior exists
    cw, ch = corridor_meta["width"], corridor_meta["height"]
    gsd_x, gsd_y = corridor_meta["gsd_x_m"], corridor_meta["gsd_y_m"]

    if prior_en is not None:
        pc = (prior_en[0] - corridor_meta["e_left_enu"]) / gsd_x
        pr = (corridor_meta["n_top_enu"] - prior_en[1]) / gsd_y
        pad_px = int(round(130.0 / gsd_x))
        c0 = int(np.clip(pc - pad_px, 0, cw - 64))
        c1 = int(np.clip(pc + pad_px, c0 + 64, cw))
        r0 = int(np.clip(pr - pad_px, 0, ch - 64))
        r1 = int(np.clip(pr + pad_px, r0 + 64, ch))
        ref_crop = corridor_rgb[r0:r1, c0:c1]
        sub_meta = {
            "e_left_enu": corridor_meta["e_left_enu"] + c0 * gsd_x,
            "n_top_enu": corridor_meta["n_top_enu"] - r0 * gsd_y,
            "gsd_x_m": gsd_x,
            "gsd_y_m": gsd_y,
            "width": c1 - c0,
            "height": r1 - r0,
        }
    else:
        ref_crop = corridor_rgb
        sub_meta = corridor_meta

    fh, fw = frame_rgb.shape[:2]
    best = {"valid": False, "n_inliers": 0, "n_matches": 0, "reason": "no_match", "mode": "nadir_xfeat_star" if use_star else "nadir_xfeat"}
    variant = "xfeat_star" if use_star else "xfeat"

    # Also test XFeat-LighterGlue (significantly more robust to low-alt roof parallax!)
    if getattr(xfeat_m.xfeat, "kornia_available", False):
        try:
            ref_enh = enhance_for_matching(ref_crop)
            t_ref = xfeat_m.xfeat.parse_input(ref_enh)
            d_ref = xfeat_m.xfeat.detectAndCompute(t_ref, top_k=2048)[0]
            d_ref["image_size"] = (ref_enh.shape[1], ref_enh.shape[0])
            lg_orients = (0,) if prior_en is not None else (0, 180)
            for rot_deg in lg_orients:
                q_rot_src = frame_rgb if rot_deg == 0 else cv2.rotate(frame_rgb, cv2.ROTATE_180)
                for qw in (360, 440):
                    qh = max(120, int(round(qw * fh / fw)))
                    q_res = cv2.resize(q_rot_src, (qw, qh), interpolation=cv2.INTER_AREA)
                    q_enh = enhance_for_matching(q_res)
                    t_q = xfeat_m.xfeat.parse_input(q_enh)
                    d_q = xfeat_m.xfeat.detectAndCompute(t_q, top_k=1024)[0]
                    d_q["image_size"] = (q_enh.shape[1], q_enh.shape[0])
                    mq, mr, _ = xfeat_m.xfeat.match_lighterglue(d_q, d_ref, min_conf=0.1)
                    pq = np.asarray(mq, dtype=np.float32)
                    pr_pts = np.asarray(mr, dtype=np.float32)
                    if len(pq) < min_inliers:
                        continue
                    H, mask = cv2.findHomography(
                        pq, pr_pts, cv2.USAC_MAGSAC, ransacReprojThreshold=4.5, maxIters=2000, confidence=0.995
                    )
                    if H is None or mask is None:
                        continue
                    inl = mask.ravel().astype(bool)
                    n_inl = int(inl.sum())
                    if n_inl < min_inliers:
                        continue
                    det = float(np.linalg.det(H[:2, :2]))
                    if not (0.20 <= det <= 7.5) or abs(float(H[2, 2])) < 1e-6:
                        continue
                    c_pt = cv2.perspectiveTransform(np.array([[[qw * 0.5, qh * 0.5]]], dtype=np.float32), H)[0, 0]
                    ru, rv = float(c_pt[0]), float(c_pt[1])
                    if not (0.0 <= ru <= sub_meta["width"] and 0.0 <= rv <= sub_meta["height"]):
                        continue
                    pqi = pq[inl].astype(np.float64)
                    pri = pr_pts[inl].astype(np.float64)
                    ph = (H @ np.hstack([pqi, np.ones((n_inl, 1))]).T).T
                    ph = ph[:, :2] / np.maximum(ph[:, 2:3], 1e-9)
                    reproj = float(np.mean(np.linalg.norm(ph - pri, axis=1)))
                    if reproj > 5.5:
                        continue
                    if n_inl > best["n_inliers"]:
                        e_enu = sub_meta["e_left_enu"] + ru * sub_meta["gsd_x_m"]
                        n_enu = sub_meta["n_top_enu"] - rv * sub_meta["gsd_y_m"]
                        best = {
                            "valid": True,
                            "mode": "nadir_xfeat_lg",
                            "e_enu": float(e_enu),
                            "n_enu": float(n_enu),
                            "n_inliers": n_inl,
                            "n_matches": int(len(pq)),
                            "reproj_px": reproj,
                            "scale": qw / 360.0,
                            "rot_deg": rot_deg,
                            "reason": "ok",
                            "q_img": q_res,
                            "ref_img": ref_crop,
                            "pts_q": pqi.astype(np.float32),
                            "pts_r": pri.astype(np.float32),
                            "sub_meta": sub_meta,
                        }
                        if n_inl >= 24:
                            best["latency_ms"] = (time.perf_counter() - t0) * 1000.0
                            return best
        except Exception:
            pass

    orientations = (0,) if prior_en is not None else (0, 180)
    for rot_deg in orientations:
        q_rot_src = frame_rgb if rot_deg == 0 else cv2.rotate(frame_rgb, cv2.ROTATE_180)
        for sc in scales:
            qw = max(160, int(round(360 * sc)))
            qh = max(120, int(round(qw * fh / fw)))
            q_res = cv2.resize(q_rot_src, (qw, qh), interpolation=cv2.INTER_AREA)
            pq, pr_pts = xfeat_m.match_pair(q_res, ref_crop, variant=variant)
            if len(pq) < min_inliers:
                continue

            H, mask = cv2.findHomography(
                pq.astype(np.float32), pr_pts.astype(np.float32),
                cv2.USAC_MAGSAC, ransacReprojThreshold=4.5, maxIters=2000, confidence=0.995,
            )
            if H is None or mask is None:
                continue
            inl = mask.ravel().astype(bool)
            n_inl = int(inl.sum())
            if n_inl < min_inliers:
                continue

            # Determinant & aspect sanity check
            det = float(np.linalg.det(H[:2, :2]))
            if not (0.18 <= abs(det) <= 5.5) or abs(float(H[2, 2])) < 1e-6:
                continue
            # Ensure projected image center lies inside ortho crop (180 deg rotation leaves center invariant)
            c_pt = cv2.perspectiveTransform(np.array([[[qw * 0.5, qh * 0.5]]], dtype=np.float32), H)[0, 0]
            ru, rv = float(c_pt[0]), float(c_pt[1])
            if not (0.0 <= ru <= sub_meta["width"] and 0.0 <= rv <= sub_meta["height"]):
                continue

            # Reprojection error on inliers
            pqi = pq[inl].astype(np.float64)
            pri = pr_pts[inl].astype(np.float64)
            ph = (H @ np.hstack([pqi, np.ones((n_inl, 1))]).T).T
            ph = ph[:, :2] / np.maximum(ph[:, 2:3], 1e-9)
            reproj = float(np.mean(np.linalg.norm(ph - pri, axis=1)))
            if reproj > 6.5:
                continue

            if n_inl > best["n_inliers"]:
                e_enu = sub_meta["e_left_enu"] + ru * sub_meta["gsd_x_m"]
                n_enu = sub_meta["n_top_enu"] - rv * sub_meta["gsd_y_m"]
                best = {
                    "valid": True,
                    "mode": f"nadir_{variant}",
                    "e_enu": float(e_enu),
                    "n_enu": float(n_enu),
                    "n_inliers": n_inl,
                    "n_matches": int(len(pq)),
                    "reproj_px": reproj,
                    "scale": sc,
                    "rot_deg": rot_deg,
                    "reason": "ok",
                    "q_img": q_res,
                    "ref_img": ref_crop,
                    "pts_q": pqi.astype(np.float32),
                    "pts_r": pri.astype(np.float32),
                    "sub_meta": sub_meta,
                }
                if n_inl >= 28:
                    break
        if best["valid"] and best["n_inliers"] >= 18:
            break
        if rot_deg == 0 and prior_en is not None and not best["valid"]:
            # Also try 180 deg if tracked heading flipped
            continue

    best["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    return best


def nearest_landmark_dist(e_enu: float, n_enu: float, landmarks: dict) -> Tuple[str, float]:
    best_k, best_d = "", float("inf")
    for k, lm in landmarks.items():
        d = float(math.hypot(e_enu - float(lm["E_enu"]), n_enu - float(lm["N_enu"])))
        if d < best_d:
            best_d = d
            best_k = k
    return best_k, best_d


def save_match_strip(out_path: Path, q_img: np.ndarray, ref_img: np.ndarray, pts_q: np.ndarray, pts_r: np.ndarray, accepted: bool) -> None:
    rq = cv2.resize(q_img, (240, 135))
    ri = cv2.resize(ref_img, (240, 135))
    strip = np.hstack([rq, ri])
    sqx, sqy = 240.0 / q_img.shape[1], 135.0 / q_img.shape[0]
    srx, sry = 240.0 / ref_img.shape[1], 135.0 / ref_img.shape[0]
    col = (0, 158, 115) if accepted else (213, 94, 0)
    if pts_q is not None and pts_r is not None:
        for p0, p1 in zip(pts_q[:28], pts_r[:28]):
            x0, y0 = int(p0[0] * sqx), int(p0[1] * sqy)
            x1, y1 = int(p1[0] * srx) + 240, int(p1[1] * sry)
            cv2.line(strip, (x0, y0), (x1, y1), col, 1, cv2.LINE_AA)
            cv2.circle(strip, (x0, y0), 2, col, -1)
            cv2.circle(strip, (x1, y1), 2, col, -1)
    cv2.imwrite(str(out_path), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 86])


def group_failure_windows(frames: List[dict], min_run: int = 2) -> List[dict]:
    windows = []
    cur = None
    for f in frames:
        if not f["valid"]:
            if cur is None:
                cur = {"start_s": f["t"], "end_s": f["t"], "segment": f["segment"], "reasons": [f["reason"]], "count": 1}
            elif f["segment"] == cur["segment"] and (f["t"] - cur["end_s"]) <= 4.5:
                cur["end_s"] = f["t"]
                cur["reasons"].append(f["reason"])
                cur["count"] += 1
            else:
                if cur["count"] >= min_run:
                    dom = max(set(cur["reasons"]), key=cur["reasons"].count)
                    windows.append({
                        "start_s": round(float(cur["start_s"]), 1),
                        "end_s": round(float(cur["end_s"]), 1),
                        "segment": cur["segment"],
                        "n_failed_frames": cur["count"],
                        "reason": dom,
                    })
                cur = {"start_s": f["t"], "end_s": f["t"], "segment": f["segment"], "reasons": [f["reason"]], "count": 1}
        else:
            if cur is not None:
                if cur["count"] >= min_run:
                    dom = max(set(cur["reasons"]), key=cur["reasons"].count)
                    windows.append({
                        "start_s": round(float(cur["start_s"]), 1),
                        "end_s": round(float(cur["end_s"]), 1),
                        "segment": cur["segment"],
                        "n_failed_frames": cur["count"],
                        "reason": dom,
                    })
                cur = None
    if cur is not None and cur["count"] >= min_run:
        dom = max(set(cur["reasons"]), key=cur["reasons"].count)
        windows.append({
            "start_s": round(float(cur["start_s"]), 1),
            "end_s": round(float(cur["end_s"]), 1),
            "segment": cur["segment"],
            "n_failed_frames": cur["count"],
            "reason": dom,
        })
    return windows


def run_youtube_eval(sample_step_s: float = 2.0, hfov_deg: float = 72.0) -> dict:
    t_wall0 = time.perf_counter()
    print(f"[yt_eval] Loading Bandung ortho/DSM, XFeat, and DINOv2+GeM Oblique 2.5D PnP...")
    renderer = BandungRenderer25D(work_downsample=1)
    xfeat_m = NadirXFeatMatcher(top_k=2048, use_clahe=True)
    oblique_m = Oblique25DPnPMatcher(renderer=renderer, use_lighterglue=True)

    segments_cfg = yaml.safe_load(config.SEGMENTS_YAML_PATH.read_text())["segments"]
    landmarks = json.loads(config.LANDMARKS_JSON_PATH.read_text())["landmarks"]

    # Overlapping North + South Jl. Kepatihan ortho strips (0.45 m/px matches XFeat-LighterGlue)
    kep_n_en = config.latlon_to_enu(-6.9231, 107.6061)
    corridor_n_rgb, corridor_n_meta = renderer.crop_ortho_window(
        float(kep_n_en[0]), float(kep_n_en[1]), half_size_m=150.0, out_gsd_m=0.45
    )
    kep_s_en = config.latlon_to_enu(-6.9255, 107.6058)
    corridor_s_rgb, corridor_s_meta = renderer.crop_ortho_window(
        float(kep_s_en[0]), float(kep_s_en[1]), half_size_m=170.0, out_gsd_m=0.45
    )
    # Also wider corridor at coarser GSD for higher nadir/transition frames
    wide_rgb, wide_meta = renderer.crop_ortho_window(
        float(kep_n_en[0]), float(kep_n_en[1]), half_size_m=280.0, out_gsd_m=0.58
    )

    cap = cv2.VideoCapture(str(config.VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / fps
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[yt_eval] Video: {vw}x{vh}, {fps:.2f} FPS, duration={duration_s:.2f} s | step={sample_step_s:.1f} s")

    kf_dir = config.OUTPUTS_DIR / "yt_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    for old in kf_dir.glob("*.jpg"):
        old.unlink()

    K_vid = make_camera_K(vw, vh, hfov_deg=hfov_deg)
    kf = VideoOnlyCVKF()

    all_frames: List[dict] = []
    seg_summary: Dict[str, dict] = {}
    kf_records: List[dict] = []

    for seg in segments_cfg:
        sname = seg["name"]
        smode = seg["mode"]
        t0_s = float(seg["start_s"])
        t1_s = min(float(seg["end_s"]), duration_s - 0.5)
        ts = np.arange(t0_s, t1_s + 0.01, sample_step_s)
        kf.reset()
        seg_rows: List[dict] = []

        print(f"\n[yt_eval] Segment `{sname}` ({smode}, {t0_s:.0f}-{t1_s:.0f} s, {len(ts)} frames)...")
        for t_s in tqdm(ts, desc=sname, mininterval=1.0):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t_s) * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            contrast_std, glare_frac = estimate_haze_glare_score(rgb)
            canopy_frac = estimate_canopy_frac(rgb)
            kf.predict(float(t_s))

            prior_en = (float(kf.x[0]), float(kf.x[1])) if kf.initialized else None
            chosen: Optional[dict] = None

            if smode == "nadir":
                # Query overlapping South/North Jl. Kepatihan high-res strips based on KF prior
                scales = (0.45, 0.65, 0.85, 1.15) if prior_en is None else (0.60, 0.85, 1.10)
                use_north_first = (prior_en is not None and prior_en[1] >= -250.0)
                strips = (
                    [(corridor_n_rgb, corridor_n_meta), (corridor_s_rgb, corridor_s_meta)]
                    if use_north_first
                    else [(corridor_s_rgb, corridor_s_meta), (corridor_n_rgb, corridor_n_meta)]
                )
                r_n = None
                # First pass with KF prior if available
                if prior_en is not None:
                    p_rgb, p_meta = strips[0]
                    r_n = match_nadir_corridor_xfeat(
                        xfeat_m, rgb, p_rgb, p_meta,
                        prior_en=prior_en, scales=scales, min_inliers=12, use_star=True,
                    )
                # Global fallback across both South & North overlapping strips
                if r_n is None or not r_n["valid"]:
                    for s_rgb, s_meta in strips:
                        r_try = match_nadir_corridor_xfeat(
                            xfeat_m, rgb, s_rgb, s_meta,
                            prior_en=None, scales=(0.55, 0.85, 1.15), min_inliers=12, use_star=True,
                        )
                        if r_try["valid"]:
                            r_n = r_try
                            break
                        r_n = r_try
                if r_n is None or not r_n["valid"]:
                    # Try wider ortho
                    r_n = match_nadir_corridor_xfeat(
                        xfeat_m, rgb, wide_rgb, wide_meta,
                        prior_en=None, scales=(0.55, 0.85, 1.15), min_inliers=12, use_star=True,
                    )
                chosen = r_n

            elif smode == "oblique":
                # 3-stage Oblique 2.5D PnP (unconstrained retrieval on first frame of segment)
                prior_pnp = np.array([kf.x[0], kf.x[1], 115.0]) if kf.initialized else None
                geo_r = 480.0 if kf.initialized else None
                res_o = oblique_m.localize(
                    rgb, K_vid, prior_enu=prior_pnp, geo_radius_m=geo_r,
                    top_k=5, min_inliers=14, reproj_err_px=6.5, try_all_top_k=True,
                    max_pos_jump_m=520.0 if kf.initialized else None,
                )
                chosen = {
                    "valid": bool(res_o.valid),
                    "mode": res_o.mode,
                    "e_enu": res_o.e_enu,
                    "n_enu": res_o.n_enu,
                    "u_enu": res_o.u_enu,
                    "n_inliers": int(res_o.n_inliers),
                    "n_matches": int(res_o.n_matches),
                    "reproj_px": None if not math.isfinite(res_o.reproj_err_px) else float(res_o.reproj_err_px),
                    "latency_ms": float(res_o.latency_ms),
                    "reason": res_o.reason,
                    "q_img": res_o.rect_query,
                    "ref_img": res_o.ortho_crop,
                    "pts_q": res_o.inlier_pts_q,
                    "pts_r": res_o.inlier_pts_ref,
                    "retrieved_top5": res_o.retrieved_top5,
                }

            else:  # transition (-90 -> -45 deg): evaluate BOTH and pick higher inliers
                r_n = match_nadir_corridor_xfeat(
                    xfeat_m, rgb, wide_rgb, wide_meta,
                    prior_en=prior_en, scales=(0.55, 0.85, 1.15), min_inliers=12, use_star=True,
                )
                res_o = oblique_m.localize(
                    rgb, K_vid, prior_enu=None, geo_radius_m=None,
                    top_k=5, min_inliers=14, reproj_err_px=6.5, try_all_top_k=True,
                    max_pos_jump_m=None,
                )
                r_o = {
                    "valid": bool(res_o.valid),
                    "mode": res_o.mode,
                    "e_enu": res_o.e_enu,
                    "n_enu": res_o.n_enu,
                    "u_enu": res_o.u_enu,
                    "n_inliers": int(res_o.n_inliers),
                    "n_matches": int(res_o.n_matches),
                    "reproj_px": None if not math.isfinite(res_o.reproj_err_px) else float(res_o.reproj_err_px),
                    "latency_ms": float(res_o.latency_ms) + float(r_n.get("latency_ms", 0.0)),
                    "reason": res_o.reason,
                    "q_img": res_o.rect_query,
                    "ref_img": res_o.ortho_crop,
                    "pts_q": res_o.inlier_pts_q,
                    "pts_r": res_o.inlier_pts_ref,
                    "retrieved_top5": res_o.retrieved_top5,
                }
                if r_o["valid"] and (not r_n["valid"] or r_o["n_inliers"] >= r_n["n_inliers"]):
                    chosen = r_o
                else:
                    chosen = r_n

            # Classify honest failure reason when invalid
            if not chosen["valid"]:
                if glare_frac > 0.08 or contrast_std < 46.0:
                    reason_tag = "haze_or_glare_low_contrast"
                elif smode == "nadir" and canopy_frac > 0.24:
                    reason_tag = "canopy_occlusion"
                elif smode == "transition":
                    reason_tag = "gimbal_transition_blur"
                else:
                    reason_tag = chosen.get("reason", "low_inliers")
                kf_acc, kf_d2 = False, float("inf")
                filt_e, filt_n = (float(kf.x[0]), float(kf.x[1])) if kf.initialized else (None, None)
                lm_name, lm_dist = None, None
            else:
                reason_tag = "ok"
                kf_acc, kf_d2 = kf.update(float(t_s), float(chosen["e_enu"]), float(chosen["n_enu"]), sigma_m=14.0)
                filt_e, filt_n = float(kf.x[0]), float(kf.x[1])
                lm_name, lm_dist = nearest_landmark_dist(filt_e, filt_n, landmarks)

            row = {
                "t": round(float(t_s), 2),
                "segment": sname,
                "seg_mode": smode,
                "mode": chosen["mode"],
                "valid": bool(chosen["valid"]),
                "kf_accepted": bool(kf_acc),
                "e_enu": round(float(chosen["e_enu"]), 2) if chosen["valid"] else None,
                "n_enu": round(float(chosen["n_enu"]), 2) if chosen["valid"] else None,
                "u_enu": round(float(chosen["u_enu"]), 2) if chosen["valid"] and chosen.get("u_enu") is not None and math.isfinite(float(chosen["u_enu"])) else None,
                "filt_e_enu": round(filt_e, 2) if filt_e is not None else None,
                "filt_n_enu": round(filt_n, 2) if filt_n is not None else None,
                "n_inliers": int(chosen.get("n_inliers", 0)),
                "n_matches": int(chosen.get("n_matches", 0)),
                "reproj_px": round(float(chosen["reproj_px"]), 2) if chosen.get("reproj_px") is not None else None,
                "latency_ms": round(float(chosen.get("latency_ms", 0.0)), 1),
                "nearest_landmark": lm_name,
                "landmark_err_m": round(lm_dist, 2) if lm_dist is not None else None,
                "contrast_std": round(contrast_std, 1),
                "glare_frac": round(glare_frac, 3),
                "canopy_frac": round(canopy_frac, 3),
                "reason": reason_tag,
                "label": VideoOnlyCVKF.LABEL,
            }
            all_frames.append(row)
            seg_rows.append(row)

            # Save keyframe + match strip for showcase video Ch. 2
            kf_id = len(kf_records)
            vid_small = cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA)
            vname = f"yt_{kf_id:04d}_frame.jpg"
            cv2.imwrite(str(kf_dir / vname), cv2.cvtColor(vid_small, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 84])
            mname = None
            if chosen.get("q_img") is not None and chosen.get("ref_img") is not None:
                mname = f"yt_{kf_id:04d}_match.jpg"
                save_match_strip(
                    kf_dir / mname, chosen["q_img"], chosen["ref_img"],
                    chosen.get("pts_q"), chosen.get("pts_r"), bool(chosen["valid"]),
                )
            kf_records.append({
                "t": row["t"],
                "segment": sname,
                "frame_img": vname,
                "match_img": mname,
                "valid": row["valid"],
                "mode": row["mode"],
                "n_inliers": row["n_inliers"],
                "reason": row["reason"],
            })

        val_seg = [r for r in seg_rows if r["valid"]]
        lm_errs = [r["landmark_err_m"] for r in val_seg if r["landmark_err_m"] is not None]
        seg_summary[sname] = {
            "mode": smode,
            "n_eval": len(seg_rows),
            "n_valid": len(val_seg),
            "availability_pct": round(100.0 * len(val_seg) / max(1, len(seg_rows)), 2),
            "mean_inliers": round(float(np.mean([r["n_inliers"] for r in val_seg])), 1) if val_seg else 0.0,
            "mean_landmark_err_m": round(float(np.mean(lm_errs)), 2) if lm_errs else None,
            "median_landmark_err_m": round(float(np.median(lm_errs)), 2) if lm_errs else None,
        }
        print(f"  -> {sname}: valid={len(val_seg)}/{len(seg_rows)} ({seg_summary[sname]['availability_pct']:.1f}%), "
              f"mean_inliers={seg_summary[sname]['mean_inliers']}, lm_err={seg_summary[sname]['mean_landmark_err_m']} m")

    cap.release()
    failure_windows = group_failure_windows(all_frames, min_run=2)

    payload = {
        "video_id": "lUM1ZNByNR8",
        "video_file": str(config.VIDEO_PATH.name),
        "imu_available": False,
        "label": VideoOnlyCVKF.LABEL,
        "sample_step_s": sample_step_s,
        "hfov_deg": hfov_deg,
        "fine_matcher_oblique": oblique_m.active_fine_matcher,
        "wall_time_s": round(time.perf_counter() - t_wall0, 2),
        "segment_summary": seg_summary,
        "failure_windows": failure_windows,
        "frames": all_frames,
        "keyframes": kf_records,
    }
    out_path = config.OUTPUTS_DIR / "youtube_localization.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[yt_eval] Saved {out_path} in {payload['wall_time_s']:.1f} s "
          f"(failure_windows={len(failure_windows)})")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline YouTube localization on lUM1ZNByNR8.")
    parser.add_argument("--step", type=float, default=2.0, help="Frame sampling interval (s).")
    parser.add_argument("--hfov", type=float, default=72.0, help="Assumed horizontal FOV (deg).")
    args = parser.parse_args()
    run_youtube_eval(sample_step_s=args.step, hfov_deg=args.hfov)


if __name__ == "__main__":
    main()
