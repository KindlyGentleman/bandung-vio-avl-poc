"""Zero-Fluff, Map-Hero IEEE Landscape Showcase Video — XFeat-Only + 3-Way ESKF (1920x1080, 30 FPS).

Outputs: `outputs/bandung_vio_avl_poc.mp4`
  - Pure **XFeat (`XFeat / XFeat* + LighterGlue`)** + **2.5D Render-and-Compare** (no SIFT clutter!)
  - Unobstructed Hero Map (60% width) showing **3-way ESKF** on BOTH Sim AND Real Video:
      * Reference / Ground Truth (dashed black)
      * GPS-Aided ESKF (green — 1 Hz GNSS ref. in Sim; motion-derived 1 Hz Mockup GPS in Real)
      * VIO+AVL XFeat ESKF (bold blue + 2σ ellipse + heading arrow, GPS-Denied)
      * VIO-Only ESKF (vermilion + heading arrow, GPS-Denied drifting baseline)
  - Live cross-panel **cyan XFeat match lines** connecting onboard pixels to exact satellite map coords
  - Real ORB keypoints + moving VIO optical-flow arrows + live circular `VIO` dial
  - 6 continuous 30 FPS real scenes across BOTH `lUM1ZNByNR8` and `f6CnHROjsK4`, hard-cut per scene
  - Honest `Mockup IMU (200 Hz, motion-derived)` & `GPS: DENIED (Mockup Ref.)` labeling on real video
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_pipeline.build_gasibu_region import GASIBU_LANDMARKS_PATH
from viz.zero_fluff_common import (
    BG_PAPER,
    BORDER,
    C_BLACK,
    C_BLUE,
    C_CYAN,
    C_GREEN,
    C_INFO_BG,
    C_OK_BG,
    C_ORANGE,
    C_VERM,
    C_WARN_BG,
    C_WHITE,
    C_YELLOW,
    ORBFeatureFlowTracker,
    PANEL_BG,
    TEXT_DARK,
    TEXT_MUTED,
    aa_cased_polyline,
    aa_dashed_polyline,
    build_sim_time_knots,
    crop_cover_rgb,
    crop_cover_rgb_and_pts,
    draw_badge_rect,
    draw_corner_pill,
    draw_cov_ellipse,
    draw_cross_panel_match_lines,
    draw_diamond,
    draw_live_keypoints,
    draw_map_heading_arrow,
    draw_oblique_fov_wedge,
    draw_onboard_micro_key,
    draw_orb_and_vio_arrows,
    draw_scale_bar_and_north,
    draw_sparkline,
    enu_to_px,
    find_nearest_anchor_pts,
    load_ortho_basemap,
    load_serif_font,
    load_smooth_sim_index,
    strip_letterbox_and_remap_pts,
)

W_OUT, H_OUT, FPS = 1920, 1080, 30
PAD, GUT = 16, 14
LX, LW = PAD, 720
CAM_Y, CAM_H = PAD, 496
COND_Y, COND_H = CAM_Y + CAM_H + GUT, 224
LOC_Y, LOC_H = COND_Y + COND_H + GUT, H_OUT - PAD - (COND_Y + COND_H + GUT)  # 314
MX, MY = LX + LW + GUT, PAD
MW, MH = W_OUT - PAD - MX, H_OUT - 2 * PAD  # 1154 x 1048

F = {
    "lbl": load_serif_font(12, bold=True),
    "val": load_serif_font(19, bold=True),
    "val_big": load_serif_font(25, bold=True),
    "small": load_serif_font(12, bold=False),
    "small_b": load_serif_font(12, bold=True),
    "tiny": load_serif_font(11, bold=False),
    "tiny_b": load_serif_font(11, bold=True),
}


def _nearest_match_tick(match_ticks: List[dict], sim_t: float, max_dt: float = 0.70) -> Optional[dict]:
    if not match_ticks:
        return None
    best = min(match_ticks, key=lambda m: abs(m["t"] - sim_t))
    return best if abs(best["t"] - sim_t) <= max_dt else None


def render_sim_frame(
    sim_t: float,
    sim: dict,
    events: List[dict],
    match_ticks: List[dict],
    smooth_ts: np.ndarray,
    smooth_recs: List[dict],
    smooth_dir: Path,
    frame_cache: Dict[str, np.ndarray],
    flow_tracker: ORBFeatureFlowTracker,
    map_bg: np.ndarray,
    ext: Tuple[float, float, float, float],
    landmarks: dict,
    sim_max_t: float,
) -> np.ndarray:
    ts = sim["t"]
    si = int(np.clip(np.searchsorted(ts, sim_t), 0, len(ts) - 1))
    gt_p, gps_p, vio_p, fused_p = sim["gt_p"], sim["gps_p"], sim["vio_p"], sim["fused_p"]
    fused_cov = sim["fused_cov_xy"]
    gps_denied = bool(sim["gps_denied"][si])
    lidar_valid = bool(sim["lidar_valid"][si])
    lidar_m = float(sim["lidar_m"][si])
    agl = float(sim["agl_true"][si])
    g_deg = float(sim["gimbal_deg"][si])
    is_oblique = abs(g_deg + 90.0) > 15.0

    err_gps = np.linalg.norm(gps_p[:, :2] - gt_p[:, :2], axis=1)
    err_xf = np.linalg.norm(fused_p[:, :2] - gt_p[:, :2], axis=1)
    err_vio = np.linalg.norm(vio_p[:, :2] - gt_p[:, :2], axis=1)
    rmse_gps = float(np.sqrt(np.mean(err_gps[: si + 1] ** 2)))
    rmse_xf = float(np.sqrt(np.mean(err_xf[: si + 1] ** 2)))
    rmse_vio = float(np.sqrt(np.mean(err_vio[: si + 1] ** 2)))

    ev = next((e for e in reversed(events) if e["t"] <= sim_t + 0.05), None)
    mt = _nearest_match_tick(match_ticks, sim_t, max_dt=0.70)
    xf_pairs = mt["xfeat"]["pairs"] if (mt and mt["xfeat"]["valid"]) else []

    oi = int(np.clip(np.argmin(np.abs(smooth_ts - sim_t)), 0, len(smooth_recs) - 1))
    fname = smooth_recs[oi]["file"]
    if fname not in frame_cache:
        bgr = cv2.imread(str(smooth_dir / fname))
        frame_cache[fname] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if len(frame_cache) > 80:
            frame_cache.pop(next(iter(frame_cache)))
    cam_rgb = crop_cover_rgb(frame_cache[fname], LW, CAM_H)
    orb_pts, flow_p0, flow_p1, ego_vec = flow_tracker.update(cam_rgb, source_key=fname)
    cam_rgb = draw_orb_and_vio_arrows(cam_rgb, orb_pts, flow_p0, flow_p1, ego_vec, arrow_gain=1.5, show_ego_dial=True)

    mc = map_bg.copy()
    for _, lm_info in landmarks.items():
        le = float(lm_info.get("e_enu", lm_info.get("E_enu", 0.0)))
        ln = float(lm_info.get("n_enu", lm_info.get("N_enu", 0.0)))
        px, py = enu_to_px(le, ln, ext, MW, MH)
        if 8 <= px < MW - 8 and 8 <= py < MH - 8:
            draw_diamond(mc, px, py, r=7)

    if ev is not None and abs(ev["t"] - sim_t) < 0.7 and not is_oblique and ev.get("search_radius_m"):
        sr = float(ev["search_radius_m"])
        ce, cn = float(fused_p[si, 0]), float(fused_p[si, 1])
        cv2.rectangle(mc, enu_to_px(ce - sr, cn + sr, ext, MW, MH), enu_to_px(ce + sr, cn - sr, ext, MW, MH), C_ORANGE, 2, cv2.LINE_AA)

    _, _, yaw_rad = config.rot_to_euler_zyx(config.quat_to_rot(sim["gt_q"][si]))
    if is_oblique:
        look_dist = min(420.0, agl / math.tan(math.radians(max(18.0, abs(g_deg)))))
        draw_oblique_fov_wedge(
            mc, float(gt_p[si, 0]), float(gt_p[si, 1]),
            float(gt_p[si, 0]) + look_dist * math.cos(yaw_rad),
            float(gt_p[si, 1]) + look_dist * math.sin(yaw_rad),
            ext, MW, MH, half_fov_deg=28.0, color=C_ORANGE, label_deg=f"{g_deg:.0f}° FOV",
        )

    if si >= 1:
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in vio_p[: si + 1]]), C_VERM, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in gps_p[: si + 1]]), C_GREEN, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in fused_p[: si + 1]]), C_BLUE, thickness=4, case_pad=2)
        aa_dashed_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in gt_p[: si + 1]]), C_BLACK, thickness=2, dash=8, gap=6)

    draw_cov_ellipse(mc, float(fused_p[si, 0]), float(fused_p[si, 1]), fused_cov[si], ext, MW, MH, color=C_BLUE, n_sigma=2.0)

    if si >= 2:
        for p_arr, col, ln_px in ((vio_p, C_VERM, 24), (fused_p, C_BLUE, 28)):
            dv = p_arr[si, :2] - p_arr[max(0, si - 4), :2]
            if float(np.linalg.norm(dv)) > 0.4:
                px_a, py_a = enu_to_px(float(p_arr[si, 0]), float(p_arr[si, 1]), ext, MW, MH)
                draw_map_heading_arrow(mc, px_a, py_a, math.atan2(float(dv[1]), float(dv[0])), col, length_px=ln_px)

    for p_arr, col, r in ((vio_p[si], C_VERM, 6), (gps_p[si], C_GREEN, 6), (fused_p[si], C_BLUE, 8)):
        px, py = enu_to_px(float(p_arr[0]), float(p_arr[1]), ext, MW, MH)
        cv2.circle(mc, (px, py), r + 2, C_WHITE, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, col, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, C_BLACK, 1, cv2.LINE_AA)

    canvas = np.full((H_OUT, W_OUT, 3), BG_PAPER, dtype=np.uint8)
    canvas[CAM_Y : CAM_Y + CAM_H, LX : LX + LW] = cam_rgb
    canvas[MY : MY + MH, MX : MX + MW] = mc

    if xf_pairs:
        draw_cross_panel_match_lines(canvas, xf_pairs, (LX, CAM_Y, LW, CAM_H), (MX, MY, MW, MH), ext, C_CYAN, max_lines=10, alpha=0.52, thickness=1)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.rectangle([LX, CAM_Y, LX + LW, CAM_Y + CAM_H], outline=BORDER, width=1)
    draw.rectangle([MX, MY, MX + MW, MY + MH], outline=BORDER, width=1)

    gim_lbl = f"ONBOARD · {g_deg:.0f}° OBLIQUE" if is_oblique else f"ONBOARD · {g_deg:.0f}° NADIR"
    draw_corner_pill(draw, LX + 12, CAM_Y + 12, gim_lbl, F["small_b"], accent=C_ORANGE if is_oblique else C_BLUE)
    draw_onboard_micro_key(draw, LX + LW - 12, CAM_Y + 12, F["tiny"], show_avl=bool(xf_pairs))
    draw_corner_pill(draw, LX + 12, CAM_Y + CAM_H - 38, f"t = {sim_t:5.1f} s  |  AGL {agl:5.1f} m  |  Bandung Sim", F["small"], accent=C_BLACK)

    for _, lm_info in landmarks.items():
        le = float(lm_info.get("e_enu", lm_info.get("E_enu", 0.0)))
        ln = float(lm_info.get("n_enu", lm_info.get("N_enu", 0.0)))
        px, py = enu_to_px(le, ln, ext, MW, MH)
        if 20 <= px < MW - 120 and 20 <= py < MH - 25:
            short_nm = str(lm_info["name"]).replace(" Shopping Centre", "").replace(" Bandung", "")
            tx, ty = MX + px + 11, MY + py - 8
            draw.rectangle([tx - 3, ty - 1, tx + len(short_nm) * 7 + 8, ty + 16], fill=(255, 255, 255), outline=BORDER, width=1)
            draw.text((tx + 2, ty), short_nm, fill=TEXT_DARK, font=F["tiny"])

    draw_scale_bar_and_north(draw, ext, MX, MY, MW, MH, F["small"], F["small_b"])

    leg_w, leg_h = 266, 128
    lx0, ly0 = MX + MW - leg_w - 16, MY + MH - leg_h - 16
    draw.rectangle([lx0, ly0, lx0 + leg_w, ly0 + leg_h], fill=(255, 255, 255), outline=BORDER, width=1)
    for ri, (col, txt, dashed) in enumerate([
        (C_BLACK, "Ground Truth", True),
        (C_GREEN, "GPS-Aided (1 Hz GNSS)", False),
        (C_BLUE, "XFeat VIO+AVL (No GPS) + 2σ", False),
        (C_VERM, "VIO-Only (No GPS)", False),
        (C_CYAN, "XFeat Match Lines", False),
    ]):
        ry = ly0 + 14 + ri * 22
        if dashed:
            for dx in range(0, 24, 8):
                draw.line([(lx0 + 12 + dx, ry + 5), (lx0 + 17 + dx, ry + 5)], fill=col, width=2)
        else:
            draw.line([(lx0 + 12, ry + 5), (lx0 + 36, ry + 5)], fill=col, width=3 if ri < 4 else 2)
        draw.text((lx0 + 44, ry - 2), txt, fill=TEXT_DARK, font=F["tiny"])

    draw.rectangle([LX, COND_Y, LX + LW, COND_Y + COND_H], fill=PANEL_BG, outline=BORDER, width=1)
    cw2, ch2 = (LW - 36) // 2, (COND_H - 36) // 2
    draw_badge_rect(draw, LX + 12, COND_Y + 12, LX + 12 + cw2, COND_Y + 12 + ch2,
                    C_WARN_BG if gps_denied else C_OK_BG, C_VERM if gps_denied else C_GREEN,
                    "GPS STATUS", "DENIED" if gps_denied else "ACTIVE (1 Hz)", C_VERM if gps_denied else C_GREEN,
                    F["lbl"], F["val"], sub="Cut at t = 3.0 s" if gps_denied else "GNSS ref. locked", f_sub=F["tiny"])
    lid_txt = f"{lidar_m:.1f} m  (OK)" if lidar_valid else "NaN (>40 m cap)"
    draw_badge_rect(draw, LX + 24 + cw2, COND_Y + 12, LX + LW - 12, COND_Y + 12 + ch2,
                    C_INFO_BG if not lidar_valid else C_OK_BG, C_BLUE if not lidar_valid else C_GREEN,
                    "LIDAR / ALTITUDE", lid_txt, C_VERM if not lidar_valid else C_GREEN,
                    F["lbl"], F["val"], sub="Baro-anchored GSD + AVL" if not lidar_valid else "Low-alt VO + Opt. Flow", f_sub=F["tiny"])
    mode_str = "Oblique 2.5D RC" if is_oblique else ("Nadir XFeat" if not lidar_valid else "Low-Alt VIO")
    draw_badge_rect(draw, LX + 12, COND_Y + 24 + ch2, LX + 12 + cw2, COND_Y + COND_H - 12,
                    (254, 246, 229) if is_oblique else PANEL_BG, C_ORANGE if is_oblique else BORDER,
                    "GIMBAL & REGIME", f"{g_deg:.0f}° · {mode_str}", TEXT_DARK,
                    F["lbl"], load_serif_font(17, bold=True),
                    sub="DINOv2 + Render-and-Compare" if is_oblique else "Pre-aligned ortho homography", f_sub=F["tiny"])
    if ev is not None and abs(ev["t"] - sim_t) < 2.0:
        acc = bool(ev.get("accepted", False))
        inl = int(ev.get("n_inliers", 0))
        d2 = ev.get("d2")
        d2_s = f"χ²={d2:.2f}" if (d2 is not None and math.isfinite(d2)) else "no fix"
        avl_val = f"{'LOCKED' if acc else 'REJECT'} · {inl} inl"
        avl_col = C_BLUE if acc else C_VERM
        avl_sub = f"{d2_s}  |  {str(ev.get('mode', '')).replace('_', ' ')}"
    else:
        avl_val, avl_col, avl_sub = "VIO TRACKING", TEXT_MUTED, "200 Hz IMU + 15-state ESKF"
    draw_badge_rect(draw, LX + 24 + cw2, COND_Y + 24 + ch2, LX + LW - 12, COND_Y + COND_H - 12,
                    PANEL_BG, BORDER, "XFEAT / χ² GATE", avl_val, avl_col, F["lbl"], F["val"], sub=avl_sub, f_sub=F["tiny"])

    draw.rectangle([LX, LOC_Y, LX + LW, LOC_Y + LOC_H], fill=PANEL_BG, outline=BORDER, width=1)
    tw3 = (LW - 40) // 3
    for i, (ttl, val, sub, col, bg) in enumerate([
        ("GPS-AIDED (REF)", f"{err_gps[si]:.2f} m", f"RMSE {rmse_gps:.2f} m", C_GREEN, C_OK_BG),
        ("XFEAT (NO GPS)", f"{err_xf[si]:.2f} m", f"RMSE {rmse_xf:.2f} m", C_BLUE, C_INFO_BG),
        ("VIO-ONLY (NO GPS)", f"{err_vio[si]:.1f} m", f"RMSE {rmse_vio:.1f} m", C_VERM, C_WARN_BG),
    ]):
        cx0 = LX + 12 + i * (tw3 + 8)
        draw_badge_rect(draw, cx0, LOC_Y + 12, cx0 + tw3, LOC_Y + 102, bg, col, ttl, val, col, F["tiny_b"], F["val_big"], sub=sub, f_sub=F["small"])

    y_cap = max(25.0, float(np.max(err_vio[: si + 1])) * 1.15)
    draw_sparkline(
        draw, LX + 12, LOC_Y + 114, LW - 24, LOC_H - 126, ts,
        [(err_vio, C_VERM, ""), (err_gps, C_GREEN, ""), (err_xf, C_BLUE, "")],
        sim_t, sim_max_t, y_cap,
        vlines=[(3.0, C_VERM, "GPS Off"), (25.0, C_BLUE, "LiDAR>40m"), (55.0, C_ORANGE, "−45°")],
        font_tiny=F["tiny"], y_unit="m",
    )
    return np.asarray(img, dtype=np.uint8)


def render_real_frame(
    rgb_full: np.ndarray,
    k_idx: int,
    scene: dict,
    scene_num: int,
    n_scenes: int,
    flow_tracker: ORBFeatureFlowTracker,
    map_bg: np.ndarray,
    ext: Tuple[float, float, float, float],
    landmarks: dict,
) -> np.ndarray:
    ts = scene["t"]
    t_cur = float(ts[k_idx])
    ref_p = np.asarray(scene["ref_p_enu"], dtype=np.float64)
    gps_p = np.asarray(scene["gps_p_enu"], dtype=np.float64)
    xf_p = np.asarray(scene["xfeat_p_enu"], dtype=np.float64)
    vio_p = np.asarray(scene["vio_p_enu"], dtype=np.float64)
    sig_xf = scene["xfeat_sigma_xy_m"]
    look_xf = np.asarray(scene["look_enu"], dtype=np.float64)
    gd_flag = bool(scene["gps_denied"][k_idx])
    acc_norm = float(scene["imu_accel_mps2"][k_idx])
    gyr_deg = float(scene["imu_gyro_deg_s"][k_idx])
    is_oblique = scene["mode"] == "oblique"
    crop_y = int(scene.get("crop_y", 0))

    err_gps = np.linalg.norm(gps_p[:, :2] - ref_p[:, :2], axis=1)
    err_xf = np.linalg.norm(xf_p[:, :2] - ref_p[:, :2], axis=1)
    err_vio = np.linalg.norm(vio_p[:, :2] - ref_p[:, :2], axis=1)
    rmse_gps = float(np.sqrt(np.mean(err_gps[: k_idx + 1] ** 2)))
    rmse_xf = float(np.sqrt(np.mean(err_xf[: k_idx + 1] ** 2)))
    rmse_vio = float(np.sqrt(np.mean(err_vio[: k_idx + 1] ** 2)))

    anchors = scene.get("anchors", [])
    pts_xf, near_xf = find_nearest_anchor_pts(anchors, t_cur, max_dt=0.75)
    xf_pairs = near_xf.get("pairs", []) if (near_xf and abs(near_xf["t"] - t_cur) <= 0.75) else []

    h_raw = rgb_full.shape[0]
    rgb_clean = rgb_full[crop_y : h_raw - crop_y, :] if crop_y > 0 else rgb_full
    if crop_y > 0:
        _, pts_xf = strip_letterbox_and_remap_pts(rgb_full, pts_xf, crop_y=crop_y)
        nh_c = h_raw - 2 * crop_y
        xf_pairs = [[p[0], (p[1] * h_raw - crop_y) / nh_c, p[2], p[3]] for p in xf_pairs if 0 <= p[1] * h_raw - crop_y <= nh_c]

    cam_rgb, pts_xf_m = crop_cover_rgb_and_pts(rgb_clean, LW, CAM_H, pts_xf)
    h_c, w_c = rgb_clean.shape[:2]
    src_ar, dst_ar = w_c / h_c, LW / CAM_H
    x0_c = (w_c - int(round(h_c * dst_ar))) // 2 if src_ar > dst_ar else 0
    cw_c = int(round(h_c * dst_ar)) if src_ar > dst_ar else w_c
    y0_c = (h_c - int(round(w_c / dst_ar))) // 2 if src_ar < dst_ar else 0
    ch_c = int(round(w_c / dst_ar)) if src_ar < dst_ar else h_c
    xf_pairs_m = [[(p[0] * w_c - x0_c) / cw_c, (p[1] * h_c - y0_c) / ch_c, p[2], p[3]]
                  for p in xf_pairs if 0.0 <= (p[0] * w_c - x0_c) / cw_c <= 1.0 and 0.0 <= (p[1] * h_c - y0_c) / ch_c <= 1.0]

    orb_pts, flow_p0, flow_p1, ego_vec = flow_tracker.update(cam_rgb, source_key=f"{scene['id']}_{k_idx}")
    cam_rgb = draw_orb_and_vio_arrows(cam_rgb, orb_pts, flow_p0, flow_p1, ego_vec, arrow_gain=2.0, show_ego_dial=True)
    if pts_xf_m:
        cam_rgb = draw_live_keypoints(cam_rgb, pts_xf_m, color=(0, 215, 145))

    mc = map_bg.copy()
    for _, lm_info in landmarks.items():
        le = float(lm_info.get("e_enu", lm_info.get("E_enu", 0.0)))
        ln = float(lm_info.get("n_enu", lm_info.get("N_enu", 0.0)))
        px, py = enu_to_px(le, ln, ext, MW, MH)
        if 8 <= px < MW - 8 and 8 <= py < MH - 8:
            draw_diamond(mc, px, py, r=8)

    if is_oblique:
        draw_oblique_fov_wedge(
            mc, float(xf_p[k_idx, 0]), float(xf_p[k_idx, 1]),
            float(look_xf[k_idx, 0]), float(look_xf[k_idx, 1]),
            ext, MW, MH, half_fov_deg=25.0, color=C_ORANGE,
            label_deg=f"{scene.get('est_pitch_deg', -45):.0f}° FOV",
        )

    if k_idx >= 1:
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in vio_p[: k_idx + 1]]), C_VERM, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in gps_p[: k_idx + 1]]), C_GREEN, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in xf_p[: k_idx + 1]]), C_BLUE, thickness=5, case_pad=3)
        aa_dashed_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, MW, MH) for p in ref_p[: k_idx + 1]]), C_BLACK, thickness=2, dash=8, gap=6)

    if k_idx >= 3:
        for p_arr, col, ln_px in ((vio_p, C_VERM, 22), (xf_p, C_BLUE, 28)):
            dr = p_arr[k_idx, :2] - p_arr[max(0, k_idx - 10), :2]
            if float(np.linalg.norm(dr)) > 0.25:
                px_a, py_a = enu_to_px(float(p_arr[k_idx, 0]), float(p_arr[k_idx, 1]), ext, MW, MH)
                draw_map_heading_arrow(mc, px_a, py_a, math.atan2(float(dr[1]), float(dr[0])), col, length_px=ln_px)

    px_c, py_c = enu_to_px(float(xf_p[k_idx, 0]), float(xf_p[k_idx, 1]), ext, MW, MH)
    rad_px = max(8, int(round(2.0 * float(sig_xf[k_idx]) * (MW / (ext[1] - ext[0])))))
    ov = mc.copy()
    cv2.circle(ov, (px_c, py_c), rad_px, C_BLUE, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.14, mc, 0.86, 0, mc)
    cv2.circle(mc, (px_c, py_c), rad_px, C_BLUE, 2, cv2.LINE_AA)
    for p_arr, col, r in ((vio_p[k_idx], C_VERM, 6), (gps_p[k_idx], C_GREEN, 6), (xf_p[k_idx], C_BLUE, 8)):
        px, py = enu_to_px(float(p_arr[0]), float(p_arr[1]), ext, MW, MH)
        cv2.circle(mc, (px, py), r + 2, C_WHITE, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, col, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, C_BLACK, 1, cv2.LINE_AA)

    canvas = np.full((H_OUT, W_OUT, 3), BG_PAPER, dtype=np.uint8)
    canvas[CAM_Y : CAM_Y + CAM_H, LX : LX + LW] = cam_rgb
    canvas[MY : MY + MH, MX : MX + MW] = mc

    if xf_pairs_m:
        draw_cross_panel_match_lines(canvas, xf_pairs_m, (LX, CAM_Y, LW, CAM_H), (MX, MY, MW, MH), ext, C_CYAN, max_lines=10, alpha=0.52, thickness=1)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.rectangle([LX, CAM_Y, LX + LW, CAM_Y + CAM_H], outline=BORDER, width=1)
    draw.rectangle([MX, MY, MX + MW, MY + MH], outline=BORDER, width=1)

    pitch_lbl = f"{scene['video_label']} · {scene.get('est_pitch_deg', -45):.0f}° OBLIQUE" if is_oblique else f"{scene['video_label']} · −90° NADIR"
    draw_corner_pill(draw, LX + 12, CAM_Y + 12, pitch_lbl, F["small_b"], accent=C_ORANGE if is_oblique else C_BLUE)
    draw_onboard_micro_key(draw, LX + LW - 12, CAM_Y + 12, F["tiny"], show_avl=True)
    draw_corner_pill(draw, LX + 12, CAM_Y + CAM_H - 38, f"t = {t_cur:5.1f} s  |  Scene {scene_num}/{n_scenes}: {scene['name']}", F["small"], accent=C_BLACK)

    for _, lm_info in landmarks.items():
        le = float(lm_info.get("e_enu", lm_info.get("E_enu", 0.0)))
        ln = float(lm_info.get("n_enu", lm_info.get("N_enu", 0.0)))
        px, py = enu_to_px(le, ln, ext, MW, MH)
        if 20 <= px < MW - 120 and 20 <= py < MH - 25:
            nm = str(lm_info["name"]).replace(" Shopping Centre", "").replace(" Bandung", "")
            tx, ty = MX + px + 12, MY + py - 9
            draw.rectangle([tx - 3, ty - 1, tx + len(nm) * 7 + 8, ty + 16], fill=(255, 255, 255), outline=BORDER, width=1)
            draw.text((tx + 2, ty), nm, fill=TEXT_DARK, font=F["tiny"])

    draw_scale_bar_and_north(draw, ext, MX, MY, MW, MH, F["small"], F["small_b"])

    leg_w, leg_h = 278, 128
    lx0, ly0 = MX + MW - leg_w - 16, MY + MH - leg_h - 16
    draw.rectangle([lx0, ly0, lx0 + leg_w, ly0 + leg_h], fill=(255, 255, 255), outline=BORDER, width=1)
    for ri, (col, txt, dashed) in enumerate([
        (C_BLACK, "Ref. Path (RTS Smooth)", True),
        (C_GREEN, "GPS-Aided (Mockup 1 Hz)", False),
        (C_BLUE, "XFeat ESKF (No GPS) + 2σ", False),
        (C_VERM, "VIO-Only (No GPS)", False),
        (C_CYAN, "XFeat Match Lines", False),
    ]):
        ry = ly0 + 14 + ri * 22
        if dashed:
            for dx in range(0, 24, 8):
                draw.line([(lx0 + 12 + dx, ry + 5), (lx0 + 17 + dx, ry + 5)], fill=col, width=2)
        else:
            draw.line([(lx0 + 12, ry + 5), (lx0 + 36, ry + 5)], fill=col, width=3 if ri < 4 else 2)
        draw.text((lx0 + 44, ry - 2), txt, fill=TEXT_DARK, font=F["tiny"])

    draw.rectangle([LX, COND_Y, LX + LW, COND_Y + COND_H], fill=PANEL_BG, outline=BORDER, width=1)
    cw2, ch2 = (LW - 36) // 2, (COND_H - 36) // 2
    draw_badge_rect(draw, LX + 12, COND_Y + 12, LX + 12 + cw2, COND_Y + 12 + ch2,
                    C_WARN_BG if gd_flag else C_OK_BG, C_VERM if gd_flag else C_GREEN,
                    "GPS (MOCKUP REF.)", "DENIED" if gd_flag else "ACTIVE (1 Hz)", C_VERM if gd_flag else C_GREEN,
                    F["lbl"], F["val"], sub="Cut at +1.0 s (motion-derived)" if gd_flag else "Initial alignment", f_sub=F["tiny"])
    draw_badge_rect(draw, LX + 24 + cw2, COND_Y + 12, LX + LW - 12, COND_Y + 12 + ch2,
                    C_INFO_BG, C_BLUE,
                    "MOCKUP IMU (200 Hz)", f"|a|={acc_norm:.2f} m/s²", C_BLUE,
                    F["lbl"], F["val"], sub=f"|ω|={gyr_deg:.1f}°/s · motion-derived", f_sub=F["tiny"])
    draw_badge_rect(draw, LX + 12, COND_Y + 24 + ch2, LX + 12 + cw2, COND_Y + COND_H - 12,
                    (254, 246, 229) if is_oblique else PANEL_BG, C_ORANGE if is_oblique else BORDER,
                    "CAMERA & PIPELINE", "Oblique 2.5D RC" if is_oblique else "Nadir XFeat + LG", TEXT_DARK,
                    F["lbl"], load_serif_font(17, bold=True),
                    sub=f"Scene {scene_num}/{n_scenes} · {scene['video_label']}", f_sub=F["tiny"])
    inl_x = int(near_xf["inliers"]) if (near_xf and abs(near_xf["t"] - t_cur) <= 1.2) else 0
    draw_badge_rect(draw, LX + 24 + cw2, COND_Y + 24 + ch2, LX + LW - 12, COND_Y + COND_H - 12,
                    C_OK_BG if inl_x >= 18 else PANEL_BG, C_GREEN if inl_x >= 18 else BORDER,
                    "XFEAT / χ² GATE", f"LOCKED · {inl_x} inl", C_GREEN if inl_x >= 18 else TEXT_DARK,
                    F["lbl"], F["val"], sub=f"{scene['availability_pct']:.0f}% avail · σ={sig_xf[k_idx]:.1f} m", f_sub=F["tiny"])

    draw.rectangle([LX, LOC_Y, LX + LW, LOC_Y + LOC_H], fill=PANEL_BG, outline=BORDER, width=1)
    tw3 = (LW - 40) // 3
    for i, (ttl, val, sub, col, bg) in enumerate([
        ("GPS-AIDED (MOCKUP)", f"{err_gps[k_idx]:.2f} m", f"RMSE {rmse_gps:.2f} m", C_GREEN, C_OK_BG),
        ("XFEAT (NO GPS)", f"{err_xf[k_idx]:.2f} m", f"RMSE {rmse_xf:.2f} m", C_BLUE, C_INFO_BG),
        ("VIO-ONLY (NO GPS)", f"{err_vio[k_idx]:.1f} m", f"RMSE {rmse_vio:.1f} m", C_VERM, C_WARN_BG),
    ]):
        cx0 = LX + 12 + i * (tw3 + 8)
        draw_badge_rect(draw, cx0, LOC_Y + 12, cx0 + tw3, LOC_Y + 102, bg, col, ttl, val, col, F["tiny_b"], F["val_big"], sub=sub, f_sub=F["small"])

    t_rel = np.asarray(ts, dtype=np.float64) - float(ts[0])
    y_cap = max(6.0, float(np.max(err_vio[: k_idx + 1])) * 1.18)
    draw_sparkline(
        draw, LX + 12, LOC_Y + 114, LW - 24, LOC_H - 126, t_rel,
        [(err_vio, C_VERM, ""), (err_gps, C_GREEN, ""), (err_xf, C_BLUE, "")],
        t_cur - float(ts[0]), max(1.0, float(t_rel[-1])), y_cap,
        vlines=[(1.0, C_VERM, "GPS Off")], font_tiny=F["tiny"], y_unit="m",
    )
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    t0_wall = time.perf_counter()
    sim = np.load(config.OUTPUTS_DIR / "sim_run_log.npz")
    events = json.loads((config.OUTPUTS_DIR / "sim_events.json").read_text())["events"]
    ml_path = config.OUTPUTS_DIR / "sim_match_lines.json"
    match_ticks = json.loads(ml_path.read_text()) if ml_path.exists() else []
    sim_lm = json.loads(config.LANDMARKS_JSON_PATH.read_text())["landmarks"]
    gasibu_lm = json.loads(GASIBU_LANDMARKS_PATH.read_text())["landmarks"]
    smooth_ts, smooth_recs, smooth_dir = load_smooth_sim_index()

    data_real = json.loads((config.OUTPUTS_DIR / "real_scenes_xfeat_eskf.json").read_text())
    valid_scenes = [s for s in data_real["scenes"] if s.get("valid_scene")]
    print(f"[render-16x9] Sim (XFeat-only) + {len(valid_scenes)} verified dual-video 3-way ESKF scenes")

    all_e = np.concatenate([sim["gt_p"][:, 0], sim["vio_p"][:, 0], sim["fused_p"][:, 0]])
    all_n = np.concatenate([sim["gt_p"][:, 1], sim["vio_p"][:, 1], sim["fused_p"][:, 1]])
    pad_m = 135.0
    sim_map_bg, sim_ext = load_ortho_basemap(
        config.ORTHO_PATH, float(all_e.min()) - pad_m, float(all_e.max()) + pad_m,
        float(all_n.min()) - pad_m, float(all_n.max()) + pad_m, MW, MH, lighten=0.18,
    )

    sim_out_s = 26.0
    n_sim_frames = int(round(sim_out_s * FPS))
    t_knots_out, t_knots_sim = build_sim_time_knots(sim_out_s, float(sim["t"][-1]))
    max_sc_frames = int(round(8.5 * FPS))
    sc_frame_counts = [min(s["n_frames"], max_sc_frames) for s in valid_scenes]

    out_mp4 = config.OUTPUTS_DIR / "bandung_vio_avl_poc.mp4"
    ffmpeg_bin = config.find_binary("ffmpeg")
    cmd = [
        ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W_OUT}x{H_OUT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    frame_cache: Dict[str, np.ndarray] = {}
    flow_tracker = ORBFeatureFlowTracker(stride_frames=1)
    total_frames = n_sim_frames + sum(sc_frame_counts)
    print(f"[render-16x9] Rendering {total_frames} frames ({total_frames / FPS:.1f} s) -> {out_mp4}")

    with tqdm(total=total_frames, desc="16:9 XFeat+ESKF") as pbar:
        for fi in range(n_sim_frames):
            sim_t = float(np.interp(fi / FPS, t_knots_out, t_knots_sim))
            rgb = render_sim_frame(
                sim_t, sim, events, match_ticks, smooth_ts, smooth_recs, smooth_dir,
                frame_cache, flow_tracker, sim_map_bg, sim_ext, sim_lm, float(sim["t"][-1]),
            )
            proc.stdin.write(rgb.tobytes())
            pbar.update(1)

        for s_idx, (sc, nf_cap) in enumerate(zip(valid_scenes, sc_frame_counts), 1):
            flow_tracker.reset(stride_frames=3)
            pr = np.asarray(sc["ref_p_enu"], dtype=np.float64)
            pv = np.asarray(sc["vio_p_enu"], dtype=np.float64)
            lk = np.asarray(sc["look_enu"], dtype=np.float64)
            all_se = np.concatenate([pr[:, 0], pv[:, 0], lk[:, 0], [sc["landmark_enu"][0]]])
            all_sn = np.concatenate([pr[:, 1], pv[:, 1], lk[:, 1], [sc["landmark_enu"][1]]])
            cx, cy = 0.5 * (all_se.min() + all_se.max()), 0.5 * (all_sn.min() + all_sn.max())
            span = max(240.0, float(max(all_se.max() - all_se.min(), all_sn.max() - all_sn.min())) * 1.40)
            sc_map_bg, sc_ext = load_ortho_basemap(
                config.resolve_project_path(sc["ortho_path"]), cx - 0.55 * span, cx + 0.55 * span,
                cy - 0.50 * span, cy + 0.50 * span, MW, MH, lighten=0.14,
            )
            lms = sim_lm if sc["video_id"] == "v1_alun" else gasibu_lm

            cap = cv2.VideoCapture(str(config.resolve_project_path(sc["video_path"])))
            fidx_src = sc["fidx_src"][:nf_cap]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx_src[0]))
            cur_src = int(fidx_src[0])
            for k_i, target_f in enumerate(fidx_src):
                while cur_src < target_f:
                    if not cap.grab():
                        break
                    cur_src += 1
                ok, bgr = cap.read()
                cur_src += 1
                if not ok:
                    continue
                out_rgb = render_real_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), k_i, sc, s_idx, len(valid_scenes), flow_tracker, sc_map_bg, sc_ext, lms)
                proc.stdin.write(out_rgb.tobytes())
                pbar.update(1)
            cap.release()

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}")
    print(f"[render-16x9] Done: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
