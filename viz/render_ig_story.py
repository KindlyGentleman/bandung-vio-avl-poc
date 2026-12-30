"""Zero-Fluff, Map-Hero Minimalist IEEE Instagram Story — XFeat-Only + 3-Way ESKF (9:16, 1080x1920, 30 FPS).

Outputs: `outputs/bandung_vio_avl_poc_ig_story.mp4`
  - Pure XFeat (no SIFT clutter!), unobstructed centered Hero Map
  - Unified 3-way ESKF (`GPS-Aided` vs `XFeat VIO+AVL` vs `VIO-Only`) on BOTH Sim AND all 6 Real Scenes
  - Motion-derived 200 Hz Mockup IMU & 1 Hz Mockup GPS on real footage (clearly labeled)
  - Live cyan cross-panel XFeat match lines, ORB + moving VIO flow arrows + `VIO` dial, `−45°` FOV wedge
  - Strict Instagram Story safe zones (top y=0..115, bottom y=1785..1920 clear)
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
    ORBFeatureFlowTracker,
    PANEL_BG,
    TEXT_DARK,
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

W_OUT, H_OUT, FPS = 1080, 1920, 30
MX0, CW = 36, 1008
CAM_Y, CAM_H = 122, 418
STRIP_Y, STRIP_H = 552, 58
MAP_Y, MAP_H = 622, 908
BOT_Y, BOT_H = 1542, 236

F = {
    "lbl": load_serif_font(12, bold=True),
    "pill": load_serif_font(14, bold=True),
    "val_big": load_serif_font(26, bold=True),
    "small": load_serif_font(13, bold=False),
    "small_b": load_serif_font(13, bold=True),
    "tiny": load_serif_font(11, bold=False),
}


def draw_status_strip(draw: ImageDraw.ImageDraw, segments: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]]) -> None:
    n, gap = len(segments), 8
    sw = (CW - gap * (n - 1)) // n
    for i, (txt, col, bg) in enumerate(segments):
        sx0 = MX0 + i * (sw + gap)
        sx1 = sx0 + sw if i < n - 1 else MX0 + CW
        draw.rectangle([sx0, STRIP_Y, sx1, STRIP_Y + STRIP_H], fill=bg, outline=col, width=1)
        bb = draw.textbbox((0, 0), txt, font=F["pill"])
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.text((sx0 + (sx1 - sx0 - tw) // 2, STRIP_Y + (STRIP_H - th) // 2 - 2), txt, fill=col, font=F["pill"])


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
    cam_rgb = crop_cover_rgb(frame_cache[fname], CW, CAM_H)
    orb_pts, flow_p0, flow_p1, ego_vec = flow_tracker.update(cam_rgb, source_key=fname)
    cam_rgb = draw_orb_and_vio_arrows(cam_rgb, orb_pts, flow_p0, flow_p1, ego_vec, arrow_gain=1.5, show_ego_dial=True)

    mc = map_bg.copy()
    for _, lm_info in landmarks.items():
        le = float(lm_info.get("e_enu", lm_info.get("E_enu", 0.0)))
        ln = float(lm_info.get("n_enu", lm_info.get("N_enu", 0.0)))
        px, py = enu_to_px(le, ln, ext, CW, MAP_H)
        if 8 <= px < CW - 8 and 8 <= py < MAP_H - 8:
            draw_diamond(mc, px, py, r=8)

    if ev is not None and abs(ev["t"] - sim_t) < 0.7 and not is_oblique and ev.get("search_radius_m"):
        sr = float(ev["search_radius_m"])
        ce, cn = float(fused_p[si, 0]), float(fused_p[si, 1])
        cv2.rectangle(mc, enu_to_px(ce - sr, cn + sr, ext, CW, MAP_H), enu_to_px(ce + sr, cn - sr, ext, CW, MAP_H), C_ORANGE, 2, cv2.LINE_AA)

    _, _, yaw_rad = config.rot_to_euler_zyx(config.quat_to_rot(sim["gt_q"][si]))
    if is_oblique:
        look_dist = min(400.0, agl / math.tan(math.radians(max(18.0, abs(g_deg)))))
        draw_oblique_fov_wedge(
            mc, float(gt_p[si, 0]), float(gt_p[si, 1]),
            float(gt_p[si, 0]) + look_dist * math.cos(yaw_rad),
            float(gt_p[si, 1]) + look_dist * math.sin(yaw_rad),
            ext, CW, MAP_H, half_fov_deg=28.0, color=C_ORANGE, label_deg=f"{g_deg:.0f}° FOV",
        )

    if si >= 1:
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in vio_p[: si + 1]]), C_VERM, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in gps_p[: si + 1]]), C_GREEN, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in fused_p[: si + 1]]), C_BLUE, thickness=4, case_pad=2)
        aa_dashed_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in gt_p[: si + 1]]), C_BLACK, thickness=2, dash=9, gap=6)

    draw_cov_ellipse(mc, float(fused_p[si, 0]), float(fused_p[si, 1]), fused_cov[si], ext, CW, MAP_H, color=C_BLUE, n_sigma=2.0)
    if si >= 2:
        for p_arr, col, ln_px in ((vio_p, C_VERM, 24), (fused_p, C_BLUE, 28)):
            dv = p_arr[si, :2] - p_arr[max(0, si - 4), :2]
            if float(np.linalg.norm(dv)) > 0.4:
                px_a, py_a = enu_to_px(float(p_arr[si, 0]), float(p_arr[si, 1]), ext, CW, MAP_H)
                draw_map_heading_arrow(mc, px_a, py_a, math.atan2(float(dv[1]), float(dv[0])), col, length_px=ln_px)
    for p_arr, col, r in ((vio_p[si], C_VERM, 6), (gps_p[si], C_GREEN, 6), (fused_p[si], C_BLUE, 9)):
        px, py = enu_to_px(float(p_arr[0]), float(p_arr[1]), ext, CW, MAP_H)
        cv2.circle(mc, (px, py), r + 2, C_WHITE, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, col, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, C_BLACK, 1, cv2.LINE_AA)

    canvas = np.full((H_OUT, W_OUT, 3), BG_PAPER, dtype=np.uint8)
    canvas[CAM_Y : CAM_Y + CAM_H, MX0 : MX0 + CW] = cam_rgb
    canvas[MAP_Y : MAP_Y + MAP_H, MX0 : MX0 + CW] = mc

    if xf_pairs:
        draw_cross_panel_match_lines(canvas, xf_pairs, (MX0, CAM_Y, CW, CAM_H), (MX0, MAP_Y, CW, MAP_H), ext, C_CYAN, max_lines=9, alpha=0.50, thickness=1)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.rectangle([MX0, CAM_Y, MX0 + CW, CAM_Y + CAM_H], outline=BORDER, width=1)
    draw.rectangle([MX0, MAP_Y, MX0 + CW, MAP_Y + MAP_H], outline=BORDER, width=1)

    draw_corner_pill(draw, MX0 + 14, CAM_Y + 14, f"{'−45° OBLIQUE' if is_oblique else '−90° NADIR'}  ·  t={sim_t:.1f} s", F["small_b"], accent=C_ORANGE if is_oblique else C_BLUE)
    draw_onboard_micro_key(draw, MX0 + CW - 14, CAM_Y + 14, F["tiny"], show_avl=bool(xf_pairs))

    draw_status_strip(draw, [
        ("GPS: DENIED" if gps_denied else "GPS: ACTIVE", C_VERM if gps_denied else C_GREEN, C_WARN_BG if gps_denied else C_OK_BG),
        ("LiDAR: NaN >40m" if not lidar_valid else f"LiDAR: {lidar_m:.0f} m", C_VERM if not lidar_valid else C_GREEN, C_INFO_BG if not lidar_valid else C_OK_BG),
        (f"Gimbal: {g_deg:.0f}°", C_ORANGE if is_oblique else C_BLUE, (254, 246, 229) if is_oblique else C_INFO_BG),
        (f"AGL: {agl:.0f} m", TEXT_DARK, PANEL_BG),
    ])

    draw_scale_bar_and_north(draw, ext, MX0, MAP_Y, CW, MAP_H, F["small"], F["small_b"])

    leg_w, leg_h = 286, 130
    draw.rectangle([MX0 + 14, MAP_Y + 14, MX0 + 14 + leg_w, MAP_Y + 14 + leg_h], fill=(255, 255, 255), outline=BORDER, width=1)
    for ri, (col, txt, dashed) in enumerate([
        (C_BLACK, "Ground Truth", True),
        (C_GREEN, "GPS-Aided (Ref.)", False),
        (C_BLUE, "XFeat VIO+AVL + 2σ", False),
        (C_VERM, "VIO-Only (No GPS)", False),
        (C_CYAN, "XFeat Match Lines", False),
    ]):
        ry = MAP_Y + 26 + ri * 23
        if dashed:
            for dx in range(0, 26, 8):
                draw.line([(MX0 + 26 + dx, ry + 6), (MX0 + 31 + dx, ry + 6)], fill=col, width=2)
        else:
            draw.line([(MX0 + 26, ry + 6), (MX0 + 52, ry + 6)], fill=col, width=4 if ri < 4 else 2)
        draw.text((MX0 + 62, ry - 2), txt, fill=TEXT_DARK, font=F["small"])

    draw.rectangle([MX0, BOT_Y, MX0 + CW, BOT_Y + BOT_H], fill=PANEL_BG, outline=BORDER, width=1)
    tw3 = (CW - 40) // 3
    for i, (ttl, val, sub, col, bg) in enumerate([
        ("GPS-AIDED", f"{err_gps[si]:.2f} m", f"RMSE {float(np.sqrt(np.mean(err_gps[:si+1]**2))):.2f} m", C_GREEN, C_OK_BG),
        ("XFEAT (NO GPS)", f"{err_xf[si]:.2f} m", f"RMSE {float(np.sqrt(np.mean(err_xf[:si+1]**2))):.2f} m", C_BLUE, C_INFO_BG),
        ("VIO-ONLY (NO GPS)", f"{err_vio[si]:.1f} m", f"RMSE {float(np.sqrt(np.mean(err_vio[:si+1]**2))):.1f} m", C_VERM, C_WARN_BG),
    ]):
        cx0 = MX0 + 12 + i * (tw3 + 8)
        draw_badge_rect(draw, cx0, BOT_Y + 10, cx0 + tw3, BOT_Y + 106, bg, col, ttl, val, col, F["lbl"], F["val_big"], sub=sub, f_sub=F["small"])

    y_cap = max(25.0, float(np.max(err_vio[: si + 1])) * 1.15)
    draw_sparkline(
        draw, MX0 + 12, BOT_Y + 116, CW - 24, BOT_H - 126, ts,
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
    is_oblique = scene["mode"] == "oblique"
    crop_y = int(scene.get("crop_y", 0))

    err_gps = np.linalg.norm(gps_p[:, :2] - ref_p[:, :2], axis=1)
    err_xf = np.linalg.norm(xf_p[:, :2] - ref_p[:, :2], axis=1)
    err_vio = np.linalg.norm(vio_p[:, :2] - ref_p[:, :2], axis=1)

    anchors = scene.get("anchors", [])
    pts_xf, near_xf = find_nearest_anchor_pts(anchors, t_cur, max_dt=0.75)
    xf_pairs = near_xf.get("pairs", []) if (near_xf and abs(near_xf["t"] - t_cur) <= 0.75) else []

    h_raw = rgb_full.shape[0]
    rgb_clean = rgb_full[crop_y : h_raw - crop_y, :] if crop_y > 0 else rgb_full
    if crop_y > 0:
        _, pts_xf = strip_letterbox_and_remap_pts(rgb_full, pts_xf, crop_y=crop_y)
        nh_c = h_raw - 2 * crop_y
        xf_pairs = [[p[0], (p[1] * h_raw - crop_y) / nh_c, p[2], p[3]] for p in xf_pairs if 0 <= p[1] * h_raw - crop_y <= nh_c]

    cam_rgb, pts_xf_m = crop_cover_rgb_and_pts(rgb_clean, CW, CAM_H, pts_xf)
    h_c, w_c = rgb_clean.shape[:2]
    src_ar, dst_ar = w_c / h_c, CW / CAM_H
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
        px, py = enu_to_px(le, ln, ext, CW, MAP_H)
        if 8 <= px < CW - 8 and 8 <= py < MAP_H - 8:
            draw_diamond(mc, px, py, r=9)

    if is_oblique:
        draw_oblique_fov_wedge(
            mc, float(xf_p[k_idx, 0]), float(xf_p[k_idx, 1]),
            float(look_xf[k_idx, 0]), float(look_xf[k_idx, 1]),
            ext, CW, MAP_H, half_fov_deg=25.0, color=C_ORANGE,
            label_deg=f"{scene.get('est_pitch_deg', -45):.0f}° FOV",
        )

    if k_idx >= 1:
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in vio_p[: k_idx + 1]]), C_VERM, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in gps_p[: k_idx + 1]]), C_GREEN, thickness=3, case_pad=2)
        aa_cased_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in xf_p[: k_idx + 1]]), C_BLUE, thickness=5, case_pad=3)
        aa_dashed_polyline(mc, np.array([enu_to_px(float(p[0]), float(p[1]), ext, CW, MAP_H) for p in ref_p[: k_idx + 1]]), C_BLACK, thickness=2, dash=8, gap=6)

    if k_idx >= 3:
        for p_arr, col, ln_px in ((vio_p, C_VERM, 22), (xf_p, C_BLUE, 28)):
            dr = p_arr[k_idx, :2] - p_arr[max(0, k_idx - 10), :2]
            if float(np.linalg.norm(dr)) > 0.25:
                px_a, py_a = enu_to_px(float(p_arr[k_idx, 0]), float(p_arr[k_idx, 1]), ext, CW, MAP_H)
                draw_map_heading_arrow(mc, px_a, py_a, math.atan2(float(dr[1]), float(dr[0])), col, length_px=ln_px)

    px_c, py_c = enu_to_px(float(xf_p[k_idx, 0]), float(xf_p[k_idx, 1]), ext, CW, MAP_H)
    rad_px = max(9, int(round(2.0 * float(sig_xf[k_idx]) * (CW / (ext[1] - ext[0])))))
    ov = mc.copy()
    cv2.circle(ov, (px_c, py_c), rad_px, C_BLUE, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.14, mc, 0.86, 0, mc)
    cv2.circle(mc, (px_c, py_c), rad_px, C_BLUE, 2, cv2.LINE_AA)
    for p_arr, col, r in ((vio_p[k_idx], C_VERM, 6), (gps_p[k_idx], C_GREEN, 6), (xf_p[k_idx], C_BLUE, 9)):
        px, py = enu_to_px(float(p_arr[0]), float(p_arr[1]), ext, CW, MAP_H)
        cv2.circle(mc, (px, py), r + 2, C_WHITE, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, col, -1, cv2.LINE_AA)
        cv2.circle(mc, (px, py), r, C_BLACK, 1, cv2.LINE_AA)

    canvas = np.full((H_OUT, W_OUT, 3), BG_PAPER, dtype=np.uint8)
    canvas[CAM_Y : CAM_Y + CAM_H, MX0 : MX0 + CW] = cam_rgb
    canvas[MAP_Y : MAP_Y + MAP_H, MX0 : MX0 + CW] = mc

    if xf_pairs_m:
        draw_cross_panel_match_lines(canvas, xf_pairs_m, (MX0, CAM_Y, CW, CAM_H), (MX0, MAP_Y, CW, MAP_H), ext, C_CYAN, max_lines=9, alpha=0.50, thickness=1)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.rectangle([MX0, CAM_Y, MX0 + CW, CAM_Y + CAM_H], outline=BORDER, width=1)
    draw.rectangle([MX0, MAP_Y, MX0 + CW, MAP_Y + MAP_H], outline=BORDER, width=1)

    draw_corner_pill(draw, MX0 + 14, CAM_Y + 14, f"[{scene['video_label']}] {scene['name']} · t={t_cur:.1f} s", F["small_b"], accent=C_ORANGE if is_oblique else C_BLUE)
    draw_onboard_micro_key(draw, MX0 + CW - 14, CAM_Y + 14, F["tiny"], show_avl=True)

    inl_x = int(near_xf["inliers"]) if (near_xf and abs(near_xf["t"] - t_cur) <= 1.2) else 0
    draw_status_strip(draw, [
        ("GPS: DENIED (Mockup)" if gd_flag else "GPS: ACTIVE (Mockup)", C_VERM if gd_flag else C_GREEN, C_WARN_BG if gd_flag else C_OK_BG),
        (f"IMU*: {acc_norm:.1f} m/s²", C_BLUE, C_INFO_BG),
        (f"XFeat: {inl_x} inl", C_GREEN if inl_x >= 18 else TEXT_DARK, C_OK_BG if inl_x >= 18 else PANEL_BG),
        (f"Scene {scene_num}/{n_scenes}", TEXT_DARK, PANEL_BG),
    ])

    for _, lm_info in landmarks.items():
        le = float(lm_info.get("e_enu", lm_info.get("E_enu", 0.0)))
        ln = float(lm_info.get("n_enu", lm_info.get("N_enu", 0.0)))
        px, py = enu_to_px(le, ln, ext, CW, MAP_H)
        if 24 <= px < CW - 140 and 24 <= py < MAP_H - 28:
            nm = str(lm_info["name"]).replace(" Shopping Centre", "").replace(" Bandung", "")
            tx, ty = MX0 + px + 13, MAP_Y + py - 9
            draw.rectangle([tx - 3, ty - 1, tx + len(nm) * 8 + 10, ty + 18], fill=(255, 255, 255), outline=BORDER, width=1)
            draw.text((tx + 2, ty), nm, fill=TEXT_DARK, font=F["tiny"])

    draw_scale_bar_and_north(draw, ext, MX0, MAP_Y, CW, MAP_H, F["small"], F["small_b"])

    leg_w, leg_h = 286, 108
    draw.rectangle([MX0 + 14, MAP_Y + 14, MX0 + 14 + leg_w, MAP_Y + 14 + leg_h], fill=(255, 255, 255), outline=BORDER, width=1)
    for ri, (col, txt) in enumerate([
        (C_GREEN, "GPS-Aided (Mockup 1 Hz)"),
        (C_BLUE, "XFeat ESKF (No GPS) + 2σ"),
        (C_VERM, "VIO-Only (No GPS)"),
        (C_CYAN, "XFeat Match Lines"),
    ]):
        ry = MAP_Y + 26 + ri * 23
        draw.line([(MX0 + 26, ry + 6), (MX0 + 52, ry + 6)], fill=col, width=4 if ri < 3 else 2)
        draw.text((MX0 + 62, ry - 2), txt, fill=TEXT_DARK, font=F["small"])

    draw.rectangle([MX0, BOT_Y, MX0 + CW, BOT_Y + BOT_H], fill=PANEL_BG, outline=BORDER, width=1)
    tw3 = (CW - 40) // 3
    for i, (ttl, val, sub, col, bg) in enumerate([
        ("GPS-AIDED (MOCKUP)", f"{err_gps[k_idx]:.2f} m", f"RMSE {float(np.sqrt(np.mean(err_gps[:k_idx+1]**2))):.2f} m", C_GREEN, C_OK_BG),
        ("XFEAT (NO GPS)", f"{err_xf[k_idx]:.2f} m", f"RMSE {float(np.sqrt(np.mean(err_xf[:k_idx+1]**2))):.2f} m", C_BLUE, C_INFO_BG),
        ("VIO-ONLY (NO GPS)", f"{err_vio[k_idx]:.1f} m", f"RMSE {float(np.sqrt(np.mean(err_vio[:k_idx+1]**2))):.1f} m", C_VERM, C_WARN_BG),
    ]):
        cx0 = MX0 + 12 + i * (tw3 + 8)
        draw_badge_rect(draw, cx0, BOT_Y + 10, cx0 + tw3, BOT_Y + 106, bg, col, ttl, val, col, F["lbl"], F["val_big"], sub=sub, f_sub=F["small"])

    t_rel = np.asarray(ts, dtype=np.float64) - float(ts[0])
    y_cap = max(6.0, float(np.max(err_vio[: k_idx + 1])) * 1.18)
    draw_sparkline(
        draw, MX0 + 12, BOT_Y + 116, CW - 24, BOT_H - 126, t_rel,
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

    all_e = np.concatenate([sim["gt_p"][:, 0], sim["vio_p"][:, 0], sim["fused_p"][:, 0]])
    all_n = np.concatenate([sim["gt_p"][:, 1], sim["vio_p"][:, 1], sim["fused_p"][:, 1]])
    pad_m = 135.0
    sim_map_bg, sim_ext = load_ortho_basemap(
        config.ORTHO_PATH, float(all_e.min()) - pad_m, float(all_e.max()) + pad_m,
        float(all_n.min()) - pad_m, float(all_n.max()) + pad_m, CW, MAP_H, lighten=0.18,
    )

    sim_out_s = 20.0
    n_sim_frames = int(round(sim_out_s * FPS))
    t_knots_out, t_knots_sim = build_sim_time_knots(sim_out_s, float(sim["t"][-1]))
    max_sc_frames = int(round(6.5 * FPS))
    sc_frame_counts = [min(s["n_frames"], max_sc_frames) for s in valid_scenes]

    out_mp4 = config.OUTPUTS_DIR / "bandung_vio_avl_poc_ig_story.mp4"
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
    print(f"[render-9x16] Rendering {total_frames} frames ({total_frames / FPS:.1f} s) -> {out_mp4}")

    with tqdm(total=total_frames, desc="9:16 XFeat+ESKF") as pbar:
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
                cy - 0.50 * span, cy + 0.50 * span, CW, MAP_H, lighten=0.14,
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
    print(f"[render-9x16] Done: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
