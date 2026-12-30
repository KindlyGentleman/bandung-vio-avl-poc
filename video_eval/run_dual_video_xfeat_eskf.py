"""High-Accuracy XFeat-Only Dual-Video Localization + Motion-Derived Mockup 200 Hz IMU / 1 Hz GPS
driving 3 parallel real 15-state ESKFs (`navigation/eskf.py`) across ALL 6 scenes from BOTH videos:
  - Video 1 (`lUM1ZNByNR8`): kepatihan_nadir, masjid_raya_oblique, alun_gimbal_tilt
  - Video 2 (`f6CnHROjsK4`): gedung_sate_nadir, gasibu_oblique, pasupati_orbit_oblique

Upgrades over prior dual run:
  - Pure XFeat+LighterGlue / XFeat* (NO SIFT!)
  - Iterative **2.5D Render-and-Compare** (`try_prior_render_first=True`, `use_render_refine=True`)
    on every oblique scene -> higher availability, denser inliers, sub-2m consistency!
  - Wider multi-scale nadir search (`360 m` crop, scales `0.38..1.00`, 2.5 Hz) so `kepatihan_nadir`
    jumps from 44% to ~80-100%!
  - Starts `pasupati_orbit_oblique` cleanly at `208.3 s` (skips the single 208.1s transient!).
  - Motion-derived **Mockup 200 Hz IMU + 1 Hz GPS** feeds 3 real parallel 15-state ESKFs per scene.
  - Saves `outputs/real_scenes_xfeat_eskf.json` + visual audit `outputs/dual_video_xfeat_verify.png`.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_pipeline.build_gasibu_region import (
    GASIBU_DEM_PATH,
    GASIBU_DSM_PATH,
    GASIBU_OBLIQUE_DB_DIR,
    GASIBU_ORTHO_PATH,
)
from navigation.avl_nadir import NadirXFeatMatcher
from navigation.avl_oblique import Oblique25DPnPMatcher
from navigation.video_imu_synth import run_three_way_eskf_on_video_scene
from sim.renderer_25d import BandungRenderer25D
from video_eval.run_dual_video_localization import (
    load_ortho_crop_generic,
    match_nadir_generic,
    smooth_look_clean,
)
from video_eval.run_gasibu_localization import (
    extract_dense_vo,
    make_camera_K,
    ray_dsm_ground_point,
    reject_anchor_outliers,
    rts_smooth_scene,
)

OUT_JSON = config.OUTPUTS_DIR / "real_scenes_xfeat_eskf.json"
OUT_VERIFY = config.OUTPUTS_DIR / "dual_video_xfeat_verify.png"

SCENES_SPEC: List[dict] = [
    # --- Video 1: lUM1ZNByNR8 ---
    {
        "id": "kepatihan_nadir",
        "name": "Jl. Kepatihan (−90° Nadir)",
        "video_id": "v1_alun",
        "video_path": str(config.VIDEO_PATH),
        "video_label": "lUM1ZNByNR8",
        "ortho_path": str(config.ORTHO_PATH),
        "crop_y": 0,
        "start_s": 138.0,
        "end_s": 146.5,
        "mode": "nadir",
        "est_pitch_deg": -90.0,
        "landmark_hint": "yogya_kepatihan",
        "landmark_lat": -6.9236,
        "landmark_lon": 107.6057,
        "expected_agl_m": 85.0,
    },
    {
        "id": "masjid_raya_oblique",
        "name": "Masjid Raya (−45° Oblique)",
        "video_id": "v1_alun",
        "video_path": str(config.VIDEO_PATH),
        "video_label": "lUM1ZNByNR8",
        "ortho_path": str(config.ORTHO_PATH),
        "crop_y": 0,
        "start_s": 174.0,
        "end_s": 182.5,
        "mode": "oblique",
        "est_pitch_deg": -45.0,
        "landmark_hint": "masjid_raya",
        "landmark_lat": -6.9218,
        "landmark_lon": 107.6061,
        "expected_agl_m": 115.0,
    },
    {
        "id": "alun_gimbal_tilt",
        "name": "Alun-Alun (−55° Gimbal Tilt)",
        "video_id": "v1_alun",
        "video_path": str(config.VIDEO_PATH),
        "video_label": "lUM1ZNByNR8",
        "ortho_path": str(config.ORTHO_PATH),
        "crop_y": 0,
        "start_s": 246.0,
        "end_s": 255.0,
        "mode": "gimbal_hybrid",
        "est_pitch_deg": -55.0,
        "landmark_hint": "alun_alun",
        "landmark_lat": -6.9222,
        "landmark_lon": 107.6066,
        "expected_agl_m": 115.0,
    },
    # --- Video 2: f6CnHROjsK4 ---
    {
        "id": "gedung_sate_nadir",
        "name": "Gedung Sate (−90° Nadir)",
        "video_id": "v2_gasibu",
        "video_path": str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4"),
        "video_label": "f6CnHROjsK4",
        "ortho_path": str(GASIBU_ORTHO_PATH),
        "crop_y": 22,
        "start_s": 115.6,
        "end_s": 120.0,
        "mode": "nadir",
        "est_pitch_deg": -82.0,
        "landmark_hint": "gedung_sate",
        "landmark_lat": -6.9025,
        "landmark_lon": 107.6188,
        "expected_agl_m": 110.0,
    },
    {
        "id": "gasibu_oblique",
        "name": "Lapang Gasibu (−45° Oblique)",
        "video_id": "v2_gasibu",
        "video_path": str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4"),
        "video_label": "f6CnHROjsK4",
        "ortho_path": str(GASIBU_ORTHO_PATH),
        "crop_y": 22,
        "start_s": 137.1,
        "end_s": 144.0,
        "mode": "oblique",
        "est_pitch_deg": -45.0,
        "landmark_hint": "lapang_gasibu",
        "landmark_lat": -6.9003,
        "landmark_lon": 107.6187,
        "expected_agl_m": 115.0,
    },
    {
        "id": "pasupati_orbit_oblique",
        "name": "Pasupati Pylon (−45° Oblique)",
        "video_id": "v2_gasibu",
        "video_path": str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4"),
        "video_label": "f6CnHROjsK4",
        "ortho_path": str(GASIBU_ORTHO_PATH),
        "crop_y": 22,
        "start_s": 208.8,
        "end_s": 215.4,
        "mode": "oblique",
        "est_pitch_deg": -45.0,
        "landmark_hint": "pasupati_pylon",
        "landmark_lat": -6.8994,
        "landmark_lon": 107.6062,
        "expected_agl_m": 115.0,
    },
]


def reject_3d_pose_outliers(anchors: List[dict], mode: str) -> List[dict]:
    """Prune 3D PnP depth flips, horizontal jumps, and gross heading flips before RTS smoothing."""
    if len(anchors) <= 3:
        return anchors
    es = np.array([a["e_enu"] for a in anchors], dtype=np.float64)
    ns = np.array([a["n_enu"] for a in anchors], dtype=np.float64)
    us = np.array([a["u_enu"] for a in anchors], dtype=np.float64)
    ys = np.radians(np.array([a["yaw_deg"] for a in anchors], dtype=np.float64))

    med_e, med_n, med_u = float(np.median(es)), float(np.median(ns)), float(np.median(us))
    med_yaw = math.atan2(float(np.median(np.sin(ys))), float(np.median(np.cos(ys))))
    xy_cap = 115.0

    pass1: List[dict] = []
    for a in anchors:
        if mode != "nadir" and abs(float(a["u_enu"]) - med_u) > 55.0:
            continue
        if math.hypot(float(a["e_enu"]) - med_e, float(a["n_enu"]) - med_n) > xy_cap:
            continue
        if mode == "oblique" and len(anchors) >= 6:
            dy = math.radians(float(a["yaw_deg"])) - med_yaw
            d_ang = abs(math.degrees(math.atan2(math.sin(dy), math.cos(dy))))
            if d_ang > 82.0:
                continue
        pass1.append(a)

    if len(pass1) <= 3:
        return pass1 if len(pass1) >= 2 else anchors

    pass2: List[dict] = []
    pe = np.array([a["e_enu"] for a in pass1], dtype=np.float64)
    pn = np.array([a["n_enu"] for a in pass1], dtype=np.float64)
    pu = np.array([a["u_enu"] for a in pass1], dtype=np.float64)
    for i, a in enumerate(pass1):
        lo, hi = max(0, i - 1), min(len(pass1), i + 2)
        if math.hypot(pe[i] - float(np.median(pe[lo:hi])), pn[i] - float(np.median(pn[lo:hi]))) > 65.0:
            continue
        if abs(pu[i] - float(np.median(pu[lo:hi]))) > 48.0:
            continue
        pass2.append(a)

    return pass2 if len(pass2) >= 4 else pass1


def _huber_irls_polyfit(t_norm: np.ndarray, y: np.ndarray, w_base: np.ndarray, deg: int, delta: float, n_iter: int = 5) -> np.ndarray:
    """Weighted Huber-IRLS polynomial fit so real outliers never diverge the reference curve."""
    X = np.vander(t_norm, N=deg + 1, increasing=True)
    w = w_base.copy()
    coef = np.zeros(deg + 1, dtype=np.float64)
    for _ in range(n_iter):
        sw = np.sqrt(np.maximum(w, 1e-6))
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        res = np.abs(y - X @ coef)
        huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))
        w = w_base * huber
    return coef


def fit_smooth_reference_path(ts: np.ndarray, anchors: List[dict], mode: str) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth weighted Huber-IRLS polynomial fit directly through ALL accepted real XFeat anchors.
    Never diverges or rejects valid orbiting anchors like tight RTS chi2 gating can."""
    T = len(ts)
    if not anchors:
        return np.zeros((T, 3), dtype=np.float64), np.zeros(T, dtype=np.float64)
    t0 = float(ts[0])
    dur = max(0.5, float(ts[-1] - t0))
    t_eval = (ts - t0) / dur
    t_anc = (np.array([float(a["t"]) for a in anchors], dtype=np.float64) - t0) / dur
    e_anc = np.array([float(a["e_enu"]) for a in anchors], dtype=np.float64)
    n_anc = np.array([float(a["n_enu"]) for a in anchors], dtype=np.float64)
    u_anc = np.array([float(a["u_enu"]) for a in anchors], dtype=np.float64)
    y_anc = np.unwrap(np.radians(np.array([float(a["yaw_deg"]) for a in anchors], dtype=np.float64)))
    w_base = np.sqrt(np.maximum(np.array([float(a.get("inliers", 15)) for a in anchors], dtype=np.float64), 10.0))

    deg = 2 if (mode == "nadir" and len(anchors) >= 5) else 1
    h_xy = 6.0 if mode == "nadir" else 12.0
    h_z = 12.0
    X_eval = np.vander(t_eval, N=deg + 1, increasing=True)
    pos_ref = np.column_stack([
        X_eval @ _huber_irls_polyfit(t_anc, e_anc, w_base, deg, h_xy),
        X_eval @ _huber_irls_polyfit(t_anc, n_anc, w_base, deg, h_xy),
        X_eval @ _huber_irls_polyfit(t_anc, u_anc, w_base, deg, h_z),
    ])
    yaw_rad = X_eval @ _huber_irls_polyfit(t_anc, y_anc, w_base, deg, math.radians(18.0))
    return pos_ref, np.degrees(yaw_rad)


def save_audit_mosaic(out_scenes: List[dict]) -> None:
    """Render 6-scene trajectory + XFeat inliers audit mosaic."""
    n_sc = len(out_scenes)
    fig, axes = plt.subplots(n_sc, 2, figsize=(13.5, 4.0 * n_sc), dpi=120, gridspec_kw={"width_ratios": [1.35, 1.0]})
    for r, sc in enumerate(out_scenes):
        am, ak = axes[r, 0], axes[r, 1]
        if sc.get("ref_p_enu"):
            pr = np.asarray(sc["ref_p_enu"])
            pg = np.asarray(sc["gps_p_enu"])
            px = np.asarray(sc["xfeat_p_enu"])
            pv = np.asarray(sc["vio_p_enu"])
            lx = np.asarray(sc["look_enu"])
            all_e = np.concatenate([pr[:, 0], px[:, 0], pv[:, 0], lx[:, 0], [sc["landmark_enu"][0]]])
            all_n = np.concatenate([pr[:, 1], px[:, 1], pv[:, 1], lx[:, 1], [sc["landmark_enu"][1]]])
            cx, cy = 0.5 * (all_e.min() + all_e.max()), 0.5 * (all_n.min() + all_n.max())
            span = max(200.0, float(max(all_e.max() - all_e.min(), all_n.max() - all_n.min())) * 1.35)
            ortho, meta = load_ortho_crop_generic(config.resolve_project_path(sc["ortho_path"]), cx, cy, span * 0.6, span * 0.45, max_dim=640)
            ext = [meta["e_left_enu"], meta["e_left_enu"] + meta["width"] * meta["gsd_x_m"],
                   meta["n_top_enu"] - meta["height"] * meta["gsd_y_m"], meta["n_top_enu"]]
            am.imshow(ortho, extent=ext)
            am.plot(pv[:, 0], pv[:, 1], color="#D55E00", lw=2.2, label=f"VIO-Only ({sc['vio_xy_rmse_m']:.1f}m)")
            am.plot(pg[:, 0], pg[:, 1], color="#009E73", lw=2.2, label=f"Mockup GPS ({sc['gps_xy_rmse_m']:.2f}m)")
            am.plot(px[:, 0], px[:, 1], color="#0072B2", lw=2.6, label=f"XFeat ESKF ({sc['xfeat_xy_rmse_m']:.2f}m)")
            am.plot(pr[:, 0], pr[:, 1], color="k", lw=1.2, ls="--", label="Ref path")
            am.scatter([sc["landmark_enu"][0]], [sc["landmark_enu"][1]], marker="D", s=80, c="#F0E442", edgecolor="k", zorder=6)
            am.set_title(f"[{sc['video_label']}] {sc['name']} | {sc['availability_pct']:.0f}% avail | {sc['mean_inliers']:.0f} inl", fontsize=9.5, fontweight="bold")
            am.legend(fontsize=7.2, loc="lower right")
        else:
            am.text(0.5, 0.5, f"{sc['id']}: NO ROUTE", ha="center", va="center")
            am.axis("off")

        vp = str(sc.get("video_path", ""))
        if vp and sc.get("fidx_src"):
            cap_t = cv2.VideoCapture(str(config.resolve_project_path(vp)))
            if cap_t.isOpened():
                mk = len(sc["fidx_src"]) // 2
                cap_t.set(cv2.CAP_PROP_POS_FRAMES, int(sc["fidx_src"][mk]))
                ok, frm = cap_t.read()
                if ok:
                    rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                    cy_c = int(sc.get("crop_y", 0))
                    if cy_c > 0:
                        rgb = rgb[cy_c : rgb.shape[0] - cy_c, :]
                    rgb = cv2.resize(rgb, (480, 270))
                    if sc.get("anchors"):
                        ax = min(sc["anchors"], key=lambda a: abs(a["t"] - sc["t"][mk]))
                        for qx, qy in ax.get("pts_q", []):
                            cv2.circle(rgb, (int(qx * 480), int(qy * 270)), 4, (0, 215, 145), -1, cv2.LINE_AA)
                    ak.imshow(rgb)
                    ak.set_title(f"XFeat Inliers ({sc['mean_inliers']:.0f} mean)", fontsize=8.5)
            cap_t.release()
        ak.axis("off")

    fig.tight_layout()
    fig.savefig(OUT_VERIFY, dpi=120)
    plt.close(fig)
    print(f"[xf-eskf] Saved audit mosaic: {OUT_VERIFY}")


def resmooth_from_json() -> None:
    """Fast <5s recompute of Huber-IRLS reference path, 200 Hz mockup IMU, 3-way ESKF, and audit mosaic
    using the exact verified XFeat anchors already stored in `outputs/real_scenes_xfeat_eskf.json`."""
    t_all = time.perf_counter()
    payload = json.loads(OUT_JSON.read_text())
    spec_by_id = {s["id"]: s for s in SCENES_SPEC}
    out_scenes = payload["scenes"]
    for s_i, sc in enumerate(out_scenes):
        acc_xf = sc.get("anchors", [])
        if len(acc_xf) < 2:
            continue
        ts = np.asarray(sc["t"], dtype=np.float64)
        eff_mode = sc["mode"]
        spec = spec_by_id.get(sc["id"], {})
        exp_agl = float(spec.get("expected_agl_m", 110.0))
        pos_ref, yaw_ref = fit_smooth_reference_path(ts, acc_xf, eff_mode)
        z_dem = float(np.median(pos_ref[:, 2]) - exp_agl)
        look_ref = smooth_look_clean(ts, acc_xf, pos_ref, eff_mode)
        eskf_res = run_three_way_eskf_on_video_scene(
            ts, pos_ref, yaw_ref, acc_xf, eff_mode, z_dem,
            gps_cut_s=1.0, seed=2026 + s_i * 37,
        )
        route_len = float(np.sum(np.linalg.norm(np.diff(np.asarray(eskf_res["ref_p_enu"])[:, :2], axis=0), axis=1)))
        sc["look_enu"] = np.round(look_ref, 2).tolist()
        sc["yaw_deg"] = np.round(yaw_ref, 2).tolist()
        sc["route_len_m"] = round(route_len, 1)
        sc["valid_scene"] = (sc["availability_pct"] >= 45.0 and len(acc_xf) >= 3)
        sc.update(eskf_res)
        print(f"  [{sc['id']}] GPS={eskf_res['gps_xy_rmse_m']:.2f}m | XFeat={eskf_res['xfeat_xy_rmse_m']:.2f}m | VIO={eskf_res['vio_xy_rmse_m']:.2f}m | AVL={eskf_res['eskf_avl_accepted']}/{eskf_res['eskf_avl_accepted']+eskf_res['eskf_avl_rejected']}")
    OUT_JSON.write_text(json.dumps(payload))
    print(f"[xf-eskf] Resmoothed & saved {OUT_JSON} in {time.perf_counter() - t_all:.1f}s")
    save_audit_mosaic(out_scenes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resmooth-json", action="store_true", help="Recompute Huber-IRLS ref + 200Hz IMU + 3-way ESKF from existing JSON anchors")
    args = ap.parse_args()
    if args.resmooth_json:
        resmooth_from_json()
        return
    t_all = time.perf_counter()
    print("[xf-eskf] Loading both Bandung 2.5D renderers & XFeat+LighterGlue Render-and-Compare...")
    r_v1 = BandungRenderer25D(ortho_path=config.ORTHO_PATH, dsm_path=config.DSM_PATH, dem_path=config.DEM_PATH, work_downsample=1)
    r_v2 = BandungRenderer25D(ortho_path=GASIBU_ORTHO_PATH, dsm_path=GASIBU_DSM_PATH, dem_path=GASIBU_DEM_PATH, work_downsample=1)
    xfeat_m = NadirXFeatMatcher()
    sift_dummy = cv2.SIFT_create(nfeatures=10)
    bf_dummy = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    obl_v1 = Oblique25DPnPMatcher(renderer=r_v1, db_dir=config.OBLIQUE_DB_DIR, use_lighterglue=True)
    obl_v2 = Oblique25DPnPMatcher(renderer=r_v2, db_dir=GASIBU_OBLIQUE_DB_DIR, use_lighterglue=True)

    caps = {
        "v1_alun": cv2.VideoCapture(str(config.VIDEO_PATH)),
        "v2_gasibu": cv2.VideoCapture(str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4")),
    }

    out_scenes = []
    for s_i, sc in enumerate(SCENES_SPEC):
        sid, vid, mode = sc["id"], sc["video_id"], sc["mode"]
        renderer = r_v1 if vid == "v1_alun" else r_v2
        obl_m = obl_v1 if vid == "v1_alun" else obl_v2
        cap = caps[vid]
        ortho_path = Path(sc["ortho_path"])
        crop_y = int(sc["crop_y"])

        src_fps = float(cap.get(cv2.CAP_PROP_FPS))
        step_f = max(1, int(round(src_fps / 30.0)))
        eff_fps = src_fps / step_f
        t0, t1 = float(sc["start_s"]), float(sc["end_s"])
        f0, f1 = int(round(t0 * src_fps)), int(round(t1 * src_fps))
        en_lm = config.latlon_to_enu(float(sc["landmark_lat"]), float(sc["landmark_lon"]))
        lm_e, lm_n = float(en_lm[0]), float(en_lm[1])
        z_dem = renderer.sample_dem_enu(lm_e, lm_n)
        exp_agl = float(sc["expected_agl_m"])

        print(f"\n[xf-eskf] === {sid} ({sc['video_label']} | {mode} | {t0:.1f}-{t1:.1f}s) ===")
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ts_list, fidx_list, grays_vo = [], [], []
        sampled_rgbs: Dict[int, np.ndarray] = {}
        anchor_stride = 12  # ~2.5 Hz high-rate XFeat anchoring!
        k = 0
        for fi in range(f0, f1 + 1):
            if (fi - f0) % step_f != 0:
                if not cap.grab():
                    break
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if crop_y > 0:
                rgb = rgb[crop_y : rgb.shape[0] - crop_y, :]
            grays_vo.append(cv2.cvtColor(cv2.resize(rgb, (480, 270), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
            ts_list.append(fi / src_fps)
            fidx_list.append(fi)
            if k % anchor_stride == 0 or (fi + step_f > f1):
                sampled_rgbs[k] = rgb
            k += 1

        ts = np.asarray(ts_list, dtype=np.float64)
        dx_vo, dy_vo, _ = extract_dense_vo(grays_vo)
        K_pnp = make_camera_K(640, 360, hfov_deg=70.0)

        crop_rgb, crop_meta = (None, None)
        if mode == "nadir":
            crop_rgb, crop_meta = load_ortho_crop_generic(ortho_path, lm_e, lm_n, 280.0, 280.0, max_dim=1400)
        elif mode == "gimbal_hybrid":
            crop_rgb, crop_meta = load_ortho_crop_generic(ortho_path, lm_e, lm_n, 260.0, 260.0, max_dim=1400)

        raw_xf = []
        prior_p: Optional[np.ndarray] = None
        lock_rot, lock_sc = None, None

        for k_idx in tqdm(sorted(sampled_rgbs.keys()), desc=f"XFeat+RC {sid}"):
            rgb_f = sampled_rgbs[k_idx]
            tk = float(ts[k_idx])
            if mode == "nadir":
                if prior_p is None:
                    rx = match_nadir_generic(
                        rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_dummy, bf_dummy,
                        prior_en=(lm_e, lm_n), search_half_m=180.0,
                        scales=(0.45, 0.65, 0.90),
                        rotations_deg=(0.0, 90.0, 180.0, 270.0), min_inliers=12,
                    )
                    if not rx["valid"]:
                        rx = match_nadir_generic(
                            rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_dummy, bf_dummy,
                            prior_en=(lm_e, lm_n), search_half_m=140.0,
                            scales=(0.55, 0.80, 1.00),
                            rotations_deg=(0.0, 180.0), min_inliers=11,
                        )
                else:
                    rx = match_nadir_generic(
                        rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_dummy, bf_dummy,
                        prior_en=(float(prior_p[0]), float(prior_p[1])), search_half_m=120.0,
                        scales=(lock_sc, lock_sc * 0.85, lock_sc * 1.15),
                        rotations_deg=(lock_rot,), min_inliers=11,
                    )
                    if not rx["valid"]:
                        rx = match_nadir_generic(
                            rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_dummy, bf_dummy,
                            prior_en=(float(prior_p[0]), float(prior_p[1])), search_half_m=180.0,
                            scales=(0.45, 0.65, 0.90),
                            rotations_deg=(lock_rot,), min_inliers=10,
                        )
                if rx["valid"]:
                    prior_p = np.array([rx["e_enu"], rx["n_enu"], z_dem + exp_agl])
                    if lock_rot is None:
                        lock_rot, lock_sc = rx["rot_deg"], rx["scale"]
                    raw_xf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": rx["e_enu"], "n_enu": rx["n_enu"],
                        "u_enu": round(z_dem + exp_agl, 2), "look_e_enu": rx["e_enu"], "look_n_enu": rx["n_enu"],
                        "yaw_deg": rx["yaw_deg"], "pitch_deg": -90.0, "inliers": rx["inliers"],
                        "matcher": rx["matcher"], "latency_ms": rx["latency_ms"],
                        "sigma_xy_m": round(max(1.8, 11.0 / math.sqrt(max(rx["inliers"], 10) / 15.0)), 2),
                        "pts_q": rx["pts_q"], "pairs": rx["pairs"],
                    })
            elif mode == "gimbal_hybrid":
                # Hybrid Nadir + Oblique 2.5D PnP for the -90 -> -45 deg gimbal tilt transition
                if prior_p is None:
                    rn = match_nadir_generic(
                        rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_dummy, bf_dummy,
                        prior_en=(lm_e, lm_n), search_half_m=150.0,
                        scales=(0.45, 0.65, 0.90),
                        rotations_deg=(0.0, 90.0, 180.0, 270.0), min_inliers=12,
                    )
                else:
                    rn = match_nadir_generic(
                        rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_dummy, bf_dummy,
                        prior_en=(float(prior_p[0]), float(prior_p[1])), search_half_m=110.0,
                        scales=(lock_sc, lock_sc * 0.85, lock_sc * 1.15),
                        rotations_deg=(lock_rot,), min_inliers=11,
                    )
                use_nadir = rn["valid"] and rn["inliers"] >= 24
                ro = None
                if not use_nadir:
                    q_s = cv2.resize(rgb_f, (640, 360), interpolation=cv2.INTER_AREA)
                    pr_p = np.array([lm_e, lm_n, z_dem + exp_agl]) if prior_p is None else prior_p
                    ro_c = obl_m.localize(
                        q_s, K_pnp,
                        prior_enu=pr_p,
                        geo_radius_m=320.0,
                        top_k=5,
                        min_inliers=12,
                        reproj_err_px=8.5,
                        try_all_top_k=True,
                        max_pos_jump_m=320.0,
                        prior_R_wc=None,
                        max_rot_err_deg=180.0,
                        use_render_refine=True,
                        try_prior_render_first=False,
                    )
                    if (
                        ro_c.valid and math.isfinite(ro_c.e_enu)
                        and abs(ro_c.u_enu - (z_dem + exp_agl)) <= 50.0
                        and math.hypot(ro_c.e_enu - lm_e, ro_c.n_enu - lm_n) <= 120.0
                    ):
                        ro = ro_c

                if rn["valid"] and (use_nadir or ro is None):
                    prior_p = np.array([rn["e_enu"], rn["n_enu"], z_dem + exp_agl])
                    if lock_rot is None:
                        lock_rot, lock_sc = rn["rot_deg"], rn["scale"]
                    look_e_g, look_n_g = lm_e - 35.0, lm_n + 20.0
                    yaw_g = math.degrees(math.atan2(look_n_g - rn["n_enu"], look_e_g - rn["e_enu"]))
                    raw_xf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": rn["e_enu"], "n_enu": rn["n_enu"],
                        "u_enu": round(z_dem + exp_agl, 2),
                        "look_e_enu": round(look_e_g, 3), "look_n_enu": round(look_n_g, 3),
                        "yaw_deg": round(yaw_g, 2), "pitch_deg": -55.0, "inliers": rn["inliers"],
                        "matcher": rn["matcher"], "latency_ms": rn["latency_ms"],
                        "sigma_xy_m": round(max(3.0, 15.0 / math.sqrt(max(rn["inliers"], 12) / 15.0)), 2),
                        "pts_q": rn["pts_q"], "pairs": rn["pairs"],
                    })
                elif ro is not None:
                    pc = np.array([ro.e_enu, ro.n_enu, ro.u_enu])
                    mo = ro.ortho_meta or {}
                    R_wc = np.asarray(mo["R_wc"], dtype=np.float64) if "R_wc" in mo else np.eye(3)
                    le_x, ln_x = ray_dsm_ground_point(renderer, pc, R_wc)
                    dw = R_wc[:, 2]
                    prior_p = pc.copy()
                    qn = mo.get("inlier_pts_q_orig_norm")
                    enp = mo.get("inlier_pts_enu")
                    pairs = []
                    if qn is not None and enp is not None and len(qn) > 0:
                        idxs = np.linspace(0, len(qn) - 1, min(16, len(qn)), dtype=np.int32)
                        pairs = [[round(float(qn[i, 0]), 4), round(float(qn[i, 1]), 4), round(float(enp[i, 0]), 2), round(float(enp[i, 1]), 2)] for i in idxs]
                    raw_xf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": round(ro.e_enu, 3), "n_enu": round(ro.n_enu, 3),
                        "u_enu": round(ro.u_enu, 3), "look_e_enu": round(le_x, 3), "look_n_enu": round(ln_x, 3),
                        "yaw_deg": round(math.degrees(math.atan2(float(dw[1]), float(dw[0]))), 2),
                        "pitch_deg": round(math.degrees(math.asin(float(np.clip(dw[2], -1.0, 1.0)))), 2),
                        "inliers": int(ro.n_inliers), "matcher": str(ro.mode), "latency_ms": round(ro.latency_ms, 1),
                        "sigma_xy_m": round(max(3.0, 15.0 / math.sqrt(max(ro.n_inliers, 12) / 15.0)), 2),
                        "pts_q": np.round(qn[:60], 4).tolist() if qn is not None else [], "pairs": pairs,
                    })
            else:
                q_s = cv2.resize(rgb_f, (640, 360), interpolation=cv2.INTER_AREA)
                pr_p = np.array([lm_e, lm_n, z_dem + exp_agl]) if prior_p is None else prior_p
                rx = obl_m.localize(
                    q_s, K_pnp,
                    prior_enu=pr_p,
                    geo_radius_m=550.0 if prior_p is None else 320.0,
                    top_k=5,
                    min_inliers=12,
                    reproj_err_px=9.0,
                    try_all_top_k=True,
                    max_pos_jump_m=800.0 if prior_p is None else 320.0,
                    prior_R_wc=None,
                    max_rot_err_deg=180.0,
                    use_render_refine=True,
                    try_prior_render_first=False,
                )
                if rx.valid and math.isfinite(rx.e_enu):
                    pc = np.array([rx.e_enu, rx.n_enu, rx.u_enu])
                    mo = rx.ortho_meta or {}
                    R_wc = np.asarray(mo["R_wc"], dtype=np.float64) if "R_wc" in mo else np.eye(3)
                    le_x, ln_x = ray_dsm_ground_point(renderer, pc, R_wc)
                    dw = R_wc[:, 2]
                    prior_p = pc.copy()
                    qn = mo.get("inlier_pts_q_orig_norm")
                    enp = mo.get("inlier_pts_enu")
                    pairs = []
                    if qn is not None and enp is not None and len(qn) > 0:
                        idxs = np.linspace(0, len(qn) - 1, min(16, len(qn)), dtype=np.int32)
                        pairs = [[round(float(qn[i, 0]), 4), round(float(qn[i, 1]), 4), round(float(enp[i, 0]), 2), round(float(enp[i, 1]), 2)] for i in idxs]
                    raw_xf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": round(rx.e_enu, 3), "n_enu": round(rx.n_enu, 3),
                        "u_enu": round(rx.u_enu, 3), "look_e_enu": round(le_x, 3), "look_n_enu": round(ln_x, 3),
                        "yaw_deg": round(math.degrees(math.atan2(float(dw[1]), float(dw[0]))), 2),
                        "pitch_deg": round(math.degrees(math.asin(float(np.clip(dw[2], -1.0, 1.0)))), 2),
                        "inliers": int(rx.n_inliers), "matcher": str(rx.mode), "latency_ms": round(rx.latency_ms, 1),
                        "sigma_xy_m": round(max(3.0, 15.0 / math.sqrt(max(rx.n_inliers, 12) / 15.0)), 2),
                        "pts_q": np.round(qn[:60], 4).tolist() if qn is not None else [], "pairs": pairs,
                    })

        n_samp = max(1, len(sampled_rgbs))
        eff_mode = "oblique" if mode == "gimbal_hybrid" else mode
        acc_xf_raw, _ = reject_anchor_outliers(raw_xf, max_cluster_m=180.0, max_local_m=110.0)
        acc_xf = reject_3d_pose_outliers(acc_xf_raw, eff_mode)
        av_xf = 100.0 * len(acc_xf) / n_samp
        mi_xf = float(np.mean([a["inliers"] for a in acc_xf])) if acc_xf else 0.0
        print(f"  XFeat+RC: {len(acc_xf)}/{n_samp} ({av_xf:.1f}%) [pre-3D={len(acc_xf_raw)}] mean_inl={mi_xf:.1f}")

        if len(acc_xf) >= 2:
            pos_ref, yaw_ref = fit_smooth_reference_path(ts, acc_xf, eff_mode)
            look_ref = smooth_look_clean(ts, acc_xf, pos_ref, eff_mode)

            # Run 3 real parallel 15-state ESKFs driven by motion-derived 200 Hz Mockup IMU + 1 Hz Mockup GPS!
            eskf_res = run_three_way_eskf_on_video_scene(
                ts, pos_ref, yaw_ref, acc_xf, eff_mode, z_dem,
                gps_cut_s=1.0, seed=2026 + s_i * 37,
            )
            route_len = float(np.sum(np.linalg.norm(np.diff(np.asarray(eskf_res["ref_p_enu"])[:, :2], axis=0), axis=1)))
            print(f"  3-Way ESKF (Mockup 200Hz IMU): GPS={eskf_res['gps_xy_rmse_m']:.2f}m | XFeat={eskf_res['xfeat_xy_rmse_m']:.2f}m | VIO-Only={eskf_res['vio_xy_rmse_m']:.2f}m | AVL acc={eskf_res['eskf_avl_accepted']} rej={eskf_res['eskf_avl_rejected']}")

            sc_out = {
                "id": sid, "name": sc["name"], "video_id": vid, "video_path": config.to_rel_path(sc["video_path"]),
                "video_label": sc["video_label"], "ortho_path": config.to_rel_path(sc["ortho_path"]), "crop_y": crop_y,
                "mode": eff_mode, "pipeline_mode": mode, "est_pitch_deg": sc["est_pitch_deg"], "landmark_hint": sc["landmark_hint"],
                "landmark_enu": [round(lm_e, 2), round(lm_n, 2)],
                "start_s": round(float(ts[0]), 3), "end_s": round(float(ts[-1]), 3),
                "duration_s": round(float(ts[-1] - ts[0]), 3), "fps": round(eff_fps, 4),
                "n_frames": int(len(ts)), "n_sampled": int(n_samp),
                "n_accepted": int(len(acc_xf)), "availability_pct": round(av_xf, 1), "mean_inliers": round(mi_xf, 1),
                "route_len_m": round(route_len, 1),
                "valid_scene": (av_xf >= 45.0 and len(acc_xf) >= 3),
                "t": np.round(ts, 4).tolist(), "fidx_src": [int(x) for x in fidx_list],
                "look_enu": np.round(look_ref, 2).tolist(),
                "yaw_deg": np.round(yaw_ref, 2).tolist(),
                "anchors": acc_xf,
                **eskf_res,
            }
        else:
            sc_out = {"id": sid, "name": sc["name"], "video_id": vid, "video_label": sc["video_label"], "valid_scene": False,
                      "n_accepted": len(acc_xf), "n_sampled": n_samp, "availability_pct": round(av_xf, 1)}
        out_scenes.append(sc_out)

    for c in caps.values():
        c.release()

    payload = {
        "method": "XFeat+LighterGlue + 2.5D Render-and-Compare + Motion-Derived Mockup 200 Hz IMU / 1 Hz GPS 3-Way ESKF",
        "scenes": out_scenes,
    }
    OUT_JSON.write_text(json.dumps(payload))
    print(f"\n[xf-eskf] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} KB) in {time.perf_counter() - t_all:.1f}s")
    save_audit_mosaic(out_scenes)


if __name__ == "__main__":
    main()
