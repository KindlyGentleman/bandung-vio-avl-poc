"""Dual-Video Seamless Localization Runner (XFeat + SIFT) across BOTH Bandung videos:
  - Video 1 (`lUM1ZNByNR8`, `data/bandung_drone_2026.mp4`, Alun-Alun / Kepatihan / Masjid Raya)
  - Video 2 (`f6CnHROjsK4`, `data/bandung_gasibu_pasupati.mp4`, Gedung Sate / Lapang Gasibu / Pasupati)

Strictly `NO IMU / VIDEO-ONLY`:
  - Processes each continuous uncut scene completely independently (zero state across cuts).
  - Runs BOTH **XFeat/LighterGlue** AND **OpenCV SIFT** at ~2 Hz per scene:
      * Nadir: multi-scale + rotation bootstrap against georeferenced Z19 ortho crop -> MAGSAC homography
      * Oblique: 3-stage DINOv2+GeM -> LighterGlue (or SIFT) -> 2.5D DSM PnP+LM in local ENU
  - Computes real consecutive-frame optical-flow VO at 30 FPS and runs bidirectional
    Rauch-Tung-Striebel (RTS) Kalman smoothing separately for XFeat AND SIFT.
  - Saves exact correspondence pairs `[[qx, qy, ref_e, ref_n], ...]` for cross-panel match lines.
  - Outputs:
      * `outputs/real_scenes_dual.json`
      * `outputs/dual_video_routes_verify.png` (mandatory visual audit mosaic!)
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
from video_eval.run_gasibu_localization import (
    extract_dense_vo,
    make_camera_K,
    ray_dsm_ground_point,
    reject_anchor_outliers,
    rts_smooth_scene,
)

OUT_JSON = config.OUTPUTS_DIR / "real_scenes_dual.json"
OUT_VERIFY = config.OUTPUTS_DIR / "dual_video_routes_verify.png"

SCENES_SPEC: List[dict] = [
    # --- Video 1: lUM1ZNByNR8 (Alun-Alun / Kepatihan / Masjid Raya) ---
    {
        "id": "kepatihan_nadir",
        "name": "Jl. Kepatihan (−90° Nadir)",
        "video_id": "v1_alun",
        "video_path": str(config.VIDEO_PATH),
        "video_label": "lUM1ZNByNR8",
        "ortho_path": str(config.ORTHO_PATH),
        "crop_y": 0,
        "start_s": 138.0,
        "end_s": 147.0,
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
        "start_s": 172.5,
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
        "mode": "oblique",
        "est_pitch_deg": -55.0,
        "landmark_hint": "alun_alun",
        "landmark_lat": -6.9218,
        "landmark_lon": 107.6071,
        "expected_agl_m": 115.0,
    },
    # --- Video 2: f6CnHROjsK4 (Gedung Sate / Gasibu / Pasupati) ---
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
        "end_s": 149.1,
        "mode": "oblique",
        "est_pitch_deg": -45.0,
        "landmark_hint": "lapang_gasibu",
        "landmark_lat": -6.9003,
        "landmark_lon": 107.6187,
        "expected_agl_m": 115.0,
    },
    {
        "id": "pasupati_approach_oblique",
        "name": "Pasupati Approach (−45° Oblique)",
        "video_id": "v2_gasibu",
        "video_path": str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4"),
        "video_label": "f6CnHROjsK4",
        "ortho_path": str(GASIBU_ORTHO_PATH),
        "crop_y": 22,
        "start_s": 188.6,
        "end_s": 198.0,
        "mode": "oblique",
        "est_pitch_deg": -45.0,
        "landmark_hint": "pasupati_pylon",
        "landmark_lat": -6.8994,
        "landmark_lon": 107.6062,
        "expected_agl_m": 120.0,
    },
    {
        "id": "pasupati_orbit_oblique",
        "name": "Pasupati Pylon (−45° Oblique)",
        "video_id": "v2_gasibu",
        "video_path": str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4"),
        "video_label": "f6CnHROjsK4",
        "ortho_path": str(GASIBU_ORTHO_PATH),
        "crop_y": 22,
        "start_s": 206.9,
        "end_s": 215.4,
        "mode": "oblique",
        "est_pitch_deg": -45.0,
        "landmark_hint": "pasupati_pylon",
        "landmark_lat": -6.8994,
        "landmark_lon": 107.6062,
        "expected_agl_m": 115.0,
    },
]


def load_ortho_crop_generic(ortho_path: Path, e_c: float, n_c: float, half_w_m: float, half_h_m: float, max_dim: int = 1600):
    with rasterio.open(ortho_path) as src:
        el = float(src.transform.c - config.E0_UTM)
        nt = float(src.transform.f - config.N0_UTM)
        gx = float(abs(src.transform.a))
        gy = float(abs(src.transform.e))
        c0 = int(np.clip((e_c - half_w_m - el) / gx, 0, src.width - 100))
        c1 = int(np.clip((e_c + half_w_m - el) / gx, c0 + 100, src.width))
        r0 = int(np.clip((nt - (n_c + half_h_m)) / gy, 0, src.height - 100))
        r1 = int(np.clip((nt - (n_c - half_h_m)) / gy, r0 + 100, src.height))
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        sc = min(1.0, max_dim / max(c1 - c0, r1 - r0))
        ow = int(round((c1 - c0) * sc))
        oh = int(round((r1 - r0) * sc))
        rgb = np.transpose(src.read(window=win, out_shape=(3, oh, ow), resampling=rasterio.enums.Resampling.bilinear), (1, 2, 0)).copy()
        meta = {
            "e_left_enu": el + c0 * gx,
            "n_top_enu": nt - r0 * gy,
            "gsd_x_m": gx * ((c1 - c0) / ow),
            "gsd_y_m": gy * ((r1 - r0) / oh),
            "width": ow,
            "height": oh,
        }
    return rgb, meta


def _unrotate_norm(pts_norm: np.ndarray, rot_d: float, M_inv: Optional[np.ndarray], bw: int, bh: int) -> np.ndarray:
    if rot_d == 90.0:
        return np.column_stack([pts_norm[:, 1], 1.0 - pts_norm[:, 0]])
    if rot_d == 180.0:
        return np.column_stack([1.0 - pts_norm[:, 0], 1.0 - pts_norm[:, 1]])
    if rot_d == 270.0:
        return np.column_stack([1.0 - pts_norm[:, 1], pts_norm[:, 0]])
    if M_inv is not None:
        p = np.column_stack([pts_norm[:, 0] * bw, pts_norm[:, 1] * bh, np.ones(len(pts_norm))])
        po = (M_inv @ p.T).T
        return np.clip(np.column_stack([po[:, 0] / bw, po[:, 1] / bh]), 0.0, 1.0)
    return pts_norm


def match_nadir_generic(
    frame_rgb: np.ndarray,
    crop_rgb: np.ndarray,
    crop_meta: dict,
    matcher_kind: str,  # "xfeat" or "sift"
    xfeat_m: NadirXFeatMatcher,
    sift_det: cv2.SIFT,
    sift_bf: cv2.BFMatcher,
    prior_en: Optional[Tuple[float, float]] = None,
    search_half_m: float = 160.0,
    scales: Tuple[float, ...] = (0.45, 0.65, 0.90),
    rotations_deg: Tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
    min_inliers: int = 12,
) -> dict:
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
            "gsd_x_m": gx, "gsd_y_m": gy,
            "width": c1 - c0, "height": r1 - r0,
        }
    else:
        ref_sub, sub_meta = crop_rgb, crop_meta

    ref_enh = enhance_for_matching(ref_sub)
    ref_gray = cv2.cvtColor(ref_enh, cv2.COLOR_RGB2GRAY) if matcher_kind == "sift" else None
    kr, dr = sift_det.detectAndCompute(ref_gray, None) if matcher_kind == "sift" else (None, None)

    qf_h, qf_w = frame_rgb.shape[:2]
    q_base = cv2.resize(frame_rgb, (640, int(round(qf_h * (640.0 / qf_w)))), interpolation=cv2.INTER_AREA)

    best = {"valid": False, "inliers": 0, "matches": 0, "e_enu": float("nan"), "n_enu": float("nan"),
            "yaw_deg": 0.0, "scale": 0.65, "rot_deg": 0.0, "matcher": matcher_kind,
            "pts_q": [], "pairs": [], "latency_ms": 0.0}

    xfeat = xfeat_m.xfeat
    use_lg = (matcher_kind == "xfeat") and bool(getattr(xfeat, "kornia_available", False))
    d1_lg = None
    if use_lg:
        try:
            d1_lg = xfeat.detectAndCompute(xfeat.parse_input(ref_enh), top_k=1536)[0]
            d1_lg["image_size"] = (ref_enh.shape[1], ref_enh.shape[0])
        except Exception:
            use_lg = False

    for rot_d in rotations_deg:
        M_inv = None
        if rot_d == 0.0:
            q_rot = q_base
        elif rot_d == 90.0:
            q_rot = cv2.rotate(q_base, cv2.ROTATE_90_CLOCKWISE)
        elif rot_d == 180.0:
            q_rot = cv2.rotate(q_base, cv2.ROTATE_180)
        elif rot_d == 270.0:
            q_rot = cv2.rotate(q_base, cv2.ROTATE_90_COUNTERCLOCKWISE)
        else:
            M = cv2.getRotationMatrix2D((q_base.shape[1] * 0.5, q_base.shape[0] * 0.5), -rot_d, 1.0)
            q_rot = cv2.warpAffine(q_base, M, (q_base.shape[1], q_base.shape[0]))
            M_inv = cv2.invertAffineTransform(M)

        for sc in scales:
            nw = max(160, int(round(q_rot.shape[1] * sc)))
            nh = max(120, int(round(q_rot.shape[0] * sc)))
            if nw >= ref_enh.shape[1] * 1.15 or nh >= ref_enh.shape[0] * 1.15:
                continue
            q_sc = cv2.resize(q_rot, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
            q_enh = enhance_for_matching(q_sc)

            mk_q = np.empty((0, 2), dtype=np.float32)
            mk_r = np.empty((0, 2), dtype=np.float32)
            m_name = matcher_kind

            if matcher_kind == "xfeat":
                if use_lg and d1_lg is not None:
                    try:
                        d0 = xfeat.detectAndCompute(xfeat.parse_input(q_enh), top_k=1024)[0]
                        d0["image_size"] = (nw, nh)
                        mq, mr, _ = xfeat.match_lighterglue(d0, d1_lg, min_conf=0.10)
                        mk_q = np.asarray(mq, dtype=np.float32)
                        mk_r = np.asarray(mr, dtype=np.float32)
                        m_name = "xfeat_lg"
                    except Exception:
                        pass
                if len(mk_q) < min_inliers:
                    try:
                        mq, mr = xfeat.match_xfeat_star(q_enh, ref_enh, top_k=1400)
                        if len(mq) > len(mk_q):
                            mk_q = np.asarray(mq, dtype=np.float32)
                            mk_r = np.asarray(mr, dtype=np.float32)
                            m_name = "xfeat_star"
                    except (IndexError, RuntimeError):
                        pass
            else:
                if dr is not None and len(kr) >= 4:
                    kq, dq = sift_det.detectAndCompute(cv2.cvtColor(q_enh, cv2.COLOR_RGB2GRAY), None)
                    if dq is not None and len(kq) >= 4:
                        raw = sift_bf.knnMatch(dq, dr, k=2)
                        pq, pr = [], []
                        for pair in raw:
                            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                                pq.append(kq[pair[0].queryIdx].pt)
                                pr.append(kr[pair[0].trainIdx].pt)
                        if pq:
                            mk_q = np.asarray(pq, dtype=np.float32)
                            mk_r = np.asarray(pr, dtype=np.float32)
                            m_name = "sift"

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
            if not (0.18 <= det <= 4.8):
                continue
            ctr_r = cv2.perspectiveTransform(np.array([[[nw * 0.5, nh * 0.5]]], dtype=np.float32), H)[0, 0]
            if not (0 <= ctr_r[0] < ref_enh.shape[1] and 0 <= ctr_r[1] < ref_enh.shape[0]):
                continue
            top_r = cv2.perspectiveTransform(np.array([[[nw * 0.5, nh * 0.2]]], dtype=np.float32), H)[0, 0]
            yaw_deg = math.degrees(math.atan2(-(top_r[1] - ctr_r[1]) * gy, (top_r[0] - ctr_r[0]) * gx))
            e_enu = sub_meta["e_left_enu"] + float(ctr_r[0]) * gx
            n_enu = sub_meta["n_top_enu"] - float(ctr_r[1]) * gy

            pq_in = mk_q[inl]
            pr_in = mk_r[inl]
            qn = _unrotate_norm(np.column_stack([pq_in[:, 0] / nw, pq_in[:, 1] / nh]), rot_d, M_inv, q_base.shape[1], q_base.shape[0])
            en_pts = np.column_stack([sub_meta["e_left_enu"] + pr_in[:, 0] * gx, sub_meta["n_top_enu"] - pr_in[:, 1] * gy])
            idxs = np.linspace(0, len(qn) - 1, min(16, len(qn)), dtype=np.int32)
            pairs = [[round(float(qn[i, 0]), 4), round(float(qn[i, 1]), 4), round(float(en_pts[i, 0]), 2), round(float(en_pts[i, 1]), 2)] for i in idxs]

            best = {
                "valid": True, "inliers": n_inl, "matches": int(len(mk_q)),
                "e_enu": round(e_enu, 3), "n_enu": round(n_enu, 3), "yaw_deg": round(yaw_deg, 2),
                "scale": round(sc, 3), "rot_deg": float(rot_d), "matcher": m_name,
                "pts_q": np.round(qn[:60], 4).tolist(), "pairs": pairs,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            if (n_inl >= 42 and prior_en is not None) or (n_inl >= 35 and len(rotations_deg) > 4):
                return best

    best["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return best


def smooth_look_clean(ts: np.ndarray, anchors: List[dict], pos_s: np.ndarray, mode: str) -> np.ndarray:
    if mode != "oblique":
        return pos_s[:, :2].copy()
    good = [a for a in anchors if 40.0 <= math.hypot(a["look_e_enu"] - a["e_enu"], a["look_n_enu"] - a["n_enu"]) <= 380.0]
    if len(good) >= 2:
        ta = np.array([a["t"] for a in good], dtype=np.float64)
        le = np.interp(ts, ta, [a["look_e_enu"] for a in good])
        ln = np.interp(ts, ta, [a["look_n_enu"] for a in good])
        if len(ts) > 15:
            win = np.hanning(15); win /= win.sum()
            le = np.convolve(np.pad(le, 7, mode="edge"), win, mode="valid")
            ln = np.convolve(np.pad(ln, 7, mode="edge"), win, mode="valid")
        return np.column_stack([le, ln])
    return np.array([[a["look_e_enu"], a["look_n_enu"]] for a in anchors]).mean(axis=0) * np.ones((len(ts), 2))


def main() -> None:
    t_all = time.perf_counter()
    print("[dual] Loading both Bandung 2.5D renderers & XFeat/SIFT/DINOv2 matchers...")
    r_v1 = BandungRenderer25D(ortho_path=config.ORTHO_PATH, dsm_path=config.DSM_PATH, dem_path=config.DEM_PATH, work_downsample=1)
    r_v2 = BandungRenderer25D(ortho_path=GASIBU_ORTHO_PATH, dsm_path=GASIBU_DSM_PATH, dem_path=GASIBU_DEM_PATH, work_downsample=1)
    xfeat_m = NadirXFeatMatcher()
    sift_det = cv2.SIFT_create(nfeatures=2000)
    sift_bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    obl_v1 = Oblique25DPnPMatcher(renderer=r_v1, db_dir=config.OBLIQUE_DB_DIR, use_lighterglue=True)
    obl_v2 = Oblique25DPnPMatcher(renderer=r_v2, db_dir=GASIBU_OBLIQUE_DB_DIR, use_lighterglue=True)

    caps = {
        "v1_alun": cv2.VideoCapture(str(config.VIDEO_PATH)),
        "v2_gasibu": cv2.VideoCapture(str(config.DATA_DIR / "bandung_gasibu_pasupati.mp4")),
    }
    lm_v1 = json.loads(config.LANDMARKS_JSON_PATH.read_text())["landmarks"]
    lm_v2 = json.loads(GASIBU_LANDMARKS_PATH.read_text())["landmarks"]

    out_scenes = []
    for sc in SCENES_SPEC:
        sid = sc["id"]
        vid = sc["video_id"]
        mode = sc["mode"]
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

        print(f"\n[dual] === {sid} ({sc['video_label']} | {mode} | {t0:.1f}-{t1:.1f}s) ===")
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ts_list, fidx_list, grays_vo = [], [], []
        sampled_rgbs: Dict[int, np.ndarray] = {}
        anchor_stride = 18  # ~1.67 Hz (fast + smooth RTS)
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

        raw_xf, raw_sf = [], []
        prior_xf, prior_sf = None, None
        lock_rot_xf, lock_sc_xf = None, None
        lock_rot_sf, lock_sc_sf = None, None

        for k_idx in tqdm(sorted(sampled_rgbs.keys()), desc=f"Dual {sid}"):
            rgb_f = sampled_rgbs[k_idx]
            tk = float(ts[k_idx])
            if mode == "nadir":
                # XFeat
                if prior_xf is None:
                    rx = match_nadir_generic(rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_det, sift_bf,
                                             prior_en=(lm_e, lm_n), search_half_m=220.0, scales=(0.45, 0.65, 0.90),
                                             rotations_deg=(0.0, 90.0, 180.0, 270.0), min_inliers=12)
                else:
                    rx = match_nadir_generic(rgb_f, crop_rgb, crop_meta, "xfeat", xfeat_m, sift_det, sift_bf,
                                             prior_en=(float(prior_xf[0]), float(prior_xf[1])), search_half_m=120.0,
                                             scales=(lock_sc_xf, lock_sc_xf * 0.85, lock_sc_xf * 1.15),
                                             rotations_deg=(lock_rot_xf,), min_inliers=12)
                if rx["valid"]:
                    prior_xf = np.array([rx["e_enu"], rx["n_enu"], z_dem + exp_agl])
                    if lock_rot_xf is None:
                        lock_rot_xf, lock_sc_xf = rx["rot_deg"], rx["scale"]
                    raw_xf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": rx["e_enu"], "n_enu": rx["n_enu"],
                        "u_enu": round(z_dem + exp_agl, 2), "look_e_enu": rx["e_enu"], "look_n_enu": rx["n_enu"],
                        "yaw_deg": rx["yaw_deg"], "pitch_deg": -90.0, "inliers": rx["inliers"],
                        "matcher": rx["matcher"], "latency_ms": rx["latency_ms"],
                        "sigma_xy_m": round(max(2.5, 14.0 / math.sqrt(max(rx["inliers"], 10) / 15.0)), 2),
                        "pts_q": rx["pts_q"], "pairs": rx["pairs"],
                    })
                # SIFT
                if prior_sf is None:
                    rs = match_nadir_generic(rgb_f, crop_rgb, crop_meta, "sift", xfeat_m, sift_det, sift_bf,
                                             prior_en=(lm_e, lm_n), search_half_m=220.0, scales=(0.45, 0.65, 0.90),
                                             rotations_deg=(0.0, 90.0, 180.0, 270.0), min_inliers=12)
                else:
                    rs = match_nadir_generic(rgb_f, crop_rgb, crop_meta, "sift", xfeat_m, sift_det, sift_bf,
                                             prior_en=(float(prior_sf[0]), float(prior_sf[1])), search_half_m=120.0,
                                             scales=(lock_sc_sf, lock_sc_sf * 0.85, lock_sc_sf * 1.15),
                                             rotations_deg=(lock_rot_sf,), min_inliers=12)
                if rs["valid"]:
                    prior_sf = np.array([rs["e_enu"], rs["n_enu"], z_dem + exp_agl])
                    if lock_rot_sf is None:
                        lock_rot_sf, lock_sc_sf = rs["rot_deg"], rs["scale"]
                    raw_sf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": rs["e_enu"], "n_enu": rs["n_enu"],
                        "u_enu": round(z_dem + exp_agl, 2), "look_e_enu": rs["e_enu"], "look_n_enu": rs["n_enu"],
                        "yaw_deg": rs["yaw_deg"], "pitch_deg": -90.0, "inliers": rs["inliers"],
                        "matcher": "sift", "latency_ms": rs["latency_ms"],
                        "sigma_xy_m": round(max(2.8, 16.0 / math.sqrt(max(rs["inliers"], 10) / 15.0)), 2),
                        "pts_q": rs["pts_q"], "pairs": rs["pairs"],
                    })
            else:
                q_s = cv2.resize(rgb_f, (640, 360), interpolation=cv2.INTER_AREA)
                pr_x = np.array([lm_e, lm_n, z_dem + exp_agl]) if prior_xf is None else prior_xf
                pr_s = np.array([lm_e, lm_n, z_dem + exp_agl]) if prior_sf is None else prior_sf
                geo_rx = 550.0 if prior_xf is None else 320.0
                geo_rs = 550.0 if prior_sf is None else 320.0
                rx = obl_m.localize(q_s, K_pnp, prior_enu=pr_x, geo_radius_m=geo_rx, top_k=5,
                                    min_inliers=12, reproj_err_px=9.0, try_all_top_k=True, max_pos_jump_m=800.0 if prior_xf is None else 320.0,
                                    prior_R_wc=None, max_rot_err_deg=180.0)
                if rx.valid and math.isfinite(rx.e_enu):
                    pc = np.array([rx.e_enu, rx.n_enu, rx.u_enu])
                    mo = rx.ortho_meta or {}
                    R_wc = np.asarray(mo["R_wc"], dtype=np.float64) if "R_wc" in mo else np.eye(3)
                    le_x, ln_x = ray_dsm_ground_point(renderer, pc, R_wc)
                    dw = R_wc[:, 2]
                    prior_xf = pc.copy()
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
                        "sigma_xy_m": round(max(4.0, 22.0 / math.sqrt(max(rx.n_inliers, 10) / 14.0)), 2),
                        "pts_q": np.round(qn[:60], 4).tolist() if qn is not None else [], "pairs": pairs,
                    })

                rs = obl_m.localize_sift(q_s, K_pnp, prior_enu=pr_s, geo_radius_m=geo_rs, top_k=5,
                                         min_inliers=12, reproj_err_px=9.0, try_all_top_k=True, max_pos_jump_m=800.0 if prior_sf is None else 320.0,
                                         prior_R_wc=None, max_rot_err_deg=180.0)
                if rs.valid and math.isfinite(rs.e_enu):
                    pc = np.array([rs.e_enu, rs.n_enu, rs.u_enu])
                    mo = rs.ortho_meta or {}
                    R_wc = np.asarray(mo["R_wc"], dtype=np.float64) if "R_wc" in mo else np.eye(3)
                    le_s, ln_s = ray_dsm_ground_point(renderer, pc, R_wc)
                    dw = R_wc[:, 2]
                    prior_sf = pc.copy()
                    qn = mo.get("inlier_pts_q_orig_norm")
                    enp = mo.get("inlier_pts_enu")
                    pairs = []
                    if qn is not None and enp is not None and len(qn) > 0:
                        idxs = np.linspace(0, len(qn) - 1, min(16, len(qn)), dtype=np.int32)
                        pairs = [[round(float(qn[i, 0]), 4), round(float(qn[i, 1]), 4), round(float(enp[i, 0]), 2), round(float(enp[i, 1]), 2)] for i in idxs]
                    raw_sf.append({
                        "k": int(k_idx), "t": round(tk, 3), "e_enu": round(rs.e_enu, 3), "n_enu": round(rs.n_enu, 3),
                        "u_enu": round(rs.u_enu, 3), "look_e_enu": round(le_s, 3), "look_n_enu": round(ln_s, 3),
                        "yaw_deg": round(math.degrees(math.atan2(float(dw[1]), float(dw[0]))), 2),
                        "pitch_deg": round(math.degrees(math.asin(float(np.clip(dw[2], -1.0, 1.0)))), 2),
                        "inliers": int(rs.n_inliers), "matcher": "oblique_25d_pnp_sift", "latency_ms": round(rs.latency_ms, 1),
                        "sigma_xy_m": round(max(4.5, 24.0 / math.sqrt(max(rs.n_inliers, 10) / 14.0)), 2),
                        "pts_q": np.round(qn[:60], 4).tolist() if qn is not None else [], "pairs": pairs,
                    })

        n_samp = max(1, len(sampled_rgbs))
        acc_xf, _ = reject_anchor_outliers(raw_xf)
        acc_sf, _ = reject_anchor_outliers(raw_sf)
        av_xf = 100.0 * len(acc_xf) / n_samp
        av_sf = 100.0 * len(acc_sf) / n_samp
        mi_xf = float(np.mean([a["inliers"] for a in acc_xf])) if acc_xf else 0.0
        mi_sf = float(np.mean([a["inliers"] for a in acc_sf])) if acc_sf else 0.0
        print(f"  XFeat: {len(acc_xf)}/{n_samp} ({av_xf:.1f}%) mean_inl={mi_xf:.1f} | SIFT: {len(acc_sf)}/{n_samp} ({av_sf:.1f}%) mean_inl={mi_sf:.1f}")

        if len(acc_xf) >= 2:
            pos_xf, _, sig_xf, _, yaw_xf = rts_smooth_scene(ts, acc_xf, dx_vo, dy_vo, mode, sc["est_pitch_deg"], exp_agl, renderer)
            look_xf = smooth_look_clean(ts, acc_xf, pos_xf, mode)
            route_len = float(np.sum(np.linalg.norm(np.diff(pos_xf[:, :2], axis=0), axis=1)))
            sc_out = {
                "id": sid, "name": sc["name"], "video_id": vid, "video_path": sc["video_path"],
                "video_label": sc["video_label"], "ortho_path": sc["ortho_path"], "crop_y": crop_y,
                "mode": mode, "est_pitch_deg": sc["est_pitch_deg"], "landmark_hint": sc["landmark_hint"],
                "landmark_enu": [round(lm_e, 2), round(lm_n, 2)],
                "start_s": round(float(ts[0]), 3), "end_s": round(float(ts[-1]), 3),
                "duration_s": round(float(ts[-1] - ts[0]), 3), "fps": round(eff_fps, 4),
                "n_frames": int(len(ts)), "n_sampled": int(n_samp),
                "n_accepted": int(len(acc_xf)), "availability_pct": round(av_xf, 1), "mean_inliers": round(mi_xf, 1),
                "route_len_m": round(route_len, 1),
                "valid_scene": (av_xf >= 30.0 and len(acc_xf) >= 2),
                "t": np.round(ts, 4).tolist(), "fidx_src": [int(x) for x in fidx_list],
                "pos_enu": np.round(pos_xf, 2).tolist(), "look_enu": np.round(look_xf, 2).tolist(),
                "yaw_deg": np.round(yaw_xf, 2).tolist(), "sigma_xy_m": np.round(sig_xf, 2).tolist(),
                "anchors": acc_xf,
                "sift_valid": len(acc_sf) >= 2,
                "sift_n_accepted": int(len(acc_sf)), "sift_availability_pct": round(av_sf, 1),
                "sift_mean_inliers": round(mi_sf, 1),
                "sift_anchors": acc_sf,
            }
            if len(acc_sf) >= 2:
                pos_sf, _, sig_sf, _, _ = rts_smooth_scene(ts, acc_sf, dx_vo, dy_vo, mode, sc["est_pitch_deg"], exp_agl, renderer)
                sc_out["sift_pos_enu"] = np.round(pos_sf, 2).tolist()
                sc_out["sift_sigma_xy_m"] = np.round(sig_sf, 2).tolist()
            else:
                sc_out["sift_pos_enu"] = []
                sc_out["sift_sigma_xy_m"] = []
        else:
            sc_out = {"id": sid, "name": sc["name"], "video_id": vid, "video_label": sc["video_label"], "valid_scene": False,
                      "n_accepted": len(acc_xf), "n_sampled": n_samp, "availability_pct": round(av_xf, 1),
                      "sift_n_accepted": len(acc_sf), "sift_availability_pct": round(av_sf, 1)}
        out_scenes.append(sc_out)

    for c in caps.values():
        c.release()

    payload = {"method": "NO IMU / VIDEO-ONLY (Dual Video: XFeat vs. SIFT + RTS Smoother)", "scenes": out_scenes}
    OUT_JSON.write_text(json.dumps(payload))
    print(f"\n[dual] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1e3:.1f} KB) in {time.perf_counter() - t_all:.1f}s")

    # Visual audit mosaic
    n_sc = len(out_scenes)
    fig, axes = plt.subplots(n_sc, 2, figsize=(13.5, 4.0 * n_sc), dpi=120, gridspec_kw={"width_ratios": [1.35, 1.0]})
    for r, sc in enumerate(out_scenes):
        am, ak = axes[r, 0], axes[r, 1]
        if sc.get("pos_enu"):
            px = np.asarray(sc["pos_enu"])
            lx = np.asarray(sc["look_enu"])
            ps = np.asarray(sc["sift_pos_enu"]) if sc.get("sift_valid") else np.empty((0, 3))
            all_e = np.concatenate([px[:, 0], lx[:, 0], [sc["landmark_enu"][0]]] + ([ps[:, 0]] if len(ps) else []))
            all_n = np.concatenate([px[:, 1], lx[:, 1], [sc["landmark_enu"][1]]] + ([ps[:, 1]] if len(ps) else []))
            cx, cy = 0.5 * (all_e.min() + all_e.max()), 0.5 * (all_n.min() + all_n.max())
            span = max(240.0, float(max(all_e.max() - all_e.min(), all_n.max() - all_n.min())) * 1.35)
            ortho, meta = load_ortho_crop_generic(Path(sc["ortho_path"]), cx, cy, span * 0.6, span * 0.45, max_dim=640)
            ext = [meta["e_left_enu"], meta["e_left_enu"] + meta["width"] * meta["gsd_x_m"],
                   meta["n_top_enu"] - meta["height"] * meta["gsd_y_m"], meta["n_top_enu"]]
            am.imshow(ortho, extent=ext)
            am.plot(px[:, 0], px[:, 1], color="#0072B2", lw=2.8, label=f"XFeat ({sc['availability_pct']:.0f}%, {sc['mean_inliers']:.0f} inl)")
            if len(ps):
                am.plot(ps[:, 0], ps[:, 1], color="#BA55A5", lw=2.4, ls="-", label=f"SIFT ({sc['sift_availability_pct']:.0f}%, {sc['sift_mean_inliers']:.0f} inl)")
            if sc["mode"] == "oblique":
                am.plot(lx[:, 0], lx[:, 1], color="#009E73", lw=1.6, ls="--", label="Look-point")
            am.scatter([sc["landmark_enu"][0]], [sc["landmark_enu"][1]], marker="D", s=80, c="#F0E442", edgecolor="k", zorder=6)
            am.set_title(f"[{sc['video_label']}] {sc['name']} ({sc['duration_s']:.1f}s)", fontsize=9.5, fontweight="bold")
            am.legend(fontsize=7.5, loc="lower right")
        else:
            am.text(0.5, 0.5, f"{sc['id']}: NO ROUTE ({sc.get('n_accepted',0)}/{sc.get('n_sampled',0)})", ha="center", va="center")
            am.axis("off")

        # Show sample mid-scene video frame with XFeat (green) + SIFT (purple) dots
        cap_t = cv2.VideoCapture(str(sc.get("video_path", "")))
        if sc.get("fidx_src") and cap_t.isOpened():
            mid_k = len(sc["fidx_src"]) // 2
            cap_t.set(cv2.CAP_PROP_POS_FRAMES, int(sc["fidx_src"][mid_k]))
            ok, frm = cap_t.read()
            if ok:
                rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                cy_c = int(sc.get("crop_y", 0))
                if cy_c > 0:
                    rgb = rgb[cy_c : rgb.shape[0] - cy_c, :]
                rgb = cv2.resize(rgb, (480, 270))
                tm = sc["t"][mid_k]
                if sc.get("anchors"):
                    ax = min(sc["anchors"], key=lambda a: abs(a["t"] - tm))
                    for qx, qy in ax.get("pts_q", []):
                        cv2.circle(rgb, (int(qx * 480), int(qy * 270)), 4, (0, 215, 145), -1, cv2.LINE_AA)
                if sc.get("sift_anchors"):
                    as_ = min(sc["sift_anchors"], key=lambda a: abs(a["t"] - tm))
                    for qx, qy in as_.get("pts_q", []):
                        cv2.circle(rgb, (int(qx * 480), int(qy * 270)), 3, (186, 85, 165), -1, cv2.LINE_AA)
                ak.imshow(rgb)
                ak.set_title("Green=XFeat | Purple=SIFT", fontsize=8.5)
        cap_t.release()
        ak.axis("off")

    fig.tight_layout()
    fig.savefig(OUT_VERIFY, dpi=120)
    plt.close(fig)
    print(f"[dual] Saved audit mosaic: {OUT_VERIFY}")


if __name__ == "__main__":
    main()
