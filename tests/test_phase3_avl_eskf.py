"""Phase 3 tests & real-data benchmarks:
1. XFeat vs. XFeat* vs. OpenCV SIFT benchmark on >= 25 real Bandung ortho tiles
   with yaw/tilt/scale/haze perturbations -> outputs/xfeat_vs_sift_bench.json
2. Oblique 2.5D PnP retrieval & positioning benchmark on >= 15 unseen oblique
   haze queries over Masjid Raya / Alun-Alun / corridor / Tegallega
   -> outputs/oblique_retrieval_bench.json
3. ESKF unit test: valid AVL acceptance, 100 m outlier Mahalanobis rejection,
   and strict NaN LiDAR safety.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from navigation.avl_nadir import NadirXFeatMatcher
from navigation.avl_oblique import Oblique25DPnPMatcher
from navigation.avl_sift import NadirSIFTMatcher
from navigation.eskf import CHI2_95_2D, ESKF
from sim.renderer_25d import BandungRenderer25D


def test_eskf_gating() -> None:
    print("\n--- [1/3] ESKF Gating & NaN LiDAR Safety ---")
    p0 = np.array([0.0, 0.0, 90.0])
    eskf = ESKF(p0, v0=np.zeros(3), yaw0=math.pi / 2.0)
    eskf.P[0:2, 0:2] = np.eye(2) * (10.0 ** 2)

    # NaN / >40 m LiDAR must be rejected safely without corrupting state
    assert not eskf.update_lidar(float("nan"), False, 0.0)
    assert not eskf.update_lidar(45.0, True, 0.0)
    assert np.isfinite(eskf.p).all() and np.isfinite(eskf.P).all()

    # Valid AVL update (~4 m offset inside 2-sigma) must be ACCEPTED
    ok_good, d2_good = eskf.update_avl_nadir(10.0, 4.0, -2.0, np.eye(2) * 9.0, 42, 35.0)
    assert ok_good and d2_good < CHI2_95_2D, f"Expected accept, got ok={ok_good}, d2={d2_good}"

    # 100 m outlier AVL update must be REJECTED by chi-squared 95% Mahalanobis gate
    p_before = eskf.p.copy()
    ok_bad, d2_bad = eskf.update_avl_nadir(10.5, 105.0, -90.0, np.eye(2) * 9.0, 14, 38.0)
    assert (not ok_bad) and d2_bad > CHI2_95_2D, f"Expected reject, got ok={ok_bad}, d2={d2_bad}"
    assert np.allclose(eskf.p, p_before), "State must never be overwritten on rejected AVL!"
    print(f"[OK] NaN/45m LiDAR safely gated; valid d2={d2_good:.2f} accepted; outlier d2={d2_bad:.1f} rejected")


def bench_xfeat_vs_sift(renderer: BandungRenderer25D) -> dict:
    print("\n--- [2/3] XFeat vs. XFeat* vs. OpenCV SIFT Real Bandung Tile Benchmark ---")
    xfeat_m = NadirXFeatMatcher(top_k=2048, use_clahe=True)
    sift_m = NadirSIFTMatcher(nfeatures=2000, ratio=0.75, use_clahe=True)

    # 28 real Bandung nadir locations spanning Kepatihan, Kings, Masjid Raya, Alun-Alun, corridor, Tegallega
    rng = np.random.default_rng(2026)
    lats = np.linspace(-6.9365, -6.9212, 7)
    lons = np.linspace(107.6010, 107.6082, 4)
    test_poses = []
    for lat in lats:
        for lon in lons:
            en = config.latlon_to_enu(float(lat), float(lon))
            agl = float(rng.uniform(75.0, 125.0))
            yaw = float(rng.uniform(-math.pi, math.pi))
            pitch = float(rng.uniform(-90.0, -76.0))
            roll = float(rng.uniform(-5.0, 5.0))
            z_dem = renderer.sample_dem_enu(float(en[0]), float(en[1]))
            p_true = np.array([float(en[0]), float(en[1]), z_dem + agl])
            R_wb = config.euler_zyx_to_rot(math.radians(roll), 0.0, yaw)
            R_wc = R_wb @ config.rot_bc(math.radians(pitch))
            # Prior perturbed by realistic VIO drift (~15-38 m)
            drift = rng.uniform(-35.0, 35.0, size=2)
            p_prior = p_true[:2] + drift
            test_poses.append((p_true, R_wc, agl, p_prior))

    # Warm up XFeat CPU graph once with a real textured ortho crop
    warm_crop, _ = renderer.crop_ortho_window(0.0, 0.0, 120.0, out_gsd_m=0.55)
    _ = xfeat_m.match_pair(warm_crop, warm_crop, variant="xfeat")

    results = {"xfeat": [], "xfeat_star": [], "sift": []}
    for i, (p_true, R_wc, agl, p_prior) in enumerate(test_poses):
        # Render realistic haze-matched query from 2.5D Bandung ortho+DSM
        q_rgb, _, _, _ = renderer.render(
            p_true, R_wc, config.K_DOWN,
            width=config.CAM_WIDTH, height=config.CAM_HEIGHT,
            mode="match_video", haze_strength=0.0014,
            coarse_steps=26, refine_steps=5, return_world_pts=False,
        )
        # Mild baro AGL estimation error (~2 m)
        agl_est = agl + float(rng.normal(0.0, 2.0))

        rx = xfeat_m.localize(renderer, q_rgb, float(p_prior[0]), float(p_prior[1]), R_wc,
                              config.K_DOWN, agl_est, sigma_pos_xy=28.0, variant="xfeat", out_gsd_m=0.55)
        rs = xfeat_m.localize(renderer, q_rgb, float(p_prior[0]), float(p_prior[1]), R_wc,
                              config.K_DOWN, agl_est, sigma_pos_xy=28.0, variant="xfeat_star", out_gsd_m=0.55)
        rk = sift_m.localize(renderer, q_rgb, float(p_prior[0]), float(p_prior[1]), R_wc,
                             config.K_DOWN, agl_est, sigma_pos_xy=28.0, out_gsd_m=0.55)

        for key, r in [("xfeat", rx), ("xfeat_star", rs), ("sift", rk)]:
            err_m = float(np.hypot(r.e_enu - p_true[0], r.n_enu - p_true[1])) if r.valid else float("nan")
            results[key].append({
                "idx": i,
                "valid": bool(r.valid),
                "err_m": None if not math.isfinite(err_m) else round(err_m, 3),
                "n_inliers": int(r.n_inliers),
                "n_matches": int(r.n_matches),
                "latency_ms": round(float(r.latency_ms), 2),
                "reproj_px": None if not math.isfinite(r.reproj_err_px) else round(float(r.reproj_err_px), 3),
                "reason": r.reason,
            })

    summary = {"n_tiles": len(test_poses), "methods": {}}
    for key, rows in results.items():
        valid_rows = [r for r in rows if r["valid"] and r["err_m"] is not None]
        errs = np.array([r["err_m"] for r in valid_rows], dtype=np.float64) if valid_rows else np.array([np.nan])
        lats = np.array([r["latency_ms"] for r in rows], dtype=np.float64)
        inls = np.array([r["n_inliers"] for r in valid_rows], dtype=np.float64) if valid_rows else np.array([0.0])
        lat_mean = float(np.mean(lats))
        m_stats = {
            "availability_pct": round(100.0 * len(valid_rows) / len(rows), 2),
            "n_valid": len(valid_rows),
            "mean_latency_ms": round(lat_mean, 2),
            "fps": round(1000.0 / max(1e-3, lat_mean), 2),
            "mean_inliers": round(float(np.mean(inls)), 1),
            "rmse_m": round(float(np.sqrt(np.mean(errs ** 2))), 3) if valid_rows else None,
            "median_err_m": round(float(np.median(errs)), 3) if valid_rows else None,
            "p95_err_m": round(float(np.percentile(errs, 95)), 3) if valid_rows else None,
            "samples": rows,
        }
        summary["methods"][key] = m_stats
        print(f"  {key:11s} | avail={m_stats['availability_pct']:5.1f}% | "
              f"lat={m_stats['mean_latency_ms']:6.1f} ms ({m_stats['fps']:4.1f} FPS) | "
              f"inliers={m_stats['mean_inliers']:5.1f} | RMSE={m_stats['rmse_m']} m")

    out_path = config.OUTPUTS_DIR / "xfeat_vs_sift_bench.json"
    out_path.write_text(json.dumps(summary, indent=2))
    assert summary["methods"]["xfeat"]["n_valid"] >= 15 or summary["methods"]["xfeat_star"]["n_valid"] >= 15, \
        "XFeat failed to match sufficient real Bandung tiles!"
    return summary


def bench_oblique_25d(renderer: BandungRenderer25D) -> dict:
    print("\n--- [3/3] 3-Stage Oblique 2.5D Retrieval & PnP Benchmark ---")
    oblique = Oblique25DPnPMatcher(renderer=renderer, use_lighterglue=True)

    # 18 unseen oblique queries (shifted position/yaw/pitch + haze relative to DB grid)
    rng = np.random.default_rng(77)
    query_specs = [
        ("masjid_raya",   -6.9219, 107.6062, 110.0,  22.0, -40.0),
        ("masjid_raya",   -6.9216, 107.6060, 118.0, 200.0, -35.0),
        ("alun_alun",     -6.9219, 107.6069, 114.0,  75.0, -42.0),
        ("alun_alun",     -6.9220, 107.6074, 116.0, 145.0, -30.0),
        ("yogya_kep",     -6.9235, 107.6056, 106.0,  95.0, -44.0),
        ("the_kings",     -6.9228, 107.6051, 112.0, 280.0, -38.0),
        ("kepatihan_e",   -6.9232, 107.6067, 112.0, 320.0, -43.0),
        ("asia_afrika_w", -6.9214, 107.6051, 116.0,  15.0, -28.0),
        ("corridor_n1",   -6.9249, 107.6063, 122.0, 240.0, -42.0),
        ("corridor_n2",   -6.9263, 107.6053, 126.0, 250.0, -44.0),
        ("corridor_n3",   -6.9279, 107.6045, 128.0, 235.0, -38.0),
        ("corridor_m1",   -6.9297, 107.6037, 124.0, 260.0, -42.0),
        ("corridor_m2",   -6.9315, 107.6029, 122.0, 220.0, -34.0),
        ("corridor_s1",   -6.9333, 107.6021, 118.0, 290.0, -40.0),
        ("tegallega_n",   -6.9346, 107.6019, 116.0, 185.0, -36.0),
        ("tegallega_c",   -6.9360, 107.6015, 120.0,  35.0, -42.0),
        ("tegallega_e",   -6.9347, 107.6037, 114.0, 125.0, -40.0),
        ("return_m",      -6.9319, 107.6050, 110.0,  80.0, -43.0),
    ]

    r1_hits = 0
    r5_hits = 0
    pnp_rows = []
    pos_hit_radius_m = 180.0  # ground-truth geo-node proximity threshold for retrieval recall

    for idx, (label, lat, lon, agl, yaw_deg, pitch_deg) in enumerate(query_specs):
        en = config.latlon_to_enu(lat, lon)
        z_dem = renderer.sample_dem_enu(float(en[0]), float(en[1]))
        p_true = np.array([float(en[0]), float(en[1]), z_dem + agl])
        R_wb = config.euler_zyx_to_rot(0.0, 0.0, math.radians(yaw_deg))
        R_wc = R_wb @ config.rot_bc(math.radians(pitch_deg))
        q_rgb, _, _, _ = renderer.render(
            p_true, R_wc, config.K_DOWN,
            width=config.CAM_WIDTH, height=config.CAM_HEIGHT,
            mode="match_video", haze_strength=0.0014,
            coarse_steps=26, refine_steps=5, return_world_pts=False,
        )

        # Unconstrained retrieval evaluation (Recall@1, Recall@5)
        cand_ids, cand_sims, _ = oblique.retrieve_topk(q_rgb, k=5, prior_enu=None, geo_radius_m=None)
        cand_dists = [
            float(np.linalg.norm(oblique.node_pos_enu[c, :2] - p_true[:2])) for c in cand_ids
        ]
        # Also verify angular alignment within 50 deg
        def yaw_diff(a: float, b: float) -> float:
            d = (a - b + 180.0) % 360.0 - 180.0
            return abs(d)
        hit1 = cand_dists[0] <= pos_hit_radius_m and yaw_diff(oblique.records[cand_ids[0]]["yaw_deg"], yaw_deg) <= 50.0
        hit5 = any(
            d <= pos_hit_radius_m and yaw_diff(oblique.records[c]["yaw_deg"], yaw_deg) <= 50.0
            for c, d in zip(cand_ids[:5], cand_dists[:5])
        )
        r1_hits += int(hit1)
        r5_hits += int(hit5)

        # Full 3-stage localization (with realistic geo-prior +-450 m)
        prior = p_true + np.array([rng.uniform(-35, 35), rng.uniform(-35, 35), 0.0])
        res = oblique.localize(q_rgb, config.K_DOWN, prior_enu=prior, geo_radius_m=450.0, top_k=3)
        err_xy = float(np.hypot(res.e_enu - p_true[0], res.n_enu - p_true[1])) if res.valid else float("nan")
        err_3d = float(np.linalg.norm(np.array([res.e_enu, res.n_enu, res.u_enu]) - p_true)) if res.valid else float("nan")
        pnp_rows.append({
            "idx": idx,
            "label": label,
            "recall1_hit": bool(hit1),
            "recall5_hit": bool(hit5),
            "top1_dist_m": round(cand_dists[0], 1),
            "top1_sim": round(float(cand_sims[0]), 4),
            "valid": bool(res.valid),
            "mode": res.mode,
            "err_xy_m": None if not math.isfinite(err_xy) else round(err_xy, 3),
            "err_3d_m": None if not math.isfinite(err_3d) else round(err_3d, 3),
            "n_inliers": int(res.n_inliers),
            "reproj_px": None if not math.isfinite(res.reproj_err_px) else round(float(res.reproj_err_px), 3),
            "latency_ms": round(float(res.latency_ms), 1),
            "reason": res.reason,
        })

    n_q = len(query_specs)
    valid_pnp = [r for r in pnp_rows if r["valid"] and r["err_xy_m"] is not None]
    errs_xy = np.array([r["err_xy_m"] for r in valid_pnp], dtype=np.float64) if valid_pnp else np.array([np.nan])
    errs_3d = np.array([r["err_3d_m"] for r in valid_pnp], dtype=np.float64) if valid_pnp else np.array([np.nan])
    lats = np.array([r["latency_ms"] for r in pnp_rows], dtype=np.float64)

    summary = {
        "n_queries": n_q,
        "db_views": len(oblique.records),
        "fine_matcher_active": oblique.active_fine_matcher,
        "retrieval_hit_radius_m": pos_hit_radius_m,
        "recall_at_1_pct": round(100.0 * r1_hits / n_q, 2),
        "recall_at_5_pct": round(100.0 * r5_hits / n_q, 2),
        "pnp_availability_pct": round(100.0 * len(valid_pnp) / n_q, 2),
        "pnp_n_valid": len(valid_pnp),
        "pnp_xy_rmse_m": round(float(np.sqrt(np.mean(errs_xy ** 2))), 3) if valid_pnp else None,
        "pnp_3d_rmse_m": round(float(np.sqrt(np.mean(errs_3d ** 2))), 3) if valid_pnp else None,
        "pnp_mean_inliers": round(float(np.mean([r["n_inliers"] for r in valid_pnp])), 1) if valid_pnp else 0.0,
        "mean_latency_ms": round(float(np.mean(lats)), 1),
        "samples": pnp_rows,
    }
    out_path = config.OUTPUTS_DIR / "oblique_retrieval_bench.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"  DINOv2+GeM Recall@1={summary['recall_at_1_pct']:.1f}%, Recall@5={summary['recall_at_5_pct']:.1f}% | "
          f"PnP avail={summary['pnp_availability_pct']:.1f}% | XY RMSE={summary['pnp_xy_rmse_m']} m | "
          f"3D RMSE={summary['pnp_3d_rmse_m']} m | fine={summary['fine_matcher_active']} | "
          f"lat={summary['mean_latency_ms']:.1f} ms")
    assert len(valid_pnp) >= 8, f"Expected >= 8 valid oblique 2.5D PnP poses, got {len(valid_pnp)}"
    return summary


def main() -> None:
    print("=== Phase 3 ESKF + Nadir/Oblique AVL Benchmark & Tests ===")
    test_eskf_gating()
    renderer = BandungRenderer25D(work_downsample=1)
    bench_xfeat_vs_sift(renderer)
    bench_oblique_25d(renderer)
    print("\n=== PHASE 3 TESTS & BENCHMARKS PASSED ===")


if __name__ == "__main__":
    main()
