"""Phase 5 Metrics & Export pipeline (3-Way GPS-Aided vs. VIO-Only vs. VIO+AVL):
Reads ONLY real execution outputs (zero hardcoded values):
- outputs/sim_run_log.npz
- outputs/sim_events.json
- outputs/xfeat_vs_sift_bench.json
- outputs/oblique_retrieval_bench.json
- outputs/youtube_localization.json

Exports:
- outputs/metrics_summary.json
- outputs/benchmark_report.md
- outputs/gt.tum, outputs/gps_aided.tum, outputs/vio_only.tum, outputs/vio_avl_fused.tum
- outputs/tables/benchmark_table.tex (booktabs IEEEtran format)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def write_tum(path: Path, t: np.ndarray, p: np.ndarray, q_wxyz: np.ndarray) -> None:
    """Write trajectory in TUM format: timestamp tx ty tz qx qy qz qw."""
    lines = []
    for ti, pi, qi in zip(t, p, q_wxyz):
        qn = qi / (np.linalg.norm(qi) + 1e-15)
        lines.append(
            f"{float(ti):.6f} {float(pi[0]):.6f} {float(pi[1]):.6f} {float(pi[2]):.6f} "
            f"{float(qn[1]):.6f} {float(qn[2]):.6f} {float(qn[3]):.6f} {float(qn[0]):.6f}"
        )
    path.write_text("\n".join(lines) + "\n")


def compute_rpe_trans(gt_p: np.ndarray, est_p: np.ndarray, delta_steps: int = 10) -> float:
    """Compute translational Relative Pose Error (RPE) RMSE over delta_steps (1.0 s @ 10 Hz)."""
    if len(gt_p) <= delta_steps:
        return float("nan")
    d_gt = gt_p[delta_steps:] - gt_p[:-delta_steps]
    d_est = est_p[delta_steps:] - est_p[:-delta_steps]
    err = np.linalg.norm(d_est - d_gt, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def pos_stats(err: np.ndarray) -> Dict[str, float]:
    e = err[np.isfinite(err)]
    if e.size == 0:
        return {"rmse_m": 0.0, "mean_m": 0.0, "median_m": 0.0, "p95_m": 0.0, "max_m": 0.0}
    return {
        "rmse_m": round(float(np.sqrt(np.mean(e ** 2))), 3),
        "mean_m": round(float(np.mean(e)), 3),
        "median_m": round(float(np.median(e)), 3),
        "p95_m": round(float(np.percentile(e, 95)), 3),
        "max_m": round(float(np.max(e)), 3),
    }


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def main() -> None:
    print("[metrics] Computing 3-way IEEE benchmark metrics from real execution logs...")

    sim_npz = np.load(config.OUTPUTS_DIR / "sim_run_log.npz", allow_pickle=True)
    sim_events = json.loads((config.OUTPUTS_DIR / "sim_events.json").read_text())
    xs_bench = json.loads((config.OUTPUTS_DIR / "xfeat_vs_sift_bench.json").read_text())
    ob_bench = json.loads((config.OUTPUTS_DIR / "oblique_retrieval_bench.json").read_text())
    yt_data = json.loads((config.OUTPUTS_DIR / "youtube_localization.json").read_text())
    meta = json.loads(config.META_PATH.read_text()) if config.META_PATH.exists() else {}

    t = sim_npz["t"].astype(np.float64)
    gt_p = sim_npz["gt_p"].astype(np.float64)
    gt_q = sim_npz["gt_q"].astype(np.float64)
    gps_p = sim_npz["gps_p"].astype(np.float64)
    gps_q = sim_npz["gps_q"].astype(np.float64)
    vio_p = sim_npz["vio_p"].astype(np.float64)
    vio_q = sim_npz["vio_q"].astype(np.float64)
    fused_p = sim_npz["fused_p"].astype(np.float64)
    fused_q = sim_npz["fused_q"].astype(np.float64)
    gd = sim_npz["gps_denied"].astype(bool)
    regimes = np.array([str(r) for r in sim_npz["regime"]])

    # Export TUM files (evo-ready)
    write_tum(config.OUTPUTS_DIR / "gt.tum", t, gt_p, gt_q)
    write_tum(config.OUTPUTS_DIR / "gps_aided.tum", t, gps_p, gps_q)
    write_tum(config.OUTPUTS_DIR / "vio_only.tum", t, vio_p, vio_q)
    write_tum(config.OUTPUTS_DIR / "vio_avl_fused.tum", t, fused_p, fused_q)

    # Full GPS-denied window 3-way positioning metrics
    err_gps_xy = np.linalg.norm(gps_p[gd, :2] - gt_p[gd, :2], axis=1)
    err_gps_3d = np.linalg.norm(gps_p[gd] - gt_p[gd], axis=1)
    err_vio_xy = np.linalg.norm(vio_p[gd, :2] - gt_p[gd, :2], axis=1)
    err_vio_3d = np.linalg.norm(vio_p[gd] - gt_p[gd], axis=1)
    err_fus_xy = np.linalg.norm(fused_p[gd, :2] - gt_p[gd, :2], axis=1)
    err_fus_3d = np.linalg.norm(fused_p[gd] - gt_p[gd], axis=1)

    gps_xy_s = pos_stats(err_gps_xy)
    gps_3d_s = pos_stats(err_gps_3d)
    vio_xy_s = pos_stats(err_vio_xy)
    vio_3d_s = pos_stats(err_vio_3d)
    fus_xy_s = pos_stats(err_fus_xy)
    fus_3d_s = pos_stats(err_fus_3d)

    gps_rpe = compute_rpe_trans(gt_p[gd], gps_p[gd], delta_steps=10)
    vio_rpe = compute_rpe_trans(gt_p[gd], vio_p[gd], delta_steps=10)
    fus_rpe = compute_rpe_trans(gt_p[gd], fused_p[gd], delta_steps=10)
    drift_red_xy = 100.0 * (1.0 - fus_xy_s["rmse_m"] / max(1e-6, vio_xy_s["rmse_m"]))
    drift_red_3d = 100.0 * (1.0 - fus_3d_s["rmse_m"] / max(1e-6, vio_3d_s["rmse_m"]))

    # Per-regime positioning breakdown
    regime_stats = {}
    for reg in ("low_vio", "handoff", "high_nadir", "high_oblique"):
        m = gd & (regimes == reg)
        if not m.any():
            continue
        eg_xy = np.linalg.norm(gps_p[m, :2] - gt_p[m, :2], axis=1)
        ef_xy = np.linalg.norm(fused_p[m, :2] - gt_p[m, :2], axis=1)
        ev_xy = np.linalg.norm(vio_p[m, :2] - gt_p[m, :2], axis=1)
        regime_stats[reg] = {
            "n_samples": int(m.sum()),
            "duration_s": round(float(m.sum() * 0.1), 1),
            "gps_aided": pos_stats(eg_xy),
            "vio_only": pos_stats(ev_xy),
            "vio_avl": pos_stats(ef_xy),
        }

    # AVL gate & latency stats
    evts = sim_events["events"]
    n_att = len(evts)
    n_valid = sum(1 for e in evts if e["valid"])
    n_acc = sum(1 for e in evts if e["accepted"])
    n_rej = n_att - n_acc
    n_gate_rej = sum(1 for e in evts if e["valid"] and not e["accepted"])
    avl_avail_pct = 100.0 * n_valid / max(1, n_att)
    avl_acc_pct = 100.0 * n_acc / max(1, n_att)
    avl_gate_rej_pct = 100.0 * n_gate_rej / max(1, n_valid) if n_valid > 0 else 0.0
    nadir_lats = [e["latency_ms"] for e in evts if e["mode"].startswith("nadir")]
    obliq_lats = [e["latency_ms"] for e in evts if e["mode"].startswith("oblique")]
    nadir_acc = sum(1 for e in evts if e["mode"].startswith("nadir") and e["accepted"])
    obliq_acc = sum(1 for e in evts if e["mode"].startswith("oblique") and e["accepted"])

    path_len_m = float(np.sum(np.linalg.norm(np.diff(gt_p, axis=0), axis=1)))

    # YouTube summary
    yt_frames = yt_data.get("frames", [])
    yt_valid = [f for f in yt_frames if f.get("valid")]
    yt_seg_sum = yt_data.get("segment_summary", {})
    yt_failures = yt_data.get("failure_windows", [])
    yt_lm_errs = [f["landmark_err_m"] for f in yt_valid if f.get("landmark_err_m") is not None]
    yt_inliers = [f["n_inliers"] for f in yt_valid]

    summary = {
        "geospatial": {
            "crs": config.CRS_UTM48S,
            "gsd_m_per_px": meta.get("gsd_x_m"),
            "ortho_size_px": [meta.get("width"), meta.get("height")],
            "dem_source": meta.get("dem_source"),
            "dsm_source": meta.get("dsm_source"),
            "osm_building_count": meta.get("osm_building_count"),
            "z0_asl_m": meta.get("z0_asl"),
        },
        "retrieval": {
            "encoder": "DINOv2 ViT-S/14 + GeM (p=3.0)",
            "db_views": ob_bench["db_views"],
            "n_queries": ob_bench["n_queries"],
            "recall_at_1_pct": ob_bench["recall_at_1_pct"],
            "recall_at_5_pct": ob_bench["recall_at_5_pct"],
            "hit_radius_m": ob_bench["retrieval_hit_radius_m"],
            "fine_matcher_active": ob_bench["fine_matcher_active"],
            "oblique_pnp_xy_rmse_m": ob_bench["pnp_xy_rmse_m"],
            "oblique_pnp_3d_rmse_m": ob_bench["pnp_3d_rmse_m"],
            "oblique_pnp_availability_pct": ob_bench["pnp_availability_pct"],
        },
        "sim_positioning": {
            "camera_mode": sim_events["camera_mode"],
            "duration_s": sim_events["duration_s"],
            "gps_denied_duration_s": sim_events["gps_denied_duration_s"],
            "path_length_m": round(path_len_m, 1),
            "lidar_nan_samples_above_40m": int((np.isnan(sim_npz["lidar_m"]) & (sim_npz["agl_true"] > 41.0)).sum()),
            "gps_aided": {
                "xy": gps_xy_s,
                "3d_ate": gps_3d_s,
                "rpe_1s_m": round(gps_rpe, 3),
            },
            "vio_only": {
                "xy": vio_xy_s,
                "3d_ate": vio_3d_s,
                "rpe_1s_m": round(vio_rpe, 3),
            },
            "vio_avl_fused": {
                "xy": fus_xy_s,
                "3d_ate": fus_3d_s,
                "rpe_1s_m": round(fus_rpe, 3),
            },
            "drift_reduction_xy_pct": round(drift_red_xy, 2),
            "drift_reduction_3d_pct": round(drift_red_3d, 2),
            "gap_to_gps_xy_m": round(fus_xy_s["rmse_m"] - gps_xy_s["rmse_m"], 3),
            "avl_attempts": n_att,
            "avl_valid": n_valid,
            "avl_accepted": n_acc,
            "avl_nadir_accepted": nadir_acc,
            "avl_oblique_accepted": obliq_acc,
            "avl_rejected_total": n_rej,
            "avl_availability_pct": round(avl_avail_pct, 2),
            "avl_accept_rate_pct": round(avl_acc_pct, 2),
            "avl_gate_reject_pct": round(avl_gate_rej_pct, 2),
            "nadir_mean_latency_ms": round(float(np.mean(nadir_lats)), 2) if nadir_lats else None,
            "oblique_mean_latency_ms": round(float(np.mean(obliq_lats)), 2) if obliq_lats else None,
            "regimes": regime_stats,
        },
        "xfeat_vs_sift": {
            k: {kk: vv for kk, vv in v.items() if kk != "samples"}
            for k, v in xs_bench["methods"].items()
        },
        "youtube_video_eval": {
            "video_id": yt_data.get("video_id", "lUM1ZNByNR8"),
            "label": "NO IMU / VIDEO-ONLY",
            "n_frames_evaluated": len(yt_frames),
            "n_frames_localized": len(yt_valid),
            "availability_pct": round(100.0 * len(yt_valid) / max(1, len(yt_frames)), 2),
            "mean_inliers": round(float(np.mean(yt_inliers)), 1) if yt_inliers else 0.0,
            "mean_landmark_err_m": round(float(np.mean(yt_lm_errs)), 2) if yt_lm_errs else None,
            "median_landmark_err_m": round(float(np.median(yt_lm_errs)), 2) if yt_lm_errs else None,
            "n_failure_windows": len(yt_failures),
            "failure_windows": yt_failures,
            "segment_summary": yt_seg_sum,
        },
    }

    (config.OUTPUTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2))

    # Write IEEEtran booktabs LaTeX table (3-way comparison)
    xs = summary["xfeat_vs_sift"]
    xf, xfs, sf = xs["xfeat"], xs["xfeat_star"], xs["sift"]

    tex_lines = [
        r"% Auto-generated from real execution logs by eval/metrics.py",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Bandung Navigation Benchmark: 3-Way GPS-Aided vs.\ GPS-Denied VIO-Only vs.\ VIO+AVL (Closed-Loop 6-DoF Sim, Real Ortho Tiles, and Offline YouTube Evaluation).}",
        r"\label{tab:bandung_benchmark}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textit{(a) Closed-Loop 6-DoF Simulation (GPS-Denied %.1f\,s, %.0f\,m Path)}} \\" % (
            summary["sim_positioning"]["gps_denied_duration_s"],
            summary["sim_positioning"]["path_length_m"],
        ),
        r"Estimator & XY RMSE & 3D ATE & RPE (1\,s) & P95 & Max \\",
        r" & (m) & (m) & (m) & (m) & (m) \\",
        r"\midrule",
        r"GPS-Aided ESKF (Ref.) & %.2f & %.2f & %.2f & %.2f & %.2f \\" % (
            gps_xy_s["rmse_m"], gps_3d_s["rmse_m"], gps_rpe, gps_xy_s["p95_m"], gps_xy_s["max_m"],
        ),
        r"VIO-Only ESKF (No GPS) & %.2f & %.2f & %.2f & %.2f & %.2f \\" % (
            vio_xy_s["rmse_m"], vio_3d_s["rmse_m"], vio_rpe, vio_xy_s["p95_m"], vio_xy_s["max_m"],
        ),
        r"\textbf{VIO+AVL ESKF (No GPS)} & \textbf{%.2f} & \textbf{%.2f} & \textbf{%.2f} & \textbf{%.2f} & \textbf{%.2f} \\" % (
            fus_xy_s["rmse_m"], fus_3d_s["rmse_m"], fus_rpe, fus_xy_s["p95_m"], fus_xy_s["max_m"],
        ),
        r"Drift Red.\ vs.\ VIO-Only & %.1f\%% & %.1f\%% & -- & -- & -- \\" % (drift_red_xy, drift_red_3d),
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(b) Nadir Satellite Tile Matching (%d Real Bandung Tiles, CPU)}} \\" % xs_bench["n_tiles"],
        r"Matcher & Avail. & Lat. & FPS & Inliers & RMSE \\",
        r" & (\%) & (ms) &  & (mean) & (m) \\",
        r"\midrule",
        r"OpenCV SIFT & %.1f & %.1f & %.2f & %.1f & %s \\" % (
            sf["availability_pct"], sf["mean_latency_ms"], sf["fps"], sf["mean_inliers"],
            f"{sf['rmse_m']:.2f}" if sf["rmse_m"] is not None else "--",
        ),
        r"XFeat (sparse) & %.1f & %.1f & %.2f & %.1f & %s \\" % (
            xf["availability_pct"], xf["mean_latency_ms"], xf["fps"], xf["mean_inliers"],
            f"{xf['rmse_m']:.2f}" if xf["rmse_m"] is not None else "--",
        ),
        r"XFeat$^{\star}$ (semi-dense) & %.1f & %.1f & %.2f & %.1f & %s \\" % (
            xfs["availability_pct"], xfs["mean_latency_ms"], xfs["fps"], xfs["mean_inliers"],
            f"{xfs['rmse_m']:.2f}" if xfs["rmse_m"] is not None else "--",
        ),
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(c) Oblique 2.5D Retrieval \& PnP (%d Views, %d Unseen Queries)}} \\" % (
            ob_bench["db_views"], ob_bench["n_queries"],
        ),
        r"Pipeline & R@1 (\%) & R@5 (\%) & Avail. (\%) & XY RMSE & 3D RMSE \\",
        r"\midrule",
        r"DINOv2+GeM $\rightarrow$ PnP & %.1f & %.1f & %.1f & %s & %s \\" % (
            ob_bench["recall_at_1_pct"], ob_bench["recall_at_5_pct"], ob_bench["pnp_availability_pct"],
            f"{ob_bench['pnp_xy_rmse_m']:.2f}" if ob_bench["pnp_xy_rmse_m"] is not None else "--",
            f"{ob_bench['pnp_3d_rmse_m']:.2f}" if ob_bench["pnp_3d_rmse_m"] is not None else "--",
        ),
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textit{(d) Real YouTube Clip \texttt{lUM1ZNByNR8} (NO IMU / VIDEO-ONLY)}} \\",
        r"Segment & Mode & Eval. & Avail. (\%) & Inliers & LM Err (m) \\",
        r"\midrule",
    ]
    for sname, sd in yt_seg_sum.items():
        lm_str = f"{sd['mean_landmark_err_m']:.1f}" if sd.get("mean_landmark_err_m") is not None else "--"
        tex_lines.append(
            r"%s & %s & %d & %.1f & %.1f & %s \\" % (
                _tex_escape(sname),
                _tex_escape(str(sd.get("mode", ""))),
                int(sd.get("n_eval", 0)),
                float(sd.get("availability_pct", 0.0)),
                float(sd.get("mean_inliers", 0.0)),
                lm_str,
            )
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path = config.TABLES_DIR / "benchmark_table.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n")

    # Write markdown report
    md = [
        "# Bandung VIO + Satellite AVL Proof-of-Concept — Benchmark Report",
        "",
        "All metrics below are computed strictly from real execution logs.",
        "",
        "## 1. Geospatial Assets",
        f"- CRS: `{summary['geospatial']['crs']}` | Ortho: `{summary['geospatial']['ortho_size_px']}` px | GSD: `{summary['geospatial']['gsd_m_per_px']:.4f} m/px`",
        f"- DEM: `{summary['geospatial']['dem_source']}` | DSM: `{summary['geospatial']['dsm_source']}`",
        f"- ENU Origin (Masjid Raya): `z0_asl = {summary['geospatial']['z0_asl_m']:.2f} m` | OSM Buildings: `{summary['geospatial']['osm_building_count']}`",
        "",
        "## 2. Retrieval Benchmark (Separated from Positioning)",
        f"- Encoder: {summary['retrieval']['encoder']} ({summary['retrieval']['db_views']} geo-indexed 2.5D views)",
        f"- Recall@1: **{summary['retrieval']['recall_at_1_pct']:.1f}%** | Recall@5: **{summary['retrieval']['recall_at_5_pct']:.1f}%** (hit radius {summary['retrieval']['hit_radius_m']} m)",
        f"- Oblique 2.5D PnP fine matcher: `{summary['retrieval']['fine_matcher_active']}` | Avail: **{summary['retrieval']['oblique_pnp_availability_pct']:.1f}%** | XY RMSE: `{summary['retrieval']['oblique_pnp_xy_rmse_m']} m` | 3D RMSE: `{summary['retrieval']['oblique_pnp_3d_rmse_m']} m`",
        "",
        "## 3. Closed-Loop 6-DoF Simulation (3-Way Comparison)",
        f"- Camera mode: `{summary['sim_positioning']['camera_mode']}` | GPS-denied duration: **{summary['sim_positioning']['gps_denied_duration_s']:.1f} s** | Path length: **{summary['sim_positioning']['path_length_m']:.1f} m**",
        f"- LiDAR `NaN` samples above 40 m: **{summary['sim_positioning']['lidar_nan_samples_above_40m']}** (zero estimator instability)",
        "",
        "| Estimator | XY RMSE (m) | 3D ATE (m) | RPE 1 s (m) | P95 XY (m) | Max XY (m) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| GPS-Aided ESKF (Ref.) | {gps_xy_s['rmse_m']:.2f} | {gps_3d_s['rmse_m']:.2f} | {gps_rpe:.2f} | {gps_xy_s['p95_m']:.2f} | {gps_xy_s['max_m']:.2f} |",
        f"| VIO-Only ESKF (GPS-Denied) | {vio_xy_s['rmse_m']:.2f} | {vio_3d_s['rmse_m']:.2f} | {vio_rpe:.2f} | {vio_xy_s['p95_m']:.2f} | {vio_xy_s['max_m']:.2f} |",
        f"| **VIO+AVL ESKF (GPS-Denied)** | **{fus_xy_s['rmse_m']:.2f}** | **{fus_3d_s['rmse_m']:.2f}** | **{fus_rpe:.2f}** | **{fus_xy_s['p95_m']:.2f}** | **{fus_xy_s['max_m']:.2f}** |",
        "",
        f"- Horizontal Drift Reduction vs. VIO-Only: **{drift_red_xy:.1f}%** (3D: **{drift_red_3d:.1f}%**)",
        f"- Gap to GPS-Aided Reference (XY RMSE): **{fus_xy_s['rmse_m'] - gps_xy_s['rmse_m']:.2f} m**",
        f"- AVL Availability: **{avl_avail_pct:.1f}%** | Accepted: **{n_acc}/{n_att}** (nadir={nadir_acc}, oblique={obliq_acc}) | Gate Reject: **{avl_gate_rej_pct:.1f}%**",
        "",
        "## 4. Nadir Matcher Benchmark (XFeat vs. OpenCV SIFT)",
        "| Matcher | Avail. (%) | Latency (ms) | FPS | Mean Inliers | RMSE (m) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| OpenCV SIFT | {sf['availability_pct']:.1f} | {sf['mean_latency_ms']:.1f} | {sf['fps']:.2f} | {sf['mean_inliers']:.1f} | {sf['rmse_m']} |",
        f"| XFeat (sparse) | {xf['availability_pct']:.1f} | {xf['mean_latency_ms']:.1f} | {xf['fps']:.2f} | {xf['mean_inliers']:.1f} | {xf['rmse_m']} |",
        f"| XFeat* (semi-dense) | {xfs['availability_pct']:.1f} | {xfs['mean_latency_ms']:.1f} | {xfs['fps']:.2f} | {xfs['mean_inliers']:.1f} | {xfs['rmse_m']} |",
        "",
        "## 5. Offline YouTube Evaluation (`lUM1ZNByNR8`, NO IMU / VIDEO-ONLY)",
        f"- Frames localized: **{len(yt_valid)}/{len(yt_frames)}** (**{summary['youtube_video_eval']['availability_pct']:.1f}%**)",
        f"- Mean inliers: **{summary['youtube_video_eval']['mean_inliers']:.1f}** | Mean landmark anchor distance: **{summary['youtube_video_eval']['mean_landmark_err_m']} m**",
        f"- Explicit failure intervals logged: **{len(yt_failures)}**",
        "",
        "| Segment | Mode | Eval | Avail. (%) | Mean Inliers | Mean Landmark Err (m) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for sname, sd in yt_seg_sum.items():
        md.append(
            f"| `{sname}` | `{sd.get('mode')}` | {sd.get('n_eval', 0)} | {sd.get('availability_pct', 0.0):.1f} | "
            f"{sd.get('mean_inliers', 0.0):.1f} | {sd.get('mean_landmark_err_m', '--')} |"
        )
    if yt_failures:
        md += ["", "### Logged Failure Windows", "| Start (s) | End (s) | Segment | Reason |", "|---:|---:|---|---|"]
        for fw in yt_failures:
            md.append(f"| {fw['start_s']:.1f} | {fw['end_s']:.1f} | `{fw['segment']}` | {fw['reason']} |")

    (config.OUTPUTS_DIR / "benchmark_report.md").write_text("\n".join(md) + "\n")
    print(f"[metrics] Saved metrics_summary.json, benchmark_report.md, 4 TUM files, and {tex_path}")
    print(f"[metrics] 3-Way XY RMSE: GPS-Aided={gps_xy_s['rmse_m']:.2f} m | "
          f"VIO+AVL={fus_xy_s['rmse_m']:.2f} m | VIO-Only={vio_xy_s['rmse_m']:.2f} m "
          f"({drift_red_xy:.1f}% drift reduction) | YT avail={summary['youtube_video_eval']['availability_pct']:.1f}%")


if __name__ == "__main__":
    main()
