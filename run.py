#!/usr/bin/env python3
"""Unified beginner-friendly CLI for Bandung VIO + Satellite AVL Proof-of-Concept.

Examples:
    python run.py setup                     # Download Bandung ortho, DEM/DSM, OSM & drone clips
    python run.py sim --mode match_video    # Run 6-DoF closed-loop GPS-denied sim + onboard frames
    python run.py video                     # Run dual-video XFeat + 200 Hz mockup IMU 3-way ESKF
    python run.py eval                      # Export metrics, LaTeX table & IEEE figures (PDF/PNG)
    python run.py render --format all       # Render 16:9 IEEE video & 9:16 Instagram Story MP4s
    python run.py test --quick              # Run fast unit check without large datasets
    python run.py all                       # Run the entire pipeline end-to-end
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def cmd_setup(args: argparse.Namespace) -> None:
    py = sys.executable
    _run([py, "data_pipeline/download_ortho.py"])
    _run([py, "data_pipeline/build_elevation.py"])
    _run([py, "data_pipeline/generate_manifests.py"])
    if not args.skip_video:
        vid_cmd = [py, "data_pipeline/download_video.py"]
        if args.video_path:
            vid_cmd += ["--video_path", str(args.video_path)]
        _run(vid_cmd)
    if not args.skip_gasibu:
        _run([py, "data_pipeline/build_gasibu_region.py"])


def cmd_sim(args: argparse.Namespace) -> None:
    py = sys.executable
    _run([py, "sim/run_closed_loop.py", "--mode", args.mode, "--avl_hz", str(args.avl_hz)])
    _run([py, "sim/render_smooth_onboard.py"])


def cmd_video(args: argparse.Namespace) -> None:
    py = sys.executable
    if args.single_video:
        _run([py, "video_eval/run_youtube_localization.py"])
    elif args.resmooth_json:
        _run([py, "video_eval/run_dual_video_xfeat_eskf.py", "--resmooth-json"])
    else:
        _run([py, "video_eval/run_dual_video_xfeat_eskf.py"])


def cmd_eval(_args: argparse.Namespace) -> None:
    py = sys.executable
    _run([py, "eval/metrics.py"])
    _run([py, "viz/plot_ieee_figures.py"])


def cmd_render(args: argparse.Namespace) -> None:
    py = sys.executable
    smooth_dir = ROOT / "outputs" / "sim_onboard_smooth"
    if not smooth_dir.exists() or not any(smooth_dir.iterdir()):
        print("[run.py] outputs/sim_onboard_smooth missing — rendering onboard frames first...")
        _run([py, "sim/render_smooth_onboard.py"])
    if args.format in ("all", "landscape"):
        _run([py, "viz/render_poc_video.py"])
    if args.format in ("all", "story"):
        _run([py, "viz/render_ig_story.py"])


def cmd_test(args: argparse.Namespace) -> None:
    py = sys.executable
    if args.quick:
        _run([py, "-B", "-c", (
            "import numpy as np, config; "
            "from navigation.eskf import ESKF; "
            "from sim.quadrotor_6dof import Quadrotor6DoF; "
            "from navigation.video_imu_synth import synthesize_mockup_sensors; "
            "e, n = config.latlon_to_enu(config.ENU_ORIGIN_LAT, config.ENU_ORIGIN_LON); "
            "assert abs(e) < 1e-3 and abs(n) < 1e-3; "
            "q = Quadrotor6DoF(); q.step(np.zeros(3), np.zeros(3), np.zeros(3), 1.57, np.zeros(3), np.zeros(3), np.eye(3), -90.0); "
            "f = ESKF(np.array([0., 0., 50.])); f.predict(np.array([0., 0., 9.80665]), np.zeros(3), 0.005); "
            "ts = np.linspace(0.0, 4.0, 121); "
            "pos = np.column_stack([ts * 2.0, np.zeros_like(ts), np.full_like(ts, 100.0)]); "
            "syn = synthesize_mockup_sensors(ts, pos, np.zeros_like(ts)); "
            "assert syn['accel_meas'].shape[0] > 700; "
            "print('QUICK_SMOKE_TEST_OK')"
        )])
        return
    for script in (
        "tests/test_phase1_data.py",
        "tests/test_phase2_sim.py",
        "tests/test_phase3_avl_eskf.py",
        "tests/test_phase4_youtube.py",
    ):
        _run([py, script])


def cmd_all(args: argparse.Namespace) -> None:
    cmd_setup(args)
    cmd_sim(args)
    cmd_video(args)
    cmd_eval(args)
    cmd_render(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Bandung VIO + Satellite AVL Proof-of-Concept — Unified Pipeline CLI",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("setup", help="Download Bandung orthophotos, DEM/DSM, OSM buildings & drone videos.")
    sp.add_argument("--skip-video", action="store_true", help="Skip YouTube video download.")
    sp.add_argument("--video-path", type=Path, default=None, help="Optional local MP4 override.")
    sp.add_argument("--skip-gasibu", action="store_true", help="Skip Gedung Sate/Gasibu/Pasupati region setup.")
    sp.set_defaults(func=cmd_setup)

    sm = sub.add_parser("sim", help="Run closed-loop 6-DoF GPS-denied simulation.")
    sm.add_argument("--mode", default="match_video", choices=["clean", "match_video"], help="Camera haze mode.")
    sm.add_argument("--avl_hz", type=float, default=2.5, help="Satellite AVL update rate (Hz).")
    sm.set_defaults(func=cmd_sim)

    sv = sub.add_parser("video", help="Run real Bandung drone video localization + 3-way ESKF.")
    sv.add_argument("--resmooth-json", action="store_true", help="Re-fit trajectories & ESKF from cached anchors.")
    sv.add_argument("--single-video", action="store_true", help="Run single-video Phase 4 offline evaluation.")
    sv.set_defaults(func=cmd_video)

    se = sub.add_parser("eval", help="Compute IEEE metrics, LaTeX table & publication figures.")
    se.set_defaults(func=cmd_eval)

    sr = sub.add_parser("render", help="Render zero-fluff IEEE showcase MP4 videos.")
    sr.add_argument("--format", default="all", choices=["all", "landscape", "story"], help="Video format(s).")
    sr.set_defaults(func=cmd_render)

    st = sub.add_parser("test", help="Run verification test suite.")
    st.add_argument("--quick", action="store_true", help="Fast core smoke test (no large data required).")
    st.set_defaults(func=cmd_test)

    sa = sub.add_parser("all", help="Run setup -> sim -> video -> eval -> render end-to-end.")
    sa.add_argument("--skip-video", action="store_true")
    sa.add_argument("--video-path", type=Path, default=None)
    sa.add_argument("--skip-gasibu", action="store_true")
    sa.add_argument("--mode", default="match_video", choices=["clean", "match_video"])
    sa.add_argument("--avl_hz", type=float, default=2.5)
    sa.add_argument("--resmooth-json", action="store_true")
    sa.add_argument("--single-video", action="store_true")
    sa.add_argument("--format", default="all", choices=["all", "landscape", "story"])
    sa.set_defaults(func=cmd_all)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
