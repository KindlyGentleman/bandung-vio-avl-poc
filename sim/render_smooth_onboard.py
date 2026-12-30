"""Render smooth haze-matched downward/gimbal onboard sim frames from the verified
outputs/sim_run_log.npz (without altering the ESKF logs or metrics!).

Generates ~350 crisp 480x360 JPEG frames spanning t=0..105 s at ~3.3 Hz sim time
(which equals ~10-12 Hz at showcase playback speed, silky smooth across the -90 -> -45 deg
gimbal sweep!) plus outputs/sim_onboard_smooth/index.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from sim.renderer_25d import BandungRenderer25D

OUT_DIR = config.OUTPUTS_DIR / "sim_onboard_smooth"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sim_path = config.OUTPUTS_DIR / "sim_run_log.npz"
    if not sim_path.exists():
        raise FileNotFoundError(f"Missing {sim_path}")

    sim = np.load(sim_path)
    ts = sim["t"]
    p_gt = sim["gt_p"]
    q_gt = sim["gt_q"]
    gimbal_deg_arr = sim["gimbal_deg"]
    agl_arr = sim["agl_true"]

    t_max = float(ts[-1])
    # Denser sampling during takeoff/cutoff (0..6s), LiDAR handoff (23..35s), and -45 deg oblique (52..88s)
    t_samples = sorted(
        set(
            np.round(
                np.concatenate(
                    [
                        np.linspace(0.0, t_max, 260),
                        np.linspace(0.0, 6.0, 24),
                        np.linspace(23.0, 35.0, 42),
                        np.linspace(52.0, 88.0, 96),
                    ]
                ),
                3,
            ).tolist()
        )
    )
    print(f"[smooth-sim] Rendering {len(t_samples)} haze-matched onboard frames (480x360) from verified sim_run_log.npz...")
    t0 = time.perf_counter()
    renderer = BandungRenderer25D(work_downsample=1)

    w_out, h_out = 480, 360
    K_out = np.array(
        [
            [config.K_DOWN[0, 0] * (w_out / config.CAM_WIDTH), 0.0, w_out * 0.5],
            [0.0, config.K_DOWN[1, 1] * (h_out / config.CAM_HEIGHT), h_out * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    records = []
    for idx, t_req in enumerate(tqdm(t_samples, desc="Smooth sim onboard")):
        si = int(np.searchsorted(ts, t_req))
        si = int(np.clip(si, 0, len(ts) - 1))
        p = p_gt[si]
        R_gt_i = config.quat_to_rot(q_gt[si])
        _, _, yaw = config.rot_to_euler_zyx(R_gt_i)

        g_deg = float(gimbal_deg_arr[si])
        # World-stabilized 3-axis gimbal matching sim/sensors.py
        R_wb = config.euler_zyx_to_rot(0.0, 0.0, yaw)
        R_wc = R_wb @ config.rot_bc(math.radians(g_deg))
        rgb, _, _, _ = renderer.render(
            p, R_wc, K_out,
            width=w_out, height=h_out,
            mode="match_video",
            max_dist_m=1100.0,
            coarse_steps=26,
            refine_steps=5,
            return_world_pts=False,
        )
        fname = f"frame_{idx:04d}.jpg"
        cv2.imwrite(str(OUT_DIR / fname), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        records.append(
            {
                "idx": idx,
                "t": round(float(ts[si]), 4),
                "sim_idx": si,
                "gimbal_deg": round(g_deg, 2),
                "yaw_deg": round(math.degrees(yaw), 2),
                "agl_m": round(float(agl_arr[si]), 2),
                "file": fname,
            }
        )

    (OUT_DIR / "index.json").write_text(json.dumps({"width": w_out, "height": h_out, "frames": records}, indent=2))
    print(f"[smooth-sim] Saved {len(records)} frames to {OUT_DIR} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
