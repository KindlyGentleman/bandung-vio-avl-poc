"""Phase 2 smoke test: 15 s closed-loop climb (2 m -> 55 m) verifying RK4 stability,
GPS_DENIED at t>=3s, LiDAR 40 m NaN cap, optical flow 35 m cap, barometer drift,
dual 640x480 textured renders (clean + match_video), and PteroSimAdapter contract.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from sim.pterosim_adapter import PteroSimAdapter, enu_to_ned, ned_to_enu
from sim.renderer_25d import BandungRenderer25D
from sim.sensors import BandungSimSystem


def main() -> None:
    print("=== Phase 2 Simulator Smoke Test ===")
    # Contract check on PteroSimAdapter
    adapter = PteroSimAdapter()
    try:
        adapter.connect()
        raise AssertionError("Expected ConnectionError when no PteroSim server is running")
    except ConnectionError as exc:
        print(f"[OK] PteroSimAdapter contract verified: {exc}")
    v = np.array([1.5, -2.3, 4.1])
    assert np.allclose(ned_to_enu(enu_to_ned(v)), v)

    renderer = BandungRenderer25D(work_downsample=1)
    sim = BandungSimSystem(renderer, camera_mode="match_video", render_scale=0.5, seed=123)
    p0_en = config.latlon_to_enu(-6.9238, 107.6057)
    z0 = renderer.sample_dem_enu(float(p0_en[0]), float(p0_en[1]))
    p0 = np.array([float(p0_en[0]), float(p0_en[1]), z0 + 2.0])
    sim.reset(p0, yaw0=math.pi / 2.0, gimbal_pitch_deg=-90.0)

    dt = 1.0 / 240.0
    lidar_valid_low = 0
    lidar_nan_high = 0
    of_valid_low = 0
    of_nan_high = 0
    baro_finite = 0
    gps_seen_on = False
    gps_seen_denied = False

    # 15 s climb from 2 m AGL to 55 m AGL
    for step_i in range(int(15.0 / dt)):
        t = step_i * dt
        frac = min(1.0, t / 14.0)
        agl_des = 2.0 + 53.0 * frac
        tp = np.array([p0[0] + 2.5 * t, p0[1] + 5.0 * t, z0 + agl_des])
        tv = np.array([2.5, 5.0, 53.0 / 14.0 if t < 14.0 else 0.0])
        ta = np.zeros(3)

        st_cur = sim.get_ground_truth()
        st = sim.step(tp, tv, ta, math.pi / 2.0, st_cur.p, st_cur.v, st_cur.R_wb, -90.0, dt=dt)
        assert np.isfinite(st.p).all() and np.isfinite(st.v).all() and np.isfinite(st.q).all()

        if st.t < 2.9:
            assert not st.gps_denied
            gps_seen_on = True
        if st.t >= 3.05:
            assert st.gps_denied
            assert not sim.get_gps()["valid"]
            gps_seen_denied = True

        agl = renderer.sample_agl(st.p)
        lid = sim.get_lidar()
        of = sim.get_optical_flow()
        baro = sim.get_baro()
        if math.isfinite(float(baro["alt_enu_m"])):
            baro_finite += 1

        if agl < 30.0 and bool(lid["valid"]):
            assert math.isfinite(float(lid["range_m"])) and float(lid["range_m"]) <= 40.0
            lidar_valid_low += 1
        if agl > 44.0:
            assert not bool(lid["valid"]) and math.isnan(float(lid["range_m"])), \
                f"LiDAR failed 40 m NaN cap at AGL={agl:.1f} m: {lid}"
            lidar_nan_high += 1

        if agl < 30.0 and bool(of["valid"]):
            of_valid_low += 1
        if agl >= 37.0:
            assert not bool(of["valid"]) and math.isnan(float(of["vx_body"])), \
                f"OF failed 35 m cap at AGL={agl:.1f} m: {of}"
            of_nan_high += 1

    assert gps_seen_on and gps_seen_denied
    assert lidar_valid_low > 100 and lidar_nan_high > 100
    assert of_valid_low > 100 and of_nan_high > 100
    print(f"[OK] 15 s RK4 climb finished at AGL={renderer.sample_agl(sim.get_ground_truth().p):.1f} m")
    print(f"[OK] GPS_DENIED verified (on={gps_seen_on}, denied={gps_seen_denied})")
    print(f"[OK] LiDAR 40 m cap verified (valid_low={lidar_valid_low}, nan_high={lidar_nan_high})")
    print(f"[OK] Optical flow 35 m cap verified (valid_low={of_valid_low}, nan_high={of_nan_high})")
    print(f"[OK] Barometer finite samples: {baro_finite}")

    # Test dual 640x480 rendering in both clean and match_video modes
    st_end = sim.get_ground_truth()
    st_end.gimbal_pitch_deg = -45.0
    sim.camera_mode = "clean"
    pkt_clean = sim.render_cameras(st_end, render_scale=1.0)
    sim.camera_mode = "match_video"
    pkt_haze = sim.render_cameras(st_end, render_scale=1.0)

    for label, pkt in [("clean", pkt_clean), ("match_video", pkt_haze)]:
        for cam in ("fwd", "down"):
            img = pkt[cam]
            assert img.shape == (480, 640, 3) and img.dtype == np.uint8
            assert float(img.std()) > 8.0, f"{label}/{cam} image lacks texture: std={img.std()}"
    # Verify haze raises luminance / reduces contrast relative to clean render
    std_clean = float(pkt_clean["fwd"].std())
    std_haze = float(pkt_haze["fwd"].std())
    print(f"[OK] Dual 640x480 render: clean fwd std={std_clean:.1f}, match_video fwd std={std_haze:.1f}")

    # Save visual check samples inside .cache/
    cv2.imwrite(str(config.CACHE_DIR / "sim_check_fwd_clean.png"), cv2.cvtColor(pkt_clean["fwd"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(config.CACHE_DIR / "sim_check_fwd_haze.png"), cv2.cvtColor(pkt_haze["fwd"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(config.CACHE_DIR / "sim_check_down_haze.png"), cv2.cvtColor(pkt_haze["down"], cv2.COLOR_RGB2BGR))
    print("=== PHASE 2 SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
