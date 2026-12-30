"""Phase 4 smoke test: verify offline YouTube localization on lUM1ZNByNR8.
Checks:
- Explicit `NO IMU / VIDEO-ONLY` labeling
- All 6 segments from video_segments.yaml evaluated
- Oblique 2.5D PnP localizes tilted Masjid Raya / Alun-Alun frames
- Honest failure intervals logged (haze, canopy occlusion, transition, etc.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def main() -> None:
    print("=== Phase 4 YouTube Localization Smoke Test ===")
    yt_path = config.OUTPUTS_DIR / "youtube_localization.json"
    assert yt_path.exists(), f"Missing {yt_path}"
    data = json.loads(yt_path.read_text())

    assert data.get("label") == "NO IMU / VIDEO-ONLY", f"Bad label: {data.get('label')}"
    assert data.get("imu_available") is False
    frames = data.get("frames", [])
    assert len(frames) >= 100, f"Too few evaluated frames: {len(frames)}"

    seg_sum = data.get("segment_summary", {})
    expected_segs = {s["name"] for s in config.VIDEO_SEGMENTS}
    assert expected_segs == set(seg_sum.keys()), f"Missing segments: {expected_segs - set(seg_sum.keys())}"

    alun_valid = [f for f in frames if f["segment"] == "oblique_alun_minaret" and f["valid"] and "oblique" in f["mode"]]
    nadir_valid = [f for f in frames if f["segment"] in ("nadir_kepatihan_1", "nadir_kepatihan_2") and f["valid"]]
    failures = data.get("failure_windows", [])

    print(f"[OK] Label: {data['label']} | Total frames evaluated: {len(frames)}")
    print(f"[OK] Oblique Masjid Raya / Alun-Alun localized frames: {len(alun_valid)}")
    print(f"[OK] Nadir Jl. Kepatihan localized frames: {len(nadir_valid)}")
    print(f"[OK] Honest failure windows logged: {len(failures)}")
    for sname, sd in seg_sum.items():
        print(f"  - {sname:24s}: eval={sd['n_eval']:3d}, avail={sd['availability_pct']:5.1f}%, "
              f"inliers={sd['mean_inliers']:4.1f}, lm_err={sd.get('mean_landmark_err_m')} m")

    assert len(alun_valid) >= 1, "Expected at least 1 localized tilted frame from oblique_alun_minaret!"
    assert len(nadir_valid) >= 1, "Expected at least 1 localized nadir frame from Jl. Kepatihan!"
    assert len(failures) >= 1, "Expected at least 1 honest failure window logged!"
    print("=== PHASE 4 SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
