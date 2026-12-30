"""Phase 1 smoke test: verify ortho, DEM, DSM in EPSG:32748, manifests, and YouTube clip."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import rasterio
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def main() -> None:
    print("=== Phase 1 Data Smoke Test ===")

    # 1. Ortho, DEM, DSM exist & share exact grid in EPSG:32748
    for p in (config.ORTHO_PATH, config.DEM_PATH, config.DSM_PATH):
        assert p.exists(), f"Missing raster: {p}"

    with rasterio.open(config.ORTHO_PATH) as ortho, \
         rasterio.open(config.DEM_PATH) as dem, \
         rasterio.open(config.DSM_PATH) as dsm:
        assert str(ortho.crs) == config.CRS_UTM48S, f"Ortho CRS mismatch: {ortho.crs}"
        assert str(dem.crs) == config.CRS_UTM48S, f"DEM CRS mismatch: {dem.crs}"
        assert str(dsm.crs) == config.CRS_UTM48S, f"DSM CRS mismatch: {dsm.crs}"
        assert ortho.shape == dem.shape == dsm.shape, f"Shape mismatch: {ortho.shape}, {dem.shape}, {dsm.shape}"
        assert ortho.transform.almost_equals(dem.transform), "Ortho/DEM transform mismatch"
        assert ortho.transform.almost_equals(dsm.transform), "Ortho/DSM transform mismatch"
        assert ortho.count == 3, f"Expected 3 RGB bands in ortho, got {ortho.count}"

        gsd_x, gsd_y = abs(ortho.transform.a), abs(ortho.transform.e)
        dem_arr = dem.read(1)
        dsm_arr = dsm.read(1)
        assert np.isfinite(dem_arr).all(), "DEM contains NaN/Inf"
        assert np.isfinite(dsm_arr).all(), "DSM contains NaN/Inf"
        assert 550.0 < float(dem_arr.min()) < 900.0, f"Unexpected Bandung DEM min: {dem_arr.min()}"
        assert 600.0 < float(dem_arr.max()) < 1000.0, f"Unexpected Bandung DEM max: {dem_arr.max()}"
        assert (dsm_arr >= dem_arr - 1e-3).all(), "DSM below DEM detected"

        bounds = ortho.bounds
        print(f"[OK] Ortho: {ortho.width}x{ortho.height}, CRS={ortho.crs}, GSD={gsd_x:.4f}x{gsd_y:.4f} m/px")
        print(f"[OK] DEM:   range=[{dem_arr.min():.2f}, {dem_arr.max():.2f}] m ASL")
        print(f"[OK] DSM:   range=[{dsm_arr.min():.2f}, {dsm_arr.max():.2f}] m ASL, "
              f"extruded={(dsm_arr > dem_arr + 0.1).mean() * 100:.1f}% pixels")

    # 2. Check manifests
    assert config.SEGMENTS_YAML_PATH.exists(), "Missing video_segments.yaml"
    segs = yaml.safe_load(config.SEGMENTS_YAML_PATH.read_text())
    seg_names = {s["name"] for s in segs["segments"]}
    expected = {
        "oblique_ascent",
        "nadir_kepatihan_1",
        "oblique_alun_minaret",
        "nadir_kepatihan_2",
        "gimbal_tilt_transition",
        "oblique_tegallega_high",
    }
    assert expected == seg_names, f"Segment mismatch: {seg_names}"
    print(f"[OK] video_segments.yaml: {len(seg_names)} segments verified")

    assert config.LANDMARKS_JSON_PATH.exists(), "Missing bandung_landmarks.json"
    lms = json.loads(config.LANDMARKS_JSON_PATH.read_text())["landmarks"]
    assert len(lms) == 5, f"Expected 5 landmarks, got {len(lms)}"
    for k, v in lms.items():
        assert bounds.left <= v["E_utm"] <= bounds.right, f"Landmark {k} E out of bounds"
        assert bounds.bottom <= v["N_utm"] <= bounds.top, f"Landmark {k} N out of bounds"
    print(f"[OK] bandung_landmarks.json: all 5 landmarks inside ortho bounds")

    # 3. Check video with ffprobe + OpenCV
    assert config.VIDEO_PATH.exists(), f"Missing video: {config.VIDEO_PATH}"
    ffprobe = config.find_binary("ffprobe")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration:stream=width,height,codec_name,r_frame_rate",
         "-select_streams", "v:0", "-of", "json", str(config.VIDEO_PATH)],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(proc.stdout)
    dur = float(info["format"]["duration"])
    stream = info["streams"][0]
    assert dur >= 296.0, f"Video duration {dur:.2f}s < 296s"
    cap = cv2.VideoCapture(str(config.VIDEO_PATH))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None and frame.size > 0, "Failed to read frame via OpenCV"
    print(f"[OK] Video: {stream['width']}x{stream['height']} {stream['codec_name']} "
          f"fps={stream['r_frame_rate']} duration={dur:.1f}s ({config.VIDEO_PATH.stat().st_size / 1e6:.1f} MB)")

    # 4. Check metadata
    meta = json.loads(config.META_PATH.read_text())
    print(f"[OK] Meta: z0_asl={meta['z0_asl']:.2f} m, osm_buildings={meta['osm_building_count']}, "
          f"dsm_source={meta['dsm_source']}")
    print("=== PHASE 1 SMOKE TEST PASSED ===")


if __name__ == "__main__":
    main()
