"""Generate data/video_segments.yaml and data/bandung_landmarks.json with exact
UTM 48S (EPSG:32748), local ENU, and DEM elevation values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def sample_elevation(raster_path: Path, e_utm: float, n_utm: float, default: float = 710.0) -> float:
    if not raster_path.exists():
        return default
    with rasterio.open(raster_path) as src:
        col = int(np.clip((e_utm - src.transform.c) / src.transform.a, 0, src.width - 1))
        row = int(np.clip((n_utm - src.transform.f) / src.transform.e, 0, src.height - 1))
        val = float(src.read(1)[row, col])
        return val if np.isfinite(val) else default


def generate_manifests() -> None:
    # 1. video_segments.yaml
    seg_payload = {
        "video_id": "lUM1ZNByNR8",
        "video_url": config.YOUTUBE_URL,
        "video_file": str(config.VIDEO_PATH.name),
        "imu_available": False,
        "label": "NO IMU / VIDEO-ONLY",
        "segments": config.VIDEO_SEGMENTS,
    }
    config.SEGMENTS_YAML_PATH.write_text(yaml.safe_dump(seg_payload, sort_keys=False))
    print(f"[manifests] Wrote {config.SEGMENTS_YAML_PATH} ({len(config.VIDEO_SEGMENTS)} segments)")

    # 2. bandung_landmarks.json
    z0_asl = sample_elevation(config.DEM_PATH, config.E0_UTM, config.N0_UTM, default=710.0)
    landmarks_out = {}
    for key, info in config.LANDMARKS_WGS84.items():
        lat = float(info["lat"])
        lon = float(info["lon"])
        e_utm, n_utm = config.latlon_to_utm(lat, lon)
        e_utm, n_utm = float(e_utm), float(n_utm)
        z_dem = sample_elevation(config.DEM_PATH, e_utm, n_utm, default=z0_asl)
        z_dsm = sample_elevation(config.DSM_PATH, e_utm, n_utm, default=z_dem)
        landmarks_out[key] = {
            "name": info["name"],
            "category": info["category"],
            "lat": lat,
            "lon": lon,
            "E_utm": round(e_utm, 3),
            "N_utm": round(n_utm, 3),
            "E_enu": round(e_utm - float(config.E0_UTM), 3),
            "N_enu": round(n_utm - float(config.N0_UTM), 3),
            "Z_dem_asl": round(z_dem, 2),
            "Z_dsm_asl": round(z_dsm, 2),
            "U_dem_enu": round(z_dem - z0_asl, 2),
        }

    payload = {
        "crs": config.CRS_UTM48S,
        "enu_origin": {
            "name": "Masjid Raya Bandung",
            "lat": config.ENU_ORIGIN_LAT,
            "lon": config.ENU_ORIGIN_LON,
            "E0_utm": round(float(config.E0_UTM), 3),
            "N0_utm": round(float(config.N0_UTM), 3),
            "z0_asl": round(z0_asl, 3),
        },
        "landmarks": landmarks_out,
    }
    config.LANDMARKS_JSON_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[manifests] Wrote {config.LANDMARKS_JSON_PATH} ({len(landmarks_out)} landmarks)")


if __name__ == "__main__":
    generate_manifests()
