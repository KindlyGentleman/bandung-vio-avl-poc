"""Build Gasibu / Gedung Sate / Jembatan Pasupati geospatial assets & 2.5D Oblique DB.

Keeps original data/bandung_{ortho,dem,dsm}_utm48s.tif completely untouched!
Produces:
  - data/bandung_gasibu_ortho_utm48s.tif  (Esri World Imagery Z19, EPSG:32748)
  - data/bandung_gasibu_dem_utm48s.tif    (Copernicus GLO-30 COG aligned to ortho grid)
  - data/bandung_gasibu_dsm_utm48s.tif    (DEM + OSM extruded buildings + key landmarks)
  - data/bandung_gasibu_landmarks.json    (WGS84, UTM48S, ENU relative to config.E0_UTM/N0_UTM)
  - data/oblique_db_gasibu/               (2.5D renders + DINOv2 ViT-S/14 + GeM descriptors)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as shapely_transform

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from data_pipeline.build_elevation import (
    COPERNICUS_GLO30_S07_E107,
    OVERPASS_MIRRORS,
    parse_height_m,
)
from data_pipeline.download_ortho import download_and_stitch
from navigation.oblique_db import build_oblique_db
from sim.renderer_25d import BandungRenderer25D

GASIBU_ORTHO_PATH = config.DATA_DIR / "bandung_gasibu_ortho_utm48s.tif"
GASIBU_DEM_PATH = config.DATA_DIR / "bandung_gasibu_dem_utm48s.tif"
GASIBU_DSM_PATH = config.DATA_DIR / "bandung_gasibu_dsm_utm48s.tif"
GASIBU_LANDMARKS_PATH = config.DATA_DIR / "bandung_gasibu_landmarks.json"
GASIBU_OBLIQUE_DB_DIR = config.DATA_DIR / "oblique_db_gasibu"

# Default ROI covering Gedung Sate, Lapang Gasibu, Monumen Perjuangan, Jembatan Pasupati
DEFAULT_LAT_MIN = -6.9090
DEFAULT_LAT_MAX = -6.8910
DEFAULT_LON_MIN = 107.5980
DEFAULT_LON_MAX = 107.6270

GASIBU_LANDMARKS_WGS84: Dict[str, Dict[str, object]] = {
    "gedung_sate": {
        "name": "Gedung Sate",
        "lat": -6.9025,
        "lon": 107.6188,
        "category": "government",
    },
    "lapang_gasibu": {
        "name": "Lapang Gasibu",
        "lat": -6.9003,
        "lon": 107.6187,
        "category": "plaza",
    },
    "monumen_perjuangan": {
        "name": "Monumen Perjuangan",
        "lat": -6.8932,
        "lon": 107.6186,
        "category": "monument",
    },
    "pasupati_pylon": {
        "name": "Jembatan Pasupati",
        "lat": -6.8994,
        "lon": 107.6062,
        "category": "bridge",
    },
    "balubur_baltos": {
        "name": "Balubur Town Square",
        "lat": -6.8985,
        "lon": 107.6085,
        "category": "commercial",
    },
    "pasupati_east": {
        "name": "Pasupati East",
        "lat": -6.8992,
        "lon": 107.6165,
        "category": "bridge",
    },
    "taman_cikapayang": {
        "name": "Taman Cikapayang",
        "lat": -6.8989,
        "lon": 107.6129,
        "category": "park",
    },
}

# Geo-nodes covering Gedung Sate, Gasibu, Diponegoro, Monumen Perjuangan, and Pasupati corridor
GASIBU_OBLIQUE_NODES_WGS84: List[Tuple[str, float, float, float]] = [
    ("gedung_sate_s",     -6.9046, 107.6188, 100.0),
    ("gedung_sate_c",     -6.9025, 107.6188, 105.0),
    ("gedung_sate_w",     -6.9025, 107.6165, 105.0),
    ("gedung_sate_e",     -6.9025, 107.6212, 105.0),
    ("diponegoro_w",      -6.9012, 107.6152, 105.0),
    ("gasibu_s",          -6.9013, 107.6187, 100.0),
    ("gasibu_c",          -6.9001, 107.6187, 105.0),
    ("gasibu_w",          -6.9001, 107.6168, 108.0),
    ("gasibu_e",          -6.9001, 107.6208, 108.0),
    ("gasibu_n",          -6.8986, 107.6187, 110.0),
    ("monju_s",           -6.8958, 107.6186, 112.0),
    ("monju_c",           -6.8935, 107.6186, 115.0),
    ("pasupati_e1",       -6.8995, 107.6170, 105.0),
    ("pasupati_e2",       -6.8993, 107.6148, 105.0),
    ("cikapayang",        -6.8992, 107.6129, 102.0),
    ("pasupati_mid",      -6.8992, 107.6114, 102.0),
    ("pasupati_pylon",    -6.8992, 107.6098, 105.0),
    ("pasupati_w1",       -6.8992, 107.6075, 108.0),
    ("pasupati_w2",       -6.8992, 107.6050, 110.0),
    ("pasupati_w3",       -6.8992, 107.6025, 112.0),
    ("pusdai_se",         -6.9005, 107.6238, 108.0),
    ("juanda_n",          -6.8965, 107.6129, 110.0),
]


def build_region_dem(ortho_path: Path, dem_out: Path) -> Tuple[np.ndarray, dict]:
    with rasterio.open(ortho_path) as ortho:
        dst_crs = ortho.crs
        dst_transform = ortho.transform
        dst_w = ortho.width
        dst_h = ortho.height
        dst_bounds = ortho.bounds

    tr_to_wgs = Transformer.from_crs(dst_crs, config.CRS_WGS84, always_xy=True)
    xs = [dst_bounds.left, dst_bounds.right, dst_bounds.left, dst_bounds.right]
    ys = [dst_bounds.bottom, dst_bounds.bottom, dst_bounds.top, dst_bounds.top]
    lons, lats = tr_to_wgs.transform(xs, ys)
    pad = 0.008
    w_min, w_max = float(min(lons)) - pad, float(max(lons)) + pad
    s_min, s_max = float(min(lats)) - pad, float(max(lats)) + pad

    print(f"[gasibu-dem] Reading Copernicus GLO-30 COG over ({s_min:.4f}..{s_max:.4f}, {w_min:.4f}..{w_max:.4f})...")
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_TIMEOUT": "30",
    }
    with rasterio.Env(**gdal_env):
        with rasterio.open(f"/vsicurl/{COPERNICUS_GLO30_S07_E107}") as src:
            win = window_from_bounds(w_min, s_min, w_max, s_max, transform=src.transform)
            win = win.round_offsets().round_lengths()
            crop = src.read(1, window=win).astype(np.float32)
            crop_transform = src.window_transform(win)
            crop_crs = src.crs
            print(f"[gasibu-dem] Fetched COG window {crop.shape}, range=[{np.nanmin(crop):.1f}, {np.nanmax(crop):.1f}] m")

    dem_arr = np.zeros((dst_h, dst_w), dtype=np.float32)
    reproject(
        source=crop,
        destination=dem_arr,
        src_transform=crop_transform,
        src_crs=crop_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
        num_threads=8,
    )
    finite = np.isfinite(dem_arr)
    if not finite.all():
        med = float(np.median(dem_arr[finite])) if finite.any() else 720.0
        dem_arr[~finite] = med

    with rasterio.open(
        dem_out, "w", driver="GTiff",
        height=dst_h, width=dst_w, count=1, dtype=np.float32,
        crs=dst_crs, transform=dst_transform,
        tiled=True, blockxsize=256, blockysize=256,
        compress="DEFLATE", predictor=3,
    ) as dst:
        dst.write(dem_arr, 1)
        dst.update_tags(source="Copernicus_GLO30_COG", vertical_units="m_asl")

    print(f"[gasibu-dem] Saved {dem_out} ({dst_w}x{dst_h}, range=[{dem_arr.min():.2f}, {dem_arr.max():.2f}] m ASL)")
    return dem_arr, {
        "crs": dst_crs, "transform": dst_transform, "width": dst_w, "height": dst_h,
        "bounds_wgs84": (s_min, w_min, s_max, w_max),
    }


def _fetch_osm_buildings(lat_min: float, lon_min: float, lat_max: float, lon_max: float, timeout_s: int = 45):
    bbox = f"{lat_min - 0.001},{lon_min - 0.001},{lat_max + 0.001},{lon_max + 0.001}"
    query = f"[out:json][timeout:{timeout_s}];(way[\"building\"]({bbox}););out body geom;"
    headers = {"User-Agent": "BandungVIO-AVL-PoC/1.0 (IEEE-Research)"}
    last_err = None
    for url in OVERPASS_MIRRORS:
        try:
            print(f"[gasibu-dsm] Querying Overpass mirror: {url}")
            r = requests.post(url, data={"data": query}, headers=headers, timeout=timeout_s + 10)
            if r.status_code != 200:
                last_err = RuntimeError(f"HTTP {r.status_code} from {url}")
                continue
            elements = r.json().get("elements", [])
            print(f"[gasibu-dsm] Received {len(elements)} raw OSM building ways from {url}")
            tr = Transformer.from_crs(config.CRS_WGS84, config.CRS_UTM48S, always_xy=True)
            shapes = []
            for el in elements:
                geom = el.get("geometry")
                if not geom or len(geom) < 4:
                    continue
                coords = [(pt["lon"], pt["lat"]) for pt in geom]
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                try:
                    poly = Polygon(coords)
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if poly.is_empty or poly.area < 1e-11:
                        continue
                    poly_utm = shapely_transform(tr.transform, poly)
                    if poly_utm.area < 12.0 or poly_utm.area > 120000.0:
                        continue
                    h_m = parse_height_m(el.get("tags", {}))
                    shapes.append((mapping(poly_utm), float(h_m)))
                except Exception:
                    continue
            return shapes
        except Exception as exc:
            last_err = exc
            print(f"[gasibu-dsm] Overpass mirror failed ({url}): {exc}")
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def _stamp_rect(height_grid: np.ndarray, transform: rasterio.Affine, lat: float, lon: float, half_w_m: float, half_h_m: float, h_m: float) -> None:
    tr = Transformer.from_crs(config.CRS_WGS84, config.CRS_UTM48S, always_xy=True)
    e, n = tr.transform(lon, lat)
    gsd_x = abs(transform.a)
    gsd_y = abs(transform.e)
    c0 = int(round((e - half_w_m - transform.c) / gsd_x))
    c1 = int(round((e + half_w_m - transform.c) / gsd_x))
    r0 = int(round((transform.f - (n + half_h_m)) / gsd_y))
    r1 = int(round((transform.f - (n - half_h_m)) / gsd_y))
    H, W = height_grid.shape
    c0, c1 = max(0, c0), min(W, c1)
    r0, r1 = max(0, r0), min(H, r1)
    if c1 > c0 and r1 > r0:
        height_grid[r0:r1, c0:c1] = np.maximum(height_grid[r0:r1, c0:c1], np.float32(h_m))


def build_region_dsm(dem_arr: np.ndarray, profile: dict, lat_min: float, lon_min: float, lat_max: float, lon_max: float, dsm_out: Path) -> None:
    h_grid = np.zeros_like(dem_arr, dtype=np.float32)
    source_tag = "DEM_only_fallback"
    try:
        shapes = _fetch_osm_buildings(lat_min, lon_min, lat_max, lon_max, timeout_s=45)
        if shapes:
            h_grid = rasterize(
                shapes=shapes,
                out_shape=dem_arr.shape,
                transform=profile["transform"],
                fill=0.0,
                dtype=np.float32,
                merge_alg=rasterio.enums.MergeAlg.replace,
                all_touched=False,
            )
            source_tag = f"DEM+OSM({len(shapes)}_buildings)"
            print(f"[gasibu-dsm] Rasterized {len(shapes)} OSM buildings (max height={h_grid.max():.1f} m, coverage={(h_grid > 0).mean() * 100:.1f}%)")
    except Exception as exc:
        print(f"[gasibu-dsm] WARNING: Falling back to DEM ({exc})")

    # Architectural height hints for iconic Bandung landmarks if not already taller in OSM
    _stamp_rect(h_grid, profile["transform"], -6.9025, 107.6188, 10.0, 10.0, 28.0)   # Gedung Sate central tower
    _stamp_rect(h_grid, profile["transform"], -6.8932, 107.6186, 12.0, 8.0, 22.0)    # Monumen Perjuangan
    _stamp_rect(h_grid, profile["transform"], -6.8992, 107.6100, 6.0, 6.0, 45.0)     # Jembatan Pasupati main pylon

    dsm_arr = dem_arr + h_grid
    with rasterio.open(
        dsm_out, "w", driver="GTiff",
        height=profile["height"], width=profile["width"], count=1, dtype=np.float32,
        crs=profile["crs"], transform=profile["transform"],
        tiled=True, blockxsize=256, blockysize=256,
        compress="DEFLATE", predictor=3,
    ) as dst:
        dst.write(dsm_arr, 1)
        dst.update_tags(source=source_tag, vertical_units="m_asl")

    print(f"[gasibu-dsm] Saved {dsm_out} (range=[{dsm_arr.min():.2f}, {dsm_arr.max():.2f}] m ASL, src={source_tag})")


def write_landmarks(out_path: Path) -> None:
    payload = {"crs": config.CRS_UTM48S, "enu_origin": {"lat": config.ENU_ORIGIN_LAT, "lon": config.ENU_ORIGIN_LON}, "landmarks": {}}
    for key, info in GASIBU_LANDMARKS_WGS84.items():
        lat = float(info["lat"])
        lon = float(info["lon"])
        e_utm, n_utm = config.latlon_to_utm(lat, lon)
        en = config.latlon_to_enu(lat, lon)
        payload["landmarks"][key] = {
            **info,
            "e_utm": round(float(e_utm), 3),
            "n_utm": round(float(n_utm), 3),
            "e_enu": round(float(en[0]), 3),
            "n_enu": round(float(en[1]), 3),
        }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[gasibu-lm] Saved {len(payload['landmarks'])} landmarks to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Gasibu/Gedung Sate/Pasupati geo-assets and oblique DB.")
    parser.add_argument("--lat-min", type=float, default=DEFAULT_LAT_MIN)
    parser.add_argument("--lat-max", type=float, default=DEFAULT_LAT_MAX)
    parser.add_argument("--lon-min", type=float, default=DEFAULT_LON_MIN)
    parser.add_argument("--lon-max", type=float, default=DEFAULT_LON_MAX)
    parser.add_argument("--zoom", type=int, default=19)
    parser.add_argument("--force-db", action="store_true")
    parser.add_argument("--force-ortho", action="store_true")
    parser.add_argument("--skip-db", action="store_true")
    args = parser.parse_args()

    if args.force_ortho or not GASIBU_ORTHO_PATH.exists():
        info = download_and_stitch(
            zoom=args.zoom,
            lat_min=args.lat_min,
            lat_max=args.lat_max,
            lon_min=args.lon_min,
            lon_max=args.lon_max,
            out_path=GASIBU_ORTHO_PATH,
            max_workers=16,
            jpeg_quality=92,
        )
        print(f"[gasibu-ortho] Done: {info}")
    else:
        print(f"[gasibu-ortho] Reusing existing {GASIBU_ORTHO_PATH}")

    dem_arr, profile = build_region_dem(GASIBU_ORTHO_PATH, GASIBU_DEM_PATH)
    build_region_dsm(dem_arr, profile, args.lat_min, args.lon_min, args.lat_max, args.lon_max, GASIBU_DSM_PATH)
    write_landmarks(GASIBU_LANDMARKS_PATH)

    if not args.skip_db:
        renderer = BandungRenderer25D(
            ortho_path=GASIBU_ORTHO_PATH,
            dsm_path=GASIBU_DSM_PATH,
            dem_path=GASIBU_DEM_PATH,
            work_downsample=1,
        )
        descs, meta = build_oblique_db(
            renderer=renderer,
            db_dir=GASIBU_OBLIQUE_DB_DIR,
            force=args.force_db,
            nodes_wgs84=GASIBU_OBLIQUE_NODES_WGS84,
            pitches_deg=[-65.0, -45.0, -25.0],
        )
        print(f"[gasibu-db] Ready: {len(meta)} views, descriptors {descs.shape}")


if __name__ == "__main__":
    main()
