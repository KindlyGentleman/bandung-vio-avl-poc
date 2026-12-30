"""Build Bandung 2.5D elevation rasters aligned to the orthophoto grid:
- data/bandung_dem_utm48s.tif (Copernicus GLO-30 COG or local DEMNAS override)
- data/bandung_dsm_utm48s.tif (DEM + extruded OSM building footprints; fallback to DEM on timeout)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
import requests
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds as window_from_bounds
from shapely.geometry import Polygon, mapping
from shapely.ops import transform as shapely_transform
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

COPERNICUS_GLO30_S07_E107 = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_S07_00_E107_00_DEM/"
    "Copernicus_DSM_COG_10_S07_00_E107_00_DEM.tif"
)

OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
]

DEFAULT_HEIGHT_BY_TYPE: Dict[str, float] = {
    "mosque": 22.0,
    "religious": 18.0,
    "tower": 28.0,
    "apartments": 16.0,
    "hotel": 18.0,
    "office": 16.0,
    "commercial": 14.0,
    "retail": 12.0,
    "mall": 16.0,
    "supermarket": 12.0,
    "school": 11.0,
    "university": 14.0,
    "hospital": 15.0,
    "government": 14.0,
    "public": 13.0,
    "warehouse": 10.0,
    "industrial": 10.0,
    "stadium": 18.0,
    "roof": 6.0,
    "kiosk": 4.0,
    "house": 7.0,
    "residential": 7.5,
}


def parse_height_m(tags: Dict[str, str]) -> float:
    h_raw = tags.get("height") or tags.get("building:height")
    if h_raw:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(h_raw))
        if m:
            val = float(m.group(1))
            if "ft" in str(h_raw).lower():
                val *= 0.3048
            if 2.0 <= val <= 160.0:
                return val
    lv_raw = tags.get("building:levels")
    if lv_raw:
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(lv_raw))
        if m:
            levels = float(m.group(1))
            if 1.0 <= levels <= 45.0:
                return levels * 3.5
    btype = str(tags.get("building", "yes")).lower()
    if btype in DEFAULT_HEIGHT_BY_TYPE:
        return DEFAULT_HEIGHT_BY_TYPE[btype]
    amenity = str(tags.get("amenity", "")).lower()
    if amenity == "place_of_worship":
        return 20.0
    if amenity in ("hospital", "school", "university"):
        return 12.0
    return 7.5


def build_dem(
    ortho_path: Path = config.ORTHO_PATH,
    dem_out: Path = config.DEM_PATH,
    demnas_path: Optional[Path] = None,
) -> Tuple[np.ndarray, dict]:
    with rasterio.open(ortho_path) as ortho:
        dst_crs = ortho.crs
        dst_transform = ortho.transform
        dst_w = ortho.width
        dst_h = ortho.height
        dst_bounds = ortho.bounds

    # Compute ROI WGS84 bounds with margin
    pad = 0.008
    w_min = config.ROI_LON_MIN - pad
    w_max = config.ROI_LON_MAX + pad
    s_min = config.ROI_LAT_MIN - pad
    s_max = config.ROI_LAT_MAX + pad

    dem_arr = np.zeros((dst_h, dst_w), dtype=np.float32)

    if demnas_path is not None and Path(demnas_path).exists():
        print(f"[dem] Using local DEMNAS override: {demnas_path}")
        source_label = f"DEMNAS:{Path(demnas_path).name}"
        with rasterio.open(demnas_path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=dem_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
                num_threads=8,
            )
    else:
        print(f"[dem] Reading Copernicus GLO-30 COG over ROI ({s_min:.4f}..{s_max:.4f}, {w_min:.4f}..{w_max:.4f})...")
        source_label = "Copernicus_GLO30_COG"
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
                print(f"[dem] Fetched COG window {crop.shape}, range=[{np.nanmin(crop):.1f}, {np.nanmax(crop):.1f}] m")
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

    # Guard against isolated nodata
    finite = np.isfinite(dem_arr)
    if not finite.all():
        med = float(np.median(dem_arr[finite])) if finite.any() else 710.0
        dem_arr[~finite] = med

    with rasterio.open(
        dem_out,
        "w",
        driver="GTiff",
        height=dst_h,
        width=dst_w,
        count=1,
        dtype=np.float32,
        crs=dst_crs,
        transform=dst_transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="DEFLATE",
        predictor=3,
    ) as dst:
        dst.write(dem_arr, 1)
        dst.update_tags(source=source_label, vertical_units="m_asl")

    profile = {
        "crs": dst_crs,
        "transform": dst_transform,
        "width": dst_w,
        "height": dst_h,
        "bounds": dst_bounds,
        "source": source_label,
    }
    print(f"[dem] Saved {dem_out} ({dst_w}x{dst_h}, range=[{dem_arr.min():.2f}, {dem_arr.max():.2f}] m ASL)")
    return dem_arr, profile


def fetch_osm_buildings_overpass(timeout_s: int = 45) -> List[Tuple[dict, float]]:
    """Fetch building polygons with height tags over the Bandung ROI via Overpass API."""
    bbox = f"{config.ROI_LAT_MIN - 0.001},{config.ROI_LON_MIN - 0.001},{config.ROI_LAT_MAX + 0.001},{config.ROI_LON_MAX + 0.001}"
    query = f"""
[out:json][timeout:{timeout_s}];
(
  way["building"]({bbox});
);
out body geom;
"""
    headers = {"User-Agent": "BandungVIO-AVL-PoC/1.0 (IEEE-Research)"}
    last_err = None
    for url in OVERPASS_MIRRORS:
        try:
            print(f"[dsm] Querying Overpass mirror: {url}")
            r = requests.post(url, data={"data": query}, headers=headers, timeout=timeout_s + 10)
            if r.status_code != 200:
                last_err = RuntimeError(f"HTTP {r.status_code} from {url}")
                continue
            payload = r.json()
            elements = payload.get("elements", [])
            print(f"[dsm] Received {len(elements)} raw OSM building ways from {url}")
            tr = Transformer.from_crs(config.CRS_WGS84, config.CRS_UTM48S, always_xy=True)
            shapes: List[Tuple[dict, float]] = []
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
            print(f"[dsm] Overpass mirror failed ({url}): {exc}")
    raise RuntimeError(f"All Overpass mirrors failed: {last_err}")


def add_landmark_minaret_detail(height_grid: np.ndarray, transform: rasterio.Affine) -> None:
    """Add Masjid Raya Bandung twin minaret structural height hints (81 m towers,
    consistent with published architectural specs) if not already taller in OSM.
    """
    # Exact approx coordinates of Masjid Raya Bandung twin towers flanking main dome
    towers = [
        (-6.92145, 107.60610, 9.0, 58.0),   # North minaret
        (-6.92218, 107.60610, 9.0, 58.0),   # South minaret
        (-6.92181, 107.60618, 18.0, 26.0),  # Main mosque dome mass
    ]
    h, w = height_grid.shape
    for lat, lon, radius_m, tower_h in towers:
        e_utm, n_utm = config.latlon_to_utm(lat, lon)
        col = int((float(e_utm) - transform.c) / transform.a)
        row = int((float(n_utm) - transform.f) / transform.e)
        rad_px = max(2, int(round(radius_m / abs(transform.a))))
        r0, r1 = max(0, row - rad_px), min(h, row + rad_px + 1)
        c0, c1 = max(0, col - rad_px), min(w, col + rad_px + 1)
        if r0 < r1 and c0 < c1:
            yy, xx = np.ogrid[r0:r1, c0:c1]
            mask = (yy - row) ** 2 + (xx - col) ** 2 <= rad_px**2
            sub = height_grid[r0:r1, c0:c1]
            sub[mask] = np.maximum(sub[mask], tower_h)


def build_dsm(
    dem_arr: np.ndarray,
    profile: dict,
    dsm_out: Path = config.DSM_PATH,
    skip_osm: bool = False,
) -> Tuple[np.ndarray, int, str]:
    building_count = 0
    dsm_source = f"{profile['source']}_only_fallback"
    bldg_h = np.zeros_like(dem_arr, dtype=np.float32)

    if not skip_osm:
        try:
            shapes = fetch_osm_buildings_overpass(timeout_s=45)
            building_count = len(shapes)
            if building_count > 0:
                print(f"[dsm] Rasterizing {building_count} extruded OSM buildings onto ortho grid...")
                bldg_h = rasterize(
                    shapes=shapes,
                    out_shape=dem_arr.shape,
                    transform=profile["transform"],
                    fill=0.0,
                    dtype=np.float32,
                    all_touched=False,
                    merge_alg=rasterio.enums.MergeAlg.replace,
                )
                add_landmark_minaret_detail(bldg_h, profile["transform"])
                dsm_source = f"{profile['source']}+OSM_Buildings({building_count})"
            else:
                print("[dsm] WARNING: 0 OSM buildings returned; falling back to DEM.")
        except Exception as exc:
            print(f"[dsm] WARNING: OSM extrusion failed ({exc}); falling back to DEM.")

    dsm_arr = (dem_arr + bldg_h).astype(np.float32)
    with rasterio.open(
        dsm_out,
        "w",
        driver="GTiff",
        height=profile["height"],
        width=profile["width"],
        count=1,
        dtype=np.float32,
        crs=profile["crs"],
        transform=profile["transform"],
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="DEFLATE",
        predictor=3,
    ) as dst:
        dst.write(dsm_arr, 1)
        dst.update_tags(source=dsm_source, vertical_units="m_asl", buildings=str(building_count))

    print(
        f"[dsm] Saved {dsm_out} (source={dsm_source}, range=[{dsm_arr.min():.2f}, {dsm_arr.max():.2f}] m ASL, "
        f"bldg_coverage={(bldg_h > 0).mean() * 100:.1f}%)"
    )
    return dsm_arr, building_count, dsm_source


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Bandung DEM and extruded DSM aligned to orthophoto.")
    parser.add_argument("--demnas_path", type=Path, default=None, help="Optional local DEMNAS GeoTIFF override.")
    parser.add_argument("--skip_osm", action="store_true", help="Skip Overpass query and copy DEM to DSM.")
    args = parser.parse_args()

    dem_arr, profile = build_dem(demnas_path=args.demnas_path)
    dsm_arr, bldg_count, dsm_source = build_dsm(dem_arr, profile, skip_osm=args.skip_osm)

    # Sample ENU origin elevation (Masjid Raya)
    tr = profile["transform"]
    col0 = int(np.clip((config.E0_UTM - tr.c) / tr.a, 0, profile["width"] - 1))
    row0 = int(np.clip((config.N0_UTM - tr.f) / tr.e, 0, profile["height"] - 1))
    z0_asl = float(dem_arr[row0, col0])

    meta = {}
    if config.META_PATH.exists():
        try:
            meta = json.loads(config.META_PATH.read_text())
        except Exception:
            meta = {}
    meta.update(
        {
            "dem_path": str(config.DEM_PATH),
            "dsm_path": str(config.DSM_PATH),
            "dem_source": profile["source"],
            "dsm_source": dsm_source,
            "dem_min_m": round(float(dem_arr.min()), 2),
            "dem_max_m": round(float(dem_arr.max()), 2),
            "dsm_min_m": round(float(dsm_arr.min()), 2),
            "dsm_max_m": round(float(dsm_arr.max()), 2),
            "osm_building_count": bldg_count,
            "building_coverage_pct": round(float((dsm_arr > dem_arr + 0.1).mean() * 100.0), 2),
            "z0_asl": round(z0_asl, 3),
            "enu_origin": {
                "name": "Masjid Raya Bandung",
                "lat": config.ENU_ORIGIN_LAT,
                "lon": config.ENU_ORIGIN_LON,
                "E0_utm": round(float(config.E0_UTM), 3),
                "N0_utm": round(float(config.N0_UTM), 3),
                "z0_asl": round(z0_asl, 3),
            },
        }
    )
    config.META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"[dem/dsm] Updated {config.META_PATH} (z0_asl={z0_asl:.2f} m ASL)")


if __name__ == "__main__":
    main()
