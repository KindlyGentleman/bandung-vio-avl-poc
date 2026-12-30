"""Download Esri World Imagery XYZ tiles over the Bandung ROI and stitch/reproject
to a georeferenced UTM Zone 48S (EPSG:32748) GeoTIFF.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

import numpy as np
import rasterio
import requests
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import Resampling, reproject
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
USER_AGENT = "BandungVIO-AVL-PoC/1.0 (IEEE-Research; Python)"


def deg2tile(lat: float, lon: float, z: int) -> Tuple[int, int]:
    n = 2**z
    x = int((lon + 180.0) / 360.0 * n)
    lat_r = math.radians(lat)
    y = int((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n)
    return x, y


def tile2mercator_xy(x: int, y: int, z: int) -> Tuple[float, float]:
    """Return Web Mercator (EPSG:3857) coordinates of the NW corner of tile (x, y)."""
    origin_shift = 2.0 * math.pi * 6378137.0 / 2.0
    n = 2**z
    mx = x / n * 2.0 * origin_shift - origin_shift
    my = origin_shift - y / n * 2.0 * origin_shift
    return mx, my


def fetch_tile(args: Tuple[int, int, int, Path]) -> Tuple[int, int, bool, bytes]:
    z, x, y, _ = args
    url = TILE_URL.format(z=z, x=x, y=y)
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(4):
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code == 200 and len(r.content) > 500:
                return x, y, True, r.content
        except Exception:
            pass
        time.sleep(0.35 * (attempt + 1))
    return x, y, False, b""


def download_and_stitch(
    zoom: int = 19,
    lat_min: float = config.ROI_LAT_MIN,
    lat_max: float = config.ROI_LAT_MAX,
    lon_min: float = config.ROI_LON_MIN,
    lon_max: float = config.ROI_LON_MAX,
    out_path: Path = config.ORTHO_PATH,
    max_workers: int = 16,
    jpeg_quality: int = 92,
) -> dict:
    # Add 1-tile safety margin so reprojection covers ROI edges cleanly
    x0, y0 = deg2tile(lat_max, lon_min, zoom)
    x1, y1 = deg2tile(lat_min, lon_max, zoom)
    x0, x1 = max(0, x0 - 1), x1 + 1
    y0, y1 = max(0, y0 - 1), y1 + 1

    nx = x1 - x0 + 1
    ny = y1 - y0 + 1
    total_tiles = nx * ny
    print(f"[ortho] Downloading Esri World Imagery zoom={zoom}: x={x0}..{x1} ({nx}), y={y0}..{y1} ({ny}), total={total_tiles} tiles")

    mosaic = np.zeros((ny * 256, nx * 256, 3), dtype=np.uint8)
    tasks = [(zoom, x, y, out_path) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
    failed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_tile, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=total_tiles, desc=f"Esri z{zoom}"):
            x, y, ok, data = fut.result()
            if ok:
                img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
                if img.shape == (256, 256, 3):
                    ry = (y - y0) * 256
                    rx = (x - x0) * 256
                    mosaic[ry : ry + 256, rx : rx + 256] = img
                else:
                    failed += 1
            else:
                failed += 1

    if failed > total_tiles * 0.05:
        raise RuntimeError(f"Too many failed tiles: {failed}/{total_tiles}")
    print(f"[ortho] Downloaded {total_tiles - failed}/{total_tiles} tiles (failed={failed}). Reprojecting to {config.CRS_UTM48S}...")

    # Web Mercator source transform
    src_left, src_top = tile2mercator_xy(x0, y0, zoom)
    src_right, src_bottom = tile2mercator_xy(x1 + 1, y1 + 1, zoom)
    src_transform = from_bounds(src_left, src_bottom, src_right, src_top, nx * 256, ny * 256)

    # Exact ROI bounds in UTM 48S
    tr_to_utm = Transformer.from_crs(config.CRS_WGS84, config.CRS_UTM48S, always_xy=True)
    corners_lon = [lon_min, lon_max, lon_min, lon_max]
    corners_lat = [lat_min, lat_min, lat_max, lat_max]
    xs, ys = tr_to_utm.transform(corners_lon, corners_lat)
    dst_left, dst_right = float(min(xs)), float(max(xs))
    dst_bottom, dst_top = float(min(ys)), float(max(ys))

    # True ground sampling distance at ROI center latitude
    lat_mid = 0.5 * (lat_min + lat_max)
    gsd_target = 156543.03392 * math.cos(math.radians(lat_mid)) / (2**zoom)
    dst_w = int(round((dst_right - dst_left) / gsd_target))
    dst_h = int(round((dst_top - dst_bottom) / gsd_target))
    # Ensure exact uniform square pixel size
    gsd_actual = (dst_right - dst_left) / dst_w
    dst_top = dst_bottom + dst_h * gsd_actual
    dst_transform = from_origin(dst_left, dst_top, gsd_actual, gsd_actual)

    src_arr = np.transpose(mosaic, (2, 0, 1))  # (3, H, W)
    del mosaic
    dst_arr = np.zeros((3, dst_h, dst_w), dtype=np.uint8)

    reproject(
        source=src_arr,
        destination=dst_arr,
        src_transform=src_transform,
        src_crs="EPSG:3857",
        dst_transform=dst_transform,
        dst_crs=config.CRS_UTM48S,
        resampling=Resampling.bilinear,
        num_threads=8,
    )
    del src_arr

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp.tif")
    with rasterio.open(
        tmp_path,
        "w",
        driver="GTiff",
        height=dst_h,
        width=dst_w,
        count=3,
        dtype=np.uint8,
        crs=config.CRS_UTM48S,
        transform=dst_transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="JPEG",
        jpeg_quality=jpeg_quality,
        photometric="YCBCR",
    ) as dst:
        dst.write(dst_arr)
        dst.build_overviews([2, 4, 8, 16], Resampling.average)
        dst.update_tags(ns="rio_overview", resampling="average")
        dst.update_tags(
            source="Esri World Imagery",
            zoom=str(zoom),
            gsd_m_per_px=f"{gsd_actual:.6f}",
            roi_lat=f"{lat_min},{lat_max}",
            roi_lon=f"{lon_min},{lon_max}",
        )
    del dst_arr
    shutil.move(str(tmp_path), str(out_path))

    size_mb = out_path.stat().st_size / (1024 * 1024)
    meta = {}
    if config.META_PATH.exists():
        try:
            meta = json.loads(config.META_PATH.read_text())
        except Exception:
            meta = {}
    meta.update(
        {
            "ortho_path": str(out_path),
            "ortho_source": "Esri World Imagery",
            "ortho_zoom": zoom,
            "crs": config.CRS_UTM48S,
            "width": dst_w,
            "height": dst_h,
            "gsd_x_m": float(gsd_actual),
            "gsd_y_m": float(gsd_actual),
            "bounds_utm48s": {
                "left": dst_left,
                "bottom": dst_bottom,
                "right": dst_right,
                "top": dst_top,
            },
            "roi_wgs84": {
                "lat_min": lat_min,
                "lat_max": lat_max,
                "lon_min": lon_min,
                "lon_max": lon_max,
            },
            "tiles_total": total_tiles,
            "tiles_failed": failed,
            "ortho_size_mb": round(size_mb, 2),
        }
    )
    config.META_PATH.write_text(json.dumps(meta, indent=2))
    print(
        f"[ortho] Saved {out_path} ({dst_w}x{dst_h} px, GSD={gsd_actual:.4f} m/px, "
        f"size={size_mb:.2f} MB, bounds=E[{dst_left:.1f},{dst_right:.1f}] N[{dst_bottom:.1f},{dst_top:.1f}])"
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Bandung satellite orthophoto in EPSG:32748.")
    parser.add_argument("--zoom", type=int, default=19, help="XYZ tile zoom (18 or 19).")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, default=config.ORTHO_PATH)
    args = parser.parse_args()
    download_and_stitch(zoom=args.zoom, out_path=args.out, max_workers=args.workers)


if __name__ == "__main__":
    main()
