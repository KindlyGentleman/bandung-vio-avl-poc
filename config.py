"""Global configuration, paths, coordinate transforms, and constants for
Bandung VIO + Satellite AVL Proof-of-Concept.

Coordinate conventions (locked across all modules):
- CRS: UTM Zone 48S (EPSG:32748)
- ENU origin (Masjid Raya): lat0 = -6.9218, lon0 = 107.6068
    E_utm = E0 + E,  N_utm = N0 + N,  Z_asl = Z0_ASL + U
- World frame: ENU (+X East, +Y North, +Z Up), gravity g_w = [0, 0, -9.80665]
- Body frame:  FLU (+X Forward, +Y Left, +Z Up)
- Camera frame: OpenCV RDF (+X Right, +Y Down, +Z Optical Axis)
    For camera pitch theta_cam relative to body horizontal plane
    (-90 deg = nadir, -45 deg = oblique down, -15 deg = forward-down):
        R_bc(theta) = [[0,  sin(theta), cos(theta)],
                       [-1, 0,          0         ],
                       [0, -cos(theta), sin(theta)]]
    det(R_bc) = +1. At theta = -90 deg and North heading (psi = pi/2):
        +X_c = +East, +Y_c = -North, +Z_c = -Up (matches North-up GeoTIFF).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from pyproj import Transformer

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
OBLIQUE_DB_DIR = DATA_DIR / "oblique_db"

for _d in (DATA_DIR, CACHE_DIR, OUTPUTS_DIR, FIGURES_DIR, TABLES_DIR, OBLIQUE_DB_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def find_binary(name: str) -> str:
    """Resolve an external CLI tool (ffmpeg, ffprobe, yt-dlp) portably across
    system PATH, active Python environment, repo .venv, or static_ffmpeg."""
    found = shutil.which(name)
    if found:
        return found
    for d in (Path(sys.executable).resolve().parent, PROJECT_ROOT / ".venv" / "bin", PROJECT_ROOT / ".venv" / "Scripts"):
        for cand in (d / name, d / f"{name}.exe"):
            if cand.exists():
                return str(cand)
    if name in ("ffmpeg", "ffprobe"):
        try:
            import static_ffmpeg
            static_ffmpeg.add_paths()
            found = shutil.which(name)
            if found:
                return found
        except Exception:
            pass
    raise FileNotFoundError(
        f"Required executable '{name}' not found. Install it or run: pip install static-ffmpeg yt-dlp"
    )


def resolve_project_path(path_like: str | Path) -> Path:
    """Resolve relative or legacy absolute paths strictly against PROJECT_ROOT."""
    p = Path(path_like)
    if p.exists():
        return p
    if not p.is_absolute():
        return PROJECT_ROOT / p
    posix = str(path_like).replace("\\", "/")
    for marker in ("/data/", "/outputs/", "/docs/"):
        if marker in posix:
            rel = posix.split(marker, 1)[1]
            return PROJECT_ROOT / marker.strip("/") / rel
    return p


def to_rel_path(path_like: str | Path) -> str:
    """Store paths relative to PROJECT_ROOT (POSIX style) for portable JSON manifests."""
    p = Path(path_like).resolve()
    try:
        return p.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return p.as_posix()

# Keep all model/library caches strictly inside ./bandung_vio_avl_poc/.cache/
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

# Key data paths
ORTHO_PATH = DATA_DIR / "bandung_ortho_utm48s.tif"
DEM_PATH = DATA_DIR / "bandung_dem_utm48s.tif"
DSM_PATH = DATA_DIR / "bandung_dsm_utm48s.tif"
META_PATH = DATA_DIR / "bandung_meta.json"
VIDEO_PATH = DATA_DIR / "bandung_drone_2026.mp4"
SEGMENTS_YAML_PATH = DATA_DIR / "video_segments.yaml"
LANDMARKS_JSON_PATH = DATA_DIR / "bandung_landmarks.json"

# Spatial Region of Interest (Bandung corridor)
ROI_LAT_MIN = -6.9420
ROI_LAT_MAX = -6.9150
ROI_LON_MIN = 107.5960
ROI_LON_MAX = 107.6160
CRS_WGS84 = "EPSG:4326"
CRS_UTM48S = "EPSG:32748"

# ENU Origin: Masjid Raya Bandung
ENU_ORIGIN_LAT = -6.9218
ENU_ORIGIN_LON = 107.6068

# Gravity (ENU frame)
GRAVITY_W = np.array([0.0, 0.0, -9.80665], dtype=np.float64)

# Landmarks (WGS84)
LANDMARKS_WGS84: Dict[str, Dict[str, object]] = {
    "yogya_kepatihan": {
        "name": "Yogya Kepatihan",
        "lat": -6.9236,
        "lon": 107.6057,
        "category": "commercial",
    },
    "the_kings": {
        "name": "The Kings Shopping Centre",
        "lat": -6.9229,
        "lon": 107.6050,
        "category": "commercial",
    },
    "masjid_raya": {
        "name": "Masjid Raya Bandung",
        "lat": -6.9218,
        "lon": 107.6061,
        "category": "mosque",
    },
    "alun_alun": {
        "name": "Alun-Alun Bandung",
        "lat": -6.9218,
        "lon": 107.6071,
        "category": "plaza",
    },
    "taman_tegallega": {
        "name": "Taman Tegallega",
        "lat": -6.9361,
        "lon": 107.6014,
        "category": "park",
    },
}

# YouTube source clip
YOUTUBE_URL = "https://www.youtube.com/watch?v=lUM1ZNByNR8"

# Video segments matching Phase 1 specification
VIDEO_SEGMENTS = [
    {
        "name": "oblique_ascent",
        "start_s": 0.0,
        "end_s": 89.0,
        "mode": "oblique",
        "description": "Oblique ascent over downtown Bandung corridor",
        "pitch_deg_range": [-50.0, -20.0],
        "haze": "mild",
    },
    {
        "name": "nadir_kepatihan_1",
        "start_s": 90.0,
        "end_s": 158.0,
        "mode": "nadir",
        "description": "Nadir pass over Jl. Kepatihan (pass 1)",
        "pitch_deg_range": [-90.0, -78.0],
        "haze": "low",
    },
    {
        "name": "oblique_alun_minaret",
        "start_s": 159.0,
        "end_s": 185.0,
        "mode": "oblique",
        "description": "Oblique orbit around Masjid Raya minarets and Alun-Alun",
        "pitch_deg_range": [-55.0, -20.0],
        "haze": "mild",
    },
    {
        "name": "nadir_kepatihan_2",
        "start_s": 186.0,
        "end_s": 244.0,
        "mode": "nadir",
        "description": "Nadir pass over Jl. Kepatihan (pass 2)",
        "pitch_deg_range": [-90.0, -78.0],
        "haze": "low",
    },
    {
        "name": "gimbal_tilt_transition",
        "start_s": 245.0,
        "end_s": 265.0,
        "mode": "transition",
        "description": "Gimbal tilt transition from -90 deg to -45 deg",
        "pitch_deg_range": [-90.0, -45.0],
        "haze": "mild",
    },
    {
        "name": "oblique_tegallega_high",
        "start_s": 269.0,
        "end_s": 297.0,
        "mode": "oblique",
        "description": "High-altitude oblique view toward Taman Tegallega with morning haze",
        "pitch_deg_range": [-45.0, -18.0],
        "haze": "high",
    },
]

# Prebuilt transformers (lon, lat <-> E, N)
_WGS84_TO_UTM = Transformer.from_crs(CRS_WGS84, CRS_UTM48S, always_xy=True)
_UTM_TO_WGS84 = Transformer.from_crs(CRS_UTM48S, CRS_WGS84, always_xy=True)

E0_UTM, N0_UTM = _WGS84_TO_UTM.transform(ENU_ORIGIN_LON, ENU_ORIGIN_LAT)


def get_z0_asl(default: float = 710.0) -> float:
    """Return ENU origin elevation (m ASL) from metadata if available."""
    if META_PATH.exists():
        try:
            meta = json.loads(META_PATH.read_text())
            if "z0_asl" in meta:
                return float(meta["z0_asl"])
        except Exception:
            pass
    return default


def latlon_to_utm(lat: float | np.ndarray, lon: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    e, n = _WGS84_TO_UTM.transform(lon, lat)
    return e, n


def utm_to_latlon(e: float | np.ndarray, n: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lon, lat = _UTM_TO_WGS84.transform(e, n)
    return lat, lon


def latlon_to_enu(
    lat: float | np.ndarray,
    lon: float | np.ndarray,
    z_asl: float | np.ndarray | None = None,
    z0_asl: float | None = None,
) -> np.ndarray:
    e_utm, n_utm = latlon_to_utm(lat, lon)
    e = np.asarray(e_utm, dtype=np.float64) - E0_UTM
    n = np.asarray(n_utm, dtype=np.float64) - N0_UTM
    if z_asl is None:
        return np.stack([e, n], axis=-1)
    z0 = get_z0_asl() if z0_asl is None else float(z0_asl)
    u = np.asarray(z_asl, dtype=np.float64) - z0
    return np.stack([e, n, u], axis=-1)


def enu_to_utm(p_enu: np.ndarray, z0_asl: float | None = None) -> np.ndarray:
    """Convert local ENU (..., 2 or 3) to UTM Zone 48S (..., 2 or 3)."""
    p = np.asarray(p_enu, dtype=np.float64)
    out = p.copy()
    out[..., 0] = p[..., 0] + E0_UTM
    out[..., 1] = p[..., 1] + N0_UTM
    if p.shape[-1] == 3:
        z0 = get_z0_asl() if z0_asl is None else float(z0_asl)
        out[..., 2] = p[..., 2] + z0
    return out


def utm_to_enu(p_utm: np.ndarray, z0_asl: float | None = None) -> np.ndarray:
    p = np.asarray(p_utm, dtype=np.float64)
    out = p.copy()
    out[..., 0] = p[..., 0] - E0_UTM
    out[..., 1] = p[..., 1] - N0_UTM
    if p.shape[-1] == 3:
        z0 = get_z0_asl() if z0_asl is None else float(z0_asl)
        out[..., 2] = p[..., 2] - z0
    return out


def enu_to_latlon(p_enu: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    e_utm = np.asarray(p_enu)[..., 0] + E0_UTM
    n_utm = np.asarray(p_enu)[..., 1] + N0_UTM
    return utm_to_latlon(e_utm, n_utm)


def rot_bc(pitch_rad: float) -> np.ndarray:
    """Rotation matrix from OpenCV RDF camera frame to FLU body frame.

    pitch_rad: camera elevation angle relative to body horizontal plane.
      -pi/2 (-90 deg) = straight downward (nadir)
      -pi/4 (-45 deg) = oblique forward-down
      -15 deg         = forward-down navigation camera
    """
    s = float(np.sin(pitch_rad))
    c = float(np.cos(pitch_rad))
    return np.array(
        [
            [0.0, s, c],
            [-1.0, 0.0, 0.0],
            [0.0, -c, s],
        ],
        dtype=np.float64,
    )


def euler_zyx_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R_wb from body FLU to world ENU using ZYX intrinsic Euler angles (rad).

    yaw = 0 faces East (+X_w), yaw = pi/2 faces North (+Y_w).
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def rot_to_euler_zyx(R: np.ndarray) -> Tuple[float, float, float]:
    """Extract (roll, pitch, yaw) ZYX Euler angles from R_wb."""
    sp = np.clip(-R[2, 0], -1.0, 1.0)
    pitch = float(np.arcsin(sp))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] (Hamilton) to R_wb."""
    w, x, y, z = q / (np.linalg.norm(q) + 1e-15)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix R_wb to unit quaternion [qw, qx, qy, qz] with qw >= 0."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q) + 1e-15
    if q[0] < 0.0:
        q = -q
    return q.astype(np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 (*) q2 for [qw, qx, qy, qz]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) (Rodrigues)."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-10:
        return np.eye(3) + skew(omega)
    k = omega / theta
    K = skew(k)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) rotation vector."""
    cos_t = np.clip(0.5 * (float(np.trace(R)) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    )


def skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


# Default camera intrinsics (640x480)
CAM_WIDTH = 640
CAM_HEIGHT = 480
K_FWD = np.array([[460.0, 0.0, 320.0], [0.0, 460.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
K_DOWN = np.array([[480.0, 0.0, 320.0], [0.0, 480.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
PITCH_FWD_DEG = -15.0
