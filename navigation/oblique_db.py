"""Geo-indexed 2.5D Oblique Reference Database builder & DINOv2 ViT-S/14 + GeM encoder.

Generates synthetic 2.5D oblique renders from `bandung_ortho_utm48s.tif` + `bandung_dsm_utm48s.tif`
across the Bandung corridor:
- Nodes covering Jl. Kepatihan, The Kings, Masjid Raya, Alun-Alun, corridor, and Taman Tegallega
- 8 azimuths (45 deg steps: 0, 45, 90, ..., 315 deg)
- 2 camera pitch angles (-45 deg, -25 deg)
- Precomputed L2-normalized DINOv2 ViT-S/14 + GeM (p=3.0) global descriptors saved to data/oblique_db/
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from sim.renderer_25d import BandungRenderer25D

DB_WIDTH = 384
DB_HEIGHT = 288
K_OBLIQUE_DB = np.array(
    [
        [config.K_DOWN[0, 0] * (DB_WIDTH / config.CAM_WIDTH), 0.0, DB_WIDTH * 0.5],
        [0.0, config.K_DOWN[1, 1] * (DB_HEIGHT / config.CAM_HEIGHT), DB_HEIGHT * 0.5],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Geo-nodes covering the entire Bandung flight & YouTube corridor
OBLIQUE_NODES_WGS84: List[Tuple[str, float, float, float]] = [
    ("kepatihan_s",   -6.9244, 107.6057, 105.0),
    ("yogya_kep",     -6.9236, 107.6057, 108.0),
    ("the_kings",     -6.9229, 107.6050, 110.0),
    ("kepatihan_e",   -6.9231, 107.6068, 110.0),
    ("masjid_raya",   -6.9218, 107.6061, 112.0),
    ("alun_center",   -6.9218, 107.6068, 112.0),
    ("alun_east",     -6.9218, 107.6075, 112.0),
    ("asia_afrika_w", -6.9213, 107.6050, 115.0),
    ("corridor_n1",   -6.9248, 107.6064, 120.0),
    ("corridor_n2",   -6.9262, 107.6054, 124.0),
    ("corridor_n3",   -6.9278, 107.6046, 126.0),
    ("corridor_m1",   -6.9296, 107.6038, 126.0),
    ("corridor_m2",   -6.9314, 107.6030, 124.0),
    ("corridor_s1",   -6.9332, 107.6022, 120.0),
    ("tegallega_n",   -6.9345, 107.6018, 118.0),
    ("tegallega_c",   -6.9361, 107.6014, 118.0),
    ("tegallega_e",   -6.9348, 107.6038, 112.0),
    ("return_m",      -6.9318, 107.6051, 108.0),
    ("return_n",      -6.9288, 107.6058, 112.0),
]

AZIMUTHS_DEG = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
PITCHES_DEG = [-65.0, -45.0, -25.0]

_SHARED_DINOV2 = None


class DINOv2GeMEncoder:
    """DINOv2 ViT-S/14 + Generalized Mean Pooling (GeM, p=3.0) global descriptor."""

    def __init__(self, img_size: int = 224, gem_p: float = 3.0) -> None:
        self.img_size = int(img_size)
        self.gem_p = float(gem_p)
        self.dev = torch.device("cpu")
        self.model = self._load_model()
        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    @staticmethod
    def _load_model():
        global _SHARED_DINOV2
        if _SHARED_DINOV2 is None:
            torch.hub.set_dir(str(config.CACHE_DIR / "torch" / "hub"))
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True)
            model.eval()
            _SHARED_DINOV2 = model
        return _SHARED_DINOV2

    def _preprocess_batch(self, imgs_rgb: List[np.ndarray]) -> torch.Tensor:
        arr = np.empty((len(imgs_rgb), self.img_size, self.img_size, 3), dtype=np.float32)
        for i, im in enumerate(imgs_rgb):
            resized = cv2.resize(im, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
            arr[i] = resized * (1.0 / 255.0)
        t = torch.from_numpy(arr).permute(0, 3, 1, 2)
        return (t - self.mean) / self.std

    @torch.inference_mode()
    def encode_batch(self, imgs_rgb: List[np.ndarray], batch_size: int = 16) -> np.ndarray:
        descs = []
        for i in range(0, len(imgs_rgb), batch_size):
            batch = self._preprocess_batch(imgs_rgb[i : i + batch_size]).to(self.dev)
            feats = self.model.forward_features(batch)
            patch_tokens = feats["x_norm_patchtokens"]  # (B, N, D)
            # GeM pooling across spatial patch tokens (shifted positive / softplus-safe)
            p = self.gem_p
            x = F.relu(patch_tokens) + 1e-6
            gem = torch.pow(torch.mean(torch.pow(x, p), dim=1), 1.0 / p)
            cls_tok = feats["x_norm_clstoken"]
            desc = torch.cat([cls_tok, gem], dim=1)
            desc = F.normalize(desc, p=2, dim=1)
            descs.append(desc.cpu().numpy().astype(np.float32))
        return np.vstack(descs)

    def encode_one(self, img_rgb: np.ndarray) -> np.ndarray:
        return self.encode_batch([img_rgb], batch_size=1)[0]


def build_oblique_db(
    renderer: Optional[BandungRenderer25D] = None,
    db_dir: Path = config.OBLIQUE_DB_DIR,
    force: bool = False,
    nodes_wgs84: Optional[List[Tuple[str, float, float, float]]] = None,
    pitches_deg: Optional[List[float]] = None,
    azimuths_deg: Optional[List[float]] = None,
) -> Tuple[np.ndarray, List[dict]]:
    """Build or load cached geo-indexed 2.5D oblique renders + DINOv2+GeM descriptors."""
    meta_path = db_dir / "index.json"
    desc_path = db_dir / "descriptors.npy"
    img_dir = db_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    if not force and meta_path.exists() and desc_path.exists():
        meta = json.loads(meta_path.read_text())
        descs = np.load(desc_path)
        if len(meta) == descs.shape[0] and len(meta) > 0:
            print(f"[oblique_db] Loaded cached DB: {len(meta)} views, desc shape={descs.shape}")
            return descs, meta

    if renderer is None:
        renderer = BandungRenderer25D(work_downsample=1)
    encoder = DINOv2GeMEncoder(img_size=224, gem_p=3.0)

    nodes = OBLIQUE_NODES_WGS84 if nodes_wgs84 is None else nodes_wgs84
    az_list = AZIMUTHS_DEG if azimuths_deg is None else azimuths_deg
    pt_list = PITCHES_DEG if pitches_deg is None else pitches_deg

    t0 = time.perf_counter()
    records: List[dict] = []
    imgs_for_enc: List[np.ndarray] = []

    total = len(nodes) * len(az_list) * len(pt_list)
    print(f"[oblique_db] Rendering {total} synthetic 2.5D oblique views ({DB_WIDTH}x{DB_HEIGHT})...")
    idx = 0
    with tqdm(total=total, desc="Oblique DB render") as pbar:
        for node_name, lat, lon, agl in nodes:
            en = config.latlon_to_enu(lat, lon)
            e_enu, n_enu = float(en[0]), float(en[1])
            z_dem = renderer.sample_dem_enu(e_enu, n_enu)
            p_enu = np.array([e_enu, n_enu, z_dem + agl], dtype=np.float64)
            for az_deg in az_list:
                for pitch_deg in pt_list:
                    R_wb = config.euler_zyx_to_rot(0.0, 0.0, math.radians(az_deg))
                    R_wc = R_wb @ config.rot_bc(math.radians(pitch_deg))
                    rgb, _, _, _ = renderer.render(
                        p_enu, R_wc, K_OBLIQUE_DB,
                        width=DB_WIDTH, height=DB_HEIGHT,
                        mode="clean", max_dist_m=1150.0,
                        coarse_steps=26, refine_steps=5,
                        return_world_pts=False,
                    )
                    fname = f"view_{idx:04d}.jpg"
                    cv2.imwrite(
                        str(img_dir / fname),
                        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                    )
                    imgs_for_enc.append(rgb)
                    records.append(
                        {
                            "id": idx,
                            "node": node_name,
                            "lat": lat,
                            "lon": lon,
                            "p_enu": [round(float(x), 3) for x in p_enu],
                            "agl_m": float(agl),
                            "yaw_deg": float(az_deg),
                            "pitch_deg": float(pitch_deg),
                            "R_wc": np.round(R_wc, 6).tolist(),
                            "K": K_OBLIQUE_DB.tolist(),
                            "width": DB_WIDTH,
                            "height": DB_HEIGHT,
                            "image_file": fname,
                        }
                    )
                    idx += 1
                    pbar.update(1)

    print(f"[oblique_db] Encoding {len(imgs_for_enc)} views with DINOv2 ViT-S/14 + GeM...")
    descs = encoder.encode_batch(imgs_for_enc, batch_size=16)
    np.save(desc_path, descs)
    meta_path.write_text(json.dumps(records, indent=1))
    print(f"[oblique_db] Saved {len(records)} views & descriptors in {time.perf_counter() - t0:.1f}s -> {db_dir}")
    return descs, records


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Bandung geo-indexed 2.5D oblique reference DB.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_oblique_db(force=args.force)


if __name__ == "__main__":
    main()
