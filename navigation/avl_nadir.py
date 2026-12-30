"""Nadir AVL matcher using verlab/accelerated_features XFeat
(`match_xfeat` + `match_xfeat_star`).
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

import config
from navigation.avl_common import (
    AVLResult,
    prepare_nadir_pair,
    verify_nadir_matches_magsac,
)
from sim.renderer_25d import BandungRenderer25D

_SHARED_XFEAT = None


def get_xfeat(top_k: int = 2048):
    """Load and cache XFeat pretrained model on CPU strictly under .cache/torch."""
    global _SHARED_XFEAT
    if _SHARED_XFEAT is None:
        torch.hub.set_dir(str(config.CACHE_DIR / "torch" / "hub"))
        model = torch.hub.load(
            "verlab/accelerated_features",
            "XFeat",
            pretrained=True,
            top_k=top_k,
            trust_repo=True,
        )
        model.dev = torch.device("cpu")
        model.net.to(model.dev).eval()
        _SHARED_XFEAT = model
    return _SHARED_XFEAT


def enhance_for_matching(rgb: np.ndarray) -> np.ndarray:
    """Gentle CLAHE luminance normalization to improve robustness against Bandung haze."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


class NadirXFeatMatcher:
    """Pre-aligned Nadir Satellite AVL using XFeat (`match_xfeat` & `match_xfeat_star`)."""

    def __init__(self, top_k: int = 2048, use_clahe: bool = True) -> None:
        self.xfeat = get_xfeat(top_k=top_k)
        self.top_k = top_k
        self.use_clahe = use_clahe

    @torch.inference_mode()
    def match_pair(
        self,
        img_q: np.ndarray,
        img_ref: np.ndarray,
        variant: str = "xfeat",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Match two RGB images using `xfeat` (sparse) or `xfeat_star` (semi-dense)."""
        q_in = enhance_for_matching(img_q) if self.use_clahe else img_q
        r_in = enhance_for_matching(img_ref) if self.use_clahe else img_ref

        try:
            if variant == "xfeat_star":
                mkpts_q, mkpts_r = self.xfeat.match_xfeat_star(q_in, r_in, top_k=min(self.top_k, 1600))
            else:
                mkpts_q, mkpts_r = self.xfeat.match_xfeat(q_in, r_in, top_k=self.top_k)
        except (IndexError, RuntimeError):
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        return np.asarray(mkpts_q, dtype=np.float32), np.asarray(mkpts_r, dtype=np.float32)

    def localize(
        self,
        renderer: BandungRenderer25D,
        query_rgb: np.ndarray,
        est_e: float,
        est_n: float,
        est_R_wc: np.ndarray,
        K: np.ndarray,
        agl_m: float,
        sigma_pos_xy: float,
        out_gsd_m: Optional[float] = None,
        rect_size: Optional[int] = None,
        variant: str = "auto",
        min_inliers: int = 12,
    ) -> AVLResult:
        """Run pre-aligned nadir AVL localization against the Bandung orthophoto.

        variant: "xfeat", "xfeat_star", or "auto" (runs match_xfeat, escalates to
        match_xfeat_star if inliers < 18).
        """
        t0 = time.perf_counter()
        rect_q, ortho_crop, g_off, ortho_meta = prepare_nadir_pair(
            renderer, query_rgb, est_e, est_n, est_R_wc, K, agl_m, sigma_pos_xy,
            out_gsd_m=out_gsd_m, rect_size=rect_size,
        )
        eff_rect_size = int(rect_q.shape[0])

        # If rectified query is mostly black border, bail early
        valid_frac = float((rect_q.sum(axis=2) > 5).mean())
        if valid_frac < 0.25:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return AVLResult(
                valid=False, mode="nadir_xfeat", e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
                R_cov=np.eye(2) * 1e4, n_inliers=0, n_matches=0, reproj_err_px=float("inf"),
                latency_ms=lat_ms, rect_query=rect_q, ortho_crop=ortho_crop,
                ortho_meta=ortho_meta, reason="rect_empty",
            )

        if variant == "xfeat_star":
            pq, pr = self.match_pair(rect_q, ortho_crop, variant="xfeat_star")
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return verify_nadir_matches_magsac(
                pq, pr, eff_rect_size, g_off, ortho_meta, "nadir_xfeat_star",
                lat_ms, rect_q, ortho_crop, min_inliers=min_inliers,
            )

        pq, pr = self.match_pair(rect_q, ortho_crop, variant="xfeat")
        lat_ms = (time.perf_counter() - t0) * 1000.0
        res = verify_nadir_matches_magsac(
            pq, pr, eff_rect_size, g_off, ortho_meta, "nadir_xfeat",
            lat_ms, rect_q, ortho_crop, min_inliers=min_inliers,
        )
        if variant == "auto" and (not res.valid or res.n_inliers < 18):
            pq2, pr2 = self.match_pair(rect_q, ortho_crop, variant="xfeat_star")
            lat_ms2 = (time.perf_counter() - t0) * 1000.0
            res2 = verify_nadir_matches_magsac(
                pq2, pr2, eff_rect_size, g_off, ortho_meta, "nadir_xfeat_star",
                lat_ms2, rect_q, ortho_crop, min_inliers=min_inliers,
            )
            if res2.valid and res2.n_inliers >= res.n_inliers:
                return res2
        return res
