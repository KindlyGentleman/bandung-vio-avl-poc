"""OpenCV SIFT baseline matcher for Nadir Satellite AVL benchmarking vs. XFeat."""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np

from navigation.avl_common import (
    AVLResult,
    prepare_nadir_pair,
    verify_nadir_matches_magsac,
)
from navigation.avl_nadir import enhance_for_matching
from sim.renderer_25d import BandungRenderer25D


class NadirSIFTMatcher:
    """Classical OpenCV SIFT + Lowe ratio test baseline for Nadir AVL."""

    def __init__(self, nfeatures: int = 2000, ratio: float = 0.75, use_clahe: bool = True) -> None:
        self.sift = cv2.SIFT_create(nfeatures=nfeatures)
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        self.ratio = float(ratio)
        self.use_clahe = use_clahe

    def match_pair(self, img_q: np.ndarray, img_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        q_in = enhance_for_matching(img_q) if self.use_clahe else img_q
        r_in = enhance_for_matching(img_ref) if self.use_clahe else img_ref
        gq = cv2.cvtColor(q_in, cv2.COLOR_RGB2GRAY)
        gr = cv2.cvtColor(r_in, cv2.COLOR_RGB2GRAY)

        kq, dq = self.sift.detectAndCompute(gq, None)
        kr, dr = self.sift.detectAndCompute(gr, None)
        if dq is None or dr is None or len(kq) < 4 or len(kr) < 4:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

        raw = self.bf.knnMatch(dq, dr, k=2)
        pq, pr = [], []
        for pair in raw:
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                pq.append(kq[pair[0].queryIdx].pt)
                pr.append(kr[pair[0].trainIdx].pt)
        if not pq:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        return np.asarray(pq, dtype=np.float32), np.asarray(pr, dtype=np.float32)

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
        out_gsd_m: float | None = 0.55,
        rect_size: int | None = 384,
        min_inliers: int = 12,
    ) -> AVLResult:
        t0 = time.perf_counter()
        rect_q, ortho_crop, g_off, ortho_meta = prepare_nadir_pair(
            renderer, query_rgb, est_e, est_n, est_R_wc, K, agl_m, sigma_pos_xy,
            out_gsd_m=out_gsd_m, rect_size=rect_size,
        )
        pq, pr = self.match_pair(rect_q, ortho_crop)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return verify_nadir_matches_magsac(
            pq, pr, int(rect_q.shape[0]), g_off, ortho_meta, "nadir_sift",
            lat_ms, rect_q, ortho_crop, min_inliers=min_inliers,
        )
