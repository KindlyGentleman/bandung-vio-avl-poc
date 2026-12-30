"""Shared mandatory pre-alignment utilities for Nadir AVL (XFeat & SIFT):
1. Crop ortho search window: r = clip(3*sigma_pos + footprint_radius, 80, 450) m
2. Yaw de-rotate + tilt-rectify query image via ESKF attitude + gimbal pitch + baro AGL
   scaled to the exact working GSD of the cropped ortho tile
3. Geometric verification via USAC_MAGSAC homography -> UTM/ENU (E, N) + adaptive R_avl
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from sim.renderer_25d import BandungRenderer25D


@dataclass
class AVLResult:
    valid: bool
    mode: str
    e_enu: float
    n_enu: float
    u_enu: float
    R_cov: np.ndarray
    n_inliers: int
    n_matches: int
    reproj_err_px: float
    latency_ms: float
    rect_query: Optional[np.ndarray] = None
    ortho_crop: Optional[np.ndarray] = None
    ortho_meta: Optional[dict] = None
    inlier_pts_q: Optional[np.ndarray] = None
    inlier_pts_ref: Optional[np.ndarray] = None
    reason: str = ""
    retrieved_top5: Optional[list] = None


def compute_search_radius_m(sigma_pos_xy: float, agl_m: float, K: np.ndarray, width: int) -> float:
    """r = clip(3*sigma_pos + footprint_radius, 90, 450) m."""
    fx = float(K[0, 0])
    footprint_r = 0.6 * agl_m * (width / max(1.0, fx))
    return float(np.clip(3.0 * sigma_pos_xy + footprint_r, 90.0, 450.0))


def rectify_query_to_nadir_ortho(
    query_rgb: np.ndarray,
    R_wc: np.ndarray,
    K: np.ndarray,
    agl_m: float,
    out_gsd_m: float,
    out_size: int = 384,
) -> Tuple[np.ndarray, Tuple[float, float], np.ndarray]:
    """Warp a query frame to a North-up nadir virtual camera aligned to `out_gsd_m`
    using the exact projective homography induced by a flat ground plane at AGL `agl_m`.

    Returns:
        rect_img: (out_size, out_size, 3) uint8 RGB
        center_px: (cx, cy) corresponding to ground point straight below camera nadir/ray center
        H_v2q: (3, 3) homography mapping rectified pixel -> original query pixel
    """
    h, w = query_rgb.shape[:2]
    # Intersection of camera optical axis with flat ground plane z_local = -agl_m
    opt_w = R_wc[:, 2]
    if opt_w[2] >= -0.15:
        # Too horizontal for nadir homography
        cx_g, cy_g = 0.0, 0.0
    else:
        t_hit = -agl_m / float(opt_w[2])
        cx_g = float(opt_w[0] * t_hit)
        cy_g = float(opt_w[1] * t_hit)

    # Virtual North-up nadir pixels (u, v) -> world ground offset (dE, dN, -agl_m)
    #   dE = cx_g + (u - half) * out_gsd_m
    #   dN = cy_g - (v - half) * out_gsd_m
    half = 0.5 * out_size
    M_v2w = np.array(
        [
            [out_gsd_m, 0.0, cx_g - half * out_gsd_m],
            [0.0, -out_gsd_m, cy_g + half * out_gsd_m],
            [0.0, 0.0, -agl_m],
        ],
        dtype=np.float64,
    )
    H_v2q = K @ R_wc.T @ M_v2w
    if abs(H_v2q[2, 2]) > 1e-12:
        H_v2q = H_v2q / H_v2q[2, 2]

    # cv2.warpPerspective expects src -> dst homography
    try:
        H_q2v = np.linalg.inv(H_v2q)
    except np.linalg.LinAlgError:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8), (half, half), np.eye(3)

    rect = cv2.warpPerspective(
        query_rgb,
        H_q2v,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return rect, (cx_g, cy_g), H_v2q


def verify_nadir_matches_magsac(
    pts_q: np.ndarray,
    pts_ref: np.ndarray,
    rect_size: int,
    ground_offset_en: Tuple[float, float],
    ortho_meta: dict,
    mode: str,
    latency_ms: float,
    rect_query: np.ndarray,
    ortho_crop: np.ndarray,
    min_inliers: int = 12,
    reproj_thresh_px: float = 4.0,
) -> AVLResult:
    """Run USAC_MAGSAC homography verification and convert match to ENU + adaptive R."""
    n_matches = int(len(pts_q))
    if n_matches < min_inliers:
        return AVLResult(
            valid=False, mode=mode, e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(2) * 1e4, n_inliers=0, n_matches=n_matches, reproj_err_px=float("inf"),
            latency_ms=latency_ms, rect_query=rect_query, ortho_crop=ortho_crop,
            ortho_meta=ortho_meta, reason=f"few_matches({n_matches}<{min_inliers})",
        )

    H, mask = cv2.findHomography(
        pts_q.astype(np.float32),
        pts_ref.astype(np.float32),
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=reproj_thresh_px,
        maxIters=2000,
        confidence=0.999,
    )
    if H is None or mask is None:
        return AVLResult(
            valid=False, mode=mode, e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(2) * 1e4, n_inliers=0, n_matches=n_matches, reproj_err_px=float("inf"),
            latency_ms=latency_ms, rect_query=rect_query, ortho_crop=ortho_crop,
            ortho_meta=ortho_meta, reason="homography_none",
        )

    inl = mask.ravel().astype(bool)
    n_inl = int(inl.sum())
    if n_inl < min_inliers:
        return AVLResult(
            valid=False, mode=mode, e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(2) * 1e4, n_inliers=n_inl, n_matches=n_matches, reproj_err_px=float("inf"),
            latency_ms=latency_ms, rect_query=rect_query, ortho_crop=ortho_crop,
            ortho_meta=ortho_meta, reason=f"few_inliers({n_inl}<{min_inliers})",
        )

    # Sanity check homography determinant (allows urban roof-height parallax vs. DEM AGL)
    det = float(np.linalg.det(H[:2, :2]))
    if not (0.16 <= abs(det) <= 4.2) or abs(float(H[2, 2])) < 1e-6:
        return AVLResult(
            valid=False, mode=mode, e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(2) * 1e4, n_inliers=n_inl, n_matches=n_matches, reproj_err_px=float("inf"),
            latency_ms=latency_ms, rect_query=rect_query, ortho_crop=ortho_crop,
            ortho_meta=ortho_meta, reason=f"bad_det({det:.2f})",
        )

    # Compute mean reprojection error on inliers
    pq_i = pts_q[inl].astype(np.float64)
    pr_i = pts_ref[inl].astype(np.float64)
    pq_h = np.hstack([pq_i, np.ones((n_inl, 1))])
    proj = (H @ pq_h.T).T
    proj = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-9)
    errs = np.linalg.norm(proj - pr_i, axis=1)
    reproj_err = float(np.mean(errs))

    # Map rectified image center -> ortho crop pixel -> local ENU ground point below optical ray
    c = np.array([[[0.5 * rect_size, 0.5 * rect_size]]], dtype=np.float32)
    ref_pt = cv2.perspectiveTransform(c, H)[0, 0]
    ref_u, ref_v = float(ref_pt[0]), float(ref_pt[1])

    # Guard against out-of-crop hallucinated projections
    if not (-20.0 <= ref_u <= ortho_meta["width"] + 20.0 and -20.0 <= ref_v <= ortho_meta["height"] + 20.0):
        return AVLResult(
            valid=False, mode=mode, e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(2) * 1e4, n_inliers=n_inl, n_matches=n_matches, reproj_err_px=reproj_err,
            latency_ms=latency_ms, rect_query=rect_query, ortho_crop=ortho_crop,
            ortho_meta=ortho_meta, reason="proj_oob",
        )

    e_hit = ortho_meta["e_left_enu"] + ref_u * ortho_meta["gsd_x_m"]
    n_hit = ortho_meta["n_top_enu"] - ref_v * ortho_meta["gsd_y_m"]
    # Subtract optical-axis horizontal offset so measurement is camera ENU (E, N)
    e_cam = e_hit - ground_offset_en[0]
    n_cam = n_hit - ground_offset_en[1]

    # Adaptive measurement covariance R_avl scaled by inlier count & reprojection error
    # Tightened 1.1 m floor lets sub-meter high-inlier XFeat matches pull ESKF crisply
    gsd = 0.5 * (ortho_meta["gsd_x_m"] + ortho_meta["gsd_y_m"])
    sigma_pos = np.clip(
        gsd * max(0.8, reproj_err) * (35.0 / max(10.0, float(n_inl))) ** 0.55 * 1.45,
        1.1,
        14.0,
    )
    R_cov = np.eye(2, dtype=np.float64) * (sigma_pos ** 2)

    # Expose exact world ENU coords + original unrectified query norm coords for cross-panel match lines
    meta_out = dict(ortho_meta)
    inlier_enu = np.column_stack([
        ortho_meta["e_left_enu"] + pr_i[:, 0] * ortho_meta["gsd_x_m"],
        ortho_meta["n_top_enu"] - pr_i[:, 1] * ortho_meta["gsd_y_m"],
    ])
    meta_out["inlier_pts_enu"] = inlier_enu.astype(np.float64)
    H_v2q = ortho_meta.get("H_v2q")
    orig_wh = ortho_meta.get("orig_wh")
    if H_v2q is not None and orig_wh is not None:
        orig_pts = cv2.perspectiveTransform(pq_i.reshape(-1, 1, 2).astype(np.float32), H_v2q).reshape(-1, 2)
        ow, oh = float(orig_wh[0]), float(orig_wh[1])
        q_norm = np.clip(np.column_stack([orig_pts[:, 0] / max(1.0, ow), orig_pts[:, 1] / max(1.0, oh)]), 0.0, 1.0)
    else:
        rs = float(max(1, rect_size))
        q_norm = np.clip(pq_i / rs, 0.0, 1.0)
    meta_out["inlier_pts_q_orig_norm"] = q_norm.astype(np.float32)

    return AVLResult(
        valid=True,
        mode=mode,
        e_enu=float(e_cam),
        n_enu=float(n_cam),
        u_enu=float("nan"),
        R_cov=R_cov,
        n_inliers=n_inl,
        n_matches=n_matches,
        reproj_err_px=reproj_err,
        latency_ms=latency_ms,
        rect_query=rect_query,
        ortho_crop=ortho_crop,
        ortho_meta=meta_out,
        inlier_pts_q=pq_i.astype(np.float32),
        inlier_pts_ref=pr_i.astype(np.float32),
        reason="ok",
    )


def prepare_nadir_pair(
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
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], dict]:
    """Execute mandatory pre-alignment: search window crop + altitude-adaptive
    yaw/tilt/GSD rectification (prevents rect_empty & bad_det during handoff climb).
    """
    agl_eff = max(5.0, float(agl_m))
    if out_gsd_m is None:
        cam_gsd = max(0.05, agl_eff) / float(K[0, 0])
        work_gsd = float(np.clip(cam_gsd, 0.30, 0.62))
    else:
        work_gsd = float(out_gsd_m)

    if rect_size is None:
        footprint_w = max(25.0, agl_eff * (query_rgb.shape[1] / float(K[0, 0])))
        rect_size_eff = int(np.clip(round(footprint_w / work_gsd), 224, 384))
    else:
        rect_size_eff = int(rect_size)

    radius = compute_search_radius_m(sigma_pos_xy, agl_eff, K, query_rgb.shape[1])
    ortho_crop, ortho_meta = renderer.crop_ortho_window(est_e, est_n, radius, out_gsd_m=work_gsd)
    actual_gsd = 0.5 * (ortho_meta["gsd_x_m"] + ortho_meta["gsd_y_m"])
    rect_q, g_off, H_v2q = rectify_query_to_nadir_ortho(
        query_rgb, est_R_wc, K, agl_eff, out_gsd_m=actual_gsd, out_size=rect_size_eff
    )
    ortho_meta["H_v2q"] = H_v2q
    ortho_meta["orig_wh"] = (int(query_rgb.shape[1]), int(query_rgb.shape[0]))
    return rect_q, ortho_crop, g_off, ortho_meta
