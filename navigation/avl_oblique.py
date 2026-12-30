"""3-Stage Oblique 2.5D Satellite AVL Pipeline (triggered when pitch deviation > 15 deg):
  Stage 1: Coarse retrieval against cached geo-indexed synthetic 2.5D oblique renders
           (45 deg azimuth steps, -45/-25 deg pitch) using DINOv2 ViT-S/14 + GeM.
  Stage 2: Fine correspondence matching via `xfeat.match_lighterglue`
           (clean fallback to `xfeat.match_xfeat_star` if kornia LightGlue errors or
           yields insufficient inliers; active matcher logged).
  Stage 3: Lift matched reference pixels to 3D via Bandung DSM raycast -> LOCAL ENU
           (avoiding UTM Northing ~9.2e6 m conditioning issues) ->
           `cv2.solvePnPRansac` (EPnP) + `cv2.solvePnPRefineLM` -> 3D pose + adaptive R_avl.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

import config
from navigation.avl_common import AVLResult
from navigation.avl_nadir import enhance_for_matching, get_xfeat
from navigation.oblique_db import DB_HEIGHT, DB_WIDTH, DINOv2GeMEncoder, K_OBLIQUE_DB, build_oblique_db
from sim.renderer_25d import BandungRenderer25D


class Oblique25DPnPMatcher:
    """3-stage DINOv2+GeM -> XFeat-LighterGlue/XFeat* -> 2.5D DSM PnP localizer."""

    def __init__(
        self,
        renderer: BandungRenderer25D,
        db_dir: Path = config.OBLIQUE_DB_DIR,
        use_lighterglue: bool = True,
    ) -> None:
        self.renderer = renderer
        self.db_dir = Path(db_dir)
        self.img_dir = self.db_dir / "images"
        self.descs, self.records = build_oblique_db(renderer=renderer, db_dir=self.db_dir, force=False)
        self.node_pos_enu = np.array([r["p_enu"] for r in self.records], dtype=np.float64)
        self.encoder = DINOv2GeMEncoder(img_size=224, gem_p=3.0)
        self.xfeat = get_xfeat(top_k=2048)
        self.use_lighterglue = bool(use_lighterglue) and bool(getattr(self.xfeat, "kornia_available", False))
        self._lg_failed = False
        self._ref_cache: Dict[int, np.ndarray] = {}
        self.active_fine_matcher = "lighterglue" if self.use_lighterglue else "xfeat_star"

    def _load_ref_rgb(self, view_id: int) -> np.ndarray:
        if view_id not in self._ref_cache:
            rec = self.records[view_id]
            bgr = cv2.imread(str(self.img_dir / rec["image_file"]))
            if bgr is None:
                raise FileNotFoundError(f"Missing oblique DB image: {rec['image_file']}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            self._ref_cache[view_id] = rgb
        return self._ref_cache[view_id]

    def retrieve_topk(
        self,
        query_rgb: np.ndarray,
        k: int = 5,
        prior_enu: Optional[np.ndarray] = None,
        geo_radius_m: Optional[float] = None,
        q_desc: Optional[np.ndarray] = None,
    ) -> Tuple[List[int], np.ndarray, np.ndarray]:
        """Return (top_k_indices, top_k_scores, query_descriptor)."""
        if q_desc is None:
            q_desc = self.encoder.encode_one(query_rgb)
        sims = self.descs @ q_desc  # cosine similarity since L2-normalized

        if prior_enu is not None and geo_radius_m is not None:
            dists = np.linalg.norm(self.node_pos_enu[:, :2] - prior_enu[:2], axis=1)
            mask = dists <= float(geo_radius_m)
            if mask.sum() >= 3:
                sims = np.where(mask, sims, -1e9)

        order = np.argsort(-sims)[:k]
        return [int(i) for i in order], sims[order], q_desc

    @torch.inference_mode()
    def _fine_match(
        self,
        q_rgb: np.ndarray,
        ref_rgb: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        q_enh = enhance_for_matching(q_rgb)
        r_enh = enhance_for_matching(ref_rgb)

        lg_q = np.empty((0, 2), dtype=np.float32)
        lg_r = np.empty((0, 2), dtype=np.float32)
        if self.use_lighterglue and not self._lg_failed:
            try:
                t_q = self.xfeat.parse_input(q_enh)
                t_r = self.xfeat.parse_input(r_enh)
                d0 = self.xfeat.detectAndCompute(t_q, top_k=1024)[0]
                d1 = self.xfeat.detectAndCompute(t_r, top_k=1024)[0]
                d0["image_size"] = (q_enh.shape[1], q_enh.shape[0])
                d1["image_size"] = (r_enh.shape[1], r_enh.shape[0])
                mk_q, mk_r, _ = self.xfeat.match_lighterglue(d0, d1, min_conf=0.1)
                lg_q = np.asarray(mk_q, dtype=np.float32)
                lg_r = np.asarray(mk_r, dtype=np.float32)
                if len(lg_q) >= 30:
                    self.active_fine_matcher = "lighterglue"
                    return lg_q, lg_r, "lighterglue"
            except Exception as exc:
                self._lg_failed = True
                print(f"[oblique] LighterGlue unavailable ({exc}); falling back to xfeat.match_xfeat_star.")

        try:
            mk_q, mk_r = self.xfeat.match_xfeat_star(q_enh, r_enh, top_k=1400)
            xs_q = np.asarray(mk_q, dtype=np.float32)
            xs_r = np.asarray(mk_r, dtype=np.float32)
        except (IndexError, RuntimeError):
            xs_q = np.empty((0, 2), dtype=np.float32)
            xs_r = np.empty((0, 2), dtype=np.float32)

        if len(lg_q) >= len(xs_q) and len(lg_q) > 0:
            self.active_fine_matcher = "lighterglue"
            return lg_q, lg_r, "lighterglue"
        self.active_fine_matcher = "xfeat_star"
        return xs_q, xs_r, "xfeat_star"

    def _refine_with_render_and_compare(
        self,
        q_small: np.ndarray,
        K_q: np.ndarray,
        p_init: np.ndarray,
        R_wc_init: np.ndarray,
        min_inliers: int = 14,
        reproj_err_px: float = 6.5,
        prior_R_wc: Optional[np.ndarray] = None,
        max_rot_err_deg: float = 25.0,
        retrieved_top5: Optional[list] = None,
    ) -> Optional[AVLResult]:
        """Render a fresh synthetic 2.5D view directly at `(p_init, R_wc_init)`,
        match via XFeat+LighterGlue/XFeat*, lift ref pixels to 3D ENU via DSM,
        and solve EPnP + LM refinement. Eliminates static-DB discretization gaps!"""
        p_arr = np.asarray(p_init, dtype=np.float64)
        R_arr = np.asarray(R_wc_init, dtype=np.float64)
        if not (np.isfinite(p_arr).all() and np.isfinite(R_arr).all()):
            return None
        try:
            ref_rgb, _, _, _ = self.renderer.render(
                p_arr, R_arr, K_OBLIQUE_DB,
                width=DB_WIDTH, height=DB_HEIGHT,
                mode="clean", max_dist_m=1200.0,
                coarse_steps=26, refine_steps=5,
                return_world_pts=False,
            )
        except Exception:
            return None

        mk_q, mk_r, matcher_used = self._fine_match(q_small, ref_rgb)
        n_matches = int(len(mk_q))
        if n_matches < min_inliers:
            return None
        if n_matches > 240:
            idxs = np.linspace(0, n_matches - 1, 240, dtype=np.int32)
            mk_q_s, mk_r_s = mk_q[idxs], mk_r[idxs]
        else:
            mk_q_s, mk_r_s = mk_q, mk_r

        pts_3d_enu, valid_3d = self.renderer.raycast_pixels_to_enu(
            mk_r_s, p_arr, R_arr, K_OBLIQUE_DB, max_dist_m=1250.0
        )
        if int(valid_3d.sum()) < min_inliers:
            return None
        obj_pts = pts_3d_enu[valid_3d].astype(np.float64)
        img_pts = mk_q_s[valid_3d].astype(np.float64)
        ref_pts = mk_r_s[valid_3d].astype(np.float32)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts, img_pts, K_q, None,
            iterationsCount=300, reprojectionError=reproj_err_px,
            confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < min_inliers:
            return None
        inl_idx = inliers.ravel()
        try:
            rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
                obj_pts[inl_idx], img_pts[inl_idx], K_q, None, rvec, tvec
            )
        except cv2.error:
            rvec_ref, tvec_ref = rvec, tvec

        R_cw, _ = cv2.Rodrigues(rvec_ref)
        R_wc_pnp = R_cw.T
        p_cam = (-R_cw.T @ tvec_ref).ravel()
        if not np.isfinite(p_cam).all():
            return None
        if not (
            self.renderer.e0_enu - 400.0 <= p_cam[0] <= self.renderer.e_max_enu + 400.0
            and self.renderer.n_min_enu - 400.0 <= p_cam[1] <= self.renderer.n_top_enu + 400.0
            and 15.0 <= p_cam[2] <= 550.0
        ):
            return None
        if prior_R_wc is not None:
            rot_err = float(np.degrees(np.linalg.norm(config.so3_log(np.asarray(prior_R_wc, dtype=np.float64).T @ R_wc_pnp))))
            if not math.isfinite(rot_err) or rot_err > float(max_rot_err_deg):
                return None

        proj, _ = cv2.projectPoints(obj_pts[inl_idx], rvec_ref, tvec_ref, K_q, None)
        reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts[inl_idx], axis=1)))
        if not math.isfinite(reproj) or reproj > (reproj_err_px * 1.15):
            return None

        n_inl = int(len(inl_idx))
        # Tighter covariance floor when render-and-compare yields dense accurate matches
        base_sig = 1.5 if (n_inl >= 40 and reproj < 3.0) else 2.6
        sigma_xy = float(np.clip(base_sig * (40.0 / max(10.0, float(n_inl))) ** 0.50 * max(1.0, reproj / 2.2), 1.5, 22.0))
        sigma_z = float(np.clip(sigma_xy * 1.35, 2.2, 28.0))
        R_cov = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_z ** 2])
        q_norm_inl = np.clip(
            np.column_stack([img_pts[inl_idx, 0] / max(1.0, float(q_small.shape[1])), img_pts[inl_idx, 1] / max(1.0, float(q_small.shape[0]))]),
            0.0, 1.0,
        ).astype(np.float32)

        return AVLResult(
            valid=True,
            mode=f"oblique_25d_rc_{matcher_used}",
            e_enu=float(p_cam[0]),
            n_enu=float(p_cam[1]),
            u_enu=float(p_cam[2]),
            R_cov=R_cov,
            n_inliers=n_inl,
            n_matches=n_matches,
            reproj_err_px=reproj,
            latency_ms=0.0,
            rect_query=q_small,
            ortho_crop=ref_rgb,
            ortho_meta={
                "ref_id": -1,
                "ref_node": "render_refine",
                "ref_yaw_deg": 0.0,
                "ref_pitch_deg": 0.0,
                "R_wc": R_wc_pnp.tolist(),
                "inlier_pts_enu": obj_pts[inl_idx, :2].astype(np.float64),
                "inlier_pts_q_orig_norm": q_norm_inl,
            },
            inlier_pts_q=img_pts[inl_idx].astype(np.float32),
            inlier_pts_ref=ref_pts[inl_idx].astype(np.float32),
            reason="ok_render_refine",
            retrieved_top5=retrieved_top5,
        )

    def localize(
        self,
        query_rgb: np.ndarray,
        K_query: np.ndarray,
        prior_enu: Optional[np.ndarray] = None,
        geo_radius_m: Optional[float] = 450.0,
        top_k: int = 3,
        min_inliers: int = 12,
        reproj_err_px: float = 8.0,
        try_all_top_k: bool = False,
        max_pos_jump_m: Optional[float] = 420.0,
        prior_R_wc: Optional[np.ndarray] = None,
        max_rot_err_deg: float = 28.0,
        use_render_refine: bool = True,
        try_prior_render_first: bool = False,
    ) -> AVLResult:
        """Run full 3-stage Oblique 2.5D PnP localization + optional Render-and-Compare."""
        t0 = time.perf_counter()

        # Resize query to moderate size for fast CPU fine matching
        qh, qw = query_rgb.shape[:2]
        if qw > 512:
            scale = 480.0 / qw
            q_small = cv2.resize(query_rgb, (480, int(round(qh * scale))), interpolation=cv2.INTER_AREA)
            K_q = K_query.copy()
            K_q[0, :] *= q_small.shape[1] / qw
            K_q[1, :] *= q_small.shape[0] / qh
        else:
            q_small = query_rgb
            K_q = K_query.astype(np.float64)

        # Fast-path Render-and-Compare directly at ESKF/tracking pose prior!
        if try_prior_render_first and prior_enu is not None and prior_R_wc is not None:
            rc_res = self._refine_with_render_and_compare(
                q_small, K_q, prior_enu, prior_R_wc,
                min_inliers=max(16, min_inliers),
                reproj_err_px=6.5,
                prior_R_wc=prior_R_wc,
                max_rot_err_deg=max_rot_err_deg,
            )
            if rc_res is not None and rc_res.n_inliers >= 28 and rc_res.reproj_err_px < 3.4:
                rc_res.latency_ms = (time.perf_counter() - t0) * 1000.0
                return rc_res

        # Stage 1: Coarse retrieval (DINOv2 ViT-S/14 + GeM)
        cand_ids, cand_sims, _ = self.retrieve_topk(
            query_rgb, k=max(5, top_k), prior_enu=prior_enu, geo_radius_m=geo_radius_m
        )
        retrieved_top5 = [
            {
                "id": cid,
                "node": self.records[cid]["node"],
                "yaw_deg": self.records[cid]["yaw_deg"],
                "pitch_deg": self.records[cid]["pitch_deg"],
                "sim": round(float(sim), 4),
            }
            for cid, sim in zip(cand_ids[:5], cand_sims[:5])
        ]

        best_res: Optional[AVLResult] = None
        last_reason = "no_valid_pnp"

        for cid in cand_ids[:top_k]:
            rec = self.records[cid]
            ref_rgb = self._load_ref_rgb(cid)

            # Stage 2: Fine matching
            mk_q, mk_r, matcher_used = self._fine_match(q_small, ref_rgb)
            n_matches = int(len(mk_q))
            if n_matches < min_inliers:
                last_reason = f"few_matches({n_matches})"
                continue

            # Cap correspondences passed to DSM raycasting for CPU speed
            if n_matches > 220:
                idx_sub = np.linspace(0, n_matches - 1, 220, dtype=np.int32)
                mk_q_s = mk_q[idx_sub]
                mk_r_s = mk_r[idx_sub]
            else:
                mk_q_s = mk_q
                mk_r_s = mk_r

            # Stage 3: Lift reference 2D pixels -> 3D LOCAL ENU via DSM raycast
            p_ref = np.asarray(rec["p_enu"], dtype=np.float64)
            R_wc_ref = np.asarray(rec["R_wc"], dtype=np.float64)
            K_ref = np.asarray(rec["K"], dtype=np.float64)
            pts_3d_enu, valid_3d = self.renderer.raycast_pixels_to_enu(
                mk_r_s, p_ref, R_wc_ref, K_ref, max_dist_m=1250.0
            )
            n_3d = int(valid_3d.sum())
            if n_3d < min_inliers:
                last_reason = f"few_3d_pts({n_3d})"
                continue

            obj_pts = pts_3d_enu[valid_3d].astype(np.float64)
            img_pts = mk_q_s[valid_3d].astype(np.float64)
            ref_pts = mk_r_s[valid_3d].astype(np.float32)

            # Solve PnP in LOCAL ENU (avoids UTM Northing ~9.2e6 m precision collapse!)
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_pts,
                img_pts,
                K_q,
                None,
                iterationsCount=300,
                reprojectionError=reproj_err_px,
                confidence=0.995,
                flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None or len(inliers) < min_inliers:
                n_inl = 0 if inliers is None else int(len(inliers))
                last_reason = f"pnp_few_inliers({n_inl})"
                continue

            inl_idx = inliers.ravel()
            # Levenberg-Marquardt nonlinear refinement on inliers
            try:
                rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
                    obj_pts[inl_idx], img_pts[inl_idx], K_q, None, rvec, tvec
                )
            except cv2.error:
                rvec_ref, tvec_ref = rvec, tvec

            R_cw, _ = cv2.Rodrigues(rvec_ref)
            R_wc_pnp = R_cw.T
            p_cam_enu = (-R_cw.T @ tvec_ref).ravel()
            if not np.isfinite(p_cam_enu).all():
                last_reason = "pnp_nonfinite"
                continue

            # Rotation consistency check against attitude prior (rejects false-pose flips during tilt sweeps)
            if prior_R_wc is not None:
                R_err = np.asarray(prior_R_wc, dtype=np.float64).T @ R_wc_pnp
                rot_err_deg = float(np.degrees(np.linalg.norm(config.so3_log(R_err))))
                if not math.isfinite(rot_err_deg) or rot_err_deg > float(max_rot_err_deg):
                    last_reason = f"pnp_rot_reject({rot_err_deg:.1f}deg)"
                    continue

            # Sanity checks against Bandung corridor & optional prior
            if not (
                self.renderer.e0_enu - 400.0 <= p_cam_enu[0] <= self.renderer.e_max_enu + 400.0
                and self.renderer.n_min_enu - 400.0 <= p_cam_enu[1] <= self.renderer.n_top_enu + 400.0
                and 15.0 <= p_cam_enu[2] <= 550.0
            ):
                last_reason = "pnp_out_of_corridor"
                continue

            if prior_enu is not None and max_pos_jump_m is not None:
                if float(np.linalg.norm(p_cam_enu[:2] - prior_enu[:2])) > max_pos_jump_m:
                    last_reason = "pnp_jump_too_large"
                    continue

            proj, _ = cv2.projectPoints(obj_pts[inl_idx], rvec_ref, tvec_ref, K_q, None)
            reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts[inl_idx], axis=1)))
            reproj_cap = 5.0 if prior_R_wc is not None else reproj_err_px * 1.4
            if not math.isfinite(reproj) or reproj > reproj_cap:
                last_reason = f"pnp_high_reproj({reproj:.1f})"
                continue

            n_inl = int(len(inl_idx))
            # Adaptive 3D covariance R_avl_3d (4.0 m floor avoids spurious collapse on tilt transitions)
            sigma_xy = float(np.clip(4.0 * (30.0 / max(10.0, float(n_inl))) ** 0.55 * max(1.0, reproj / 2.8), 4.0, 26.0))
            sigma_z = float(np.clip(sigma_xy * 1.4, 5.5, 32.0))
            R_cov = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_z ** 2])

            lat_ms = (time.perf_counter() - t0) * 1000.0
            q_norm_inl = np.clip(
                np.column_stack([img_pts[inl_idx, 0] / max(1.0, float(q_small.shape[1])), img_pts[inl_idx, 1] / max(1.0, float(q_small.shape[0]))]),
                0.0,
                1.0,
            ).astype(np.float32)
            cand_res = AVLResult(
                valid=True,
                mode=f"oblique_25d_pnp_{matcher_used}",
                e_enu=float(p_cam_enu[0]),
                n_enu=float(p_cam_enu[1]),
                u_enu=float(p_cam_enu[2]),
                R_cov=R_cov,
                n_inliers=n_inl,
                n_matches=n_matches,
                reproj_err_px=reproj,
                latency_ms=lat_ms,
                rect_query=q_small,
                ortho_crop=ref_rgb,
                ortho_meta={
                    "ref_id": cid,
                    "ref_node": rec["node"],
                    "ref_yaw_deg": rec["yaw_deg"],
                    "ref_pitch_deg": rec["pitch_deg"],
                    "R_wc": R_cw.T.tolist(),
                    "inlier_pts_enu": obj_pts[inl_idx, :2].astype(np.float64),
                    "inlier_pts_q_orig_norm": q_norm_inl,
                },
                inlier_pts_q=img_pts[inl_idx].astype(np.float32),
                inlier_pts_ref=ref_pts[inl_idx].astype(np.float32),
                reason="ok",
                retrieved_top5=retrieved_top5,
            )
            if best_res is None or cand_res.n_inliers > best_res.n_inliers:
                best_res = cand_res
            if not try_all_top_k and n_inl >= 26 and reproj < 4.5:
                break

        if best_res is not None:
            if use_render_refine and best_res.ortho_meta and "R_wc" in best_res.ortho_meta:
                p_coarse = np.array([best_res.e_enu, best_res.n_enu, best_res.u_enu], dtype=np.float64)
                R_coarse = np.asarray(best_res.ortho_meta["R_wc"], dtype=np.float64)
                ref_res = self._refine_with_render_and_compare(
                    q_small, K_q, p_coarse, R_coarse,
                    min_inliers=max(12, min_inliers),
                    reproj_err_px=6.5,
                    prior_R_wc=prior_R_wc,
                    max_rot_err_deg=max_rot_err_deg,
                    retrieved_top5=retrieved_top5,
                )
                if ref_res is not None and (ref_res.n_inliers >= best_res.n_inliers or (ref_res.n_inliers >= 20 and ref_res.reproj_err_px < best_res.reproj_err_px * 0.85)):
                    best_res = ref_res
            best_res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return best_res

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return AVLResult(
            valid=False, mode="oblique_25d_pnp", e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(3) * 1e4, n_inliers=0, n_matches=0, reproj_err_px=float("inf"),
            latency_ms=lat_ms, rect_query=q_small,
            ortho_crop=self._load_ref_rgb(cand_ids[0]) if cand_ids else None,
            reason=last_reason, retrieved_top5=retrieved_top5,
        )

    def _sift_match(self, q_rgb: np.ndarray, ref_rgb: np.ndarray, ratio: float = 0.78) -> Tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "_sift"):
            self._sift = cv2.SIFT_create(nfeatures=2000)
            self._sift_bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
        gq = cv2.cvtColor(enhance_for_matching(q_rgb), cv2.COLOR_RGB2GRAY)
        gr = cv2.cvtColor(enhance_for_matching(ref_rgb), cv2.COLOR_RGB2GRAY)
        kq, dq = self._sift.detectAndCompute(gq, None)
        kr, dr = self._sift.detectAndCompute(gr, None)
        if dq is None or dr is None or len(kq) < 4 or len(kr) < 4:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        raw = self._sift_bf.knnMatch(dq, dr, k=2)
        pq, pr = [], []
        for pair in raw:
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                pq.append(kq[pair[0].queryIdx].pt)
                pr.append(kr[pair[0].trainIdx].pt)
        if not pq:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        return np.asarray(pq, dtype=np.float32), np.asarray(pr, dtype=np.float32)

    def localize_sift(
        self,
        query_rgb: np.ndarray,
        K_query: np.ndarray,
        prior_enu: Optional[np.ndarray] = None,
        geo_radius_m: Optional[float] = 450.0,
        top_k: int = 3,
        min_inliers: int = 12,
        reproj_err_px: float = 8.0,
        try_all_top_k: bool = False,
        max_pos_jump_m: Optional[float] = 420.0,
        prior_R_wc: Optional[np.ndarray] = None,
        max_rot_err_deg: float = 28.0,
        ratio: float = 0.78,
    ) -> AVLResult:
        """3-stage Oblique 2.5D PnP using OpenCV SIFT + Lowe ratio test in Stage 2."""
        t0 = time.perf_counter()
        cand_ids, cand_sims, _ = self.retrieve_topk(
            query_rgb, k=max(5, top_k), prior_enu=prior_enu, geo_radius_m=geo_radius_m
        )
        retrieved_top5 = [
            {
                "id": cid,
                "node": self.records[cid]["node"],
                "yaw_deg": self.records[cid]["yaw_deg"],
                "pitch_deg": self.records[cid]["pitch_deg"],
                "sim": round(float(sim), 4),
            }
            for cid, sim in zip(cand_ids[:5], cand_sims[:5])
        ]
        qh, qw = query_rgb.shape[:2]
        if qw > 512:
            scale = 480.0 / qw
            q_small = cv2.resize(query_rgb, (480, int(round(qh * scale))), interpolation=cv2.INTER_AREA)
            K_q = K_query.copy()
            K_q[0, :] *= q_small.shape[1] / qw
            K_q[1, :] *= q_small.shape[0] / qh
        else:
            q_small = query_rgb
            K_q = K_query.astype(np.float64)

        best_res: Optional[AVLResult] = None
        last_reason = "sift_no_valid_pnp"
        for cid in cand_ids[:top_k]:
            rec = self.records[cid]
            ref_rgb = self._load_ref_rgb(cid)
            mk_q, mk_r = self._sift_match(q_small, ref_rgb, ratio=ratio)
            n_matches = int(len(mk_q))
            if n_matches < min_inliers:
                last_reason = f"sift_few_matches({n_matches})"
                continue
            if n_matches > 220:
                idx_sub = np.linspace(0, n_matches - 1, 220, dtype=np.int32)
                mk_q_s, mk_r_s = mk_q[idx_sub], mk_r[idx_sub]
            else:
                mk_q_s, mk_r_s = mk_q, mk_r

            p_ref = np.asarray(rec["p_enu"], dtype=np.float64)
            R_wc_ref = np.asarray(rec["R_wc"], dtype=np.float64)
            K_ref = np.asarray(rec["K"], dtype=np.float64)
            pts_3d_enu, valid_3d = self.renderer.raycast_pixels_to_enu(
                mk_r_s, p_ref, R_wc_ref, K_ref, max_dist_m=1250.0
            )
            if int(valid_3d.sum()) < min_inliers:
                last_reason = "sift_few_3d_pts"
                continue
            obj_pts = pts_3d_enu[valid_3d].astype(np.float64)
            img_pts = mk_q_s[valid_3d].astype(np.float64)
            ref_pts = mk_r_s[valid_3d].astype(np.float32)

            ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                obj_pts, img_pts, K_q, None,
                iterationsCount=300, reprojectionError=reproj_err_px,
                confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None or len(inliers) < min_inliers:
                last_reason = "sift_pnp_few_inliers"
                continue
            inl_idx = inliers.ravel()
            try:
                rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
                    obj_pts[inl_idx], img_pts[inl_idx], K_q, None, rvec, tvec
                )
            except cv2.error:
                rvec_ref, tvec_ref = rvec, tvec

            R_cw, _ = cv2.Rodrigues(rvec_ref)
            R_wc_pnp = R_cw.T
            p_cam_enu = (-R_cw.T @ tvec_ref).ravel()
            if not np.isfinite(p_cam_enu).all():
                continue
            if prior_R_wc is not None:
                rot_err_deg = float(np.degrees(np.linalg.norm(config.so3_log(np.asarray(prior_R_wc).T @ R_wc_pnp))))
                if not math.isfinite(rot_err_deg) or rot_err_deg > float(max_rot_err_deg):
                    last_reason = f"sift_rot_reject({rot_err_deg:.1f})"
                    continue
            if not (
                self.renderer.e0_enu - 400.0 <= p_cam_enu[0] <= self.renderer.e_max_enu + 400.0
                and self.renderer.n_min_enu - 400.0 <= p_cam_enu[1] <= self.renderer.n_top_enu + 400.0
                and 15.0 <= p_cam_enu[2] <= 550.0
            ):
                continue
            if prior_enu is not None and max_pos_jump_m is not None:
                if float(np.linalg.norm(p_cam_enu[:2] - prior_enu[:2])) > max_pos_jump_m:
                    continue
            proj, _ = cv2.projectPoints(obj_pts[inl_idx], rvec_ref, tvec_ref, K_q, None)
            reproj = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img_pts[inl_idx], axis=1)))
            reproj_cap = 5.0 if prior_R_wc is not None else reproj_err_px * 1.4
            if not math.isfinite(reproj) or reproj > reproj_cap:
                continue

            n_inl = int(len(inl_idx))
            sigma_xy = float(np.clip(4.0 * (30.0 / max(10.0, float(n_inl))) ** 0.55 * max(1.0, reproj / 2.8), 4.0, 26.0))
            sigma_z = float(np.clip(sigma_xy * 1.4, 5.5, 32.0))
            R_cov = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_z ** 2])
            q_norm_inl = np.clip(
                np.column_stack([img_pts[inl_idx, 0] / max(1.0, float(q_small.shape[1])), img_pts[inl_idx, 1] / max(1.0, float(q_small.shape[0]))]),
                0.0, 1.0,
            ).astype(np.float32)
            cand_res = AVLResult(
                valid=True, mode="oblique_25d_pnp_sift",
                e_enu=float(p_cam_enu[0]), n_enu=float(p_cam_enu[1]), u_enu=float(p_cam_enu[2]),
                R_cov=R_cov, n_inliers=n_inl, n_matches=n_matches, reproj_err_px=reproj,
                latency_ms=(time.perf_counter() - t0) * 1000.0, rect_query=q_small, ortho_crop=ref_rgb,
                ortho_meta={
                    "ref_id": cid, "ref_node": rec["node"],
                    "ref_yaw_deg": rec["yaw_deg"], "ref_pitch_deg": rec["pitch_deg"],
                    "R_wc": R_cw.T.tolist(),
                    "inlier_pts_enu": obj_pts[inl_idx, :2].astype(np.float64),
                    "inlier_pts_q_orig_norm": q_norm_inl,
                },
                inlier_pts_q=img_pts[inl_idx].astype(np.float32),
                inlier_pts_ref=ref_pts[inl_idx].astype(np.float32),
                reason="ok", retrieved_top5=retrieved_top5,
            )
            if best_res is None or cand_res.n_inliers > best_res.n_inliers:
                best_res = cand_res
            if not try_all_top_k and n_inl >= 26 and reproj < 4.5:
                break

        if best_res is not None:
            if use_render_refine and best_res.ortho_meta and "R_wc" in best_res.ortho_meta:
                p_coarse = np.array([best_res.e_enu, best_res.n_enu, best_res.u_enu], dtype=np.float64)
                R_coarse = np.asarray(best_res.ortho_meta["R_wc"], dtype=np.float64)
                ref_res = self._refine_with_render_and_compare(
                    q_small, K_q, p_coarse, R_coarse,
                    min_inliers=max(12, min_inliers),
                    reproj_err_px=6.5,
                    prior_R_wc=prior_R_wc,
                    max_rot_err_deg=max_rot_err_deg,
                    retrieved_top5=retrieved_top5,
                )
                if ref_res is not None and (ref_res.n_inliers >= best_res.n_inliers or (ref_res.n_inliers >= 20 and ref_res.reproj_err_px < best_res.reproj_err_px * 0.85)):
                    best_res = ref_res
            best_res.latency_ms = (time.perf_counter() - t0) * 1000.0
            return best_res
        return AVLResult(
            valid=False, mode="oblique_25d_pnp_sift", e_enu=float("nan"), n_enu=float("nan"), u_enu=float("nan"),
            R_cov=np.eye(3) * 1e4, n_inliers=0, n_matches=0, reproj_err_px=float("inf"),
            latency_ms=(time.perf_counter() - t0) * 1000.0, rect_query=q_small,
            ortho_crop=self._load_ref_rgb(cand_ids[0]) if cand_ids else None,
            reason=last_reason, retrieved_top5=retrieved_top5,
        )
