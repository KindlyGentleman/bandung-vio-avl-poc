"""Fast vectorized 2.5D heightfield raymarcher & LiDAR raycaster over the
Bandung orthophoto + DSM GeoTIFFs (EPSG:32748, converted to local ENU).

Supports:
- Arbitrary pinhole camera (p_enu, R_wc, K, width, height)
- Exact DSM surface intersection via coarse max-DSM stepping + binary refinement
- Sun-directional shading on steep building facades (from DSM gradient)
- `mode="match_video"` applying Bandung morning atmospheric Mie haze, contrast
  shift, subtle vignette, and sensor noise
- Fast single-ray downward LiDAR raycast strictly capped at max_range=40.0 m
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import rasterio

import config


class BandungRenderer25D:
    """CPU-vectorized 2.5D textured heightfield renderer for Bandung corridor."""

    def __init__(
        self,
        ortho_path: Path = config.ORTHO_PATH,
        dsm_path: Path = config.DSM_PATH,
        dem_path: Path = config.DEM_PATH,
        work_downsample: int = 1,
        coarse_factor: int = 4,
    ) -> None:
        self.ortho_path = Path(ortho_path)
        self.dsm_path = Path(dsm_path)
        self.dem_path = Path(dem_path)

        with rasterio.open(self.ortho_path) as src:
            self.transform = src.transform
            self.crs = src.crs
            full_w, full_h = src.width, src.height
            self.gsd_full = float(abs(self.transform.a))
            self.e_left_utm = float(self.transform.c)
            self.n_top_utm = float(self.transform.f)
            if work_downsample > 1:
                out_h = full_h // work_downsample
                out_w = full_w // work_downsample
                rgb = src.read(
                    out_shape=(3, out_h, out_w),
                    resampling=rasterio.enums.Resampling.bilinear,
                )
            else:
                rgb = src.read()

        # (H, W, 3) uint8 RGB
        self.rgb = np.transpose(rgb, (1, 2, 0)).copy()
        self.h, self.w = self.rgb.shape[:2]
        self.gsd = self.gsd_full * (full_w / self.w)

        with rasterio.open(self.dsm_path) as src:
            if work_downsample > 1:
                dsm = src.read(1, out_shape=(self.h, self.w), resampling=rasterio.enums.Resampling.max)
            else:
                dsm = src.read(1)
        with rasterio.open(self.dem_path) as src:
            if work_downsample > 1:
                dem = src.read(1, out_shape=(self.h, self.w), resampling=rasterio.enums.Resampling.bilinear)
            else:
                dem = src.read(1)

        self.z0_asl = config.get_z0_asl(default=float(np.median(dem)))
        self.dsm_u = (dsm.astype(np.float32) - np.float32(self.z0_asl))
        self.dem_u = (dem.astype(np.float32) - np.float32(self.z0_asl))
        self.z_min_u = float(np.nanmin(self.dem_u))
        self.z_max_u = float(np.nanmax(self.dsm_u))
        self.z_max_dsm = self.z_max_u

        # Local ENU extent: col increases with East, row increases with -North
        self.e0_enu = float(self.e_left_utm - config.E0_UTM)
        self.n_top_enu = float(self.n_top_utm - config.N0_UTM)
        self.e_max_enu = self.e0_enu + (self.w - 1) * self.gsd
        self.n_min_enu = self.n_top_enu - (self.h - 1) * self.gsd
        self.inv_gsd = float(1.0 / self.gsd)

        # Precompute subtle directional shading from DSM gradient (sun from ENE morning)
        gy, gx = np.gradient(self.dsm_u, self.gsd)
        nx_s = -gx
        ny_s = gy
        nz_s = np.ones_like(gx)
        norm = np.sqrt(nx_s * nx_s + ny_s * ny_s + nz_s * nz_s) + 1e-6
        sun = np.array([0.55, 0.35, 0.76], dtype=np.float32)
        sun /= np.linalg.norm(sun)
        ndotl = (nx_s * sun[0] + ny_s * sun[1] + nz_s * sun[2]) / norm
        # Mild shading so nadir ortho texture stays crisp while building edges pop
        shade = np.clip(0.76 + 0.30 * ndotl, 0.62, 1.08)
        # Slightly darken steep extruded walls to give visual 2.5D depth cues
        bldg_height = np.clip(self.dsm_u - self.dem_u, 0.0, 60.0)
        slope = np.sqrt(gx * gx + gy * gy)
        wall_mask = (slope > 1.2) & (bldg_height > 2.0)
        shaded_rgb = self.rgb.astype(np.float32) * shade[..., None]
        if wall_mask.any():
            # Blend wall pixels toward cool concrete gray modulated by sun
            wall_col = np.array([175.0, 178.0, 182.0], dtype=np.float32) * (0.72 + 0.35 * np.clip(ndotl[wall_mask], 0.0, 1.0))[:, None]
            shaded_rgb[wall_mask] = 0.45 * shaded_rgb[wall_mask] + 0.55 * wall_col
        self.shaded_rgb = np.clip(shaded_rgb, 0, 255).astype(np.uint8)
        del gy, gx, nx_s, ny_s, nz_s, norm, ndotl, shade, bldg_height, slope, wall_mask, shaded_rgb

        # Precompute coarse max-DSM grid for conservative stepping
        cf = int(coarse_factor)
        self.coarse_factor = cf
        ch = (self.h + cf - 1) // cf
        cw = (self.w + cf - 1) // cf
        pad_h = ch * cf - self.h
        pad_w = cw * cf - self.w
        if pad_h > 0 or pad_w > 0:
            padded = np.pad(self.dsm_u, ((0, pad_h), (0, pad_w)), mode="edge")
        else:
            padded = self.dsm_u
        self.dsm_coarse = padded.reshape(ch, cf, cw, cf).max(axis=(1, 3)).astype(np.float32)
        self.ch, self.cw = ch, cw
        self.inv_coarse_gsd = float(1.0 / (self.gsd * cf))

        # Cached normalized ray-direction grids keyed by (width, height, fx, fy, cx, cy)
        self._ray_cache: dict = {}
        self._vignette_cache: dict = {}
        self._rng = np.random.default_rng(42)

        # Warm Bandung morning haze palette (RGB)
        self.haze_color = np.array([196.0, 205.0, 214.0], dtype=np.float32)

    def enu_to_rc(self, e: np.ndarray, n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        col = (e - self.e0_enu) * self.inv_gsd
        row = (self.n_top_enu - n) * self.inv_gsd
        return row, col

    def sample_dem_enu(self, e: float, n: float) -> float:
        r = int(np.clip(round((self.n_top_enu - n) * self.inv_gsd), 0, self.h - 1))
        c = int(np.clip(round((e - self.e0_enu) * self.inv_gsd), 0, self.w - 1))
        return float(self.dem_u[r, c])

    def sample_dsm_enu(self, e: float, n: float) -> float:
        r = int(np.clip(round((self.n_top_enu - n) * self.inv_gsd), 0, self.h - 1))
        c = int(np.clip(round((e - self.e0_enu) * self.inv_gsd), 0, self.w - 1))
        return float(self.dsm_u[r, c])

    def sample_agl(self, p_enu: np.ndarray) -> float:
        return float(p_enu[2] - self.sample_dem_enu(float(p_enu[0]), float(p_enu[1])))

    def raycast_lidar(
        self,
        p_enu: np.ndarray,
        dir_w: np.ndarray,
        max_range: float = 40.0,
        step_m: float = 0.5,
    ) -> float:
        """Cast a single ray in ENU against the 2.5D DSM.
        Returns range in meters if hit <= max_range, else float('nan').
        """
        d = np.asarray(dir_w, dtype=np.float64)
        d = d / (np.linalg.norm(d) + 1e-12)
        p = np.asarray(p_enu, dtype=np.float64)

        # Quick vertical lower-bound cull
        if d[2] < -1e-4:
            t_min_ground = (self.z_max_u - p[2]) / d[2]
            if t_min_ground > max_range + 2.0:
                return float("nan")
        else:
            # Upward rays do not hit terrain
            return float("nan")

        t_lo = 0.0
        n_steps = int(math.ceil(max_range / step_m))
        prev_t = 0.0
        for i in range(1, n_steps + 1):
            t = min(i * step_m, max_range)
            q = p + t * d
            z_surf = self.sample_dsm_enu(float(q[0]), float(q[1]))
            if q[2] <= z_surf:
                # Binary refine hit inside [prev_t, t]
                a, b = prev_t, t
                for _ in range(8):
                    m = 0.5 * (a + b)
                    qm = p + m * d
                    if qm[2] <= self.sample_dsm_enu(float(qm[0]), float(qm[1])):
                        b = m
                    else:
                        a = m
                hit_t = 0.5 * (a + b)
                return float(hit_t) if hit_t <= max_range else float("nan")
            prev_t = t
        return float("nan")

    def _get_cam_rays(self, width: int, height: int, K: np.ndarray) -> np.ndarray:
        key = (width, height, round(float(K[0, 0]), 3), round(float(K[1, 1]), 3), round(float(K[0, 2]), 3), round(float(K[1, 2]), 3))
        if key not in self._ray_cache:
            u = np.arange(width, dtype=np.float32) + 0.5
            v = np.arange(height, dtype=np.float32) + 0.5
            uu, vv = np.meshgrid(u, v)
            x = (uu - float(K[0, 2])) / float(K[0, 0])
            y = (vv - float(K[1, 2])) / float(K[1, 1])
            z = np.ones_like(x)
            rays = np.stack([x, y, z], axis=-1).reshape(-1, 3)
            rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
            self._ray_cache[key] = rays.astype(np.float32)
        return self._ray_cache[key]

    def _get_vignette(self, width: int, height: int) -> np.ndarray:
        key = (width, height)
        if key not in self._vignette_cache:
            y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
            x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
            r2 = x * x + y * y
            vig = np.clip(1.0 - 0.14 * r2, 0.78, 1.0)[..., None]
            self._vignette_cache[key] = vig
        return self._vignette_cache[key]

    def _apply_match_video_effects(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        valid: np.ndarray,
        haze_strength: float = 0.0014,
        add_noise: bool = True,
    ) -> np.ndarray:
        """Apply Bandung morning Mie haze, contrast/gamma shift, vignette, and read noise."""
        out = rgb.astype(np.float32)
        # Depth-dependent haze (stronger at longer slant ranges)
        d_eff = np.where(valid, np.clip(depth_m, 0.0, 1600.0), 1600.0)
        trans = np.exp(-np.float32(haze_strength) * d_eff)[..., None]
        out = out * trans + self.haze_color[None, None, :] * (1.0 - trans)

        # Mild contrast compression & warm morning shift matching drone clip
        out = (out - 128.0) * 0.92 + 126.0
        out[..., 0] *= 1.01
        out[..., 2] *= 1.03

        # Subtle lens vignette
        out *= self._get_vignette(rgb.shape[1], rgb.shape[0])

        if add_noise:
            noise = self._rng.normal(0.0, 2.2, size=out.shape).astype(np.float32)
            out += noise
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def render(
        self,
        p_enu: np.ndarray,
        R_wc: np.ndarray,
        K: np.ndarray,
        width: int = config.CAM_WIDTH,
        height: int = config.CAM_HEIGHT,
        mode: str = "clean",
        max_dist_m: float = 1100.0,
        coarse_steps: int = 34,
        refine_steps: int = 6,
        return_world_pts: bool = True,
        haze_strength: float = 0.0014,
        add_noise: bool = True,
        render_scale: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Render an RGB image, slant depth map, hit ENU points, and valid mask.

        render_scale < 1.0 speeds up coarse raymarching and bilinearly upsamples RGB
        while preserving exact camera intrinsics for simulation throughput.
        """
        if render_scale != 1.0:
            rw = max(64, int(round(width * render_scale)))
            rh = max(48, int(round(height * render_scale)))
            Ks = K.copy()
            Ks[0, :] *= rw / width
            Ks[1, :] *= rh / height
        else:
            rw, rh, Ks = width, height, K

        rays_c = self._get_cam_rays(rw, rh, Ks)
        dirs_w = rays_c @ np.asarray(R_wc, dtype=np.float32).T  # (N, 3)
        n_rays = dirs_w.shape[0]

        p0 = np.asarray(p_enu, dtype=np.float32)
        ox, oy, oz = float(p0[0]), float(p0[1]), float(p0[2])
        dx = dirs_w[:, 0]
        dy = dirs_w[:, 1]
        dz = dirs_w[:, 2]

        # Tropical morning sky gradient background
        sky_t = np.clip((dz + 0.08) / 0.55, 0.0, 1.0)
        sky_low = np.array([216.0, 222.0, 229.0], dtype=np.float32)
        sky_high = np.array([152.0, 182.0, 214.0], dtype=np.float32)
        out_rgb = (sky_low[None, :] * (1.0 - sky_t[:, None]) + sky_high[None, :] * sky_t[:, None]).astype(np.float32)
        out_depth = np.full(n_rays, np.nan, dtype=np.float32)
        out_valid = np.zeros(n_rays, dtype=bool)

        # Only rays pointing downward can hit the 2.5D heightfield
        down_idx = np.nonzero(dz < -1e-3)[0]
        if down_idx.size > 0:
            dxi = dx[down_idx]
            dyi = dy[down_idx]
            dzi = dz[down_idx]

            # Entry & exit distances against [z_min_u, z_max_u + 1.0] slab
            t_start = np.where(oz > self.z_max_u + 1.0, (self.z_max_u + 1.0 - oz) / dzi, 0.5)
            t_start = np.maximum(t_start, 0.5)
            t_end = np.minimum((self.z_min_u - 2.0 - oz) / dzi, float(max_dist_m))
            keep = t_end > t_start
            if keep.any():
                idx = down_idx[keep]
                dxi = dxi[keep]
                dyi = dyi[keep]
                dzi = dzi[keep]
                ts = t_start[keep]
                te = t_end[keep]

                # Check if camera looks steeply down (fast direct ground-plane + small refine)
                n_act = idx.size
                hit_t = np.full(n_act, -1.0, dtype=np.float32)
                t_prev = ts.copy()
                alive = np.arange(n_act, dtype=np.int32)

                # Non-uniform step schedule: denser near t_start, coarser farther away
                fracs = np.linspace(0.0, 1.0, coarse_steps + 1, dtype=np.float32)[1:]
                fracs = fracs ** 1.28

                h_m1 = self.h - 1
                w_m1 = self.w - 1
                dsm = self.dsm_u
                e0 = self.e0_enu
                ntop = self.n_top_enu
                inv_g = self.inv_gsd

                for f in fracs:
                    if alive.size == 0:
                        break
                    ta = ts[alive]
                    tb = te[alive]
                    t_cur = ta + f * (tb - ta)
                    qx = ox + t_cur * dxi[alive]
                    qy = oy + t_cur * dyi[alive]
                    qz = oz + t_cur * dzi[alive]

                    col = ((qx - e0) * inv_g).astype(np.int32)
                    row = ((ntop - qy) * inv_g).astype(np.int32)
                    inb = (col >= 0) & (col <= w_m1) & (row >= 0) & (row <= h_m1)

                    hit_now = np.zeros(alive.size, dtype=bool)
                    if inb.any():
                        z_s = dsm[row[inb], col[inb]]
                        hit_inb = qz[inb] <= z_s
                        hit_now[inb] = hit_inb

                    if hit_now.any():
                        h_ids = alive[hit_now]
                        a = t_prev[h_ids]
                        b = t_cur[hit_now]
                        dxh = dxi[h_ids]
                        dyh = dyi[h_ids]
                        dzh = dzi[h_ids]
                        for _ in range(refine_steps):
                            tm = 0.5 * (a + b)
                            mx = ox + tm * dxh
                            my = oy + tm * dyh
                            mz = oz + tm * dzh
                            mc = np.clip(((mx - e0) * inv_g).astype(np.int32), 0, w_m1)
                            mr = np.clip(((ntop - my) * inv_g).astype(np.int32), 0, h_m1)
                            under = mz <= dsm[mr, mc]
                            b = np.where(under, tm, b)
                            a = np.where(under, a, tm)
                        hit_t[h_ids] = 0.5 * (a + b)

                    # Keep only non-hit rays
                    still = ~hit_now
                    t_prev[alive[still]] = t_cur[still]
                    alive = alive[still]

                # Sample final RGB for hits inside bounds
                found = hit_t > 0.0
                if found.any():
                    f_idx = idx[found]
                    ft = hit_t[found]
                    hx = ox + ft * dxi[found]
                    hy = oy + ft * dyi[found]
                    hc_f = (hx - e0) * inv_g
                    hr_f = (ntop - hy) * inv_g
                    in_bounds = (hc_f >= 0.0) & (hc_f <= w_m1) & (hr_f >= 0.0) & (hr_f <= h_m1)
                    if in_bounds.any():
                        v_idx = f_idx[in_bounds]
                        vt = ft[in_bounds]
                        vc = np.clip(hc_f[in_bounds], 0.0, w_m1 - 1e-4)
                        vr = np.clip(hr_f[in_bounds], 0.0, h_m1 - 1e-4)

                        # Bilinear texture lookup for crisp XFeat/SIFT matching
                        vc = np.clip(hc_f[in_bounds], 0.0, float(w_m1) - 1.001)
                        vr = np.clip(hr_f[in_bounds], 0.0, float(h_m1) - 1.001)
                        c0 = np.clip(vc.astype(np.int32), 0, w_m1 - 1)
                        r0 = np.clip(vr.astype(np.int32), 0, h_m1 - 1)
                        dc = (vc - c0)[:, None]
                        dr = (vr - r0)[:, None]
                        c00 = self.shaded_rgb[r0, c0].astype(np.float32)
                        c10 = self.shaded_rgb[r0, c0 + 1].astype(np.float32)
                        c01 = self.shaded_rgb[r0 + 1, c0].astype(np.float32)
                        c11 = self.shaded_rgb[r0 + 1, c0 + 1].astype(np.float32)
                        col_interp = (
                            c00 * (1.0 - dc) * (1.0 - dr)
                            + c10 * dc * (1.0 - dr)
                            + c01 * (1.0 - dc) * dr
                            + c11 * dc * dr
                        )
                        out_rgb[v_idx] = col_interp
                        out_depth[v_idx] = vt
                        out_valid[v_idx] = True

        rgb_img = np.clip(out_rgb.reshape(rh, rw, 3), 0, 255).astype(np.uint8)
        depth_img = out_depth.reshape(rh, rw)
        valid_img = out_valid.reshape(rh, rw)

        if mode == "match_video":
            rgb_img = self._apply_match_video_effects(
                rgb_img, depth_img, valid_img, haze_strength=haze_strength, add_noise=add_noise
            )

        if render_scale != 1.0:
            rgb_img = cv2.resize(rgb_img, (width, height), interpolation=cv2.INTER_LINEAR)
            depth_img = cv2.resize(depth_img, (width, height), interpolation=cv2.INTER_NEAREST)
            valid_img = cv2.resize(valid_img.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0

        pts_w: Optional[np.ndarray] = None
        if return_world_pts:
            full_rays = self._get_cam_rays(width, height, K) @ np.asarray(R_wc, dtype=np.float32).T
            pts_w = p0[None, None, :] + np.nan_to_num(depth_img, nan=0.0)[..., None] * full_rays.reshape(height, width, 3)
            pts_w[~valid_img] = np.nan

        return rgb_img, depth_img, pts_w, valid_img

    def raycast_pixels_to_enu(
        self,
        pixels_xy: np.ndarray,
        p_enu: np.ndarray,
        R_wc: np.ndarray,
        K: np.ndarray,
        max_dist_m: float = 1200.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Lift specific 2D reference image pixels (N, 2) to 3D ENU via DSM raycasting."""
        uv = np.asarray(pixels_xy, dtype=np.float64)
        n = uv.shape[0]
        pts = np.full((n, 3), np.nan, dtype=np.float64)
        valid = np.zeros(n, dtype=bool)
        if n == 0:
            return pts, valid

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        xc = (uv[:, 0] - cx) / fx
        yc = (uv[:, 1] - cy) / fy
        zc = np.ones_like(xc)
        rc = np.stack([xc, yc, zc], axis=-1)
        rc /= np.linalg.norm(rc, axis=-1, keepdims=True)
        dw = rc @ np.asarray(R_wc, dtype=np.float64).T
        p0 = np.asarray(p_enu, dtype=np.float64)

        for i in range(n):
            d = dw[i]
            if d[2] >= -1e-3:
                continue
            r = self.raycast_lidar(p0, d, max_range=max_dist_m, step_m=1.2)
            if math.isfinite(r):
                q = p0 + r * d
                if (
                    self.e0_enu <= q[0] <= self.e_max_enu
                    and self.n_min_enu <= q[1] <= self.n_top_enu
                ):
                    pts[i] = q
                    valid[i] = True
        return pts, valid

    def crop_ortho_window(
        self,
        e_center_enu: float,
        n_center_enu: float,
        half_size_m: float,
        out_gsd_m: float = 0.55,
    ) -> Tuple[np.ndarray, dict]:
        """Crop a North-up RGB ortho patch around (e_center_enu, n_center_enu) resampled
        to exact uniform out_gsd_m (m/px).
        """
        e_min = max(self.e0_enu, e_center_enu - half_size_m)
        e_max = min(self.e_max_enu, e_center_enu + half_size_m)
        n_min = max(self.n_min_enu, n_center_enu - half_size_m)
        n_max = min(self.n_top_enu, n_center_enu + half_size_m)

        c0 = int(np.clip(np.floor((e_min - self.e0_enu) * self.inv_gsd), 0, self.w - 2))
        c1 = int(np.clip(np.ceil((e_max - self.e0_enu) * self.inv_gsd), c0 + 2, self.w))
        r0 = int(np.clip(np.floor((self.n_top_enu - n_max) * self.inv_gsd), 0, self.h - 2))
        r1 = int(np.clip(np.ceil((self.n_top_enu - n_min) * self.inv_gsd), r0 + 2, self.h))

        crop = self.rgb[r0:r1, c0:c1]
        scale = self.gsd / out_gsd_m
        out_w = max(32, int(round(crop.shape[1] * scale)))
        out_h = max(32, int(round(crop.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        patch = cv2.resize(crop, (out_w, out_h), interpolation=interp)

        actual_e0 = self.e0_enu + c0 * self.gsd
        actual_n_top = self.n_top_enu - r0 * self.gsd
        actual_gsd_x = (c1 - c0) * self.gsd / out_w
        actual_gsd_y = (r1 - r0) * self.gsd / out_h
        meta = {
            "e_left_enu": float(actual_e0),
            "n_top_enu": float(actual_n_top),
            "gsd_x_m": float(actual_gsd_x),
            "gsd_y_m": float(actual_gsd_y),
            "width": out_w,
            "height": out_h,
        }
        return patch, meta
