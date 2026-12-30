"""Shared minimalist IEEE publication drawing helpers for zero-fluff, map-hero videos
(both 16:9 1920x1080 and 9:16 1080x1920 Instagram Story).

Strict aesthetic:
  - Light paper #F5F7FA, crisp #FFFFFF panels, 1 px #C8D1DC hairlines
  - DejaVu / STIX serif typography, SI units, Unicode math (−90° → −45°, χ², 2σ, ±)
  - Okabe-Ito colorblind-safe palette
  - Crisp satellite basemap (0.82 * ortho + 0.18 * white) with white-cased AA paths
  - Live camera FOV wedge showing −45° oblique viewing cones explicitly on the map!
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont

import config

# Palette (RGB) — IEEE light neutral + Okabe-Ito
BG_PAPER = (245, 247, 250)
PANEL_BG = (255, 255, 255)
SUB_BG = (237, 241, 246)
BORDER = (200, 209, 220)
TEXT_DARK = (18, 26, 38)
TEXT_MUTED = (82, 94, 110)

C_BLACK = (16, 22, 30)       # Ground truth / outlines
C_BLUE = (0, 114, 178)       # VIO+AVL (GPS-Denied) / Real AVL route
C_VERM = (213, 94, 0)        # VIO-Only (GPS-Denied) / Denied badge
C_GREEN = (0, 158, 115)      # GPS-Aided / Active badge / Look trace
C_ORANGE = (230, 159, 0)     # Search window / 45° oblique cone highlight
C_YELLOW = (240, 228, 66)    # Landmark diamond fill
C_SKY = (86, 180, 233)       # ORB keypoints / VIO optical-flow arrows (Okabe-Ito sky blue)
C_WARN_BG = (253, 236, 227)
C_OK_BG = (228, 245, 238)
C_INFO_BG = (229, 240, 249)
C_WHITE = (255, 255, 255)


def load_serif_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    mpl_fonts = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
    candidates = (
        [
            mpl_fonts / "DejaVuSerif-Bold.ttf",
            mpl_fonts / "STIXGeneralBol.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
        ]
        if bold
        else [
            mpl_fonts / "DejaVuSerif.ttf",
            mpl_fonts / "STIXGeneral.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
        ]
    )
    for p in candidates:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_ortho_basemap(
    ortho_path: Path,
    e_min: float,
    e_max: float,
    n_min: float,
    n_max: float,
    out_w: int,
    out_h: int,
    lighten: float = 0.18,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Load aspect-locked georeferenced ortho basemap in local ENU."""
    cx, cy = 0.5 * (e_min + e_max), 0.5 * (n_min + n_max)
    span_e = max(60.0, e_max - e_min)
    span_n = max(60.0, n_max - n_min)
    target_ar = out_w / out_h
    if span_e / span_n < target_ar:
        span_e = span_n * target_ar
    else:
        span_n = span_e / target_ar
    e0, e1 = cx - 0.5 * span_e, cx + 0.5 * span_e
    n0, n1 = cy - 0.5 * span_n, cy + 0.5 * span_n

    with rasterio.open(ortho_path) as src:
        el = float(src.transform.c - config.E0_UTM)
        nt = float(src.transform.f - config.N0_UTM)
        gsd_x = float(abs(src.transform.a))
        gsd_y = float(abs(src.transform.e))
        c0 = int(np.clip((e0 - el) / gsd_x, 0, src.width - 10))
        c1 = int(np.clip((e1 - el) / gsd_x, c0 + 10, src.width))
        r0 = int(np.clip((nt - n1) / gsd_y, 0, src.height - 10))
        r1 = int(np.clip((nt - n0) / gsd_y, r0 + 10, src.height))
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        rgb = src.read(window=win, out_shape=(3, out_h, out_w), resampling=rasterio.enums.Resampling.bilinear)
        img = np.transpose(rgb, (1, 2, 0)).astype(np.float32)
        img = np.clip(img * (1.0 - lighten) + 255.0 * lighten, 0, 255).astype(np.uint8)
        ext = (el + c0 * gsd_x, el + c1 * gsd_x, nt - r1 * gsd_y, nt - r0 * gsd_y)
    return img, ext


def enu_to_px(e: float, n: float, ext: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int]:
    u = int(round((e - ext[0]) / (ext[1] - ext[0]) * w))
    v = int(round((ext[3] - n) / (ext[3] - ext[2]) * h))
    return u, v


def draw_diamond(img: np.ndarray, px: int, py: int, r: int = 7, fill=C_YELLOW) -> None:
    pts = np.array([[px, py - r], [px + r, py], [px, py + r], [px - r, py]], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, fill, cv2.LINE_AA)
    cv2.polylines(img, [pts], True, C_BLACK, 1, cv2.LINE_AA)


def aa_cased_polyline(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 3,
    case_color: Tuple[int, int, int] = C_WHITE,
    case_pad: int = 2,
) -> None:
    if len(pts) < 2:
        return
    p = pts.reshape(-1, 1, 2).astype(np.int32)
    if case_pad > 0:
        cv2.polylines(canvas, [p], False, case_color, thickness + case_pad, cv2.LINE_AA)
    cv2.polylines(canvas, [p], False, color, thickness, cv2.LINE_AA)


def aa_dashed_polyline(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash: int = 10,
    gap: int = 6,
) -> None:
    if len(pts) < 2:
        return
    dist_acc = 0.0
    draw_on = True
    for i in range(len(pts) - 1):
        p0 = pts[i].astype(np.float64)
        p1 = pts[i + 1].astype(np.float64)
        seg = p1 - p0
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 1e-3:
            continue
        pos = 0.0
        while pos < seg_len:
            limit = dash if draw_on else gap
            step = min(limit - dist_acc, seg_len - pos)
            a = p0 + seg * (pos / seg_len)
            b = p0 + seg * ((pos + step) / seg_len)
            if draw_on:
                cv2.line(canvas, (int(round(a[0])), int(round(a[1]))), (int(round(b[0])), int(round(b[1]))), color, thickness, cv2.LINE_AA)
            pos += step
            dist_acc += step
            if dist_acc >= limit - 1e-6:
                dist_acc = 0.0
                draw_on = not draw_on


def draw_cov_ellipse(
    canvas: np.ndarray,
    e: float,
    n: float,
    cov_xy: np.ndarray,
    ext: Tuple[float, float, float, float],
    w: int,
    h: int,
    color: Tuple[int, int, int] = C_BLUE,
    n_sigma: float = 2.0,
) -> None:
    try:
        vals, vecs = np.linalg.eigh(cov_xy)
        vals = np.maximum(vals, 0.25)
    except np.linalg.LinAlgError:
        return
    ang = np.linspace(0, 2 * np.pi, 48)
    circle = np.vstack([np.cos(ang), np.sin(ang)])
    scaled = np.diag(n_sigma * np.sqrt(vals)) @ circle
    ell = vecs @ scaled
    pts = np.array([enu_to_px(e + dx, n + dy, ext, w, h) for dx, dy in ell.T], dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [pts], color, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)
    cv2.polylines(canvas, [pts], True, color, 2, cv2.LINE_AA)


def draw_oblique_fov_wedge(
    canvas: np.ndarray,
    cam_e: float,
    cam_n: float,
    look_e: float,
    look_n: float,
    ext: Tuple[float, float, float, float],
    w: int,
    h: int,
    half_fov_deg: float = 26.0,
    color: Tuple[int, int, int] = C_ORANGE,
    label_deg: Optional[str] = None,
) -> None:
    """Draw a crisp translucent ground viewing cone from camera to look-point."""
    dx = look_e - cam_e
    dy = look_n - cam_n
    dist = math.hypot(dx, dy)
    if dist < 12.0:
        return
    ang0 = math.atan2(dy, dx)
    hf = math.radians(half_fov_deg)
    # Slightly fan out beyond look point for readability
    r_far = dist * 1.18
    p_c = enu_to_px(cam_e, cam_n, ext, w, h)
    p_l = enu_to_px(cam_e + r_far * math.cos(ang0 + hf), cam_n + r_far * math.sin(ang0 + hf), ext, w, h)
    p_r = enu_to_px(cam_e + r_far * math.cos(ang0 - hf), cam_n + r_far * math.sin(ang0 - hf), ext, w, h)
    p_look = enu_to_px(look_e, look_n, ext, w, h)
    poly = np.array([p_c, p_l, p_r], dtype=np.int32)
    overlay = canvas.copy()
    cv2.fillConvexPoly(overlay, poly, color, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0, canvas)
    cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)
    cv2.line(canvas, p_c, p_look, color, 1, cv2.LINE_AA)
    cv2.circle(canvas, p_look, 5, color, -1, cv2.LINE_AA)
    cv2.circle(canvas, p_look, 6, C_BLACK, 1, cv2.LINE_AA)
    if label_deg:
        mx = int(0.5 * (p_c[0] + p_look[0]))
        my = int(0.5 * (p_c[1] + p_look[1]))
        cv2.putText(canvas, label_deg, (mx + 6, my - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_BLACK, 3, cv2.LINE_AA)
        cv2.putText(canvas, label_deg, (mx + 6, my - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)


def draw_scale_bar_and_north(
    draw: ImageDraw.ImageDraw,
    ext: Tuple[float, float, float, float],
    x0: int,
    y0: int,
    mw: int,
    mh: int,
    font_small: ImageFont.FreeTypeFont,
    font_bold: ImageFont.FreeTypeFont,
) -> None:
    """Draw IEEE-style metric scale bar (bottom-left) and crisp North arrow (top-right)."""
    px_per_m = mw / max(1e-3, ext[1] - ext[0])
    # Pick nice round bar length ~10-20% of map width
    target_m = 0.14 * (ext[1] - ext[0])
    nice_vals = [25, 50, 100, 150, 200, 250, 300, 400, 500]
    bar_m = min(nice_vals, key=lambda v: abs(v - target_m))
    bar_px = max(44, int(round(bar_m * px_per_m)))

    bx, by = x0 + 18, y0 + mh - 36
    draw.rectangle([bx - 8, by - 18, bx + bar_px + 54, by + 16], fill=(255, 255, 255), outline=BORDER, width=1)
    draw.rectangle([bx, by, bx + bar_px, by + 6], fill=C_BLACK)
    draw.rectangle([bx, by, bx + bar_px // 2, by + 6], fill=C_WHITE, outline=C_BLACK, width=1)
    draw.text((bx + bar_px + 6, by - 9), f"{bar_m} m", fill=C_BLACK, font=font_small)

    # North arrow top-right inside map
    nx, ny = x0 + mw - 36, y0 + 36
    draw.ellipse([nx - 22, ny - 22, nx + 22, ny + 22], fill=(255, 255, 255), outline=BORDER, width=1)
    draw.polygon([(nx, ny - 15), (nx - 6, ny + 10), (nx, ny + 5)], fill=C_BLACK)
    draw.polygon([(nx, ny - 15), (nx + 6, ny + 10), (nx, ny + 5)], fill=(180, 190, 202), outline=C_BLACK)
    draw.text((nx - 5, ny + 6), "N", fill=C_BLACK, font=font_bold)


def build_sim_time_knots(total_out_s: float, sim_max_t: float = 105.0) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth nonlinear playback mapping output seconds -> sim seconds so key regimes
    (GPS cutoff t=0..6s, LiDAR 40m dropout t=24..34s, and −45° oblique t=54..86s)
    receive generous, silky-smooth screen time!
    """
    u_fracs = np.array([0.0, 0.10, 0.28, 0.42, 0.56, 0.84, 1.0], dtype=np.float64)
    sim_ts = np.array([0.0, 6.0, 24.0, 35.0, 54.0, 88.0, sim_max_t], dtype=np.float64)
    return u_fracs * total_out_s, sim_ts


def draw_sparkline(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    pw: int,
    ph: int,
    ts: np.ndarray,
    series_list: List[Tuple[np.ndarray, Tuple[int, int, int], str]],
    t_cur: float,
    t_max: float,
    y_max: float,
    vlines: Optional[List[Tuple[float, Tuple[int, int, int], str]]] = None,
    font_tiny: Optional[ImageFont.FreeTypeFont] = None,
    y_unit: str = "m",
) -> None:
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(250, 251, 253), outline=BORDER, width=1)
    pad_l, pad_r, pad_t, pad_b = 42, 10, 12, 20
    gx0, gy0 = x0 + pad_l, y0 + pad_t
    gw, gh = pw - pad_l - pad_r, ph - pad_t - pad_b
    # Light gridlines
    for frac in (0.0, 0.5, 1.0):
        yy = int(gy0 + (1.0 - frac) * gh)
        draw.line([(gx0, yy), (gx0 + gw, yy)], fill=(224, 230, 238), width=1)
        if font_tiny:
            val = y_max * frac
            draw.text((x0 + 4, yy - 7), f"{val:.0f}{y_unit}", fill=TEXT_MUTED, font=font_tiny)

    if vlines:
        for vt, vcol, vlbl in vlines:
            vx = int(gx0 + np.clip(vt / max(t_max, 1e-3), 0.0, 1.0) * gw)
            for yy in range(gy0, gy0 + gh, 6):
                draw.line([(vx, yy), (vx, min(yy + 3, gy0 + gh))], fill=vcol, width=1)
            if font_tiny and vlbl:
                draw.text((vx + 3, gy0 + 1), vlbl, fill=vcol, font=font_tiny)

    # Active mask
    m = ts <= t_cur + 1e-6
    for vals, col, _ in series_list:
        idx = np.where(m)[0]
        if len(idx) < 2:
            continue
        pts = []
        step = max(1, len(idx) // 220)
        for ii in idx[::step]:
            px = gx0 + float(np.clip(ts[ii] / max(t_max, 1e-3), 0.0, 1.0)) * gw
            py = gy0 + (1.0 - float(np.clip(vals[ii] / max(y_max, 1e-3), 0.0, 1.0))) * gh
            pts.append((px, py))
        if idx[-1] % step != 0:
            ii = idx[-1]
            px = gx0 + float(np.clip(ts[ii] / max(t_max, 1e-3), 0.0, 1.0)) * gw
            py = gy0 + (1.0 - float(np.clip(vals[ii] / max(y_max, 1e-3), 0.0, 1.0))) * gh
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=2)


def draw_live_keypoints(img_rgb: np.ndarray, pts_q_norm: List[List[float]], color=(0, 220, 145)) -> np.ndarray:
    """Subtle clean anti-aliased keypoint rings on onboard frame."""
    out = img_rgb.copy()
    h, w = out.shape[:2]
    for qx, qy in pts_q_norm[:55]:
        px, py = int(round(qx * w)), int(round(qy * h))
        if 2 <= px < w - 2 and 2 <= py < h - 2:
            cv2.circle(out, (px, py), 4, color, -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), 5, C_BLACK, 1, cv2.LINE_AA)
    return out


def find_nearest_anchor_pts(anchors: List[dict], t_cur: float, max_dt: float = 0.65) -> Tuple[List[List[float]], Optional[dict]]:
    if not anchors:
        return [], None
    best = min(anchors, key=lambda a: abs(a["t"] - t_cur))
    if abs(best["t"] - t_cur) <= max_dt:
        return best.get("pts_q", []), best
    return [], best


def draw_badge_rect(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    bg: Tuple[int, int, int],
    outline: Tuple[int, int, int],
    title: str,
    value: str,
    val_color: Tuple[int, int, int],
    f_lbl: ImageFont.FreeTypeFont,
    f_val: ImageFont.FreeTypeFont,
    sub: str = "",
    f_sub: Optional[ImageFont.FreeTypeFont] = None,
) -> None:
    draw.rectangle([x0, y0, x1, y1], fill=bg, outline=outline, width=1)
    draw.text((x0 + 12, y0 + 8), title, fill=TEXT_MUTED, font=f_lbl)
    draw.text((x0 + 12, y0 + 29), value, fill=val_color, font=f_val)
    if sub and f_sub:
        draw.text((x0 + 12, y1 - 24), sub, fill=TEXT_MUTED, font=f_sub)


def draw_corner_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font: ImageFont.FreeTypeFont, accent: Tuple[int, int, int] = C_BLUE) -> None:
    bb = draw.textbbox((0, 0), text, font=font)
    tw = bb[2] - bb[0]
    th = bb[3] - bb[1]
    pad_x, pad_y = 10, 5
    draw.rectangle([x, y, x + tw + 2 * pad_x + 6, y + th + 2 * pad_y], fill=(255, 255, 255), outline=BORDER, width=1)
    draw.rectangle([x, y, x + 5, y + th + 2 * pad_y], fill=accent)
    draw.text((x + 5 + pad_x, y + pad_y - 1), text, fill=TEXT_DARK, font=font)


def load_smooth_sim_index() -> Tuple[np.ndarray, List[dict], Path]:
    idx_dir = config.OUTPUTS_DIR / "sim_onboard_smooth"
    data = json.loads((idx_dir / "index.json").read_text())
    frames = data["frames"]
    ts = np.array([f["t"] for f in frames], dtype=np.float64)
    return ts, frames, idx_dir


def crop_cover_rgb(rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Aspect-preserving center-crop + resize (cover mode) to fill viewport cleanly."""
    h, w = rgb.shape[:2]
    src_ar = w / h
    dst_ar = out_w / out_h
    if src_ar > dst_ar:
        nw = int(round(h * dst_ar))
        x0 = (w - nw) // 2
        rgb = rgb[:, x0 : x0 + nw]
    elif src_ar < dst_ar:
        nh = int(round(w / dst_ar))
        y0 = (h - nh) // 2
        rgb = rgb[y0 : y0 + nh, :]
    return cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)


class ORBFeatureFlowTracker:
    """Real ORB keypoint extractor + KLT optical-flow tracker with forward-backward
    consistency & RANSAC affine verification to visualize live VIO features and
    moving motion arrows on the onboard camera feed.
    """

    def __init__(
        self,
        stride_frames: int = 1,
        n_features: int = 400,
        grid_cols: int = 8,
        grid_rows: int = 6,
        max_per_cell: int = 2,
        ema_alpha: float = 0.28,
    ) -> None:
        self.stride_frames = max(1, int(stride_frames))
        self.grid_cols = int(grid_cols)
        self.grid_rows = int(grid_rows)
        self.max_per_cell = int(max_per_cell)
        self.ema_alpha = float(ema_alpha)
        self.orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=14)
        self.lk_params = dict(
            winSize=(23, 23),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.reset()

    def reset(self, stride_frames: Optional[int] = None) -> None:
        if stride_frames is not None:
            self.stride_frames = max(1, int(stride_frames))
        self._buf: deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=self.stride_frames + 1)
        self._last_key: Optional[str] = None
        self._last_out: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            np.zeros(2, dtype=np.float64),
        )
        self._ego_ema = np.zeros(2, dtype=np.float64)

    def _detect_bucketed_orb(self, gray: np.ndarray) -> np.ndarray:
        kps = self.orb.detect(gray, None)
        if not kps:
            return np.empty((0, 2), dtype=np.float32)
        h, w = gray.shape[:2]
        cw = w / self.grid_cols
        ch = h / self.grid_rows
        buckets: Dict[Tuple[int, int], List[cv2.KeyPoint]] = {}
        for kp in kps:
            cx = int(min(self.grid_cols - 1, max(0, kp.pt[0] / cw)))
            cy = int(min(self.grid_rows - 1, max(0, kp.pt[1] / ch)))
            buckets.setdefault((cx, cy), []).append(kp)
        pts = []
        for lst in buckets.values():
            lst.sort(key=lambda k: -k.response)
            for kp in lst[: self.max_per_cell]:
                pts.append([kp.pt[0], kp.pt[1]])
        return np.asarray(pts, dtype=np.float32) if pts else np.empty((0, 2), dtype=np.float32)

    def update(
        self,
        img_rgb: np.ndarray,
        source_key: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (orb_pts_cur, flow_p0, flow_p1, ego_vec_px) in `img_rgb` pixel coordinates."""
        if source_key is not None and source_key == self._last_key:
            return self._last_out

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        orb_cur = self._detect_bucketed_orb(gray)
        self._buf.append((gray, orb_cur))

        if len(self._buf) <= self.stride_frames:
            # Not enough temporal baseline yet -> show ORB keypoints without arrows
            out = (
                orb_cur,
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32),
                self._ego_ema.copy(),
            )
            self._last_key = source_key
            self._last_out = out
            return out

        g_prev, pts_prev = self._buf[0]
        p0_out = np.empty((0, 2), dtype=np.float32)
        p1_out = np.empty((0, 2), dtype=np.float32)

        if len(pts_prev) >= 8:
            p0_in = pts_prev.reshape(-1, 1, 2)
            p1, st_f, _ = cv2.calcOpticalFlowPyrLK(g_prev, gray, p0_in, None, **self.lk_params)
            if p1 is not None and st_f is not None:
                p0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, g_prev, p1, None, **self.lk_params)
                if p0_back is not None and st_b is not None:
                    fb_err = np.linalg.norm(p0_in.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
                    good = (st_f.ravel() == 1) & (st_b.ravel() == 1) & (fb_err < 2.2)
                    if good.sum() >= 6:
                        q0 = p0_in.reshape(-1, 2)[good]
                        q1 = p1.reshape(-1, 2)[good]
                        disp = np.linalg.norm(q1 - q0, axis=1)
                        # Reject extreme wild jumps (>18% of frame width)
                        keep = disp < (0.18 * img_rgb.shape[1])
                        q0, q1 = q0[keep], q1[keep]
                        if len(q0) >= 6:
                            _, inl = cv2.estimateAffinePartial2D(
                                q0, q1, method=cv2.RANSAC, ransacReprojThreshold=3.5
                            )
                            if inl is not None and inl.sum() >= 5:
                                m = inl.ravel().astype(bool)
                                p0_out, p1_out = q0[m], q1[m]
                            else:
                                p0_out, p1_out = q0, q1

        if len(p0_out) >= 4:
            med_flow = np.median(p1_out - p0_out, axis=0)
            ego_raw = -med_flow  # Camera moves opposite to image scene flow
            self._ego_ema = (1.0 - self.ema_alpha) * self._ego_ema + self.ema_alpha * ego_raw
        else:
            # Gentle decay when texture momentarily drops
            self._ego_ema *= 0.85

        out = (orb_cur, p0_out, p1_out, self._ego_ema.copy())
        self._last_key = source_key
        self._last_out = out
        return out


def draw_orb_and_vio_arrows(
    img_rgb: np.ndarray,
    orb_pts: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    ego_vec: np.ndarray,
    arrow_gain: float = 1.6,
    show_ego_dial: bool = True,
    dial_margin: Tuple[int, int] = (50, 50),
) -> np.ndarray:
    """Draw real ORB keypoints, moving optical-flow arrows, and a compact IEEE
    circular VIO ego-motion arrow dial on the onboard camera view.
    """
    out = img_rgb.copy()
    h, w = out.shape[:2]

    # 1. Moving optical-flow arrows (dark-cased Okabe-Ito sky blue)
    if len(p0) > 0 and len(p1) == len(p0):
        for a, b in zip(p0, p1):
            d = (b - a) * float(arrow_gain)
            d_len = float(np.linalg.norm(d))
            if d_len < 2.0:
                continue
            if d_len > 48.0:
                d = d * (48.0 / d_len)
            pa = (int(round(a[0])), int(round(a[1])))
            pb = (int(round(a[0] + d[0])), int(round(a[1] + d[1])))
            if 0 <= pa[0] < w and 0 <= pa[1] < h:
                cv2.arrowedLine(out, pa, pb, C_BLACK, 3, cv2.LINE_AA, tipLength=0.30)
                cv2.arrowedLine(out, pa, pb, C_SKY, 2, cv2.LINE_AA, tipLength=0.30)

    # 2. ORB keypoints (small sky-blue rings with dark outline; distinct from green AVL dots)
    if len(orb_pts) > 0:
        for px_f, py_f in orb_pts:
            px, py = int(round(px_f)), int(round(py_f))
            if 2 <= px < w - 2 and 2 <= py < h - 2:
                cv2.circle(out, (px, py), 3, C_SKY, -1, cv2.LINE_AA)
                cv2.circle(out, (px, py), 4, C_BLACK, 1, cv2.LINE_AA)

    # 3. Compact IEEE VIO Ego-Motion Moving Arrow Dial (bottom-right)
    if show_ego_dial:
        r = 34
        cx = w - dial_margin[0]
        cy = h - dial_margin[1]
        if cx - r >= 4 and cy - r >= 4:
            ov = out.copy()
            cv2.circle(ov, (cx, cy), r, C_WHITE, -1, cv2.LINE_AA)
            cv2.addWeighted(ov, 0.86, out, 0.14, 0, out)
            cv2.circle(out, (cx, cy), r, BORDER, 1, cv2.LINE_AA)
            # Crosshair ticks
            cv2.line(out, (cx - r + 5, cy), (cx + r - 5, cy), (218, 224, 232), 1, cv2.LINE_AA)
            cv2.line(out, (cx, cy - r + 5), (cx, cy + r - 5), (218, 224, 232), 1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 3, C_BLACK, -1, cv2.LINE_AA)
            # Moving ego-motion arrow scaled into 0..26 px
            mag = float(np.linalg.norm(ego_vec))
            if mag > 0.35:
                v_len = min(26.0, 5.0 + mag * 1.45)
                ux, uy = float(ego_vec[0]) / mag, float(ego_vec[1]) / mag
                tip = (int(round(cx + ux * v_len)), int(round(cy + uy * v_len)))
                cv2.arrowedLine(out, (cx, cy), tip, C_BLUE, 3, cv2.LINE_AA, tipLength=0.35)
            # Tiny "VIO" caption above dial
            cv2.putText(out, "VIO", (cx - 12, cy - r - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_BLACK, 3, cv2.LINE_AA)
            cv2.putText(out, "VIO", (cx - 12, cy - r - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, C_WHITE, 1, cv2.LINE_AA)

    return out


def draw_map_heading_arrow(
    canvas: np.ndarray,
    px: int,
    py: int,
    heading_rad: float,
    color: Tuple[int, int, int],
    length_px: int = 24,
) -> None:
    """Draw a crisp white-cased moving directional arrow on the hero map.
    heading_rad follows ENU math angle (0 = +East, +pi/2 = +North -> image -Y).
    """
    ex = int(round(px + length_px * math.cos(heading_rad)))
    ey = int(round(py - length_px * math.sin(heading_rad)))
    cv2.arrowedLine(canvas, (px, py), (ex, ey), C_WHITE, 5, cv2.LINE_AA, tipLength=0.38)
    cv2.arrowedLine(canvas, (px, py), (ex, ey), color, 3, cv2.LINE_AA, tipLength=0.38)


def crop_cover_rgb_and_pts(
    rgb: np.ndarray,
    out_w: int,
    out_h: int,
    pts_norm: Optional[List[List[float]]] = None,
) -> Tuple[np.ndarray, List[List[float]]]:
    """Aspect-preserving center-crop + resize (cover mode) AND exact normalized
    keypoint remapping so AVL dots stay pixel-accurate after cropping."""
    h, w = rgb.shape[:2]
    src_ar = w / h
    dst_ar = out_w / out_h
    x0, y0, cw, ch = 0, 0, w, h
    if src_ar > dst_ar:
        cw = int(round(h * dst_ar))
        x0 = (w - cw) // 2
    elif src_ar < dst_ar:
        ch = int(round(w / dst_ar))
        y0 = (h - ch) // 2
    cropped = rgb[y0 : y0 + ch, x0 : x0 + cw]
    out_img = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)
    remapped: List[List[float]] = []
    if pts_norm:
        for qx, qy in pts_norm:
            nx = (qx * w - x0) / cw
            ny = (qy * h - y0) / ch
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                remapped.append([nx, ny])
    return out_img, remapped


def draw_onboard_micro_key(
    draw: ImageDraw.ImageDraw,
    x_right: int,
    y_top: int,
    font: ImageFont.FreeTypeFont,
    show_avl: bool = True,
) -> None:
    """Tiny minimalist top-right IEEE key pill for ORB / VIO Flow (+ optional AVL dots)."""
    txt_vio = "ORB + VIO Flow"
    txt_avl = "AVL"
    bb_v = draw.textbbox((0, 0), txt_vio, font=font)
    wv = bb_v[2] - bb_v[0]
    wa = (draw.textbbox((0, 0), txt_avl, font=font)[2] - draw.textbbox((0, 0), txt_avl, font=font)[0]) if show_avl else 0
    pill_w = 10 + 18 + wv + ((18 + 12 + wa) if show_avl else 0) + 10
    pill_h = 24
    x0 = x_right - pill_w
    draw.rectangle([x0, y_top, x_right, y_top + pill_h], fill=(255, 255, 255), outline=BORDER, width=1)
    # Sky-blue dot + short arrow glyph
    draw.ellipse([x0 + 8, y_top + 8, x0 + 15, y_top + 15], fill=C_SKY, outline=C_BLACK)
    draw.line([(x0 + 17, y_top + 12), (x0 + 25, y_top + 12)], fill=C_SKY, width=2)
    draw.text((x0 + 28, y_top + 5), txt_vio, fill=TEXT_DARK, font=font)
    if show_avl:
        ax = x0 + 28 + wv + 12
        draw.ellipse([ax, y_top + 8, ax + 8, y_top + 16], fill=(0, 215, 145), outline=C_BLACK)
        draw.text((ax + 12, y_top + 5), txt_avl, fill=TEXT_DARK, font=font)


def strip_letterbox_and_remap_pts(
    rgb: np.ndarray,
    pts_q_norm: List[List[float]],
    crop_y: int = 22,
) -> Tuple[np.ndarray, List[List[float]]]:
    """Remove symmetric top/bottom cinematic letterbox bars from source video frame
    and remap normalized [0,1] AVL keypoint coordinates into the cropped frame.
    """
    h = rgb.shape[0]
    if crop_y <= 0 or crop_y * 2 >= h - 64:
        return rgb, pts_q_norm
    cropped = rgb[crop_y : h - crop_y, :]
    new_h = h - 2 * crop_y
    remapped: List[List[float]] = []
    for qx, qy in pts_q_norm:
        py = qy * h - crop_y
        if 0.0 <= py <= new_h:
            remapped.append([qx, py / new_h])
    return cropped, remapped


C_PURPLE = (186, 85, 165)     # Okabe-Ito-compatible magenta/purple for SIFT line, inset & match lines
C_CYAN = (40, 175, 225)       # Crisp XFeat cross-panel match lines


def draw_cross_panel_match_lines(
    canvas: np.ndarray,
    pairs: List[List[float]],
    cam_rect: Tuple[int, int, int, int],
    map_rect: Tuple[int, int, int, int],
    map_ext: Tuple[float, float, float, float],
    color: Tuple[int, int, int],
    max_lines: int = 9,
    alpha: float = 0.50,
    thickness: int = 1,
) -> None:
    """Draw sleek alpha-blended anti-aliased correspondence rays directly connecting
    matched onboard camera pixels (qx, qy) [normalized 0..1] to their exact matched
    geographic coordinates (ref_e, ref_n) inside the Hero Map panel!
    Always call BEFORE drawing floating text pills so labels stay razor-sharp.
    """
    if not pairs:
        return
    cx0, cy0, cw, ch = cam_rect
    mx0, my0, mw, mh = map_rect
    valid_segs = []
    for item in pairs:
        if len(item) < 4:
            continue
        qx, qy, re_m, rn_m = float(item[0]), float(item[1]), float(item[2]), float(item[3])
        if not (0.0 <= qx <= 1.0 and 0.0 <= qy <= 1.0):
            continue
        u_map, v_map = enu_to_px(re_m, rn_m, map_ext, mw, mh)
        if not (4 <= u_map < mw - 4 and 4 <= v_map < mh - 4):
            continue
        p_cam = (int(round(cx0 + qx * cw)), int(round(cy0 + qy * ch)))
        p_map = (mx0 + u_map, my0 + v_map)
        valid_segs.append((p_cam, p_map))

    if not valid_segs:
        return
    if len(valid_segs) > max_lines:
        idxs = np.linspace(0, len(valid_segs) - 1, max_lines, dtype=np.int32)
        valid_segs = [valid_segs[i] for i in idxs]

    overlay = canvas.copy()
    for p_cam, p_map in valid_segs:
        cv2.line(overlay, p_cam, p_map, color, thickness, cv2.LINE_AA)
    cv2.addWeighted(overlay, float(alpha), canvas, 1.0 - float(alpha), 0, canvas)
    for p_cam, p_map in valid_segs:
        cv2.circle(canvas, p_cam, 3, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p_cam, 4, C_BLACK, 1, cv2.LINE_AA)
        cv2.circle(canvas, p_map, 4, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, p_map, 5, C_WHITE, 1, cv2.LINE_AA)


_RASTER_CACHE: Dict[str, rasterio.DatasetReader] = {}


def _get_raster(ortho_path: Path) -> rasterio.DatasetReader:
    key = str(Path(ortho_path).resolve())
    src = _RASTER_CACHE.get(key)
    if src is None or src.closed:
        src = rasterio.open(key)
        _RASTER_CACHE[key] = src
    return src


def render_sift_inset_map(
    ortho_path: Path,
    sift_traj_enu: np.ndarray,
    ref_pt_enu: Optional[Tuple[float, float]],
    gt_traj_enu: Optional[np.ndarray],
    sift_match_enu: List[List[float]],
    out_w: int,
    out_h: int,
    status_ok: bool = True,
    zoom_half_m: float = 135.0,
    font_lbl: Optional[ImageFont.FreeTypeFont] = None,
    font_tiny: Optional[ImageFont.FreeTypeFont] = None,
    subtitle: str = "",
) -> np.ndarray:
    """Render a crisp, strictly clipped live zoomed SIFT Map inset showing the
    purple SIFT trajectory line, matched SIFT feature points, and optional GT/XFeat
    reference dot. Honestly displays 'SIFT: LOST / NO FIX' when SIFT has no valid pose.
    """
    if len(sift_traj_enu) > 0 and status_ok:
        ce, cn = float(sift_traj_enu[-1, 0]), float(sift_traj_enu[-1, 1])
    elif ref_pt_enu is not None:
        ce, cn = float(ref_pt_enu[0]), float(ref_pt_enu[1])
    else:
        ce, cn = 0.0, 0.0

    src = _get_raster(ortho_path)
    el = float(src.transform.c - config.E0_UTM)
    nt = float(src.transform.f - config.N0_UTM)
    gsd_x = float(abs(src.transform.a))
    gsd_y = float(abs(src.transform.e))
    hy = zoom_half_m * (out_h / out_w)
    c0 = int(np.clip((ce - zoom_half_m - el) / gsd_x, 0, src.width - 16))
    c1 = int(np.clip((ce + zoom_half_m - el) / gsd_x, c0 + 16, src.width))
    r0 = int(np.clip((nt - (cn + hy)) / gsd_y, 0, src.height - 16))
    r1 = int(np.clip((nt - (cn - hy)) / gsd_y, r0 + 16, src.height))
    win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
    rgb = src.read(window=win, out_shape=(3, out_h, out_w), resampling=rasterio.enums.Resampling.bilinear)
    bg = np.ascontiguousarray(np.clip(np.transpose(rgb, (1, 2, 0)).astype(np.float32) * 0.78 + 255.0 * 0.22, 0, 255), dtype=np.uint8)
    ext = (el + c0 * gsd_x, el + c1 * gsd_x, nt - r1 * gsd_y, nt - r0 * gsd_y)
    # Dashed GT or XFeat reference track inside inset
    if gt_traj_enu is not None and len(gt_traj_enu) >= 2:
        pts_gt = np.array([enu_to_px(float(p[0]), float(p[1]), ext, out_w, out_h) for p in gt_traj_enu[-120:]])
        aa_dashed_polyline(bg, pts_gt, C_BLACK, thickness=1, dash=6, gap=4)

    # SIFT purple match points inside inset
    for item in sift_match_enu[:20]:
        if len(item) >= 4:
            mx, my = enu_to_px(float(item[2]), float(item[3]), ext, out_w, out_h)
            if 4 <= mx < out_w - 4 and 4 <= my < out_h - 4:
                cv2.circle(bg, (mx, my), 3, C_PURPLE, -1, cv2.LINE_AA)
                cv2.circle(bg, (mx, my), 4, C_WHITE, 1, cv2.LINE_AA)

    # SIFT purple trajectory line
    if status_ok and len(sift_traj_enu) >= 2:
        pts_s = np.array([enu_to_px(float(p[0]), float(p[1]), ext, out_w, out_h) for p in sift_traj_enu[-200:]])
        aa_cased_polyline(bg, pts_s, C_PURPLE, thickness=3, case_pad=2)

    if ref_pt_enu is not None:
        rx, ry = enu_to_px(float(ref_pt_enu[0]), float(ref_pt_enu[1]), ext, out_w, out_h)
        if 4 <= rx < out_w - 4 and 4 <= ry < out_h - 4:
            cv2.circle(bg, (rx, ry), 4, C_BLUE, -1, cv2.LINE_AA)
            cv2.circle(bg, (rx, ry), 5, C_WHITE, 1, cv2.LINE_AA)

    if status_ok and len(sift_traj_enu) > 0:
        sx, sy = enu_to_px(float(sift_traj_enu[-1, 0]), float(sift_traj_enu[-1, 1]), ext, out_w, out_h)
        cv2.circle(bg, (sx, sy), 7, C_WHITE, -1, cv2.LINE_AA)
        cv2.circle(bg, (sx, sy), 5, C_PURPLE, -1, cv2.LINE_AA)
        cv2.circle(bg, (sx, sy), 5, C_BLACK, 1, cv2.LINE_AA)

    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)
    # Header bar
    draw.rectangle([0, 0, out_w - 1, 24], fill=(255, 255, 255), outline=BORDER, width=1)
    draw.rectangle([0, 0, 5, 24], fill=C_PURPLE)
    if font_lbl:
        hdr = "SIFT MAP" if status_ok else "SIFT MAP · LOST"
        draw.text((11, 5), hdr, fill=C_PURPLE if status_ok else C_VERM, font=font_lbl)
    if subtitle and font_tiny:
        bb = draw.textbbox((0, 0), subtitle, font=font_tiny)
        sw = bb[2] - bb[0]
        draw.text((out_w - sw - 8, 6), subtitle, fill=TEXT_MUTED, font=font_tiny)
    # Outer crisp border
    draw.rectangle([0, 0, out_w - 1, out_h - 1], outline=C_PURPLE if status_ok else C_VERM, width=2)
    return np.asarray(img, dtype=np.uint8)
