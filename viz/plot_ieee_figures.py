"""IEEE Publication Figure Suite using SciencePlots (`['science', 'ieee']`).

3-Way Navigation Comparison:
  - Ground Truth (black solid)
  - GPS-Aided ESKF Reference (Okabe-Ito green dotted)
  - GPS-Denied VIO-Only ESKF (Okabe-Ito vermilion dashed)
  - GPS-Denied VIO+AVL ESKF (Ours, Okabe-Ito blue solid)

Exports vector `.pdf` AND 600 DPI `.png` in outputs/figures/:
  1. fig1_bandung_trajectory (double-col, 7.16 x 3.55 in)
  2. fig2_handoff_error      (double-col, 7.16 x 3.55 in, with 3-way inset zoom!)
  3. fig3_regime_cdf         (single-col, 3.5 x 2.55 in)
  4. fig4_xfeat_vs_sift      (single-col, 3.5 x 2.40 in)
  5. fig5_youtube_timeline   (double-col, 7.16 x 3.20 in)
"""

from __future__ import annotations

import json
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import scienceplots  # noqa: F401
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

sys.path.insert(0, str(Path := __import__("pathlib").Path(__file__).resolve().parent.parent))
import config

OKABE = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E7781",
}


def setup_ieee_style() -> str:
    has_tex = shutil.which("pdflatex") is not None and shutil.which("dvipng") is not None
    style = ["science", "ieee"] if has_tex else ["science", "ieee", "no-latex"]
    plt.style.use(style)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.4,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.15,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
        }
    )
    print(f"[ieee_plots] Using matplotlib style={style}")
    return "+".join(style)


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_p = config.FIGURES_DIR / f"{stem}.pdf"
    png_p = config.FIGURES_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf")
    fig.savefig(png_p, format="png", dpi=600)
    plt.close(fig)
    print(f"[ieee_plots] Saved {pdf_p.name} & {png_p.name} (600 DPI)")


def add_scale_bar(ax: plt.Axes, x0: float, y0: float, length_m: float = 250.0, label: str = "250 m") -> None:
    tick = length_m * 0.075
    ax.plot([x0, x0 + length_m], [y0, y0], color="black", linewidth=2.1, zorder=15)
    ax.plot([x0, x0], [y0 - tick, y0 + tick], color="black", linewidth=1.2, zorder=15)
    ax.plot([x0 + length_m, x0 + length_m], [y0 - tick, y0 + tick], color="black", linewidth=1.2, zorder=15)
    ax.text(
        x0 + 0.5 * length_m, y0 + tick * 1.4, label,
        ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="black",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85), zorder=16,
    )


def add_north_arrow(ax: plt.Axes, x: float, y: float, length_m: float = 160.0) -> None:
    ax.annotate(
        "N", xy=(x, y + length_m), xytext=(x, y),
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="black",
        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3, mutation_scale=10),
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), zorder=16,
    )


def draw_cov_ellipse(ax: plt.Axes, mean_xy: np.ndarray, cov_xy: np.ndarray, n_std: float = 2.0, **kwargs) -> None:
    eigvals, eigvecs = np.linalg.eigh(cov_xy)
    eigvals = np.maximum(eigvals, 1e-4)
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    theta = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
    w, h = 2.0 * n_std * np.sqrt(eigvals)
    ax.add_patch(mpatches.Ellipse(xy=mean_xy, width=w, height=h, angle=theta, **kwargs))


def fig1_bandung_trajectory(sim_npz, landmarks: dict) -> None:
    gt_p = sim_npz["gt_p"]
    gps_p = sim_npz["gps_p"]
    vio_p = sim_npz["vio_p"]
    fus_p = sim_npz["fused_p"]
    fus_cov = sim_npz["fused_cov_xy"]

    all_e = np.concatenate([gt_p[:, 0], fus_p[:, 0], vio_p[:, 0], gps_p[:, 0]])
    all_n = np.concatenate([gt_p[:, 1], fus_p[:, 1], vio_p[:, 1], gps_p[:, 1]])
    e_min = float(min(all_e.min(), -680.0) - 260.0)
    e_max = float(max(all_e.max(), 260.0) + 260.0)
    n_min = float(min(all_n.min(), -1680.0) - 220.0)
    n_max = float(max(all_n.max(), 180.0) + 220.0)

    with rasterio.open(config.ORTHO_PATH) as src:
        e_left = src.transform.c - config.E0_UTM
        n_top = src.transform.f - config.N0_UTM
        gsd = abs(src.transform.a)
        c0 = int(np.clip((e_min - e_left) / gsd, 0, src.width - 10))
        c1 = int(np.clip((e_max - e_left) / gsd, c0 + 10, src.width))
        r0 = int(np.clip((n_top - n_max) / gsd, 0, src.height - 10))
        r1 = int(np.clip((n_top - n_min) / gsd, r0 + 10, src.height))
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        ds = max(1, int(max(c1 - c0, r1 - r0) / 1500))
        rgb = src.read(
            window=win,
            out_shape=(3, max(10, (r1 - r0) // ds), max(10, (c1 - c0) // ds)),
            resampling=rasterio.enums.Resampling.bilinear,
        )
        img = np.transpose(rgb, (1, 2, 0))
        img = np.clip(img.astype(np.float32) * 0.64 + 255.0 * 0.36, 0, 255).astype(np.uint8)
        ext = [e_left + c0 * gsd, e_left + c1 * gsd, n_top - r1 * gsd, n_top - r0 * gsd]

    fig, (ax, ax_z) = plt.subplots(1, 2, figsize=(7.16, 3.55), gridspec_kw={"width_ratios": [1.34, 1.0]})

    ax.imshow(img, extent=ext, origin="upper", aspect="equal")
    ax.plot(gt_p[:, 0], gt_p[:, 1], color=OKABE["black"], ls="-", lw=1.45, label="Ground Truth", zorder=5)
    ax.plot(gps_p[:, 0], gps_p[:, 1], color=OKABE["green"], ls=":", lw=1.35, label="GPS-Aided ESKF (Ref.)", zorder=6)
    ax.plot(vio_p[:, 0], vio_p[:, 1], color=OKABE["vermilion"], ls="--", lw=1.20, label="VIO-Only (GPS-Denied)", zorder=7)
    ax.plot(fus_p[:, 0], fus_p[:, 1], color=OKABE["blue"], ls="-", lw=1.35, label="VIO+AVL (GPS-Denied)", zorder=8)

    for idx in range(50, len(fus_p), 120):
        draw_cov_ellipse(
            ax, fus_p[idx, :2], fus_cov[idx], n_std=2.0,
            facecolor="none", edgecolor=OKABE["blue"], lw=0.72, alpha=0.82, zorder=8,
        )

    ax.scatter([gt_p[0, 0]], [gt_p[0, 1]], marker="^", s=34, c=OKABE["green"], edgecolors="k", lw=0.5, zorder=10, label="Start (Takeoff)")
    ax.scatter([gt_p[-1, 0]], [gt_p[-1, 1]], marker="s", s=26, c=OKABE["purple"], edgecolors="k", lw=0.5, zorder=10, label="End")

    lm_offsets = {
        "yogya_kepatihan": (22, -40, "left"),
        "the_kings": (-22, -26, "right"),
        "masjid_raya": (-22, 42, "right"),
        "alun_alun": (22, 34, "left"),
        "taman_tegallega": (22, -16, "left"),
    }
    short_names = {
        "yogya_kepatihan": "Yogya Kepatihan",
        "the_kings": "The Kings",
        "masjid_raya": "Masjid Raya",
        "alun_alun": "Alun-Alun",
        "taman_tegallega": "Tegallega",
    }
    for k, lm in landmarks.items():
        le, ln = float(lm["E_enu"]), float(lm["N_enu"])
        ax.scatter([le], [ln], marker="D", s=18, c=OKABE["yellow"], edgecolors="black", lw=0.55, zorder=9)
        dx, dy, ha = lm_offsets.get(k, (15, 15, "left"))
        ax.text(
            le + dx, ln + dy, short_names.get(k, k),
            fontsize=6.1, ha=ha, va="center", color="black",
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82), zorder=11,
        )

    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_xlabel("East ENU (m)")
    ax.set_ylabel("North ENU (m)")
    ax.set_title("(a) Bandung Corridor (UTM 48S, Origin: Masjid Raya)")
    add_scale_bar(ax, ext[0] + 90, ext[2] + 95, length_m=250.0, label="250 m")
    add_north_arrow(ax, ext[1] - 115, ext[3] - 290, length_m=150.0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="0.72", fontsize=5.8, handlelength=1.8)

    # Right panel: Zoom on Kepatihan–Alun-Alun handoff
    zx0, zx1, zy0, zy1 = -320.0, 180.0, -420.0, 120.0
    ax_z.imshow(img, extent=ext, origin="upper", aspect="equal")
    ax_z.plot(gt_p[:, 0], gt_p[:, 1], color=OKABE["black"], ls="-", lw=1.5, zorder=5)
    ax_z.plot(gps_p[:, 0], gps_p[:, 1], color=OKABE["green"], ls=":", lw=1.4, zorder=6)
    ax_z.plot(vio_p[:, 0], vio_p[:, 1], color=OKABE["vermilion"], ls="--", lw=1.25, zorder=7)
    ax_z.plot(fus_p[:, 0], fus_p[:, 1], color=OKABE["blue"], ls="-", lw=1.45, zorder=8)
    for idx in range(180, min(len(fus_p), 560), 45):
        draw_cov_ellipse(
            ax_z, fus_p[idx, :2], fus_cov[idx], n_std=2.0,
            facecolor=OKABE["sky"], edgecolor=OKABE["blue"], lw=0.65, alpha=0.16, zorder=4,
        )
    for k in ("yogya_kepatihan", "the_kings", "masjid_raya", "alun_alun"):
        if k in landmarks:
            le, ln = float(landmarks[k]["E_enu"]), float(landmarks[k]["N_enu"])
            ax_z.scatter([le], [ln], marker="D", s=22, c=OKABE["yellow"], edgecolors="black", lw=0.6, zorder=9)
            ax_z.text(le + 12, ln + 12, short_names[k], fontsize=6.4, color="black",
                      bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.84), zorder=11)
    ax_z.set_xlim(zx0, zx1)
    ax_z.set_ylim(zy0, zy1)
    ax_z.set_xlabel("East ENU (m)")
    ax_z.set_ylabel("North ENU (m)")
    ax_z.set_title("(b) Zoom: Kepatihan–Alun-Alun Handoff ($2\\sigma$ Ellipses)")
    add_scale_bar(ax_z, zx0 + 25, zy0 + 28, length_m=100.0, label="100 m")

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig1_bandung_trajectory")


def fig2_handoff_error(sim_npz, sim_events: dict) -> None:
    t = sim_npz["t"]
    gt_p = sim_npz["gt_p"]
    gps_p = sim_npz["gps_p"]
    vio_p = sim_npz["vio_p"]
    fus_p = sim_npz["fused_p"]
    fus_cov = sim_npz["fused_cov_xy"]
    agl = sim_npz["agl_true"]
    lidar_valid = sim_npz["lidar_valid"].astype(bool)

    err_gps = np.linalg.norm(gps_p[:, :2] - gt_p[:, :2], axis=1)
    err_vio = np.linalg.norm(vio_p[:, :2] - gt_p[:, :2], axis=1)
    err_fus = np.linalg.norm(fus_p[:, :2] - gt_p[:, :2], axis=1)
    sig2_fus = 2.0 * np.sqrt(np.maximum(0.0, np.maximum(fus_cov[:, 0, 0], fus_cov[:, 1, 1])))

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(7.16, 3.60), sharex=True, gridspec_kw={"height_ratios": [0.95, 1.35]})

    # Top panel: Altitude + handoff regimes
    ax_top.axvspan(3.0, 22.0, color=OKABE["green"], alpha=0.06, label="Low-VIO (<35 m)")
    ax_top.axvspan(52.0, 86.0, color=OKABE["purple"], alpha=0.08, label="Oblique 2.5D PnP")
    ax_top.plot(t, agl, color=OKABE["black"], lw=1.25, label="AGL Altitude (m)")
    ax_top.axhline(40.0, color=OKABE["vermilion"], ls="--", lw=1.0, label="LiDAR 40 m Cap (NaN)")
    ax_top.axhline(35.0, color=OKABE["orange"], ls=":", lw=0.95, label="OF 35 m Cutoff")
    ax_top.axvline(3.0, color=OKABE["gray"], ls="-.", lw=0.9, label="GPS Denied (t=3 s)")

    drop_idx = np.nonzero(~lidar_valid)[0]
    if drop_idx.size > 0:
        t_drop = float(t[drop_idx[0]])
        ax_top.annotate(
            f"LiDAR NaN\n(t={t_drop:.1f} s)",
            xy=(t_drop, 40.0), xytext=(t_drop - 12.5, 64.0),
            fontsize=6.3, ha="center",
            arrowprops=dict(arrowstyle="->", color=OKABE["vermilion"], lw=0.9),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=OKABE["vermilion"], lw=0.5),
        )
    ax_top.set_ylabel("Altitude AGL (m)")
    ax_top.set_ylim(0, 155)
    ax_top.grid(True, linestyle=":", linewidth=0.4, alpha=0.55)
    ax_top.legend(loc="upper left", ncol=3, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.90, edgecolor="0.75")
    ax_top.set_title("Altitude Handoff, 40 m LiDAR Dropout, and 3-Way Horizontal Positioning Error")

    # Bottom panel: 3-way horizontal error + ±2σ uncertainty envelope
    ax_bot.axvspan(52.0, 86.0, color=OKABE["purple"], alpha=0.07)
    ax_bot.fill_between(t, np.maximum(0.0, err_fus - sig2_fus), err_fus + sig2_fus, color=OKABE["sky"], alpha=0.18, label=r"VIO+AVL $\pm 2\sigma$ Env.")
    ax_bot.plot(t, err_vio, color=OKABE["vermilion"], ls="--", lw=1.25, label="VIO-Only (GPS-Denied)")
    ax_bot.plot(t, err_gps, color=OKABE["green"], ls=":", lw=1.30, label="GPS-Aided ESKF (Ref.)")
    ax_bot.plot(t, err_fus, color=OKABE["blue"], ls="-", lw=1.40, label="VIO+AVL (GPS-Denied)")
    ax_bot.axvline(3.0, color=OKABE["gray"], ls="-.", lw=0.9)

    evts = sim_events["events"]
    t_acc = [e["t"] for e in evts if e["accepted"]]
    t_rej = [e["t"] for e in evts if not e["accepted"]]
    if t_acc:
        ax_bot.scatter(t_acc, np.interp(t_acc, t, err_fus), marker="o", s=9, c=OKABE["green"], edgecolors="none", alpha=0.82, label="AVL Accepted", zorder=6)
    if t_rej:
        ax_bot.scatter(t_rej, np.interp(t_rej, t, err_fus), marker="x", s=13, c=OKABE["orange"], linewidths=0.85, label="AVL Rejected", zorder=7)

    ax_bot.set_xlabel("Mission Time (s)")
    ax_bot.set_ylabel("Horiz. Error (m)")
    ax_bot.set_xlim(0, float(t[-1]))
    ax_bot.set_ylim(0, max(18.0, float(np.max(err_vio)) * 1.12))
    ax_bot.grid(True, linestyle=":", linewidth=0.4, alpha=0.55)
    ax_bot.legend(loc="upper left", ncol=2, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.90, edgecolor="0.75")

    # Inset zoom: t=30..105 s, y=0..8 m comparing VIO+AVL directly against GPS-Aided!
    ax_ins = inset_axes(ax_bot, width="36%", height="42%", loc="upper center", bbox_to_anchor=(0.06, -0.14, 1.0, 1.0), bbox_transform=ax_bot.transAxes)
    m_z = t >= 30.0
    ax_ins.plot(t[m_z], err_gps[m_z], color=OKABE["green"], ls=":", lw=1.15, label="GPS-Aided")
    ax_ins.plot(t[m_z], err_fus[m_z], color=OKABE["blue"], ls="-", lw=1.20, label="VIO+AVL")
    ax_ins.set_xlim(30.0, float(t[-1]))
    ax_ins.set_ylim(0.0, max(6.0, float(np.percentile(err_fus[m_z], 95)) * 1.42))
    ax_ins.set_title("Zoom: VIO+AVL vs. GPS-Aided", fontsize=5.8, pad=2.5)
    ax_ins.tick_params(labelsize=5.5, length=2)
    ax_ins.grid(True, linestyle=":", linewidth=0.35, alpha=0.55)
    ax_ins.set_facecolor("#FFFFFF")

    fig.tight_layout(h_pad=0.55)
    save_fig(fig, "fig2_handoff_error")


def fig3_regime_cdf(sim_npz) -> None:
    gt_p = sim_npz["gt_p"]
    gps_p = sim_npz["gps_p"]
    vio_p = sim_npz["vio_p"]
    fus_p = sim_npz["fused_p"]
    gd = sim_npz["gps_denied"].astype(bool)
    regimes = np.array([str(r) for r in sim_npz["regime"]])

    fig, ax = plt.subplots(figsize=(3.5, 2.55))

    series = [
        ("GPS-Aided (Ref.)", gd, gps_p, OKABE["black"], ":"),
        ("Low-VIO (<35 m)", gd & (regimes == "low_vio"), fus_p, OKABE["green"], "-"),
        ("High-Nadir (AVL)", gd & (regimes == "high_nadir"), fus_p, OKABE["blue"], "-."),
        ("High-Oblique (PnP)", gd & (regimes == "high_oblique"), fus_p, OKABE["purple"], (0, (2, 1.2))),
    ]
    for label, mask, arr, col, ls in series:
        if not mask.any():
            continue
        e = np.sort(np.linalg.norm(arr[mask, :2] - gt_p[mask, :2], axis=1))
        y = np.arange(1, len(e) + 1) / len(e)
        p95 = float(np.percentile(e, 95))
        ax.plot(e, y, color=col, ls=ls, lw=1.25, label=f"{label} (P95={p95:.1f} m)")
        ax.scatter([p95], [0.95], marker="o", s=14, color=col, edgecolors="k", lw=0.4, zorder=6)

    ev = np.sort(np.linalg.norm(vio_p[gd, :2] - gt_p[gd, :2], axis=1))
    yv = np.arange(1, len(ev) + 1) / len(ev)
    p95v = float(np.percentile(ev, 95))
    ax.plot(ev, yv, color=OKABE["vermilion"], ls="--", lw=1.2, label=f"VIO-Only (P95={p95v:.1f} m)")

    xlim_hi = min(max(p95v * 1.15, 20.0), float(ev[-1]) * 1.05)
    ax.axhline(0.95, color=OKABE["gray"], ls=":", lw=0.7)
    ax.set_xlim(0, xlim_hi)
    ax.text(xlim_hi * 0.97, 0.962, "P95", fontsize=5.8, color=OKABE["gray"], ha="right", va="bottom")
    ax.set_xlabel("Horizontal Position Error (m)")
    ax.set_ylabel("Empirical CDF")
    ax.set_ylim(0, 1.03)
    ax.grid(True, linestyle=":", linewidth=0.4, alpha=0.6)
    ax.legend(loc="lower right", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.75")
    ax.set_title("3-Way & Regime Error CDF (GPS-Denied)")
    save_fig(fig, "fig3_regime_cdf")


def fig4_xfeat_vs_sift(xs_bench: dict) -> None:
    methods = xs_bench["methods"]
    labels = ["SIFT", "XFeat", r"XFeat$^{\star}$"]
    keys = ["sift", "xfeat", "xfeat_star"]
    colors = [OKABE["vermilion"], OKABE["blue"], OKABE["green"]]
    markers = ["s", "o", "^"]

    lats = [methods[k]["mean_latency_ms"] for k in keys]
    rmses = [methods[k]["rmse_m"] if methods[k]["rmse_m"] is not None else np.nan for k in keys]
    inls = [methods[k]["mean_inliers"] for k in keys]
    avails = [methods[k]["availability_pct"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.40))
    ann_offsets = {
        "SIFT": (0, -14, "center", "top"),
        "XFeat": (0, -14, "center", "top"),
        r"XFeat$^{\star}$": (0, 10, "center", "bottom"),
    }
    for lab, lat, rmse, col, mk, av in zip(labels, lats, rmses, colors, markers, avails):
        if np.isfinite(rmse):
            ax1.scatter([lat], [rmse], s=50, color=col, marker=mk, edgecolors="k", lw=0.5, zorder=5)
            ox, oy, ha, va = ann_offsets.get(lab, (0, 8, "center", "bottom"))
            ax1.annotate(f"{lab}\n({av:.0f}%)", (lat, rmse), xytext=(ox, oy), textcoords="offset points", fontsize=5.8, ha=ha, va=va)
    ax1.set_xlabel("Latency (ms)")
    ax1.set_ylabel("RMSE (m)")
    ax1.set_xlim(min(lats) * 0.55, max(lats) * 1.25)
    ax1.set_ylim(0.55, max(1.42, float(np.nanmax(rmses)) * 1.38))
    ax1.grid(True, linestyle=":", linewidth=0.4, alpha=0.6)
    ax1.set_title("(a) Speed vs. Accuracy")

    x = np.arange(len(labels))
    hatches = ["///", "", "..."]
    bars = ax2.bar(x, inls, width=0.58, color=colors, edgecolor="black", linewidth=0.6)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    for xi, val in zip(x, inls):
        ax2.text(xi, val + max(inls) * 0.03, f"{val:.0f}", ha="center", va="bottom", fontsize=6.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylabel("Mean Inliers")
    ax2.set_ylim(0, max(inls) * 1.28)
    ax2.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
    ax2.set_title("(b) Inlier Count")

    fig.tight_layout(w_pad=0.9)
    save_fig(fig, "fig4_xfeat_vs_sift")


def fig5_youtube_timeline(yt_data: dict) -> None:
    frames = yt_data.get("frames", [])
    failures = yt_data.get("failure_windows", [])
    t = np.array([f["t"] for f in frames], dtype=np.float64)
    inliers = np.array([f["n_inliers"] if f["valid"] else 0 for f in frames], dtype=np.float64)
    valid = np.array([bool(f["valid"]) for f in frames])
    lm_err = np.array([f["landmark_err_m"] if (f["valid"] and f.get("landmark_err_m") is not None) else np.nan for f in frames], dtype=np.float64)
    modes = [f.get("mode", "") for f in frames]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.16, 3.20), sharex=True, gridspec_kw={"height_ratios": [1.1, 0.9]})
    for i, fw in enumerate(failures):
        lbl = "Failure Window (Haze/Occ.)" if i == 0 else None
        ax1.axvspan(fw["start_s"], fw["end_s"], color=OKABE["vermilion"], alpha=0.14, label=lbl, zorder=1)
        ax2.axvspan(fw["start_s"], fw["end_s"], color=OKABE["vermilion"], alpha=0.14, zorder=1)

    nadir_m = valid & np.array(["nadir" in m for m in modes])
    obliq_m = valid & np.array(["oblique" in m for m in modes])
    ax1.bar(t[nadir_m], inliers[nadir_m], width=1.6, color=OKABE["blue"], alpha=0.88, label="Nadir XFeat+LG Inliers", zorder=3)
    ax1.bar(t[obliq_m], inliers[obliq_m], width=1.6, color=OKABE["green"], alpha=0.88, label="Oblique 2.5D PnP Inliers", zorder=3)
    ax1.axhline(12.0, color=OKABE["black"], ls="--", lw=0.8, label="Min Inlier Gate (12)")
    ax1.set_ylabel("Verified Inliers")
    ax1.set_ylim(0, max(35.0, float(np.max(inliers)) * 1.25))
    ax1.grid(True, axis="y", linestyle=":", linewidth=0.4, alpha=0.6)
    ax1.legend(loc="upper right", ncol=4, fontsize=5.9, frameon=True, facecolor="white", framealpha=0.90, edgecolor="0.75")
    ax1.set_title("Real YouTube Clip (lUM1ZNByNR8) — NO IMU / VIDEO-ONLY Localization Timeline")

    for seg in config.VIDEO_SEGMENTS:
        ax1.axvline(seg["start_s"], color=OKABE["gray"], ls=":", lw=0.6, alpha=0.6)
        ax2.axvline(seg["start_s"], color=OKABE["gray"], ls=":", lw=0.6, alpha=0.6)

    fin = np.isfinite(lm_err)
    if fin.any():
        ax2.plot(t[fin], lm_err[fin], marker="o", ms=2.6, lw=0.9, color=OKABE["blue"], label="Nearest Landmark Dist. (m)")
    ax2.set_ylabel("Landmark Dist. (m)")
    ax2.set_xlabel("YouTube Video Time (s)")
    ax2.set_xlim(0, 300)
    ymax_lm = min(780.0, max(200.0, float(np.nanmax(lm_err[fin])) * 1.26)) if fin.any() else 200.0
    ax2.set_ylim(0, ymax_lm)
    ax2.grid(True, linestyle=":", linewidth=0.4, alpha=0.6)

    short_seg = {
        "oblique_ascent": "Oblique Asc.",
        "nadir_kepatihan_1": "Nadir Kep. 1",
        "oblique_alun_minaret": "Alun/Min.",
        "nadir_kepatihan_2": "Nadir Kep. 2",
        "gimbal_tilt_transition": "Tilt",
        "oblique_tegallega_high": "Tegallega (Haze)",
    }
    for seg in config.VIDEO_SEGMENTS:
        xc = 0.5 * (seg["start_s"] + seg["end_s"])
        ax2.text(
            xc, ax2.get_ylim()[1] * 0.94, short_seg.get(seg["name"], seg["name"]),
            ha="center", va="top", fontsize=5.8, color="0.2",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.75),
        )
    ax2.legend(loc="lower left", fontsize=6.1, frameon=True, facecolor="white", framealpha=0.90, edgecolor="0.75")

    fig.tight_layout(h_pad=0.55)
    save_fig(fig, "fig5_youtube_timeline")


def main() -> None:
    setup_ieee_style()
    sim_npz = np.load(config.OUTPUTS_DIR / "sim_run_log.npz", allow_pickle=True)
    sim_events = json.loads((config.OUTPUTS_DIR / "sim_events.json").read_text())
    xs_bench = json.loads((config.OUTPUTS_DIR / "xfeat_vs_sift_bench.json").read_text())
    yt_data = json.loads((config.OUTPUTS_DIR / "youtube_localization.json").read_text())
    landmarks = json.loads(config.LANDMARKS_JSON_PATH.read_text())["landmarks"]

    fig1_bandung_trajectory(sim_npz, landmarks)
    fig2_handoff_error(sim_npz, sim_events)
    fig3_regime_cdf(sim_npz)
    fig4_xfeat_vs_sift(xs_bench)
    fig5_youtube_timeline(yt_data)
    print("[ieee_plots] All 5 upgraded IEEE figures generated (PDF + 600 DPI PNG).")


if __name__ == "__main__":
    main()
