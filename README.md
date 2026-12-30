<div align="center">

# 🛰️ Bandung VIO + Satellite AVL Proof-of-Concept

**GPS-Denied UAV Visual-Inertial Odometry fused with Multi-View Satellite Aerial Visual Localization**  
*6-DoF Closed-Loop Simulation • Real Bandung Drone Footage • 15-State ESKF • XFeat & DINOv2 2.5D PnP • IEEE Publication Suite*

[![CI](https://github.com/KindlyGentleman/bandung-vio-avl-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/KindlyGentleman/bandung-vio-avl-poc/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-009E73.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/github/v/release/KindlyGentleman/bandung-vio-avl-poc?color=0072B2)](https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/tag/v1.0.0)
[![PyTorch](https://img.shields.io/badge/PyTorch-XFeat%20%7C%20DINOv2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![IEEE Figures](https://img.shields.io/badge/Figures-SciencePlots%20IEEE%20600%20DPI-D55E00)](outputs/figures/)

[**▶ Watch Full HD Demo (Release v1.0.0)**](https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/tag/v1.0.0) ·
[**🚀 Quickstart**](#-quickstart-3-steps-for-anyone) ·
[**📊 Benchmarks**](#-verified-benchmark-results) ·
[**📈 IEEE Figures**](#-ieee-publication-figure-gallery) ·
[**🏗 Architecture**](#-system-architecture)

</div>

---

## 🎬 Live Showcase

<p align="center">
  <img src="docs/assets/showcase_preview.gif" alt="Bandung VIO + Satellite AVL Live Preview" width="90%">
</p>

<p align="center">
  <strong>Full 30 FPS HD videos (zero-fluff, map-hero IEEE style) are attached to <a href="https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/tag/v1.0.0">Release v1.0.0</a>:</strong><br>
  <a href="https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/download/v1.0.0/bandung_vio_avl_poc.mp4"><strong>⬇ Landscape 1920×1080 MP4 (69.5 s, 39 MB)</strong></a>
  &nbsp;•&nbsp;
  <a href="https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/download/v1.0.0/bandung_vio_avl_poc_ig_story.mp4"><strong>⬇ Instagram Story 1080×1920 MP4 (56.9 s, 31 MB)</strong></a>
</p>

<table>
  <tr>
    <th align="center">Closed-Loop Sim (−48° Oblique 2.5D RC)</th>
    <th align="center">Real Bandung Drone (Masjid Raya −45°)</th>
    <th align="center">9:16 IG Story Layout</th>
  </tr>
  <tr>
    <td align="center" width="38%">
      <img src="docs/assets/showcase_16x9_sim.png" alt="Closed-loop 6-DoF simulation frame">
      <br><sub><code>XFeat: 0.57 m</code> vs. <code>VIO-Only: 13.4 m</code> (<code>RMSE 40.7 m</code>) · <code>236 inl</code></sub>
    </td>
    <td align="center" width="38%">
      <img src="docs/assets/showcase_16x9_real.png" alt="Real Bandung drone Masjid Raya oblique frame">
      <br><sub>Cyan XFeat lines pin the exact Masjid Raya domes · <code>−45° FOV</code></sub>
    </td>
    <td align="center" width="24%">
      <img src="docs/assets/showcase_ig_story.png" alt="Instagram Story 9:16 IEEE layout" width="200">
      <br><sub>Minimalist 9:16 safe-zone IEEE layout</sub>
    </td>
  </tr>
</table>

### What This Project Demonstrates
- **Zero-GPS Recovery over Real Satellite Imagery:** A 15-state Error-State Kalman Filter (**ESKF**) runs **3 parallel estimators** (`GPS-Aided Ref.`, `VIO-Only`, and `VIO+AVL XFeat`) over a haze-matched 2.5D Bandung corridor (`EPSG:32748`, `0.2964 m/px`).
- **LiDAR Dropout Handoff (`> 40 m`):** Strict downward 1D LiDAR `NaN` cap above 40 m (783 `NaN` samples) seamlessly hands off altitude to a bias-anchored barometer for GSD scaling and triggers nadir/oblique Satellite AVL.
- **Nadir + Oblique 2.5D Localization:**
  - *Nadir (`−90°`):* Pre-aligned ortho window cropping, ESKF attitude rectification, `XFeat / XFeat* + LighterGlue`, `USAC_MAGSAC` homography.
  - *Oblique (`−45° / −55°`):* **DINOv2 ViT-S/14 + GeM** coarse retrieval → `XFeat-LighterGlue` fine matching → 2.5D DSM raycast 3D lifting → `solvePnPRansac` + LM + **2.5D Render-and-Compare** refinement.
- **Real Dual-Video Bandung Benchmark:** Evaluates **6 continuous uncut scenes** spanning **two real YouTube drone videos** (`lUM1ZNByNR8`: Jl. Kepatihan, Masjid Raya, Alun-Alun; `f6CnHROjsK4`: Gedung Sate, Lapang Gasibu, Pasupati Bridge) with live ORB keypoints, moving VIO optical-flow arrows, and cross-panel cyan XFeat match lines.
- **Honest Real Execution Only:** Zero hardcoded metrics or fabricated trajectories. Real-video IMU/GPS telemetry is explicitly derived via inverse quadrotor differential flatness from each scene's localized path and clearly labeled **`Mockup IMU (200 Hz)`** / **`GPS: DENIED (Mockup Ref.)`**.

---

## 📊 Verified Benchmark Results

All metrics below come directly from real execution logs ([`outputs/benchmark_report.md`](outputs/benchmark_report.md), [`outputs/metrics_summary.json`](outputs/metrics_summary.json), [`outputs/tables/benchmark_table.tex`](outputs/tables/benchmark_table.tex), [`outputs/real_scenes_xfeat_eskf.json`](outputs/real_scenes_xfeat_eskf.json)).

### 1. Closed-Loop 6-DoF Bandung Simulation (`101.9 s` GPS-Denied, `2281.9 m` Flight)

| Estimator | XY RMSE (m) | 3D ATE (m) | RPE 1 s (m) | P95 XY (m) | Max XY (m) |
|---|---:|---:|---:|---:|---:|
| GPS-Aided ESKF *(1 Hz GNSS Ref.)* | 0.75 | 1.26 | 0.50 | 1.20 | 1.55 |
| VIO-Only ESKF *(GPS-Denied)* | 39.58 | 39.58 | 14.01 | 95.33 | 142.23 |
| **VIO+AVL XFeat ESKF *(GPS-Denied)*** | **0.51** | **0.73** | **0.37** | **1.14** | **1.96** |

- **98.7% horizontal drift reduction** vs. VIO-Only (`98.2%` 3D), **0.24 m better** than 1 Hz GNSS reference.
- **99.5% AVL availability** (`197/198` accepted: `109` nadir, `88` oblique), **0.0% false gate rejects** across **783 LiDAR `NaN` samples** above 40 m.

### 2. Coarse Retrieval & Nadir Matcher Comparison

| Benchmark | Metric | Value |
|---|---|---:|
| DINOv2 ViT-S/14 + GeM *(456 views)* | Recall@1 / Recall@5 (`180 m` radius) | **94.4%** / **100.0%** |
| Oblique 2.5D PnP (`LighterGlue`) | Availability / XY RMSE / 3D RMSE | **100.0%** / `0.493 m` / `0.554 m` |
| OpenCV SIFT *(nadir)* | Avail / Latency / Inliers / RMSE | `92.9%` / `43.3 ms` / `57.7` / `0.931 m` |
| **XFeat sparse *(nadir)*** | Avail / Latency / Inliers / RMSE | **`96.4%`** / `67.3 ms` / **`72.7`** / `0.940 m` |
| XFeat* semi-dense *(nadir)* | Avail / Latency / Inliers / RMSE | `82.1%` / `66.9 ms` / **`73.1`** / `1.048 m` |

### 3. Real Bandung YouTube Videos — 6 Uncut Scenes (3-Way ESKF with Mockup 200 Hz IMU)

> **Note:** Real YouTube footage has no onboard IMU or RTK log. A motion-derived `200 Hz` Mockup IMU + `1 Hz` Mockup GPS (via inverse quadrotor differential flatness from the Huber-IRLS localized path) drives 3 parallel 15-state ESKFs for consistent side-by-side comparison.

| Scene *(Source Video)* | Avail. (Frames) | Mean Inliers | AVL Gate | GPS *(Mockup)* | **XFeat *(No GPS)*** | VIO-Only |
|---|---:|---:|---:|---:|---:|---:|
| Jl. Kepatihan −90° *(`lUM1ZNByNR8`)* | **100.0%** (`23/23`) | 44.7 | `20/20` | 0.36 m | **1.51 m** | 5.01 m |
| Masjid Raya −45° *(`lUM1ZNByNR8`)* | 56.5% (`13/23`) | 50.8 | `11/12` | 0.49 m | **4.10 m** | 3.46 m |
| Alun-Alun −55° *(`lUM1ZNByNR8`)* | 79.2% (`19/24`) | 37.4 | `15/16` | 0.42 m | **4.46 m** | 5.53 m |
| Gedung Sate −90° *(`f6CnHROjsK4`)* | **100.0%** (`12/12`) | 73.1 | `9/9` | 0.29 m | **0.47 m** | 0.51 m |
| Lapang Gasibu −45° *(`f6CnHROjsK4`)* | 84.2% (`16/19`) | 72.6 | `6/13` | 0.67 m | **3.89 m** | 3.02 m |
| Pasupati Pylon −45° *(`f6CnHROjsK4`)* | 61.1% (`11/18`) | 37.1 | `6/9` | 0.64 m | **2.95 m** | 1.73 m |

*(Over short `4–8 s` real-video oblique clips, consumer IMU+VO drifts only `1.7–3.5 m` while single-frame cross-domain oblique PnP has `10–17 m` horizontal scatter; over the `101.9 s` GPS-denied flight, XFeat holds `0.51 m` vs. `39.58 m` drift.)*

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A["Satellite GeoTIFF + DEM/DSM\n(EPSG:32748, 0.2964 m/px)"] --> B["2.5D Textured Renderer\n& Oblique View DB"]
    C["6-DoF Quadrotor Sim\n(240 Hz RK4, LiDAR ≤40 m)"] --> D["Dual Cameras + 200 Hz IMU\n+ Baro + Optical Flow"]
    E["Real Bandung Drone Videos\n(lUM1ZNByNR8 & f6CnHROjsK4)"] --> F["Motion-Derived Mockup\n200 Hz IMU + 1 Hz GPS"]
    D --> G["15-State ESKF\n(GPS / VIO-Only / VIO+AVL)"]
    F --> G
    B --> H["Nadir: XFeat + MAGSAC\nOblique: DINOv2 → LG → 2.5D PnP + RC"]
    H -->|"95% χ² Mahalanobis Gate"| G
    G --> I["IEEE Figures, LaTeX Table,\nTUM Logs & 16:9 / 9:16 Videos"]
```

---

## 📈 IEEE Publication Figure Gallery

Vector **`.pdf`** and **600 DPI `.png`** figures generated with [`SciencePlots`](https://github.com/garrettj403/SciencePlots) (`ieee` style, Okabe-Ito colorblind-safe palette) are stored in [`outputs/figures/`](outputs/figures/), alongside [`outputs/tables/benchmark_table.tex`](outputs/tables/benchmark_table.tex).

| Fig. 1 — Bandung Trajectory & 2σ Covariance ([PDF](outputs/figures/fig1_bandung_trajectory.pdf)) | Fig. 2 — 40 m LiDAR Handoff & Error ([PDF](outputs/figures/fig2_handoff_error.pdf)) |
|---|---|
| ![Fig 1 Bandung Trajectory](outputs/figures/fig1_bandung_trajectory.png) | ![Fig 2 LiDAR Handoff Error](outputs/figures/fig2_handoff_error.png) |

| Fig. 3 — Error CDF by Regime ([PDF](outputs/figures/fig3_regime_cdf.pdf)) | Fig. 4 — XFeat vs. OpenCV SIFT ([PDF](outputs/figures/fig4_xfeat_vs_sift.pdf)) | Fig. 5 — YouTube Timeline ([PDF](outputs/figures/fig5_youtube_timeline.pdf)) |
|---|---|---|
| ![Fig 3 Regime CDF](outputs/figures/fig3_regime_cdf.png) | ![Fig 4 XFeat vs SIFT](outputs/figures/fig4_xfeat_vs_sift.png) | ![Fig 5 YouTube Timeline](outputs/figures/fig5_youtube_timeline.png) |

<details>
<summary><strong>Click to view 6-Scene Dual-Video Trajectory & XFeat Inlier Audit</strong></summary>
<p align="center">
  <img src="outputs/dual_video_xfeat_verify.png" alt="Dual-video 6-scene XFeat verification mosaic" width="95%">
</p>
</details>

---

## 🚀 Quickstart (3 Steps for Anyone)

Works on **Linux, macOS, and Windows** with **Python 3.10+** (CPU-only works out of the box — no GPU required!).

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/KindlyGentleman/bandung-vio-avl-poc.git
cd bandung-vio-avl-poc

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell)
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip (smaller CPU-only PyTorch download):**
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before `pip install -r requirements.txt`.  
> `ffmpeg` / `ffprobe` are bundled automatically via `static-ffmpeg` — no system install needed.

### 3. Run the Unified CLI (`run.py`)

```bash
# Instant smoke test (no downloads needed, ~2 seconds)
python run.py test --quick

# Download satellite tiles, DEM/DSM, OSM buildings & Bandung drone clips
python run.py setup

# Run closed-loop 6-DoF GPS-denied sim (XFeat + 2.5D Render-and-Compare)
python run.py sim --mode match_video --avl_hz 2.5

# Run real dual-video localization + 3-way ESKF
python run.py video

# Regenerate IEEE metrics, LaTeX table & 600 DPI PDF/PNG figures
python run.py eval

# Render both 1920×1080 landscape & 1080×1920 IG Story MP4s
python run.py render --format all
```

Or run the entire pipeline in one command:

```bash
python run.py all
```

---

## 🧰 CLI Reference

| Command | Description | Key Flags |
|---|---|---|
| `python run.py setup` | Fetch Esri ortho, Copernicus DEM, OSM buildings & YouTube clips | `--skip-video`, `--video-path FILE`, `--skip-gasibu` |
| `python run.py sim` | Run 240 Hz RK4 quadrotor sim & render onboard camera frames | `--mode {match_video,clean}`, `--avl_hz 2.5` |
| `python run.py video` | Localize 6 real Bandung drone scenes & run 3-way ESKF | `--resmooth-json`, `--single-video` |
| `python run.py eval` | Export `metrics_summary.json`, `.tum`, `.tex` & `fig1..5` | — |
| `python run.py render` | Encode zero-fluff IEEE showcase videos (H.264, 30 FPS) | `--format {all,landscape,story}` |
| `python run.py test` | Run verification suite across Phases 1–4 | `--quick` (no dataset needed) |

*(Note: raw GeoTIFFs, YouTube MP4s, and cached DINOv2/XFeat weights are excluded from git and downloaded automatically on first run into `./data/` and `./.cache/`.)*

---

## 📁 Project Structure

```text
bandung-vio-avl-poc/
├── run.py                    # Unified beginner-friendly CLI
├── config.py                 # Coordinate frames (EPSG:32748/ENU), paths & binary finder
├── data_pipeline/            # Ortho tiles, DEM/DSM extrusion, OSM & YouTube fetchers
├── sim/                      # 6-DoF quadrotor, sensors (40 m LiDAR cap), 2.5D renderer
├── navigation/               # 15-state ESKF, XFeat nadir, DINOv2 2.5D PnP, mockup IMU
├── video_eval/               # Dual-video XFeat+ESKF & offline YouTube localization
├── eval/                     # IEEE metrics, TUM export & LaTeX table generator
├── viz/                      # SciencePlots IEEE figures + 16:9 & 9:16 video renderers
├── tests/                    # Phase 1–4 verification tests
├── data/                     # Small landmark/segment manifests (large rasters gitignored)
├── outputs/                  # Metrics, TUM files, IEEE figures & LaTeX table
└── docs/assets/              # Lightweight README GIF & showcase stills
```

---

## 📎 Citation

If this repository helps your research or engineering project, please cite it using [`CITATION.cff`](CITATION.cff) or the BibTeX entry below:

```bibtex
@software{kamal2026bandung_vio_avl,
  author  = {Muhammad Kamal},
  title   = {Bandung VIO + Satellite AVL Proof-of-Concept},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/KindlyGentleman/bandung-vio-avl-poc},
  license = {MIT}
}
```

## 📜 License & Acknowledgements

Released under the **[MIT License](LICENSE)**.  
Powered by [XFeat (`verlab/accelerated_features`)](https://github.com/verlab/accelerated_features), [DINOv2 (`facebookresearch/dinov2`)](https://github.com/facebookresearch/dinov2), [SciencePlots](https://github.com/garrettj403/SciencePlots), Esri World Imagery, Copernicus GLO-30 DEM, and OpenStreetMap.
