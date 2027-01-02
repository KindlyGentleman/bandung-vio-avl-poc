<div align="center">

# Bandung VIO + Satellite AVL Proof-of-Concept

GPS-denied UAV localization using Visual-Inertial Odometry (VIO) and multi-view satellite matching (AVL).  
Includes a 6-DoF Bandung simulation, tests on two real drone videos, a 15-state ESKF, and IEEE figures.

[![CI](https://github.com/KindlyGentleman/bandung-vio-avl-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/KindlyGentleman/bandung-vio-avl-poc/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-009E73.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/github/v/release/KindlyGentleman/bandung-vio-avl-poc?color=0072B2)](https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/tag/v1.0.0)
[![PyTorch](https://img.shields.io/badge/PyTorch-XFeat%20%7C%20DINOv2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)

[Demo](#demo) | [Quickstart](#quickstart) | [How It Works](#how-it-works) | [Results](#results) | [Figures](#figures)

</div>

---

## Demo

<p align="center">
  <img src="docs/assets/showcase_preview.gif" alt="Bandung VIO and Satellite AVL demo preview" width="90%">
</p>

Full 30 FPS videos are available on [Release v1.0.0](https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/tag/v1.0.0):

- [Landscape MP4, 1920x1080, 69.5 s, 39 MB](https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/download/v1.0.0/bandung_vio_avl_poc.mp4)
- [Vertical MP4 (9:16 story layout), 1080x1920, 56.9 s, 31 MB](https://github.com/KindlyGentleman/bandung-vio-avl-poc/releases/download/v1.0.0/bandung_vio_avl_poc_ig_story.mp4)

<table>
  <tr>
    <th align="center">Simulation (-48 deg oblique)</th>
    <th align="center">Real drone video (Masjid Raya, -45 deg)</th>
    <th align="center">Vertical 9:16 layout</th>
  </tr>
  <tr>
    <td align="center" width="38%">
      <img src="docs/assets/showcase_16x9_sim.png" alt="Closed-loop 6-DoF simulation frame">
      <br><sub>XFeat: 0.57 m vs. VIO-only: 13.4 m (40.7 m RMSE) | 236 inliers</sub>
    </td>
    <td align="center" width="38%">
      <img src="docs/assets/showcase_16x9_real.png" alt="Real Bandung drone frame over Masjid Raya">
      <br><sub>Cyan lines match Masjid Raya domes to the satellite map | -45 deg FOV</sub>
    </td>
    <td align="center" width="24%">
      <img src="docs/assets/showcase_ig_story.png" alt="Vertical 9:16 layout" width="200">
      <br><sub>9:16 story format with safe margins</sub>
    </td>
  </tr>
</table>

---

## Quickstart

This project runs on Linux, macOS, and Windows with Python 3.10 or newer. No GPU is required.

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/KindlyGentleman/bandung-vio-avl-poc.git
cd bandung-vio-avl-poc

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows (PowerShell)
```

### 2. Install packages

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Optional: to download a smaller CPU-only PyTorch wheel, install PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`ffmpeg` and `ffprobe` are included through `static-ffmpeg`. You do not need to install them separately.

### 3. Run the pipeline

```bash
python run.py test --quick                  # Fast smoke test (no downloads, ~2 s)
python run.py setup                         # Download ortho map, DEM/DSM, OSM, and videos
python run.py sim --mode match_video        # Run 6-DoF GPS-denied simulation
python run.py video                         # Run localization on real drone videos
python run.py eval                          # Generate metrics, LaTeX table, and figures
python run.py render --format all           # Render 16:9 and 9:16 MP4 videos
```

To run every step in order:

```bash
python run.py all
```

### Command reference

| Command | Function | Useful flags |
|---|---|---|
| `python run.py setup` | Download Esri ortho tiles, Copernicus DEM, OSM buildings, and YouTube clips | `--skip-video`, `--video-path FILE`, `--skip-gasibu` |
| `python run.py sim` | Run 240 Hz RK4 quadrotor simulation and render onboard frames | `--mode {match_video,clean}`, `--avl_hz 2.5` |
| `python run.py video` | Localize 6 real Bandung drone scenes and run the 3-way ESKF | `--resmooth-json`, `--single-video` |
| `python run.py eval` | Export `metrics_summary.json`, `.tum`, `.tex`, and figures 1-5 | - |
| `python run.py render` | Encode H.264 30 FPS demo videos | `--format {all,landscape,story}` |
| `python run.py test` | Run Phase 1-4 verification scripts | `--quick` |

Large GeoTIFFs, downloaded videos, and model caches are excluded from git. They are saved in `./data/` and `./.cache/` when you run `setup`.

---

## How It Works

- **Three parallel ESKF estimators:** A 15-state Error-State Kalman Filter compares `GPS-Aided` (reference), `VIO-Only` (GPS-denied baseline), and `VIO+AVL` (GPS-denied with XFeat satellite matching) over Bandung (`EPSG:32748`, `0.2964 m/px`).
- **LiDAR handoff above 40 m:** The downward 1D LiDAR outputs `NaN` above 40 m. Above that height, the estimator switches altitude control to a bias-anchored barometer for ground-sample-distance (GSD) scaling.
- **Nadir and oblique matching:**
  - Nadir (`-90 deg`): Crop ortho search window, rectify query using ESKF attitude, match with `XFeat / XFeat* + LighterGlue`, estimate pose with `USAC_MAGSAC` homography.
  - Oblique (`-45 deg` / `-55 deg`): Retrieve coarse views with DINOv2 ViT-S/14 + GeM, match with `XFeat-LighterGlue`, lift pixels to 3D with the DSM, solve `solvePnPRansac` + LM, and refine with 2.5D render-and-compare.
- **Real video evaluation:** Tests 6 uncut scenes from two YouTube drone videos (`lUM1ZNByNR8` and `f6CnHROjsK4`). Real videos do not include IMU or RTK logs, so the code derives 200 Hz mockup IMU and 1 Hz mockup GPS data from each scene trajectory for side-by-side ESKF comparison. The video overlay labels this as mockup telemetry.

### Architecture

```mermaid
flowchart LR
    A["Satellite GeoTIFF + DEM/DSM\n(EPSG:32748, 0.2964 m/px)"] --> B["2.5D Renderer\nand Oblique View DB"]
    C["6-DoF Quadrotor Sim\n(240 Hz RK4, LiDAR <= 40 m)"] --> D["Dual Cameras, 200 Hz IMU,\nBarometer, Optical Flow"]
    E["Real Bandung Drone Videos\n(lUM1ZNByNR8 and f6CnHROjsK4)"] --> F["Motion-Derived Mockup\n200 Hz IMU + 1 Hz GPS"]
    D --> G["15-State ESKF\n(GPS / VIO-Only / VIO+AVL)"]
    F --> G
    B --> H["Nadir: XFeat + MAGSAC\nOblique: DINOv2 -> LG -> 2.5D PnP + RC"]
    H -->|"95% chi-squared gate"| G
    G --> I["IEEE Figures, LaTeX Table,\nTUM Logs, 16:9 and 9:16 MP4"]
```

---

## Results

All values are computed directly from program logs: [`outputs/benchmark_report.md`](outputs/benchmark_report.md), [`outputs/metrics_summary.json`](outputs/metrics_summary.json), [`outputs/tables/benchmark_table.tex`](outputs/tables/benchmark_table.tex), and [`outputs/real_scenes_xfeat_eskf.json`](outputs/real_scenes_xfeat_eskf.json).

### Closed-loop 6-DoF simulation (101.9 s GPS-denied, 2281.9 m path)

| Estimator | XY RMSE (m) | 3D ATE (m) | RPE 1 s (m) | P95 XY (m) | Max XY (m) |
|---|---:|---:|---:|---:|---:|
| GPS-Aided ESKF (1 Hz GNSS ref.) | 0.75 | 1.26 | 0.50 | 1.20 | 1.55 |
| VIO-Only ESKF (GPS-denied) | 39.58 | 39.58 | 14.01 | 95.33 | 142.23 |
| **VIO+AVL XFeat ESKF (GPS-denied)** | **0.51** | **0.73** | **0.37** | **1.14** | **1.96** |

- Drift reduction vs. VIO-Only: **98.7%** horizontal (98.2% 3D).
- AVL availability: **99.5%** (197/198 accepted: 109 nadir, 88 oblique; 0.0% gate rejects).
- LiDAR `NaN` samples above 40 m: **783** (no estimator instability).

### Retrieval and nadir matcher comparison

| Test | Metric | Result |
|---|---|---|
| DINOv2 ViT-S/14 + GeM (456 views) | Recall@1 / Recall@5 (180 m radius) | **94.4%** / **100.0%** |
| Oblique 2.5D PnP (LighterGlue) | Availability / XY RMSE / 3D RMSE | **100.0%** / 0.493 m / 0.554 m |
| OpenCV SIFT (nadir) | Avail / Latency / Mean inliers / RMSE | 92.9% / 43.3 ms / 57.7 / 0.931 m |
| **XFeat sparse (nadir)** | Avail / Latency / Mean inliers / RMSE | **96.4%** / 67.3 ms / **72.7** / 0.940 m |
| XFeat* semi-dense (nadir) | Avail / Latency / Mean inliers / RMSE | 82.1% / 66.9 ms / **73.1** / 1.048 m |

### Real Bandung drone videos (6 uncut scenes, 3-way ESKF)

Note: IMU (200 Hz) and GPS (1 Hz) are motion-derived mockup signals computed from each scene trajectory.

| Scene (Video ID) | Avail (Frames) | Mean Inliers | AVL Gate | GPS Mockup (m) | XFeat No GPS (m) | VIO-Only (m) |
|---|---:|---:|---:|---:|---:|---:|
| Jl. Kepatihan, -90 deg (`lUM1ZNByNR8`) | 100.0% (23/23) | 44.7 | 20/20 | 0.36 | **1.51** | 5.01 |
| Masjid Raya, -45 deg (`lUM1ZNByNR8`) | 56.5% (13/23) | 50.8 | 11/12 | 0.49 | **4.10** | 3.46 |
| Alun-Alun, -55 deg (`lUM1ZNByNR8`) | 79.2% (19/24) | 37.4 | 15/16 | 0.42 | **4.46** | 5.53 |
| Gedung Sate, -90 deg (`f6CnHROjsK4`) | 100.0% (12/12) | 73.1 | 9/9 | 0.29 | **0.47** | 0.51 |
| Lapang Gasibu, -45 deg (`f6CnHROjsK4`) | 84.2% (16/19) | 72.6 | 6/13 | 0.67 | **3.89** | 3.02 |
| Pasupati Pylon, -45 deg (`f6CnHROjsK4`) | 61.1% (11/18) | 37.1 | 6/9 | 0.64 | **2.95** | 1.73 |

Over short 4-8 s oblique video clips, IMU + VO drift is only 1.7-3.5 m, while single-frame oblique PnP has 10-17 m scatter. Over the full 101.9 s GPS-denied simulation, XFeat keeps error at 0.51 m compared with 39.58 m for VIO-only.

---

## Figures

Vector `.pdf` and 600 DPI `.png` files are in [`outputs/figures/`](outputs/figures/). The LaTeX table is in [`outputs/tables/benchmark_table.tex`](outputs/tables/benchmark_table.tex).

| Fig. 1 - Trajectory and 2σ covariance ([PDF](outputs/figures/fig1_bandung_trajectory.pdf)) | Fig. 2 - 40 m LiDAR handoff and error ([PDF](outputs/figures/fig2_handoff_error.pdf)) |
|---|---|
| ![Fig 1 Bandung trajectory](outputs/figures/fig1_bandung_trajectory.png) | ![Fig 2 LiDAR handoff error](outputs/figures/fig2_handoff_error.png) |

| Fig. 3 - Error CDF by regime ([PDF](outputs/figures/fig3_regime_cdf.pdf)) | Fig. 4 - XFeat vs. OpenCV SIFT ([PDF](outputs/figures/fig4_xfeat_vs_sift.pdf)) | Fig. 5 - YouTube timeline ([PDF](outputs/figures/fig5_youtube_timeline.pdf)) |
|---|---|---|
| ![Fig 3 regime CDF](outputs/figures/fig3_regime_cdf.png) | ![Fig 4 XFeat vs SIFT](outputs/figures/fig4_xfeat_vs_sift.png) | ![Fig 5 YouTube timeline](outputs/figures/fig5_youtube_timeline.png) |

<details>
<summary>Show 6-scene dual-video trajectory and inlier audit</summary>
<p align="center">
  <img src="outputs/dual_video_xfeat_verify.png" alt="Dual-video 6-scene XFeat verification mosaic" width="95%">
</p>
</details>

---

## Repository Layout

```text
bandung-vio-avl-poc/
├── run.py                    # Unified CLI
├── config.py                 # Coordinate frames, paths, and binary lookup
├── data_pipeline/            # Ortho tiles, DEM/DSM, OSM buildings, video download
├── sim/                      # 6-DoF quadrotor, sensors (40 m LiDAR cap), 2.5D renderer
├── navigation/               # 15-state ESKF, XFeat nadir, DINOv2 PnP, mockup IMU
├── video_eval/               # Dual-video XFeat + ESKF and offline YouTube evaluation
├── eval/                     # Metrics, TUM export, and LaTeX table generator
├── viz/                      # IEEE figures and 16:9 / 9:16 video renderers
├── tests/                    # Phase 1-4 tests
├── data/                     # Landmark and segment manifests (rasters gitignored)
├── outputs/                  # Metrics, TUM files, IEEE figures, and LaTeX table
└── docs/assets/              # README preview GIF and stills
```

---

## Citation

Use [`CITATION.cff`](CITATION.cff) or the BibTeX entry below:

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

## License

[MIT License](LICENSE).  
Uses [XFeat](https://github.com/verlab/accelerated_features), [DINOv2](https://github.com/facebookresearch/dinov2), [SciencePlots](https://github.com/garrettj403/SciencePlots), Esri World Imagery, Copernicus GLO-30 DEM, and OpenStreetMap.
