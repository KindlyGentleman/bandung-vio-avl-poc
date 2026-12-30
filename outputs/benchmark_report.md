# Bandung VIO + Satellite AVL Proof-of-Concept — Benchmark Report

All metrics below are computed strictly from real execution logs.

## 1. Geospatial Assets
- CRS: `EPSG:32748` | Ortho: `[8424, 5459]` px | GSD: `0.2964 m/px`
- DEM: `Copernicus_GLO30_COG` | DSM: `Copernicus_GLO30_COG+OSM_Buildings(25087)`
- ENU Origin (Masjid Raya): `z0_asl = 705.10 m` | OSM Buildings: `25087`

## 2. Retrieval Benchmark (Separated from Positioning)
- Encoder: DINOv2 ViT-S/14 + GeM (p=3.0) (456 geo-indexed 2.5D views)
- Recall@1: **94.4%** | Recall@5: **100.0%** (hit radius 180.0 m)
- Oblique 2.5D PnP fine matcher: `lighterglue` | Avail: **100.0%** | XY RMSE: `0.493 m` | 3D RMSE: `0.554 m`

## 3. Closed-Loop 6-DoF Simulation (3-Way Comparison)
- Camera mode: `match_video` | GPS-denied duration: **101.9 s** | Path length: **2281.9 m**
- LiDAR `NaN` samples above 40 m: **783** (zero estimator instability)

| Estimator | XY RMSE (m) | 3D ATE (m) | RPE 1 s (m) | P95 XY (m) | Max XY (m) |
|---|---:|---:|---:|---:|---:|
| GPS-Aided ESKF (Ref.) | 0.75 | 1.26 | 0.50 | 1.20 | 1.55 |
| VIO-Only ESKF (GPS-Denied) | 39.58 | 39.58 | 14.01 | 95.33 | 142.23 |
| **VIO+AVL ESKF (GPS-Denied)** | **0.51** | **0.73** | **0.37** | **1.14** | **1.96** |

- Horizontal Drift Reduction vs. VIO-Only: **98.7%** (3D: **98.2%**)
- Gap to GPS-Aided Reference (XY RMSE): **-0.24 m**
- AVL Availability: **99.5%** | Accepted: **197/198** (nadir=109, oblique=88) | Gate Reject: **0.0%**

## 4. Nadir Matcher Benchmark (XFeat vs. OpenCV SIFT)
| Matcher | Avail. (%) | Latency (ms) | FPS | Mean Inliers | RMSE (m) |
|---|---:|---:|---:|---:|---:|
| OpenCV SIFT | 92.9 | 43.3 | 23.08 | 57.7 | 0.931 |
| XFeat (sparse) | 96.4 | 67.3 | 14.86 | 72.7 | 0.94 |
| XFeat* (semi-dense) | 82.1 | 66.9 | 14.95 | 73.1 | 1.048 |

## 5. Offline YouTube Evaluation (`lUM1ZNByNR8`, NO IMU / VIDEO-ONLY)
- Frames localized: **111/119** (**93.3%**)
- Mean inliers: **37.8** | Mean landmark anchor distance: **171.1 m**
- Explicit failure intervals logged: **1**

| Segment | Mode | Eval | Avail. (%) | Mean Inliers | Mean Landmark Err (m) |
|---|---|---:|---:|---:|---:|
| `oblique_ascent` | `oblique` | 36 | 97.2 | 36.6 | 166.17 |
| `nadir_kepatihan_1` | `nadir` | 28 | 89.3 | 51.8 | 153.67 |
| `oblique_alun_minaret` | `oblique` | 11 | 100.0 | 32.4 | 80.03 |
| `nadir_kepatihan_2` | `nadir` | 24 | 87.5 | 33.0 | 149.33 |
| `gimbal_tilt_transition` | `transition` | 9 | 88.9 | 30.5 | 60.13 |
| `oblique_tegallega_high` | `oblique` | 11 | 100.0 | 30.1 | 439.73 |

### Logged Failure Windows
| Start (s) | End (s) | Segment | Reason |
|---:|---:|---|---|
| 90.0 | 95.0 | `nadir_kepatihan_1` | no_match |
