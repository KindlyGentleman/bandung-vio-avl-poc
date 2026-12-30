"""Detect continuous single-shot scenes in data/bandung_gasibu_pasupati.mp4.

Scans at 4 Hz using HSV histogram Bhattacharyya distance + downsampled normalized
grayscale MAD, then refines each candidate cut at full FPS (+/- 1.0 s window) to
pinpoint the exact cut frame. Outputs:
  - data/gasibu_scenes_raw.json
  - outputs/gasibu_scenes_contact.jpg
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

VIDEO_PATH = config.DATA_DIR / "bandung_gasibu_pasupati.mp4"
OUT_JSON = config.DATA_DIR / "gasibu_scenes_raw.json"
OUT_CONTACT = config.OUTPUTS_DIR / "gasibu_scenes_contact.jpg"


def _frame_features(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [32], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [16], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [16], [0, 256])
    hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()]).astype(np.float32)
    hist /= (hist.sum() + 1e-6)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_n = (gray - gray.mean()) / (gray.std() + 1e-5)
    return hist, gray_n


def _cut_score(f0: Tuple[np.ndarray, np.ndarray], f1: Tuple[np.ndarray, np.ndarray]) -> Tuple[float, float]:
    h0, g0 = f0
    h1, g1 = f1
    # Bhattacharyya distance in [0, 1]
    bhat = float(cv2.compareHist(h0.reshape(-1, 1), h1.reshape(-1, 1), cv2.HISTCMP_BHATTACHARYYA))
    mad = float(np.mean(np.abs(g0 - g1)))
    return bhat, mad


def detect_scenes() -> None:
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Missing video: {VIDEO_PATH}")

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = n_frames / fps if fps > 0 else 0.0
    print(f"[scenes] Opened {VIDEO_PATH.name}: {width}x{height}, {fps:.3f} fps, {n_frames} frames, {duration:.2f} s")

    # Pass 1: scan at ~4 Hz
    stride = max(1, int(round(fps / 4.0)))
    times: List[float] = []
    fidx_list: List[int] = []
    bhats: List[float] = []
    mads: List[float] = []
    prev_feat = None

    idx = 0
    while True:
        if idx % stride != 0:
            if not cap.grab():
                break
            idx += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        feat = _frame_features(frame)
        if prev_feat is not None:
            b, m = _cut_score(prev_feat, feat)
            times.append(idx / fps)
            fidx_list.append(idx)
            bhats.append(b)
            mads.append(m)
        prev_feat = feat
        idx += 1

    bhat_arr = np.asarray(bhats, dtype=np.float32)
    mad_arr = np.asarray(mads, dtype=np.float32)
    med_b = float(np.median(bhat_arr))
    med_m = float(np.median(mad_arr))
    print(f"[scenes] Coarse scan median bhat={med_b:.3f}, mad={med_m:.3f}; p95 bhat={np.percentile(bhat_arr, 95):.3f}, mad={np.percentile(mad_arr, 95):.3f}")

    # Detect coarse candidate cuts (hard cuts or strong dissolve peaks)
    combined = bhat_arr * 2.0 + mad_arr
    cand_indices: List[int] = []
    for i in range(len(combined)):
        is_cut = (bhat_arr[i] > 0.28 and mad_arr[i] > 0.55) or (bhat_arr[i] > 0.42) or (mad_arr[i] > 0.95)
        if is_cut:
            if not cand_indices or (fidx_list[i] - fidx_list[cand_indices[-1]]) > int(1.5 * fps):
                cand_indices.append(i)
            elif combined[i] > combined[cand_indices[-1]]:
                cand_indices[-1] = i

    print(f"[scenes] Found {len(cand_indices)} coarse cut candidates. Refining at full {fps:.2f} fps...")

    # Pass 2: refine each cut at full FPS within +/- 0.8 s
    refined_cuts: List[int] = []
    half_win = int(round(0.8 * fps))
    for ci in cand_indices:
        center = fidx_list[ci]
        f_start = max(0, center - half_win)
        f_end = min(n_frames - 1, center + half_win)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
        prev_f = None
        best_score = -1.0
        best_frame = center
        best_b = 0.0
        best_m = 0.0
        for fi in range(f_start, f_end + 1):
            ok, frm = cap.read()
            if not ok:
                break
            cur_f = _frame_features(frm)
            if prev_f is not None:
                b, m = _cut_score(prev_f, cur_f)
                sc = b * 2.0 + m
                if sc > best_score:
                    best_score = sc
                    best_frame = fi
                    best_b = b
                    best_m = m
            prev_f = cur_f
        # Confirm it's genuinely a sharp change
        if (best_b > 0.22 and best_m > 0.45) or best_b > 0.35 or best_m > 0.85:
            if not refined_cuts or (best_frame - refined_cuts[-1]) > int(1.5 * fps):
                refined_cuts.append(best_frame)
                print(f"  cut @ frame {best_frame} ({best_frame / fps:.2f}s) bhat={best_b:.3f} mad={best_m:.3f}")

    # Build continuous single-shot intervals
    boundaries = [0] + refined_cuts + [n_frames]
    scenes = []
    for s_id in range(len(boundaries) - 1):
        sf = int(boundaries[s_id])
        ef = int(boundaries[s_id + 1]) - 1
        t0 = sf / fps
        t1 = ef / fps
        dur = t1 - t0
        if dur < 1.0:
            continue
        contains_100 = (t0 <= 100.0 <= t1)
        scenes.append(
            {
                "scene_id": len(scenes),
                "start_frame": sf,
                "end_frame": ef,
                "start_s": round(t0, 3),
                "end_s": round(t1, 3),
                "duration_s": round(dur, 3),
                "contains_t100": contains_100,
            }
        )

    payload = {
        "video": str(VIDEO_PATH.relative_to(config.PROJECT_ROOT)),
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "n_frames": n_frames,
        "duration_s": round(duration, 3),
        "cut_frames": refined_cuts,
        "cut_times_s": [round(cf / fps, 3) for cf in refined_cuts],
        "scenes": scenes,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[scenes] Saved {len(scenes)} scenes to {OUT_JSON}")

    # Contact sheet for all scenes >= 5.0 s
    long_scenes = [s for s in scenes if s["duration_s"] >= 5.0]
    if not long_scenes:
        long_scenes = scenes
    print(f"[scenes] Building contact sheet for {len(long_scenes)} scenes >= 5.0 s...")

    tw, th = 320, 180
    pad = 8
    lbl_w = 220
    row_h = th + pad
    sheet_w = lbl_w + 3 * (tw + pad) + pad
    sheet_h = 44 + len(long_scenes) * row_h + pad
    sheet = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)
    cv2.putText(
        sheet,
        f"f6CnHROjsK4 Continuous Scenes (>=5s): {len(long_scenes)}/{len(scenes)} | Total {duration:.1f}s @ {fps:.2f} fps",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (20, 33, 52),
        2,
        cv2.LINE_AA,
    )

    for r, sc in enumerate(long_scenes):
        y0 = 44 + r * row_h
        is100 = sc["contains_t100"]
        if is100:
            cv2.rectangle(sheet, (4, y0 - 2), (sheet_w - 4, y0 + th + 2), (0, 165, 255), 3)
        bg_col = (225, 240, 255) if is100 else (255, 255, 255)
        cv2.rectangle(sheet, (8, y0), (lbl_w - 4, y0 + th), bg_col, -1)
        cv2.rectangle(sheet, (8, y0), (lbl_w - 4, y0 + th), (180, 190, 200), 1)
        tag = f"SCENE {sc['scene_id']}" + ("  [*t=100s]" if is100 else "")
        cv2.putText(sheet, tag, (16, y0 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 40, 0) if is100 else (20, 33, 52), 2, cv2.LINE_AA)
        cv2.putText(sheet, f"{sc['start_s']:.2f} - {sc['end_s']:.2f} s", (16, y0 + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 40, 55), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"Dur: {sc['duration_s']:.2f} s", (16, y0 + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (30, 40, 55), 1, cv2.LINE_AA)
        cv2.putText(sheet, f"f:{sc['start_frame']}-{sc['end_frame']}", (16, y0 + 136), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 100, 115), 1, cv2.LINE_AA)

        ts_sample = [
            min(sc["end_s"] - 0.1, sc["start_s"] + 0.5),
            0.5 * (sc["start_s"] + sc["end_s"]),
            max(sc["start_s"] + 0.1, sc["end_s"] - 0.5),
        ]
        for ci, ts in enumerate(ts_sample):
            fi = int(np.clip(round(ts * fps), sc["start_frame"], sc["end_frame"]))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frm = cap.read()
            if ok:
                thumb = cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.rectangle(thumb, (0, 0), (88, 22), (20, 33, 52), -1)
                cv2.putText(thumb, f"t={ts:.1f}s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
                x0 = lbl_w + ci * (tw + pad)
                sheet[y0 : y0 + th, x0 : x0 + tw] = thumb

    cap.release()
    cv2.imwrite(str(OUT_CONTACT), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print(f"[scenes] Saved contact sheet to {OUT_CONTACT} ({sheet_w}x{sheet_h})")


if __name__ == "__main__":
    detect_scenes()
