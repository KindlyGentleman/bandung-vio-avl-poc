"""Download Bandung drone YouTube clip (lUM1ZNByNR8) capped at <=1080p,
or accept a local --video_path override.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def download_video(
    url: str = config.YOUTUBE_URL,
    out_path: Path = config.VIDEO_PATH,
    video_path_override: Path | None = None,
    max_height: int = 1080,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if video_path_override is not None:
        src = Path(video_path_override).resolve()
        if not src.exists():
            raise FileNotFoundError(f"Video override not found: {src}")
        if src != out_path.resolve():
            shutil.copy2(src, out_path)
        print(f"[video] Using local video override: {src} -> {out_path}")
        return out_path

    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"[video] Already exists: {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
        return out_path

    yt_dlp = config.find_binary("yt-dlp")
    ffmpeg_dir = str(Path(config.find_binary("ffmpeg")).resolve().parent)
    fmt = f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/best[height<={max_height}][ext=mp4]/best[height<={max_height}]"

    attempts = [
        [yt_dlp, "--no-playlist", "--ffmpeg-location", ffmpeg_dir, "-f", fmt, "--merge-output-format", "mp4", "-o", str(out_path), url],
        [yt_dlp, "--no-playlist", "--ffmpeg-location", ffmpeg_dir, "--extractor-args", "youtube:player_client=android,ios", "-f", fmt, "--merge-output-format", "mp4", "-o", str(out_path), url],
        [yt_dlp, "--no-playlist", "--ffmpeg-location", ffmpeg_dir, "-f", f"best[height<={max_height}]/best", "--merge-output-format", "mp4", "-o", str(out_path), url],
    ]

    last_err = None
    for idx, cmd in enumerate(attempts, 1):
        print(f"[video] Attempt {idx}: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1_000_000:
            print(f"[video] Downloaded {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
            return out_path
        last_err = proc.stderr[-1500:] if proc.stderr else proc.stdout[-1500:]
        print(f"[video] Attempt {idx} failed (rc={proc.returncode}):\n{last_err}")

    raise RuntimeError(f"Failed to download {url}:\n{last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Bandung drone YouTube clip.")
    parser.add_argument("--url", type=str, default=config.YOUTUBE_URL)
    parser.add_argument("--video_path", type=Path, default=None, help="Local video override.")
    parser.add_argument("--max_height", type=int, default=1080)
    parser.add_argument("--out", type=Path, default=config.VIDEO_PATH)
    args = parser.parse_args()
    download_video(url=args.url, out_path=args.out, video_path_override=args.video_path, max_height=args.max_height)


if __name__ == "__main__":
    main()
