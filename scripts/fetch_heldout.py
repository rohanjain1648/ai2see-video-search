"""Rebuild the four held-out clips from public MEVA footage (needs ffmpeg on PATH).

    python scripts/fetch_heldout.py

Reads eval/heldout_clips.json and writes one-minute muted H.264 clips to heldout_videos/.
Only the video is used, never MEVA's annotations. Footage: MEVA, CC BY 4.0, see CREDIT.txt.
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    folder = ROOT / "heldout_videos"
    folder.mkdir(exist_ok=True)
    for clip in json.loads((ROOT / "eval/heldout_clips.json").read_text(encoding="utf-8")):
        target = folder / f"{clip['id']}.mp4"
        if target.exists():
            print(f"{target.name} already there")
            continue
        subprocess.run(["ffmpeg", "-v", "error", "-ss", str(clip["start_s"]), "-t", str(clip["duration_s"]),
                        "-i", clip["url"], "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-pix_fmt", "yuv420p", str(target)], check=True)
        print(f"wrote {target.name}")


if __name__ == "__main__":
    main()
