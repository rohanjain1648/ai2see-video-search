"""Video discovery, timestamp-preserving frame sampling, and view cropping."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator

import av
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm"}


def find_videos(folder: str | Path) -> dict[str, Path]:
    """Map video ID (file stem) to path, sorted by ID."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"video folder not found: {folder}")
    videos: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
            continue
        if path.stem in videos:
            raise ValueError(f"two files share the video ID {path.stem!r}")
        videos[path.stem] = path
    if not videos:
        raise FileNotFoundError(f"no video files in {folder}")
    return videos


def sample_frames(path: str | Path, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time_s, RGB frame), keeping the first frame at or after each 1/fps tick.

    time_s is the presentation timestamp of the frame that is actually returned,
    measured from the first frame of the clip. It is never "sample number / fps",
    so it stays right for variable-frame-rate files and non-zero start times.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start = None
        tick = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            seconds = float(frame.pts * stream.time_base)
            if start is None:
                start = seconds
            elapsed = seconds - start
            if elapsed + 1e-6 < tick / fps:
                continue
            tick = math.floor(elapsed * fps + 1e-6) + 1
            yield round(elapsed, 3), frame.to_ndarray(format="rgb24")


def view_boxes(width: int, height: int, tiles: bool) -> list[tuple[int, int, int, int]]:
    """Crop boxes (x0, y0, x1, y1) to embed for one frame. Box 0 is the full frame.

    With tiles, overlapping squares of 2/3 of the short side are added: 8 for 16:9.
    """
    boxes = [(0, 0, width, height)]
    if tiles:
        side = round(min(width, height) * 2 / 3)

        def starts(length: int) -> list[int]:
            count = math.ceil((length - side) / (side * 0.6)) + 1
            return [round(v) for v in np.linspace(0, length - side, count)]

        boxes += [(x, y, x + side, y + side) for y in starts(height) for x in starts(width)]
    return boxes
