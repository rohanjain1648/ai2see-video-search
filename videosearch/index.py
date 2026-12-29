"""Build, save, load and search the on-disk index."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .video import find_videos, sample_frames, view_boxes

FORMAT_VERSION = 1


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


@dataclass
class Index:
    embeddings: np.ndarray  # (rows, dim) unit vectors, one row per view
    video: np.ndarray       # (rows,) position in meta["videos"]
    time_s: np.ndarray      # (rows,) seconds from the start of the clip
    view: np.ndarray        # (rows,) 0 = full frame, 1.. = tile
    meta: dict

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "index.npz", embeddings=self.embeddings.astype(np.float16),
                 video=self.video, time_s=self.time_s, view=self.view)
        self.meta["index_bytes"] = (folder / "index.npz").stat().st_size
        (folder / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path) -> "Index":
        folder = Path(folder)
        if not (folder / "meta.json").is_file():
            raise FileNotFoundError(f"no index in {folder}; run `python main.py index` first")
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["format_version"] != FORMAT_VERSION:
            raise ValueError("index was written by another version; rebuild it")
        with np.load(folder / "index.npz") as data:
            return cls(data["embeddings"].astype(np.float32), data["video"],
                       data["time_s"], data["view"], meta)

    def best(self, query_vector: np.ndarray) -> dict:
        """Best row over the whole collection, scored by cosine similarity."""
        scores = self.embeddings @ query_vector
        row = int(np.argmax(scores))
        return {"video_id": self.meta["videos"][int(self.video[row])]["id"],
                "time_s": round(float(self.time_s[row]), 3),
                "score": round(float(scores[row]), 4)}


def build(videos_dir, encoder, fps: float, tiles: bool, batch_size: int = 32) -> Index:
    started = time.perf_counter()
    vectors, video_col, time_col, view_col, videos = [], [], [], [], []
    for video_id, path in find_videos(videos_dir).items():
        position, frames, pending, waiting = len(videos), 0, [], 0
        for time_s, frame in sample_frames(path, fps):
            boxes = view_boxes(frame.shape[1], frame.shape[0], tiles)
            pending.append(encoder.views(frame, boxes))
            waiting += len(boxes)
            frames += 1
            video_col += [position] * len(boxes)
            time_col += [time_s] * len(boxes)
            view_col += range(len(boxes))
            if waiting >= batch_size:
                vectors.append(_encode(encoder, pending, batch_size))
                pending, waiting = [], 0
        if pending:
            vectors.append(_encode(encoder, pending, batch_size))
        if not frames:
            raise ValueError(f"no decodable frames in {path}")
        videos.append({"id": video_id, "frames_indexed": frames})
        log(f"indexed {video_id}: {frames} frames")
    meta = {"format_version": FORMAT_VERSION, "model": encoder.name, "repo": encoder.spec.repo,
            "revision": encoder.spec.revision, "device": encoder.device, "fps": fps,
            "tiles": tiles, "videos": videos,
            "frames": sum(v["frames_indexed"] for v in videos), "vectors": len(video_col),
            "indexing_seconds": round(time.perf_counter() - started, 2)}
    return Index(np.concatenate(vectors), np.array(video_col, np.int32),
                 np.array(time_col, np.float64), np.array(view_col, np.int16), meta)


def _encode(encoder, pending, batch_size) -> np.ndarray:
    import torch
    batch = torch.cat(pending)
    return np.concatenate([encoder.encode_views(part) for part in batch.split(batch_size)])
