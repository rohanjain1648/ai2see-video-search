"""Build, save, load and search the on-disk index."""
from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

from .video import find_videos, sample_frames, view_boxes

FORMAT_VERSION = 2
PICTURES = "frames.zip"
PICTURE_SIDE = 768  # short side of a stored picture; a tile of it is 512 pixels wide


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Frame:
    """One sampled frame and the view of it that matches a query best."""
    video: int      # position in meta["videos"]
    video_id: str
    time_s: float
    view: int       # 0 = full frame, 1.. = tile
    score: float    # cosine similarity, plus what the caller added to it
    number: int     # position among all frames of the index


def picture_name(video_id: str, time_s: float) -> str:
    return f"{video_id}/{time_s:.3f}.jpg"


def store_picture(archive: zipfile.ZipFile, name: str, frame: np.ndarray) -> None:
    image = Image.fromarray(frame)
    scale = PICTURE_SIDE / min(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    data = io.BytesIO()
    image.save(data, "JPEG", quality=90)
    archive.writestr(name, data.getvalue())


@dataclass
class Index:
    embeddings: np.ndarray  # (rows, dim) unit vectors, one row per view
    video: np.ndarray       # (rows,) position in meta["videos"]
    time_s: np.ndarray      # (rows,) seconds from the start of the clip
    view: np.ndarray        # (rows,) 0 = full frame, 1.. = tile
    meta: dict
    folder: Path            # also holds the pictures

    def save(self) -> None:
        np.savez(self.folder / "index.npz", embeddings=self.embeddings.astype(np.float16),
                 video=self.video, time_s=self.time_s, view=self.view)
        self.meta["vector_bytes"] = (self.folder / "index.npz").stat().st_size
        self.meta["picture_bytes"] = (self.folder / PICTURES).stat().st_size
        (self.folder / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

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
                       data["time_s"], data["view"], meta, folder)

    @property
    def starts(self) -> np.ndarray:
        """The first row of every frame: its full view, which the rows of its tiles follow."""
        return np.flatnonzero(self.view == 0)

    def similarity(self, vector: np.ndarray) -> np.ndarray:
        """Cosine similarity of a text to every frame, by the frame's best view."""
        return np.maximum.reduceat(self.embeddings @ vector, self.starts)

    def shortlist(self, query_vector: np.ndarray, k: int, extra: np.ndarray | float = 0.0) -> list[Frame]:
        """The k best frames of the whole collection by similarity plus `extra`, best first."""
        scores, starts = self.embeddings @ query_vector, self.starts
        per_frame = np.maximum.reduceat(scores, starts) + extra
        ends = np.append(starts[1:], len(scores))
        frames = []
        for i in np.argsort(-per_frame, kind="stable")[:k]:
            row = starts[i] + int(np.argmax(scores[starts[i]:ends[i]]))
            video = int(self.video[row])
            frames.append(Frame(video, self.meta["videos"][video]["id"], round(float(self.time_s[row]), 3),
                                int(self.view[row]), float(per_frame[i]), int(i)))
        return frames

    def best(self, query_vector: np.ndarray, extra: np.ndarray | float = 0.0) -> dict:
        """The most similar frame, scored by cosine similarity. This is the checkpoint 1 search."""
        frame = self.shortlist(query_vector, 1, extra)[0]
        return {"video_id": frame.video_id, "time_s": frame.time_s, "score": round(frame.score, 4)}

    def pictures(self, frames: list[Frame]) -> list[np.ndarray]:
        """The stored RGB picture of each frame."""
        with zipfile.ZipFile(self.folder / PICTURES) as archive:
            files = [archive.read(picture_name(f.video_id, f.time_s)) for f in frames]
        with ThreadPoolExecutor(4) as pool:  # each picture briefly needs 10 MB
            return list(pool.map(lambda data: np.asarray(Image.open(io.BytesIO(data))), files))

    def crop(self, picture: np.ndarray, frame: Frame) -> np.ndarray:
        """The part of a stored picture that was embedded as the frame's best view."""
        video = self.meta["videos"][frame.video]
        box = view_boxes(video["width"], video["height"], self.meta["tiles"])[frame.view]
        scale = picture.shape[1] / video["width"]
        x0, y0, x1, y1 = (round(edge * scale) for edge in box)
        return picture[y0:y1, x0:x1]


def build(videos_dir, folder, encoder, fps: float, tiles: bool, batch_size: int = 32) -> Index:
    """Embed every video once and store a picture of every sampled frame in the index folder.

    A damaged file costs its own frames, not the whole run.
    """
    started = time.perf_counter()
    paths = find_videos(videos_dir)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").unlink(missing_ok=True)  # a stopped run must not pair old vectors with new pictures
    vectors, video_col, time_col, view_col, videos, writes = [], [], [], [], [], []
    with zipfile.ZipFile(folder / PICTURES, "w") as archive, ThreadPoolExecutor(1) as writer:
        for video_id, path in paths.items():
            frames, pending, waiting = 0, [], 0

            def flush() -> None:
                nonlocal pending, waiting
                if pending:
                    vectors.append(encoder.encode_views(torch.cat(pending)))
                pending, waiting = [], 0

            try:
                for time_s, frame in sample_frames(path, fps):
                    height, width = frame.shape[:2]
                    boxes = view_boxes(width, height, tiles)
                    pending.append(encoder.views(frame, boxes))
                    writes.append(writer.submit(store_picture, archive, picture_name(video_id, time_s), frame))
                    waiting += len(boxes)
                    frames += 1
                    video_col += [len(videos)] * len(boxes)
                    time_col += [time_s] * len(boxes)
                    view_col += range(len(boxes))
                    if waiting >= batch_size:
                        flush()
            except (av.FFmpegError, IndexError) as error:  # IndexError: no video stream
                log(f"warning: {path.name}: decoding stopped after {frames} sampled frames ({error})")
            flush()
            if frames:
                videos.append({"id": video_id, "frames_indexed": frames, "width": width, "height": height})
                log(f"indexed {video_id}: {frames} frames")
            else:
                log(f"warning: {path.name}: skipped, nothing could be decoded")
        for write in writes:
            write.result()  # raises if a picture could not be written
    if not videos:
        raise ValueError(f"no decodable video in {videos_dir}")
    meta = {"format_version": FORMAT_VERSION, "model": encoder.name, "repo": encoder.spec.repo,
            "revision": encoder.spec.revision, "logit_scale": encoder.spec.logit_scale,
            "device": encoder.device, "fps": fps, "tiles": tiles, "videos": videos,
            "frames": sum(v["frames_indexed"] for v in videos), "vectors": len(video_col),
            "indexing_seconds": round(time.perf_counter() - started, 2)}
    return Index(np.concatenate(vectors), np.array(video_col, np.int32), np.array(time_col, np.float64),
                 np.array(view_col, np.int16), meta, folder)
