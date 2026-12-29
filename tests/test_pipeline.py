"""Fast tests: no model download, no GPU, no assessment footage."""
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import load_queries  # noqa: E402
from videosearch.index import Index, build  # noqa: E402
from videosearch.text import drop_command, main_event  # noqa: E402
from videosearch.video import find_videos, sample_frames, view_boxes  # noqa: E402


def write_clip(path, times_ms, brightness=lambda ms: ms / 20):
    """Clip whose brightness encodes each frame's own presentation time."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=1000)
        stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
        stream.options = {"crf": "1", "bf": "0"}
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for ms in times_ms:
            image = np.full((64, 96, 3), round(brightness(ms)), np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = ms, stream.time_base
            out.mux(stream.encode(frame))
        out.mux(stream.encode())


class FakeSpec:
    repo, revision = "fake", "0"


class FakeEncoder:
    """Embeds mean brightness as an angle, so the right frame is known exactly."""
    name, device, spec = "fake", "cpu", FakeSpec()

    @staticmethod
    def vector(value):
        return np.array([np.cos(value / 100), np.sin(value / 100)], np.float32)

    def views(self, frame, boxes):
        import torch
        return torch.tensor([[float(frame[y0:y1, x0:x1].mean())] for x0, y0, x1, y1 in boxes])

    def encode_views(self, batch):
        return np.stack([self.vector(float(v)) for v in batch[:, 0]])


def test_sampling_reports_the_time_of_the_returned_frame(tmp_path):
    times = [0, 100, 130, 480, 700, 1040, 1500, 1990, 2600, 3000]  # variable frame rate
    write_clip(tmp_path / "a.mp4", times)
    got = list(sample_frames(tmp_path / "a.mp4", fps=2))
    assert [round(t * 1000) for t, _ in got] == [0, 700, 1040, 1500, 2600, 3000]
    for t, frame in got:
        assert abs(frame.mean() - t * 1000 / 20) < 4


def test_time_is_relative_to_the_first_frame(tmp_path):
    write_clip(tmp_path / "a.mkv", [2000, 2500, 3000])
    assert [t for t, _ in sample_frames(tmp_path / "a.mkv", fps=2)] == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920), (640, 640), (3840, 1080)])
def test_tiles_cover_the_whole_frame(size):
    width, height = size
    boxes = view_boxes(width, height, tiles=True)
    assert boxes[0] == (0, 0, width, height)
    seen = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in boxes[1:]:
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        seen[y0:y1, x0:x1] = True
    assert seen.all()
    assert view_boxes(width, height, tiles=False) == boxes[:1]


@pytest.mark.parametrize("tiles", [False, True])
def test_index_round_trip_finds_the_right_video_and_time(tmp_path, tiles):
    clips = tmp_path / "clips"
    clips.mkdir()
    write_clip(clips / "dark.mp4", range(0, 2001, 100), lambda ms: 10 + ms / 50)
    write_clip(clips / "light.mp4", range(0, 2001, 100), lambda ms: 100 + ms / 20)
    build(clips, FakeEncoder(), fps=2, tiles=tiles, batch_size=4).save(tmp_path / "idx")
    index = Index.load(tmp_path / "idx")
    assert index.meta["frames"] == 10
    assert len(index.embeddings) == index.meta["vectors"] == len(index.time_s)
    answer = index.best(FakeEncoder.vector(150))
    assert (answer["video_id"], answer["time_s"]) == ("light", 1.0)


def test_a_damaged_video_does_not_stop_the_others(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"this is not a video" * 50)
    with pytest.raises(ValueError, match="no decodable video"):
        build(tmp_path, FakeEncoder(), fps=2, tiles=False)
    write_clip(tmp_path / "good.mp4", range(0, 1001, 100))
    index = build(tmp_path, FakeEncoder(), fps=2, tiles=False)
    assert [v["id"] for v in index.meta["videos"]] == ["good"]
    assert index.best(FakeEncoder.vector(25))["video_id"] == "good"


def test_drop_command_only_drops_a_leading_command():
    assert drop_command("Find the indoor waiting area.") == "the indoor waiting area."
    assert drop_command("Show me a man who tries to find a seat") == "a man who tries to find a seat"
    assert drop_command("A showroom") == "A showroom"
    assert drop_command("Find ") == "Find"


@pytest.mark.parametrize("text, event", [
    ("a dog running after the car is gone", "a dog running"),
    ("a red van, before it turns left", "a red van"),
    ("After the lights go out, find a man with a torch", "find a man with a torch"),
    ("Show me what happens after the bus leaves", "Show me what happens after the bus leaves"),
    ("a man waiting while a bus passes", "a man waiting while a bus passes"),  # both are visible
    ("the moment before the door opens", "the moment before the door opens"),  # nothing left to search
    ("Show the moment just before the door opens", "Show the moment just before the door opens"),
    ("a man sitting down shortly after the bell", "a man sitting down"),
    ("a man following a cyclist", "a man following a cyclist"),  # an action, not an order
    ("an afternoon crowd", "an afternoon crowd"),
])
def test_main_event_drops_only_ordering_clauses(text, event):
    assert main_event(text) == event


def test_bad_inputs_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_videos(tmp_path)
    with pytest.raises(FileNotFoundError):
        Index.load(tmp_path)
    (tmp_path / "q.json").write_text(json.dumps([{"id": "x"}]))
    with pytest.raises(ValueError):
        load_queries(str(tmp_path / "q.json"))


def test_cli_reports_a_missing_index_without_a_traceback(tmp_path):
    (tmp_path / "q.json").write_text("[]")
    run = subprocess.run([sys.executable, str(ROOT / "main.py"), "search", "--index", str(tmp_path / "no"),
                          "--queries", str(tmp_path / "q.json"), "--out", str(tmp_path / "a.json")],
                         capture_output=True, text=True)
    assert run.returncode == 1 and "error: no index" in run.stderr and "Traceback" not in run.stderr
