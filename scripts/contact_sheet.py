"""Draw the chosen frame of every answer with its query ID, text and timestamp.

    python scripts/contact_sheet.py --videos videos --queries queries.json \
        --answers answers.json --out results/contact_sheet.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import av
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videosearch.video import find_videos  # noqa: E402

CELL_W, IMAGE_H, TEXT_H, COLUMNS = 800, 450, 100, 2


def frame_at(path: Path, time_s: float) -> tuple[float, Image.Image]:
    """Independently seek the MP4, so the sheet also checks the timestamps in the answers."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        start = float((stream.start_time or 0) * stream.time_base)
        container.seek(int((start + time_s) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.time - start >= time_s - 0.002:
                return frame.time - start, frame.to_image()
    raise ValueError(f"{path.name} has no frame at {time_s}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("videos", "queries", "answers", "out"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    videos = find_videos(args.videos)
    texts = {q["id"]: q["text"] for q in json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))}
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    rows = -(-len(answers) // COLUMNS)
    sheet = Image.new("RGB", (CELL_W * COLUMNS, (IMAGE_H + TEXT_H) * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, answer in enumerate(answers):
        x, y = i % COLUMNS * CELL_W, i // COLUMNS * (IMAGE_H + TEXT_H)
        time_s, image = frame_at(videos[answer["video_id"]], answer["time_s"])
        image.thumbnail((CELL_W - 10, IMAGE_H))
        sheet.paste(image, (x + 5, y + TEXT_H))
        draw.text((x + 8, y + 6), f"{answer['id']}   {answer['video_id']} @ {time_s:.2f} s   "
                  f"score {answer['score']:.3f}", fill="black", font_size=28)
        draw.text((x + 8, y + 42), "\n".join(textwrap.wrap(texts[answer["id"]], 70)),
                  fill="#444", font_size=21)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
