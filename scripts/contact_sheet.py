"""Draw the chosen frame of every answer with its query ID, text and timestamp.

    python scripts/contact_sheet.py --videos videos --queries queries.json \
        --answers answers.json --out results/contact_sheet.jpg

NOT_FOUND answers name no frame. With --scores, a file written by search --min-score 0, the
best frame that was turned down is drawn with a red border, so that the rejection can be checked by eye.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videosearch.video import find_videos  # noqa: E402

CELL_W, IMAGE_H, TEXT_H, COLUMNS = 700, 394, 100, 3
BORDER, RED = 8, "#b00020"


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
    parser.add_argument("--scores")
    args = parser.parse_args()
    videos = find_videos(args.videos)
    texts = {q["id"]: q["text"] for q in json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))}
    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    scored = json.loads(Path(args.scores).read_text(encoding="utf-8")) if args.scores else []
    turned_down = {a["id"]: a for a in scored}
    rows = -(-len(answers) // COLUMNS)
    sheet = Image.new("RGB", (CELL_W * COLUMNS, (IMAGE_H + TEXT_H) * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, answer in enumerate(answers):
        x, y = i % COLUMNS * CELL_W, i // COLUMNS * (IMAGE_H + TEXT_H)
        found = answer["status"] == "FOUND"
        shown = answer if found else turned_down.get(answer["id"])
        title = f"{answer['id']}   " if found else f"{answer['id']}   NOT_FOUND   "
        if shown:
            time_s, image = frame_at(videos[shown["video_id"]], shown["time_s"])
            image.thumbnail((CELL_W - 10, IMAGE_H))
            if not found:
                image = ImageOps.expand(ImageOps.crop(image, BORDER), BORDER, RED)
            sheet.paste(image, (x + 5, y + TEXT_H))
            title += f"{shown['video_id']} @ {time_s:.2f} s   score {shown['score']:.2f}"
        draw.text((x + 8, y + 6), title, fill="black" if found else RED, font_size=26)
        draw.text((x + 8, y + 42), "\n".join(textwrap.wrap(texts[answer["id"]], 62)),
                  fill="#444", font_size=21)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=88)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
