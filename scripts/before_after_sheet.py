"""Draw the best three frames of each question before and after re-ordering.

    python scripts/before_after_sheet.py --index index --results results/checkpoint2/dev.json \
        --ids Q10 Q11 Q12 Q13 --out results/checkpoint2/before_after.jpg

Each picture is the crop that matched the question, from the index. Green frames lie in a
labelled time window, red ones do not. The numbers show how the same frame moved.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw  # noqa: E402

from videosearch.index import Frame, Index  # noqa: E402

CELL, GAP, TITLE, CAPTION, SHOWN = 300, 40, 44, 34, 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    index = Index.load(args.index)
    position = {v["id"]: i for i, v in enumerate(index.meta["videos"])}
    rows = {r["id"]: r for r in json.loads(Path(args.results).read_text(encoding="utf-8"))}
    height = TITLE + CELL + CAPTION
    sheet = Image.new("RGB", (2 * SHOWN * CELL + GAP, 40 + height * len(args.ids)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "Before: first model alone", fill="black", font_size=24)
    draw.text((SHOWN * CELL + GAP + 8, 6), "After: second model re-orders the best 20", fill="black", font_size=24)
    for n, query_id in enumerate(args.ids):
        row, y = rows[query_id], 40 + n * height
        draw.text((8, y + 10), f"{query_id}  {row['text']}", fill="black", font_size=22)
        ranking = [{**r, "now": i + 1} for i, r in enumerate(row["ranking"])]
        before = sorted(ranking, key=lambda r: r["first_rank"])[:SHOWN]
        for side, shown in enumerate((before, ranking[:SHOWN])):
            for i, r in enumerate(shown):
                x = side * (SHOWN * CELL + GAP) + i * CELL
                frame = Frame(position[r["video_id"]], r["video_id"], r["time_s"], r["view"], r["similarity"])
                crop = Image.fromarray(index.crop(index.pictures([frame])[0], frame))
                crop.thumbnail((CELL - 16, CELL - 16))
                colour = "#1a9641" if r["right"] else "#d7191c"
                draw.rectangle((x + 3, y + TITLE, x + 3 + crop.width + 9, y + TITLE + crop.height + 9), fill=colour)
                sheet.paste(crop, (x + 8, y + TITLE + 5))
                draw.text((x + 8, y + TITLE + CELL - 2), f"{r['video_id']} {r['time_s']:g} s   #{r['first_rank']} > #{r['now']}",
                          fill=colour, font_size=20)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=85)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
