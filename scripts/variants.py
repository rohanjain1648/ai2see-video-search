"""Compare what the second model is shown and asked, on the same shortlists.

    python scripts/variants.py --index index --labels eval/cp2_dev.json --out results/checkpoint2/variants.json

With 38 questions, counting right first answers is too coarse to choose settings. This
measures how often a right frame scores above a wrong one from the same shortlist (AUC, 0.5 is
chance), over the questions whose shortlist holds both. If --out exists it is only summarised.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from videosearch import rerank  # noqa: E402
from videosearch.text import drop_command, main_event  # noqa: E402

USED = 'Does this picture show the following: "{question}"? Answer yes or no.'
STRICT = ('Check every detail of this description against the picture: "{question}". '
          "Is every detail true in the picture? Answer yes or no.")
CROP, SCENE = rerank.CROP_PIXELS, rerank.SCENE_PIXELS
VARIANTS = {"crop": (USED, "crop", CROP), "scene": (USED, "scene", SCENE),
            "crop, strict prompt": (STRICT, "crop", CROP), "scene, strict prompt": (STRICT, "scene", SCENE),
            "crop, 704 px": (USED, "crop", 704 * 704)}
SUMS = [("similarity",), ("crop",), ("scene",), ("similarity", "crop"), ("similarity", "crop", "scene"),
        ("similarity", "crop, strict prompt", "scene, strict prompt"), ("similarity", "crop, 704 px", "scene")]


def score(index_folder: str, labels: list[dict]) -> list[dict]:
    from videosearch.encoder import Encoder
    from videosearch.index import Index
    index = Index.load(index_folder)
    encoder = Encoder(index.meta["model"])
    rows, shortlists = [], []
    for q in labels:
        frames = index.shortlist(encoder.encode_text(main_event(q["text"])), rerank.SHORTLIST)
        right = [any(a <= f.time_s <= b for a, b in q["where"].get(f.video_id, [])) for f in frames]
        if any(right) and not all(right):
            shortlists.append(frames)
            rows.append({"id": q["id"], "text": q["text"], "right": right,
                         "similarity": [round(f.score * index.meta["logit_scale"], 3) for f in frames]})
    encoder.unload()
    judge = rerank.Judge(encoder.device)
    template = rerank.PROMPT
    for name, (prompt, part, pixels) in VARIANTS.items():
        rerank.PROMPT = template.replace(USED, prompt)
        for row, frames in zip(rows, shortlists):
            pictures = index.pictures(frames)
            if part == "crop":
                pictures = [index.crop(p, f) for p, f in zip(pictures, frames)]
            odds = judge.log_odds(drop_command(row["text"]).rstrip(" ."), pictures, pixels)
            row[name] = [round(float(x), 3) for x in odds]
        print(f"scored: {name}", file=sys.stderr, flush=True)
    return rows


def auc(row: dict, parts: tuple[str, ...]) -> float:
    total, right = np.sum([row[p] for p in parts], axis=0), np.array(row["right"])
    gaps = total[right][:, None] - total[~right][None]
    return float(((gaps > 0) + 0.5 * (gaps == 0)).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--labels", default=str(ROOT / "eval/cp2_dev.json"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if not out.exists():
        out.write_text(json.dumps(score(args.index, json.loads(Path(args.labels).read_text(encoding="utf-8")))) + "\n",
                       encoding="utf-8")
    rows = json.loads(out.read_text(encoding="utf-8"))
    used = np.array([auc(r, ("similarity", "crop", "scene")) for r in rows])
    draws = np.random.default_rng(0).integers(0, len(rows), (20000, len(rows)))
    print(f"{len(rows)} questions\n{'scores added up':62}{'AUC':>6}   difference from the one used, 95% interval")
    for parts in SUMS:
        values = np.array([auc(r, parts) for r in rows])
        low, high = np.percentile((values - used)[draws].mean(1), [2.5, 97.5])
        print(f"{' + '.join(parts):62}{values.mean():>6.3f}   {(values - used).mean():+.3f} [{low:+.3f}, {high:+.3f}]")


if __name__ == "__main__":
    main()
