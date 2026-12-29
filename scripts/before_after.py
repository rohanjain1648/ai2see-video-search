"""Score labelled questions with the first model alone and with the second model re-ordering.

    python scripts/before_after.py --index index --labels eval/cp2_dev.json --out results/checkpoint2/dev.json

Both rankings come from the same index, so they order the same frames. "right" means the
frame lies in a labelled time window of the right video. The labels were written by the
coding agent from decoded frames; main.py never reads them.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from videosearch.encoder import Encoder  # noqa: E402
from videosearch.index import Index  # noqa: E402
from videosearch.rerank import SHORTLIST, Judge, rerank  # noqa: E402
from videosearch.text import main_event  # noqa: E402


def average_precision(right: list[bool]) -> float:
    right = np.array(right)
    return float((np.cumsum(right) / np.arange(1, len(right) + 1))[right].mean())


def interval(gaps) -> str:
    """Mean difference with a 95% paired bootstrap interval over questions."""
    gaps = np.array(gaps, float)
    means = np.random.default_rng(0).choice(gaps, (20000, len(gaps))).mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{gaps.mean():+.3f} [{low:+.3f}, {high:+.3f}]"


def summarise(rows: list[dict]) -> None:
    def line(name, chosen):
        cells = [f"{sum(r[side][key] for r in chosen):>4}/{len(chosen)}" for key in ("right", "in_top_5")
                 for side in ("before", "after")]
        ap = [f"{statistics.mean(r[side]['ap'] for r in chosen):.3f}" for side in ("before", "after")]
        print(f"{name:26}{cells[0]} ->{cells[1]}   {cells[2]} ->{cells[3]}   {ap[0]} -> {ap[1]}")

    print(f"{'':26}{'first is right':>17}   {'right in top 5':>17}   {'mAP':>14}")
    line("all questions", rows)
    line("visible for under 30 s", [r for r in rows if r["seconds"] < 30])
    print("change in first is right ", interval([r["after"]["right"] - r["before"]["right"] for r in rows]))
    print("change in mAP            ", interval([r["after"]["ap"] - r["before"]["ap"] for r in rows]))
    for name, before, after in (("fixed", False, True), ("broken", True, False), ("still wrong", False, False)):
        print(f"{name:12}", "  ".join(
            f"{r['id']} {r['before']['video_id']}@{r['before']['time_s']:g}->{r['after']['video_id']}@{r['after']['time_s']:g}"
            for r in rows if (r["before"]["right"], r["after"]["right"]) == (before, after)) or "none")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    index = Index.load(args.index)
    encoder = Encoder(index.meta["model"])
    vectors = [encoder.encode_text(main_event(q["text"])) for q in labels]
    encoder.unload()
    judge = Judge(encoder.device)
    rows, seconds = [], []
    for label, vector in zip(labels, vectors):
        def right(video_id, time_s):
            return any(a <= time_s <= b for a, b in label["where"].get(video_id, []))

        first = [(f.video_id, f.time_s) for f in index.shortlist(vector, index.meta["frames"])]
        tick = time.perf_counter()
        second = rerank(index, vector, label["text"], judge)
        seconds.append(time.perf_counter() - tick)
        top = [(r["video_id"], r["time_s"]) for r in second]
        row = {"id": label["id"], "text": label["text"],
               "seconds": round(sum(b - a for windows in label["where"].values() for a, b in windows), 1)}
        for side, order in (("before", first), ("after", top + first[SHORTLIST:])):
            marks = [right(*frame) for frame in order]
            row[side] = {"right": marks[0], "in_top_5": any(marks[:5]), "ap": round(average_precision(marks), 4),
                         "video_id": order[0][0], "time_s": order[0][1]}
        row["ranking"] = [{**r, "right": right(r["video_id"], r["time_s"])} for r in second]
        rows.append(row)
    Path(args.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    summarise(rows)
    print(f"second model: median {statistics.median(seconds):.2f} s per question")


if __name__ == "__main__":
    main()
