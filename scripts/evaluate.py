"""Checkpoint 1: compare model, views, frame rate and query text on hand-labelled queries.

    python scripts/evaluate.py --model siglip2-b16-384 --out results/ablation_siglip2.json
    python scripts/evaluate.py --model siglip2-b16-384 --out results/heldout_siglip2.json \
        --videos videos heldout_videos --labels eval/heldout_queries.json --fps 2

Labels were written by the coding agent from frames decoded every 0.5 s, so window
edges are good to about 0.5 s. main.py never reads them. Each folder is embedded once per
model at --fps with tiles and cached under indexes/; every other setting is a subset of
those vectors, so reruns take seconds.

hits  queries whose top-1 frame lies in a labelled window of the right video
mAP   average precision over all sampled frames, averaged over queries. It uses the
      whole ranking, so it separates settings that tie on hits.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from videosearch.encoder import MODELS, Encoder  # noqa: E402
from videosearch.index import FORMAT_VERSION, Index, build  # noqa: E402
from videosearch.text import drop_command, main_event  # noqa: E402
from videosearch.video import find_videos  # noqa: E402

VIEWS = {
    "full frame": lambda s: s[:, 0],
    "full+tiles, max": lambda s: s.max(1),
    "full+tiles, mean": lambda s: (s[:, 0] + s[:, 1:].max(1)) / 2,
}
TEXTS = {
    "raw": str.strip,
    "no command": drop_command,
    "main event": main_event,
    "both": lambda text: drop_command(main_event(text)),
}


def cached_index(folder: str, encoder: Encoder, fps: float) -> Index:
    """Index a folder once, and again if its videos or the index format have changed."""
    cache = ROOT / "indexes" / f"eval_{encoder.name}_{Path(folder).name}_{fps:g}fps"
    if (cache / "meta.json").exists():
        meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
        if (meta["format_version"], [v["id"] for v in meta["videos"]]) == (FORMAT_VERSION, list(find_videos(folder))):
            return Index.load(cache)
    build(folder, cache, encoder, fps=fps, tiles=True).save()
    return Index.load(cache)


def average_precision(scores: np.ndarray, good: np.ndarray) -> float:
    ranked = good[np.argsort(-scores, kind="stable")]
    return float((np.cumsum(ranked) / np.arange(1, len(ranked) + 1))[ranked].mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--videos", nargs="+", default=[str(ROOT / "videos")],
                        help="folders searched together as one collection")
    parser.add_argument("--fps", type=float, default=4, help="densest frame rate to embed")
    parser.add_argument("--labels", default=str(ROOT / "eval/dev_queries.json"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    encoder = Encoder(args.model)
    embeddings, times, ids = [], [], []
    for folder in args.videos:
        index = cached_index(folder, encoder, args.fps)
        views = int(index.view.max()) + 1
        embeddings.append(index.embeddings.reshape(-1, views, index.embeddings.shape[1]))
        times.append(index.time_s[::views])
        ids.append(np.array([v["id"] for v in index.meta["videos"]])[index.video[::views]])
    embeddings, times, ids = (np.concatenate(part) for part in (embeddings, times, ids))
    rates = [fps for fps in (0.5, 1, 2, 4) if fps <= args.fps]

    rows = []
    for text_name, prepare in TEXTS.items():
        vectors = [encoder.encode_text(prepare(q["text"])) for q in labels]
        for fps in rates:
            keep = np.isclose((times * fps) % 1, 0, atol=0.15)
            for view_name, fuse in VIEWS.items():
                detail = {}
                for label, vector in zip(labels, vectors):
                    scores = fuse(embeddings[keep] @ vector)
                    good = (ids[keep] == label["video_id"]) & np.any(
                        [(times[keep] >= a) & (times[keep] <= b) for a, b in label["windows"]], axis=0)
                    best = int(scores.argmax())
                    detail[label["id"]] = {
                        "hit": bool(good[best]), "video_id": str(ids[keep][best]),
                        "time_s": float(times[keep][best]), "ap": round(average_precision(scores, good), 3)}
                rows.append({"model": args.model, "text": text_name, "fps": fps, "views": view_name,
                             "hits": sum(d["hit"] for d in detail.values()), "of": len(labels),
                             "mAP": round(float(np.mean([d["ap"] for d in detail.values()])), 3),
                             "detail": detail})
    Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")

    print(f"{args.model}: hits of {len(labels)} / mAP")
    print(f"{'text':15}{'views':19}" + "".join(f"{f'{fps} fps':>13}" for fps in rates))
    for text_name in TEXTS:
        for view_name in VIEWS:
            cells = [r for r in rows if r["text"] == text_name and r["views"] == view_name]
            print(f"{text_name:15}{view_name:19}" + "".join(f"{r['hits']:>5} / {r['mAP']:.3f}" for r in cells))
    print("\nmisses at 2 fps:")
    for r in rows:
        if r["fps"] == 2:
            missed = [f"{k}@{d['video_id']}:{d['time_s']:.1f}" for k, d in r["detail"].items() if not d["hit"]]
            print(f"  {r['text']:15}{r['views']:19}{' '.join(missed)}")


if __name__ == "__main__":
    main()
