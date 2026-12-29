"""Command line: `index` a folder of videos once, then `search` it by text."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

DEFAULT_FPS = 1.0


def load_queries(path: str) -> list[dict]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"queries file not found: {path}")
    queries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list):
        raise ValueError("queries file must hold a JSON array")
    for query in queries:
        if not isinstance(query, dict) or "id" not in query or not isinstance(query.get("text"), str):
            raise ValueError(f"each query needs an id and a text: {query!r}")
    return queries


def write_json(path: str, value) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def cmd_index(args) -> None:
    from videosearch.index import build
    from videosearch.video import find_videos
    find_videos(args.videos)  # fail on a bad path before loading a model
    from videosearch.encoder import Encoder, pick_device, pick_model
    started = time.perf_counter()
    device = pick_device(args.device)
    encoder = Encoder(pick_model(args.model, device), device)
    print(f"model {encoder.name} on {device}", file=sys.stderr, flush=True)
    encoder.load("image")
    load_seconds = time.perf_counter() - started
    index = build(args.videos, encoder, args.fps, args.tiles, args.batch_size)
    index.meta["model_load_seconds"] = round(load_seconds, 2)
    index.save(args.out)
    print(json.dumps({k: v for k, v in index.meta.items() if k != "videos"}, indent=2))


def cmd_search(args) -> None:
    from videosearch.index import Index
    queries = load_queries(args.queries)
    started = time.perf_counter()
    index = Index.load(args.index)
    from videosearch.encoder import Encoder  # after the cheap input checks
    from videosearch.text import main_event
    encoder = Encoder(index.meta["model"], args.device)
    index.best(encoder.encode_text("warm up"))
    load_seconds = time.perf_counter() - started
    answers, latencies = [], []
    for query in queries:
        tick = time.perf_counter()
        answers.append({"id": query["id"], "status": "FOUND",
                        **index.best(encoder.encode_text(main_event(query["text"])))})
        latencies.append((time.perf_counter() - tick) * 1000)
    write_json(args.out, answers)
    stats = {"model": encoder.name, "device": encoder.device, "queries": len(answers),
             "load_seconds": round(load_seconds, 2),
             "warm_query_ms_median": round(statistics.median(latencies), 2) if latencies else None,
             "warm_query_ms_max": round(max(latencies), 2) if latencies else None}
    print(json.dumps(stats), file=sys.stderr)
    if args.stats:
        write_json(args.stats, stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("index", help="embed every video once and save the index")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="auto", choices=["auto", "siglip2-b16-384", "clip-b32"],
                   help="auto: siglip2-b16-384 with an NVIDIA GPU, clip-b32 without")
    p.add_argument("--fps", type=float, default=DEFAULT_FPS, help="frames sampled per second")
    p.add_argument("--tiles", action=argparse.BooleanOptionalAction, default=True,
                   help="also embed overlapping square crops of each frame")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.set_defaults(run=cmd_index)
    p = commands.add_parser("search", help="answer a JSON file of queries from a saved index")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--stats", help="also write load time and warm query latency to this file")
    p.set_defaults(run=cmd_search)
    args = parser.parse_args()
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
