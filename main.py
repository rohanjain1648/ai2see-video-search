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
    index = build(args.videos, args.out, encoder, args.fps, args.tiles, args.batch_size)
    index.meta["model_load_seconds"] = round(load_seconds, 2)
    index.save()
    print(json.dumps({k: v for k, v in index.meta.items() if k != "videos"}, indent=2))


def cmd_search(args) -> None:
    from videosearch.index import Index
    if args.shortlist < 1:
        raise ValueError("--shortlist must be at least 1")
    if args.min_score is not None and not 0 <= args.min_score <= 1:
        raise ValueError("--min-score must be from 0 to 1")
    queries = load_queries(args.queries)
    started = time.perf_counter()
    index = Index.load(args.index)
    import numpy as np  # after the cheap input checks
    import torch
    from videosearch.encoder import Encoder
    from videosearch.search import MIN_SCORE, find
    from videosearch.text import main_event, split_order
    min_score = MIN_SCORE if args.min_score is None else args.min_score
    encoder = Encoder(index.meta["model"], args.device)
    encoder.encode_text("warm up")
    load_seconds = time.perf_counter() - started
    on_gpu = encoder.device.startswith("cuda")
    vectors, latencies = [], []
    for query in queries:
        tick = time.perf_counter()
        parts = split_order(query["text"]) if args.order else None
        vectors.append((encoder.encode_text(main_event(query["text"])),
                        encoder.encode_text(parts[2]) if parts else None))
        latencies.append(time.perf_counter() - tick)

    judge, reorder = None, on_gpu if args.rerank is None else args.rerank
    if reorder or args.check:
        from videosearch.rerank import Judge
        encoder.unload()  # the two models take turns, so that a small GPU can hold them
        started = time.perf_counter()
        judge = Judge(encoder.device)
        judge.log_odds("warm up", [np.zeros((512, 512, 3), np.uint8)], 512 * 512)
        load_seconds += time.perf_counter() - started
    answers = []
    for i, (query, (vector, other)) in enumerate(zip(queries, vectors)):
        tick = time.perf_counter()
        best = find(index, vector, query["text"], judge, reorder, args.check, min_score, args.shortlist, other)
        latencies[i] = (latencies[i] + time.perf_counter() - tick) * 1000
        answers.append({"id": query["id"], **({"status": "FOUND", **best} if best else {"status": "NOT_FOUND"})})
    write_json(args.out, answers)
    stats = {"model": encoder.name, "second_model": judge.name if judge else None, "device": encoder.device,
             "queries": len(answers), "load_seconds": round(load_seconds, 2),
             "warm_query_ms_median": round(statistics.median(latencies), 2) if latencies else None,
             "warm_query_ms_max": round(max(latencies), 2) if latencies else None,
             "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if on_gpu else None}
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
    p.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None,
                   help="let a second model re-order the best frames (default: only with an NVIDIA GPU)")
    p.add_argument("--shortlist", type=int, default=20, help="frames per question shown to the second model")
    p.add_argument("--check", action=argparse.BooleanOptionalAction, default=True,
                   help="let the second model confirm the best frame, or else answer NOT_FOUND")
    p.add_argument("--order", action=argparse.BooleanOptionalAction, default=True,
                   help='for "X after Y" or "X before Y", also look for Y on the right side of X in the same video')
    p.add_argument("--min-score", type=float, help="answer NOT_FOUND below this score, from 0 (always answer) to 1; "
                   "the default was chosen on labelled questions")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--stats", help="also write load time and warm query latency to this file")
    p.set_defaults(run=cmd_search)
    args = parser.parse_args()
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"error: {error}")
    except (RuntimeError, MemoryError) as error:
        if isinstance(error, RuntimeError) and "out of memory" not in str(error):
            raise
        sys.exit("error: out of memory. Close other programs, or run search with --no-rerank --no-check, which "
                 "needs much less memory but is less accurate and always answers FOUND.")


if __name__ == "__main__":
    main()
