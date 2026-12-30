"""Time the whole system: building the index, a cold start, and repeated questions.

    python scripts/benchmark.py --videos videos --queries queries.json --out results/checkpoint4/benchmark.json

The baseline and the final version differ in one thing only: whether the second model uses the
attention loop of the transformers library or videosearch/delta_rule.py. Everything else is the
same code, device, index, questions and picture sizes. They take turns, pass by pass, so that a
warmer or slower computer affects both.

A question's time runs from its text to its answer: both text embeddings, the search, reading and
decoding 20 stored pictures, re-ordering and the final check. The GPU is synchronized before every
look at the clock. No result is cached between questions; the vectors stay in memory, and after the
warm-up pass the operating system has the picture file in its cache. As in main.py, the two models
take turns on the GPU, so the text embeddings are timed first and added to the rest.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import load_queries, write_json  # noqa: E402

VERSIONS = ("baseline", "final")
LAUNCH = "import sys, videosearch.rerank as r, main; {change}sys.argv[0] = 'main.py'; main.main()"


def summary(ms: np.ndarray) -> dict:
    """Median and 95th percentile over all passes and questions; ms has one row per pass."""
    return {"median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "median_ms_of_each_pass": [round(float(m), 1) for m in np.median(ms, axis=1)]}


def compare(before: list, after: list) -> dict:
    """What the change does to the answers of the same questions; None is NOT_FOUND."""
    pairs = list(zip(before, after))
    both = [(a, b) for a, b in pairs if a and b]
    return {"questions": len(pairs), "same_decision": sum(bool(a) == bool(b) for a, b in pairs),
            "same_frame": sum((a["video_id"], a["time_s"]) == (b["video_id"], b["time_s"]) for a, b in both),
            "found_by_both": len(both),
            "largest_score_change": round(max((abs(a["score"] - b["score"]) for a, b in both), default=0), 4)}


def seconds(command: list[str]) -> float:
    """Wall time of a new process, from its start to its end."""
    started = time.perf_counter()
    subprocess.run([sys.executable, *command], cwd=ROOT, check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    return round(time.perf_counter() - started, 2)


def cold_start(version: str, index: str, question: dict) -> float:
    """A new process loads both models from the disk and answers one question."""
    change = "r.speed_up = lambda model: 0; " if version == "baseline" else ""
    with tempfile.TemporaryDirectory() as folder:
        one = Path(folder) / "one.json"
        one.write_text(json.dumps([question]), encoding="utf-8")
        return seconds(["-c", LAUNCH.format(change=change), "search", "--index", str(Path(index).resolve()),
                        "--queries", str(one), "--out", str(one)])


def repeated(index_folder: str, questions: list[dict], passes: int) -> tuple[dict, dict, dict]:
    """Times (version -> passes x questions, warm-up left out), first answers, and facts about the run."""
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    from videosearch.delta_rule import gated_delta_rule, speed_up
    from videosearch.encoder import Encoder
    from videosearch.index import Index
    from videosearch.rerank import Judge
    from videosearch.search import find
    from videosearch.text import main_event, split_order
    rules = dict(zip(VERSIONS, (torch_chunk_gated_delta_rule, gated_delta_rule)))
    index = Index.load(index_folder)
    encoder = Encoder(index.meta["model"], "auto")
    on_gpu = encoder.device.startswith("cuda")

    def clock(work):
        if on_gpu:
            torch.cuda.synchronize()
        started = time.perf_counter()
        result = work()
        if on_gpu:
            torch.cuda.synchronize()
        return (time.perf_counter() - started) * 1000, result

    def embed(text: str):
        parts = split_order(text)
        return encoder.encode_text(main_event(text)), encoder.encode_text(parts[2]) if parts else None

    text_ms, vectors = np.zeros((passes + 1, len(questions))), []
    for p in range(passes + 1):
        for q, question in enumerate(questions):
            text_ms[p, q], pair = clock(lambda: embed(question["text"]))
            vectors.append(pair)
    encoder.unload()
    judge = Judge(encoder.device)
    ms, answers = {v: text_ms.copy() for v in VERSIONS}, {v: [] for v in VERSIONS}
    for p in range(passes + 1):
        for version in VERSIONS:
            speed_up(judge.model, rules[version])
            for q, question in enumerate(questions):
                vector, other = vectors[q]
                spent, answer = clock(lambda: find(index, vector, question["text"], judge, on_gpu, other_vector=other))
                ms[version][p, q] += spent
                answers[version].append(answer)
        print(f"pass {p} of {passes}" + (" (warm-up)" if p == 0 else ""), file=sys.stderr, flush=True)
    n = len(questions)
    facts = {"device": torch.cuda.get_device_name() if on_gpu else platform.processor(), "torch": torch.__version__,
             "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if on_gpu else None,
             "text_embedding_median_ms": round(float(np.median(text_ms[1:])), 1),
             "answers_equal_in_every_pass": {v: all(a == b for a, b in zip(answers[v], answers[v][n:])) for v in VERSIONS}}
    return {v: ms[v][1:] for v in VERSIONS}, {v: answers[v][:n] for v in VERSIONS}, facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--index", default="indexes/benchmark", help="folder for the index that is built and used")
    parser.add_argument("--passes", type=int, default=3, help="measured passes of all questions, after one warm-up pass")
    parser.add_argument("--cold-starts", type=int, default=3, help="new processes per version")
    args = parser.parse_args()
    questions = load_queries(args.queries)
    build = seconds(["main.py", "index", "--videos", str(Path(args.videos).resolve()), "--out", str(Path(args.index).resolve())])
    meta = json.loads((Path(args.index) / "meta.json").read_text(encoding="utf-8"))
    print(f"index built in {build} s", file=sys.stderr, flush=True)
    cold = {v: [] for v in VERSIONS}
    for _ in range(args.cold_starts):
        for version in VERSIONS:
            cold[version].append(cold_start(version, args.index, questions[0]))
    print(f"cold starts {cold}", file=sys.stderr, flush=True)
    ms, answers, facts = repeated(args.index, questions, args.passes)
    report = {**facts, "questions": len(questions), "measured_passes": args.passes,
              "index": {"frames": meta["frames"], "vectors": meta["vectors"], "build_seconds_whole_process": build,
                        "build_seconds_without_model_loading": meta["indexing_seconds"],
                        "bytes_on_disk": sum(f.stat().st_size for f in Path(args.index).iterdir())},
              **{v: {"cold_start_seconds": cold[v], **summary(ms[v]),
                     "ms_of_each_question": {q["id"]: [round(float(t), 1) for t in ms[v][:, i]] for i, q in enumerate(questions)}}
                 for v in VERSIONS},
              "answers_compared": compare(answers["baseline"], answers["final"])}
    write_json(args.out, report)
    print(json.dumps({k: v if k not in VERSIONS else {n: x for n, x in v.items() if n != "ms_of_each_question"}
                      for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
