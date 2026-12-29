"""Show the best moments for free text, embedded exactly as typed (no query rewriting).

    python scripts/probe.py --index index "a white bus" "a white bus after it has gone"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from videosearch.encoder import Encoder  # noqa: E402
from videosearch.index import Index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="index")
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--gap", type=float, default=3, help="minimum seconds between listed moments")
    parser.add_argument("texts", nargs="+")
    args = parser.parse_args()
    index = Index.load(args.index)
    encoder = Encoder(index.meta["model"])
    for text in args.texts:
        scores = index.embeddings @ encoder.encode_text(text)
        chosen = []
        for row in scores.argsort()[::-1]:
            video, time_s = index.meta["videos"][index.video[row]]["id"], float(index.time_s[row])
            if all(video != v or abs(time_s - t) >= args.gap for v, t, _ in chosen):
                chosen.append((video, time_s, float(scores[row])))
            if len(chosen) == args.top:
                break
        print(f"{text}\n    " + "   ".join(f"{v} @ {t:.1f}s ({s:.3f})" for v, t, s in chosen))


if __name__ == "__main__":
    main()
