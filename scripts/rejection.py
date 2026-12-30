"""Count what the rejection rule keeps and what it turns away. Needs no model and no videos.

    python main.py search --index index --queries eval/cp3_calibration.json --min-score 0 --out scores.json
    python scripts/rejection.py --labels eval/cp3_calibration.json --scores scores.json --choose

--min-score 0 never rejects, so the file holds the score of every question and any threshold
can be tried on it. Several files can be given, in the same order for both options; --mix then
shows what each threshold would give if more or fewer of the questions were impossible. Labels with an empty "where" are impossible: no video shows them. Labels
were written by the coding agent from decoded frames; main.py never reads them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

OUTCOMES = {  # (which frame was best, was it rejected): what that means
    ("right", False): "right answers", ("right", True): "genuine matches lost",
    ("wrong", False): "wrong moment shown", ("wrong", True): "wrong moment rejected",
    ("impossible", False): "false matches", ("impossible", True): "false matches rejected"}


def kind(label: dict, answer: dict) -> str:
    """Whether the best frame shows the event: right, wrong, or impossible if no video shows it."""
    if not label["where"]:
        return "impossible"
    windows = label["where"].get(answer["video_id"], [])
    return "right" if any(a <= answer["time_s"] <= b for a, b in windows) else "wrong"


def count(kinds: list[str], scores: np.ndarray, threshold: float) -> dict[str, int]:
    found = [OUTCOMES[k, bool(s < threshold)] for k, s in zip(kinds, scores)]
    return {name: found.count(name) for name in OUTCOMES.values()}


def choose(kinds: list[str], scores: np.ndarray) -> tuple[int, float, float]:
    """The most right decisions any threshold can reach, and the scores between which it does.

    A decision is right if a right frame is kept or an impossible question is rejected. Questions
    with a wrong frame are left out: both keeping and rejecting it are mistakes. If separate
    ranges tie, the widest one is returned.
    """
    use = np.array([k != "wrong" for k in kinds])
    keep, scores = np.array([k == "right" for k in kinds])[use], scores[use]
    edges = np.concatenate([[0], np.unique(scores), [1]])
    right = [int((keep == (scores >= (a + b) / 2)).sum()) for a, b in zip(edges, edges[1:])]
    ties = [i for i, r in enumerate(right) if r == max(right)]
    best = max(ties, key=lambda i: edges[i + 1] - edges[i])
    return right[best], float(edges[best]), float(edges[best + 1])


def separation(kinds: list[str], scores: np.ndarray) -> float:
    """How often a right answer scores above an impossible question (AUC, 0.5 is chance)."""
    good, bad = (scores[np.array([k == name for k in kinds])] for name in ("right", "impossible"))
    gaps = good[:, None] - bad[None]
    return float(((gaps > 0) + 0.5 * (gaps == 0)).mean())


def expected(kinds: list[str], scores: np.ndarray, threshold: float, share: float) -> float:
    """Part of the questions answered rightly if this share of them were impossible."""
    impossible = np.array([k == "impossible" for k in kinds])
    right = np.array([k == "right" for k in kinds])
    kept, rejected = (right & (scores >= threshold))[~impossible].mean(), (scores < threshold)[impossible].mean()
    return float((1 - share) * kept + share * rejected)


def main() -> None:
    from videosearch.search import MIN_SCORE
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True, nargs="+")
    parser.add_argument("--scores", required=True, nargs="+", help="answers written with --min-score 0")
    parser.add_argument("--threshold", type=float, default=MIN_SCORE)
    parser.add_argument("--choose", action="store_true", help="find the best threshold for these questions")
    parser.add_argument("--mix", action="store_true", help="compare thresholds for several shares of impossible questions")
    args = parser.parse_args()
    labels, answers = ([row for path in paths for row in json.loads(Path(path).read_text(encoding="utf-8"))]
                       for paths in (args.labels, args.scores))
    if [q["id"] for q in labels] != [a["id"] for a in answers] or any(a["status"] != "FOUND" for a in answers):
        sys.exit("error: --scores must answer every question of --labels, in the same order; use --min-score 0")
    kinds = [kind(q, a) for q, a in zip(labels, answers)]
    scores = np.array([a["score"] for a in answers])

    print(f"{len(kinds)} questions: {len(kinds) - kinds.count('impossible')} genuine, "
          f"{kinds.count('impossible')} impossible")
    print(f"a right answer scores above an impossible question in {separation(kinds, scores):.1%} of pairs")
    if args.choose:
        right, low, high = choose(kinds, scores)
        print(f"best threshold: {(low + high) / 2:.3f}, the middle of {low:.4f} to {high:.4f}, with {right} right "
              f"decisions of {len(kinds) - kinds.count('wrong')}")
    if args.mix:
        shares = (1 / 6, 1 / 4, 1 / 3, 1 / 2)
        print("\nright decisions if this part of the questions is impossible")
        print("threshold  " + "".join(f"{share:>8.0%}" for share in shares) + "   genuine kept  impossible rejected")
        for t in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.61, 0.65, 0.7):
            c = count(kinds, scores, t)
            print(f"{t:9.2f}  " + "".join(f"{expected(kinds, scores, t, share):8.1%}" for share in shares)
                  + f"{c['right answers']:>15}{c['false matches rejected']:>21}")
    before, after = count(kinds, scores, 0), count(kinds, scores, args.threshold)
    print(f"\n{'':26}{'always answer':>14}{f'reject < {args.threshold:g}':>16}")
    for name in OUTCOMES.values():
        print(f"{name:26}{before[name]:>14}{after[name]:>16}")
    print(f"{'correct in all':26}" + "".join(
        f"{c['right answers'] + c['false matches rejected']:>{width}}" for c, width in ((before, 14), (after, 16))))
    for name in ("genuine matches lost", "wrong moment shown", "false matches"):
        print(f"\n{name}:")
        for label, answer, k in zip(labels, answers, kinds):
            if OUTCOMES[k, answer["score"] < args.threshold] == name:
                note = f"  ({label['note']})" if label.get("note") else ""
                print(f"  {label['id']} {answer['video_id']} {answer['time_s']:g} s  {answer['score']:.2f}  "
                      f"{label['text']}{note}")


if __name__ == "__main__":
    main()
