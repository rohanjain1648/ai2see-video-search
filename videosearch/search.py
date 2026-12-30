"""Answer one question from the index, or decide that no video shows it."""
from __future__ import annotations

import math

import numpy as np

from .rerank import SHORTLIST, rerank
from .text import drop_command, main_event, split_order

# Chosen on all labelled questions for a mix in which 1 of 6 is impossible, as in the public
# questions; see scripts/rejection.py --mix and REPORT.md. Checkpoint 3 used 0.61.
MIN_SCORE = 0.4


def around(index, other_vector: np.ndarray, order: str) -> tuple[np.ndarray, np.ndarray]:
    """For "X after Y": what do the other frames say about Y? Two cosine similarities per frame.

    evidence  how well Y is seen at its best on the required side of the frame: earlier in the same
              video for "after", later for "before"
    holds     0 if it is seen no better on the other side, else minus the difference
    """
    seen, video = index.similarity(other_vector), index.video[index.starts]
    evidence, holds = np.empty_like(seen), np.empty_like(seen)
    for v in np.unique(video):
        frames = np.flatnonzero(video == v)  # in order of time
        nothing = seen[frames].min()  # the first frame has nothing before it, the last nothing after it
        earlier = np.append(nothing, np.maximum.accumulate(seen[frames])[:-1])
        later = np.append(np.maximum.accumulate(seen[frames][::-1])[::-1][1:], nothing)
        required, other = (earlier, later) if order == "after" else (later, earlier)
        evidence[frames], holds[frames] = required, np.minimum(0, required - other)
    return evidence, holds


def find(index, query_vector: np.ndarray, question: str, judge=None, reorder: bool = True, check: bool = True,
         min_score: float = MIN_SCORE, shortlist: int = SHORTLIST,
         other_vector: np.ndarray | None = None) -> dict | None:
    """The best frame for a question, or None if the second model does not see the event in it.

    Some frame is always the best one, so its rank says nothing about whether the event is
    there. The check therefore asks the second model about the winning frame only, with the
    whole picture and the matching crop side by side. `score` is its probability of "yes".

    One picture cannot show what came earlier, so a before/after clause is left out of the
    check. `other_vector`, the text vector of the event in that clause, brings the order in:
    frames with that event on the required side rank higher, and `score` is multiplied by how
    likely the order holds. Without it, only the re-ordering reads the clause.
    """
    evidence, holds, scale = 0.0, None, index.meta["logit_scale"]
    if other_vector is not None:
        question, order, _ = split_order(question)
        evidence, holds = around(index, other_vector, order)
    answer, place = index.best(query_vector, evidence), 1
    if reorder:
        first = rerank(index, query_vector, question, judge, shortlist, extra=evidence)[0]
        answer, place = {key: first[key] for key in ("video_id", "time_s", "score")}, first["first_rank"]
    if check:
        frame = index.shortlist(query_vector, place, evidence)[-1]
        picture = index.pictures([frame])[0]
        odds = judge.confirm(drop_command(main_event(question)).rstrip(" ."), picture, index.crop(picture, frame))
        likely = 1.0 if holds is None else math.exp(scale * holds[frame.number])
        answer["score"] = round(likely / (1 + math.exp(-odds)), 4)
        if answer["score"] < min_score:
            return None
    return answer
