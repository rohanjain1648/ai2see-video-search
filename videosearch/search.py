"""Answer one question from the index, or decide that no video shows it."""
from __future__ import annotations

import math

import numpy as np

from .rerank import SHORTLIST, rerank
from .text import drop_command, main_event

# In the middle of the range with the most right decisions on eval/cp3_calibration.json,
# see scripts/rejection.py --choose and NOTES.md.
MIN_SCORE = 0.61


def find(index, query_vector: np.ndarray, question: str, judge=None, reorder: bool = True, check: bool = True,
         min_score: float = MIN_SCORE, shortlist: int = SHORTLIST) -> dict | None:
    """The best frame for a question, or None if the second model does not see the event in it.

    Some frame is always the best one, so its rank says nothing about whether the event is
    there. The check therefore asks the second model about the winning frame only, with the
    whole picture and the matching crop side by side. `score` is its probability of "yes".

    A before/after clause is left out of the check: one picture cannot show what came earlier.
    """
    answer, place = index.best(query_vector), 1
    if reorder:
        first = rerank(index, query_vector, question, judge, shortlist)[0]
        answer, place = {key: first[key] for key in ("video_id", "time_s", "score")}, first["first_rank"]
    if check:
        frame = index.shortlist(query_vector, place)[-1]
        picture = index.pictures([frame])[0]
        odds = judge.confirm(drop_command(main_event(question)).rstrip(" ."), picture, index.crop(picture, frame))
        answer["score"] = round(1 / (1 + math.exp(-odds)), 4)
        if answer["score"] < min_score:
            return None
    return answer
