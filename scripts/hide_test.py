"""Hide one thing at a time in a frame and see how much of the Q11 score it carried.

    python scripts/hide_test.py --videos videos --out results/checkpoint2/hide_test.json

The boxes were drawn by hand on two V4 frames to explain one miss (see NOTES.md). They
are used only here, never by the search.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from videosearch.encoder import Encoder  # noqa: E402
from videosearch.video import sample_frames, view_boxes  # noqa: E402

TEXT = "Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor."
# time: (best-scoring view, {thing: box in 1920x1072 frame pixels})
FRAMES = {
    47.0: (6, {"jacket on the chair": (830, 740, 1017, 953),
               "black-jacket person (cut by the crop edge)": (1074, 450, 1117, 762),
               "walker at the back": (946, 395, 1007, 551),
               "person in the blue shirt": (865, 480, 951, 781),
               "bag by the wall": (818, 692, 864, 781),
               "snack table": (932, 542, 1085, 806)}),
    28.0: (7, {"jacket on the chair": (826, 738, 1016, 960),
               "black-jacket person and bag": (1097, 549, 1186, 758),
               "walkers at the back": (928, 357, 1002, 510),
               "person in the blue shirt": (845, 476, 949, 755),
               "man in grey": (1177, 474, 1281, 829),
               "snack table": (941, 542, 1104, 804)}),
}


def hide(frame: np.ndarray, box) -> np.ndarray:
    """Blur one box so strongly that only its average colour is left."""
    image = Image.fromarray(frame)
    image.paste(image.filter(ImageFilter.GaussianBlur(45)).crop(box), box[:2])
    return np.array(image)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default=str(ROOT / "videos"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    encoder = Encoder("siglip2-b16-384")
    query = encoder.encode_text(TEXT)
    del encoder.text_tower  # one tower in memory at a time
    result = {}
    for time_s, frame in sample_frames(Path(args.videos) / "V4.mp4", 1.0):
        if time_s not in FRAMES:
            continue
        view, things = FRAMES[time_s]
        box = view_boxes(frame.shape[1], frame.shape[0], tiles=True)[view]
        images = [frame] + [hide(frame, b) for b in things.values()]
        scores = encoder.encode_views(torch.cat([encoder.views(image, [box]) for image in images])) @ query
        result[f"V4 {time_s:g}s"] = {
            "score": round(float(scores[0]), 4),
            "change when hidden": {name: round(float(s - scores[0]), 4) for name, s in zip(things, scores[1:])}}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
