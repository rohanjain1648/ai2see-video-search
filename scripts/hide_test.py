"""Hide one thing at a time in a frame and see how much each model's Q11 score relied on it.

    python scripts/hide_test.py --videos videos --out results/checkpoint2/hide_test.json

Both columns are log-odds, so they can be compared: for the first model that is its cosine
similarity times its learned scale. The boxes were drawn by hand on two V4 frames to explain
one miss (see NOTES.md). They are used only here, never by the search.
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
from videosearch.rerank import CROP_PIXELS, Judge  # noqa: E402
from videosearch.text import drop_command  # noqa: E402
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
    encoder.unload()  # one model in memory at a time
    result, crops = {}, {}
    for time_s, frame in sample_frames(Path(args.videos) / "V4.mp4", 1.0):
        if time_s not in FRAMES:
            continue
        view, things = FRAMES[time_s]
        box = view_boxes(frame.shape[1], frame.shape[0], tiles=True)[view]
        images = [frame] + [hide(frame, b) for b in things.values()]
        cosine = encoder.encode_views(torch.cat([encoder.views(image, [box]) for image in images])) @ query
        crops[time_s] = [image[box[1]:box[3], box[0]:box[2]] for image in images]
        result[time_s] = {"cosine": cosine, "first": cosine * encoder.spec.logit_scale}
    encoder.unload()
    judge = Judge(encoder.device)
    for time_s, pictures in crops.items():
        scores = result[time_s]
        scores["second"] = judge.log_odds(drop_command(TEXT).rstrip("."), pictures, CROP_PIXELS)
        result[time_s] = {
            "cosine": round(float(scores["cosine"][0]), 4),
            "second model log-odds": round(float(scores["second"][0]), 2),
            "change in log-odds when hidden": {
                name: {model: round(float(scores[model][i] - scores[model][0]), 2) for model in ("first", "second")}
                for i, name in enumerate(FRAMES[time_s][1], 1)}}
    result = {f"V4 {time_s:g} s": value for time_s, value in sorted(result.items())}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
