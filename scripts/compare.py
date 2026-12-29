"""Checkpoint 1: summarise the saved ablations and bootstrap the differences between settings.

    python scripts/compare.py

Needs only the JSON files in results/, not the videos or a model.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TILES, FULL = "full+tiles, max", "full frame"
SPLITS = {"dev": ("ablation", "dev_queries"), "held-out": ("heldout", "heldout_queries")}
ORDERING = ["Q05", "T01", "T02", "T03", "H05"]  # queries with a before/after clause


def load(model: str, split: str, views=TILES, text="main event", fps=1) -> dict:
    prefix, labels = SPLITS[split]
    right = {q["id"]: q["video_id"] for q in json.loads((ROOT / f"eval/{labels}.json").read_text())}
    for row in json.loads((ROOT / f"results/{prefix}_{model}.json").read_text()):
        if (row["views"], row["text"], row["fps"]) == (views, text, fps):
            return {k: {**d, "video_ok": d["video_id"] == right[k]} for k, d in row["detail"].items()}
    raise KeyError((model, split, views, text, fps))


def difference(name: str, a: dict, b: dict, keys=None) -> None:
    """Paired bootstrap over queries of the mean average-precision difference a - b."""
    gaps = np.array([a[k]["ap"] - b[k]["ap"] for k in keys or a])
    means = np.random.default_rng(0).choice(gaps, (20000, len(gaps))).mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    print(f"{name:40}{gaps.mean():+.3f}   [{low:+.3f}, {high:+.3f}]   n={len(gaps)}")


def main() -> None:
    print(f"{'1 fps, main event':34}{'split':10}{'right moment':>13}{'right video':>13}{'mAP':>8}")
    for model in ("clip", "siglip2"):
        for views in (FULL, TILES):
            for split in SPLITS:
                d = load(model, split, views).values()
                print(f"{model + ', ' + views:34}{split:10}{sum(x['hit'] for x in d):>10}/{len(d)}"
                      f"{sum(x['video_ok'] for x in d):>10}/{len(d)}{np.mean([x['ap'] for x in d]):>8.3f}")

    def pooled(model, **setting):
        return {**load(model, "dev", **setting), **load(model, "held-out", **setting)}

    print(f"\n{'mAP difference, dev + held-out':40}{'mean':>6}   95% interval")
    difference("SigLIP2 - CLIP (tiles)", pooled("siglip2"), pooled("clip"))
    difference("tiles - full frame (SigLIP2)", pooled("siglip2"), pooled("siglip2", views=FULL))
    difference("tiles - full frame (CLIP)", pooled("clip"), pooled("clip", views=FULL))
    difference("2 fps - 1 fps (SigLIP2)", pooled("siglip2", fps=2), pooled("siglip2"))
    difference("no 'Find/Show' - raw (SigLIP2)", pooled("siglip2", text="no command"), pooled("siglip2", text="raw"))
    difference("main event - raw, ordering queries", pooled("siglip2"), pooled("siglip2", text="raw"), ORDERING)


if __name__ == "__main__":
    main()
