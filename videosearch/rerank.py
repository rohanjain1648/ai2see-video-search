"""Second look: a small vision-language model re-orders the best frames and checks the winner.

The first model turns a picture into one vector before it knows the question, so it can tell
which things are present but not which belong together. This one reads the picture and the
question together. Asking for a yes or no and comparing the two answers follows VQAScore
(Lin et al., ECCV 2024, https://arxiv.org/abs/2404.01291).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .delta_rule import speed_up
from .text import drop_command
from .weights import load_pretrained

REPO, REVISION = "Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"
WEIGHTS = "model.safetensors-00001-of-00001.safetensors"
PROMPT = ("<|im_start|>user\n<|vision_start|>{image}<|vision_end|>"
          'Does this picture show the following: "{question}"? Answer yes or no.<|im_end|>\n'
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")
CHECK_PROMPT = PROMPT.replace("<|vision_start|>{image}<|vision_end|>Does this picture", (
    "<|vision_start|>{scene}<|vision_end|><|vision_start|>{crop}<|vision_end|>"
    "The first picture shows a scene and the second a closer look at part of it. Do they"))
SHORTLIST, FINALISTS = 20, 5
CROP_PIXELS, SCENE_PIXELS = 512 * 512, 960 * 544
BATCH_PIXELS = 5 * CROP_PIXELS  # ten crops at a time need 200 MB more and are no faster
PATCH, MERGE = 16, 2  # the model sees 16-pixel patches, joined 2 x 2 into one token


def fit(width: int, height: int, pixels: int) -> tuple[int, int]:
    """Size with about this many pixels, close to the same shape, in whole 32-pixel tokens."""
    step = PATCH * MERGE
    scale = math.sqrt(pixels / (width * height)) / step
    columns, rows = max(1, round(width * scale)), max(1, round(height * scale))
    if min(columns, rows) == 1:  # a very long picture: spend the budget along its length
        longest = round(pixels / step ** 2)
        columns, rows = (longest, 1) if width > height else (1, longest)
    return columns * step, rows * step


def to_patches(pictures, size: tuple[int, int], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize RGB pictures to (width, height) and cut them up the way Qwen's vision tower expects."""
    width, height = size
    batch = torch.cat([
        F.interpolate(torch.tensor(p, device=device).permute(2, 0, 1)[None].float(), size=(height, width),
                      mode="bicubic", antialias=True, align_corners=False) for p in pictures])
    batch = batch.clamp(0, 255) / 127.5 - 1
    rows, columns = height // PATCH, width // PATCH
    batch = batch.reshape(len(pictures), 3, rows // MERGE, MERGE, PATCH, columns // MERGE, MERGE, PATCH)
    batch = batch.permute(0, 2, 5, 3, 6, 1, 4, 7)[:, :, :, :, :, :, None]
    batch = batch.expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)  # a still picture is a two-frame video
    grid = torch.tensor([[1, rows, columns]] * len(pictures), device=device)
    return batch.reshape(len(pictures) * rows * columns, -1), grid


class Judge:
    """Asks the vision-language model whether a picture shows what the question describes."""

    def __init__(self, device: str):
        from transformers import AutoTokenizer, Qwen3_5Model
        from transformers.utils import logging
        logging.set_verbosity_error()  # else it recommends optional faster kernels
        self.device, self.name = device, REPO
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = load_pretrained(Qwen3_5Model, REPO, REVISION, WEIGHTS, device, dtype, prefix="model.")
        speed_up(self.model)
        self.tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
        words = [[self.tokenizer.encode(word, add_special_tokens=False)[0] for word in spellings]
                 for spellings in (("Yes", "yes"), ("No", "no"))]
        # Its output layer is the word table again, so these four rows score the four answers.
        self.answers = self.model.get_input_embeddings()(torch.tensor(words)).to(device, torch.float32)

    def log_odds(self, question: str, pictures, pixels: int) -> np.ndarray:
        """log(P(yes) / P(no)) for each picture, shown at about this many pixels."""
        odds = np.empty(len(pictures), np.float32)
        sizes = [fit(p.shape[1], p.shape[0], pixels) for p in pictures]
        for size in sorted(set(sizes)):  # pictures of one size have equally long prompts: no padding
            members = [i for i, s in enumerate(sizes) if s == size]
            step = max(1, BATCH_PIXELS // (size[0] * size[1]))
            for start in range(0, len(members), step):
                part = members[start:start + step]
                odds[part] = self._batch(question, [pictures[i] for i in part], size)
        return odds

    def confirm(self, question: str, scene: np.ndarray, crop: np.ndarray) -> float:
        """log(P(yes) / P(no)) when the whole picture and the matching crop are shown together."""
        (scene, scene_grid), (crop, crop_grid) = (
            to_patches([p], fit(p.shape[1], p.shape[0], pixels), self.device)
            for p, pixels in ((scene, SCENE_PIXELS), (crop, CROP_PIXELS)))
        prompt = CHECK_PROMPT.format(scene=self._image(scene), crop=self._image(crop), question=question)
        return float(self._ask(prompt, 1, torch.cat([scene, crop]), torch.cat([scene_grid, crop_grid]))[0])

    def _batch(self, question: str, pictures, size: tuple[int, int]) -> np.ndarray:
        patches, grid = to_patches(pictures, size, self.device)
        prompt = PROMPT.format(image=self._image(patches[: len(patches) // len(pictures)]), question=question)
        return self._ask(prompt, len(pictures), patches, grid)

    @staticmethod
    def _image(patches: torch.Tensor) -> str:
        """The placeholders that one picture's patches will replace in the prompt."""
        return "<|image_pad|>" * (len(patches) // MERGE ** 2)

    @torch.inference_mode()
    def _ask(self, prompt: str, copies: int, patches: torch.Tensor, grid: torch.Tensor) -> np.ndarray:
        ids = self.tokenizer(prompt, add_special_tokens=False,
                             return_tensors="pt")["input_ids"].to(self.device).repeat(copies, 1)
        output = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=patches,
                            image_grid_thw=grid, use_cache=False,
                            mm_token_type_ids=(ids == self.model.config.image_token_id).int())
        last = output.last_hidden_state[:, -1].float()
        yes, no = torch.einsum("pd,awd->apw", last, self.answers).logsumexp(2)  # p pictures, a answers, w spellings
        return (yes - no).cpu().numpy()


def rerank(index, query_vector: np.ndarray, question: str, judge, shortlist: int = SHORTLIST,
           finalists: int = FINALISTS, extra: np.ndarray | float = 0.0) -> list[dict]:
    """The best frames of the first search in a new order, by the sum of three log-odds.

    similarity  the first model (plus `extra`), times the scale learned with its weights
    crop        the second model on the best-matching crop, where small things are clear
    scene       the second model on the whole picture, where positions are clear. This costs
                twice as much, so only the finalists get it, and they always rank first.

    `score` is the second model's probability of "yes".
    """
    question = drop_command(question).rstrip(" .")
    frames = index.shortlist(query_vector, shortlist, extra)
    pictures = index.pictures(frames)
    similarity = index.meta["logit_scale"] * np.array([f.score for f in frames])
    crop = judge.log_odds(question, [index.crop(p, f) for p, f in zip(pictures, frames)], CROP_PIXELS)
    order = np.argsort(-(similarity + crop), kind="stable")
    final, rest = order[:finalists], order[finalists:]
    scene = judge.log_odds(question, [pictures[i] for i in final], SCENE_PIXELS)
    placed = np.argsort(-(similarity[final] + crop[final] + scene), kind="stable")

    def row(i: int, scene_odds: float | None) -> dict:
        odds = crop[i] if scene_odds is None else (crop[i] + scene_odds) / 2
        return {"video_id": frames[i].video_id, "time_s": frames[i].time_s, "view": frames[i].view,
                "score": round(1 / (1 + math.exp(-odds)), 4), "first_rank": int(i) + 1,
                "similarity": round(frames[i].score, 4), "crop": round(float(crop[i]), 2),
                "scene": None if scene_odds is None else round(float(scene_odds), 2)}

    return [row(final[j], scene[j]) for j in placed] + [row(i, None) for i in rest]
