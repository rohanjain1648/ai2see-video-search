"""Pretrained image/text encoders behind one small interface."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
import torch.nn.functional as F

from .weights import load_pretrained


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    revision: str
    size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    max_text_tokens: int
    lowercase: bool
    logit_scale: float  # learned with the weights: turns cosine similarity into log-odds


# Revisions are pinned so that an index can always be rebuilt with the same weights.
MODELS = {
    "siglip2-b16-384": ModelSpec(
        "google/siglip2-base-patch16-384", "f775b65a79762255128c981547af89addcfe0f88",
        384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 64, True, 112.846),
    "clip-b32": ModelSpec(
        "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        224, (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711), 77, False, 100.0),
}


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_model(requested: str, device: str) -> str:
    """SigLIP 2 needs a GPU to be practical; without one CLIP is the default (see NOTES.md)."""
    if requested != "auto":
        return requested
    return "siglip2-b16-384" if device.startswith("cuda") else "clip-b32"


class Encoder:
    """Loads the image or text tower on first use, so each command pays for one tower."""

    def __init__(self, name: str, device: str = "auto"):
        self.name = name
        self.spec = MODELS[name]
        self.device = pick_device(device)
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self._mean = torch.tensor(self.spec.mean, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(self.spec.std, device=self.device).view(1, 3, 1, 1)

    def _load(self, model_class):
        from transformers.utils import logging
        logging.disable_progress_bar()
        logging.set_verbosity_error()  # else it lists every weight of the tower we leave out
        if not self.name.startswith("clip"):  # the pinned CLIP revision has no .safetensors file
            return load_pretrained(model_class, self.spec.repo, self.spec.revision, "model.safetensors",
                                   self.device, self.dtype)
        model, info = model_class.from_pretrained(
            self.spec.repo, revision=self.spec.revision, dtype=self.dtype, output_loading_info=True)
        if info["missing_keys"]:  # these would silently stay random
            raise RuntimeError(f"{self.spec.repo} has no weights for {sorted(info['missing_keys'])[:5]}")
        return model.to(self.device).eval()

    @cached_property
    def image_tower(self):
        if self.name.startswith("clip"):
            from transformers import CLIPVisionModelWithProjection as Tower
        else:
            from transformers import SiglipVisionModel as Tower
        return self._load(Tower)

    @cached_property
    def text_tower(self):
        if self.name.startswith("clip"):
            from transformers import CLIPTextModelWithProjection as Tower
        else:
            from transformers import SiglipTextModel as Tower
        return self._load(Tower)

    @cached_property
    def tokenizer(self):
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(self.spec.repo, revision=self.spec.revision)

    def load(self, tower: str) -> None:
        """Load now ("image" or "text") so that later timings exclude it."""
        getattr(self, f"{tower}_tower")

    def unload(self) -> None:
        """Give back the memory of everything that was loaded on first use."""
        for part in ("image_tower", "text_tower", "tokenizer"):
            self.__dict__.pop(part, None)
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    @staticmethod
    def _unit(features: torch.Tensor) -> np.ndarray:
        return F.normalize(features.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def views(self, frame: np.ndarray, boxes) -> torch.Tensor:
        """Crop and resize one RGB frame to a normalised batch, one row per box.

        Each box is resized to a square rather than centre-cropped, because a centre
        crop would discard 44% of a 16:9 frame.
        """
        image = torch.from_numpy(frame).to(self.device).permute(2, 0, 1)[None].float() / 255
        size = (self.spec.size, self.spec.size)
        crops = [F.interpolate(image[:, :, y0:y1, x0:x1], size=size, mode="bilinear",
                               antialias=True, align_corners=False)
                 for x0, y0, x1, y1 in boxes]
        return ((torch.cat(crops) - self._mean) / self._std).to(self.dtype)

    @torch.inference_mode()
    def encode_views(self, batch: torch.Tensor) -> np.ndarray:
        output = self.image_tower(pixel_values=batch)
        return self._unit(output.image_embeds if self.name.startswith("clip") else output.pooler_output)

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        """Embed text exactly as given, apart from the lowercasing SigLIP 2 was trained with."""
        if self.spec.lowercase:
            text = text.lower()
        tokens = self.tokenizer([text], padding="max_length", truncation=True,
                                max_length=self.spec.max_text_tokens, return_tensors="pt")
        inputs = {"input_ids": tokens["input_ids"].to(self.device)}
        if self.name.startswith("clip"):  # SigLIP is trained without a padding mask
            inputs["attention_mask"] = tokens["attention_mask"].to(self.device)
        output = self.text_tower(**inputs)
        return self._unit(output.text_embeds if self.name.startswith("clip") else output.pooler_output)[0]
