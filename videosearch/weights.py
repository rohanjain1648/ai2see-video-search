"""Load pretrained weights without keeping a second copy of them, or anything unused, in memory."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import torch

_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def stored_tensors(path: str | Path) -> dict[str, torch.Tensor]:
    """The tensors of a .safetensors file, as read-only views of the file.

    On Windows the safetensors library reserves memory for the whole file, even to read one
    tower of it: 1.4 GB for SigLIP 2. Views of the file reserve none.
    """
    data = np.memmap(path, np.uint8, "r")
    start = 8 + int.from_bytes(data[:8].tobytes(), "little")
    tensors = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*not writable.*")  # it is only read
        for name, entry in json.loads(data[8:start].tobytes()).items():
            if entry.get("dtype") in _DTYPES:
                dtype, (begin, end) = _DTYPES[entry["dtype"]], entry["data_offsets"]
                tensors[name] = torch.frombuffer(data, dtype=dtype, offset=start + begin,
                                                 count=(end - begin) // dtype.itemsize).view(entry["shape"])
    return tensors


def read_weights(model: torch.nn.Module, path: str | Path, piece: int = 2 ** 24, prefix: str = "") -> None:
    """Fill a model from a .safetensors file, about `piece` numbers at a time.

    The numbers go straight to the device the model is on. Copying in pieces matters when the
    number format changes, because each copy is first converted in main memory. Weights the
    model does not use are skipped. `prefix` is what the file writes before the model's names.
    """
    stored = stored_tensors(path)
    wanted = {prefix + name: parameter for name, parameter in model.named_parameters()}
    with torch.no_grad():
        for name in wanted.keys() & stored.keys():
            source, target = torch.atleast_1d(stored[name]), torch.atleast_1d(wanted.pop(name))
            rows = max(1, piece * len(source) // source.numel())
            for first in range(0, len(source), rows):
                target[first:first + rows].copy_(source[first:first + rows])
    if wanted:  # these would silently stay random
        raise RuntimeError(f"{Path(path).name} has no weights for {sorted(wanted)[:5]}")


class WordTable(torch.nn.Module):
    """Takes word vectors from the model file when they are needed.

    A question uses a few dozen of the 250,000 words these models know. Keeping all of them
    ready would fill 0.4 GB of GPU memory for SigLIP 2 and 0.5 GB for Qwen3.5.
    """

    def __init__(self, path: str | Path, name: str, dtype: torch.dtype):
        super().__init__()
        self.table, self.dtype = stored_tensors(path)[name], dtype

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table[ids.cpu()].to(self.dtype).to(ids.device)


def load_pretrained(model_class, repo: str, revision: str, file: str, device: str, dtype: torch.dtype,
                    prefix: str = ""):
    """Fetch a Hugging Face model and build it on the device."""
    from huggingface_hub import hf_hub_download
    config = model_class.config_class.from_pretrained(repo, revision=revision)
    return build_model(model_class, config, hf_hub_download(repo, file, revision=revision), device, dtype, prefix)


def build_model(model_class, config, path: str | Path, device: str, dtype: torch.dtype, prefix: str = ""):
    """Build a model on the device and read its weights, except the word table."""
    for part in config.sub_configs:  # each part of a model would follow its own settings instead
        getattr(config, part).dtype = dtype
    reads_text = hasattr(config.get_text_config(), "vocab_size")
    if reads_text:
        config.get_text_config().vocab_size = 1  # a placeholder, replaced below
    with torch.device(device):
        model = model_class._from_config(config, dtype=dtype)
    if reads_text:
        placeholder = model.get_input_embeddings().weight
        name = next(name for name, parameter in model.named_parameters() if parameter is placeholder)
        model.set_input_embeddings(WordTable(path, prefix + name, dtype))
    read_weights(model, path, prefix=prefix)
    return model.eval()
