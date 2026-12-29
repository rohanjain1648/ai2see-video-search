"""Load pretrained weights without keeping a second copy of them in memory."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import torch

_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def read_weights(model: torch.nn.Module, path: str | Path, piece: int = 2 ** 24) -> None:
    """Fill a model from a .safetensors file, about `piece` numbers at a time.

    On Windows the safetensors library reserves memory for the whole file, even to read one
    tower of it: 1.4 GB for SigLIP 2. A read-only map reserves none, and the numbers go
    straight to the device the model is on. Copying in pieces matters when the number format
    changes, because each copy is first converted in main memory. Weights the model does not
    use are skipped.
    """
    data = np.memmap(path, np.uint8, "r")
    start = 8 + int.from_bytes(data[:8].tobytes(), "little")
    header = json.loads(data[8:start].tobytes())
    wanted = dict(model.named_parameters())
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*not writable.*")  # it is only read
        for name in wanted.keys() & header.keys():
            dtype, (begin, end) = _DTYPES[header[name]["dtype"]], header[name]["data_offsets"]
            tensor = torch.frombuffer(data, dtype=dtype, offset=start + begin,
                                      count=(end - begin) // dtype.itemsize)
            source = torch.atleast_1d(tensor.view(header[name]["shape"]))
            target = torch.atleast_1d(wanted.pop(name))
            rows = max(1, piece * len(source) // source.numel())
            for first in range(0, len(source), rows):
                target[first:first + rows].copy_(source[first:first + rows])
    if wanted:  # these would silently stay random
        raise RuntimeError(f"{Path(path).name} has no weights for {sorted(wanted)[:5]}")


def load_pretrained(model_class, repo: str, revision: str, file: str, device: str, dtype: torch.dtype):
    """Build a Hugging Face model on the device and read its weights into it."""
    from huggingface_hub import hf_hub_download
    config = model_class.config_class.from_pretrained(repo, revision=revision)
    with torch.device(device):
        model = model_class._from_config(config, dtype=dtype)
    read_weights(model, hf_hub_download(repo, file, revision=revision))
    return model.eval()
