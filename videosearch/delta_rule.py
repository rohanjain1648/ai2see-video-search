"""A faster way to compute the linear attention of the second model, with the same result.

18 of the 24 layers of Qwen3.5-0.8B read their tokens one after the other: every token corrects a
running summary of all earlier ones, so its correction depends on the corrections before it.
Within a block of 64 tokens this is a triangular system of equations, (I + L) x = b: row 2 needs
the solution of row 1, row 3 those of rows 1 and 2, and so on.

The version in transformers inverts (I + L) in a Python loop, one row at a time. That is 63 steps
per layer, each of which starts several small jobs on the GPU. A linear algebra library solves
the same system in one call.

Adapted from torch_chunk_gated_delta_rule in Hugging Face transformers 5 (Apache License 2.0),
models/qwen3_5/modeling_qwen3_5.py. The method is from Yang et al., "Parallelizing Linear
Transformers with the Delta Rule over Sequence Length", https://arxiv.org/abs/2406.06484
"""
import torch
import torch.nn.functional as F


def unit_length(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def gated_delta_rule(query, key, value, g, beta, chunk_size=64, use_qk_l2norm_in_kernel=True, **unused):
    """Attention output for whole sequences; takes the arguments that transformers passes.

    query, key, value  (batch, tokens, heads, dim)
    g                  (batch, tokens, heads), log of how much of the summary each token keeps
    beta               (batch, tokens, heads), how strongly each token corrects it
    """
    dtype, tokens = query.dtype, query.shape[1]
    if use_qk_l2norm_in_kernel:
        query, key = unit_length(query), unit_length(key)
    query, key, value, beta, g = (x.transpose(1, 2).float() for x in (query, key, value, beta, g))
    missing = -tokens % chunk_size  # fill up the last block; the added tokens change nothing before them
    query, key, value = (F.pad(x, (0, 0, 0, missing)).unflatten(2, (-1, chunk_size)) for x in (query, key, value))
    beta, g = (F.pad(x, (0, missing)).unflatten(2, (-1, chunk_size)) for x in (beta, g))
    query = query * query.shape[-1] ** -0.5

    kept = g.cumsum(-1)  # since the start of the block
    decay = (kept[..., :, None] - kept[..., None, :]).tril().exp().tril()
    corrections = key * beta[..., None]
    lower = corrections @ key.transpose(-1, -2) * decay  # L; its diagonal and upper half are never read
    known = torch.cat([value * beta[..., None], corrections * kept.exp()[..., None]], -1)
    solved = torch.linalg.solve_triangular(lower, known, upper=False, unitriangular=True)
    from_block, from_summary = solved.split([value.shape[-1], key.shape[-1]], -1)

    summary = value.new_zeros(*value.shape[:2], key.shape[-1], value.shape[-1])
    weights = query @ key.transpose(-1, -2) * decay
    out = []
    for i in range(query.shape[2]):
        change = from_block[:, :, i] - from_summary[:, :, i] @ summary
        out.append((query[:, :, i] * kept[:, :, i, :, None].exp()) @ summary + weights[:, :, i] @ change)
        remaining = (kept[:, :, i, -1:] - kept[:, :, i]).exp()[..., None]
        summary = summary * kept[:, :, i, -1, None, None].exp() + (key[:, :, i] * remaining).transpose(-1, -2) @ change
    return torch.cat(out, 2)[:, :, :tokens].transpose(1, 2).to(dtype), None


def speed_up(model, rule=gated_delta_rule) -> int:
    """Use this rule in every linear-attention layer of a Qwen3.5 model; returns how many there are."""
    layers = [layer.linear_attn for layer in model.language_model.layers if hasattr(layer, "linear_attn")]
    for layer in layers:
        layer.chunk_gated_delta_rule = rule
    return len(layers)
