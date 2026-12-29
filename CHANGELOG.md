# Changelog

## Checkpoint 3

- `search` can answer `{"id": ..., "status": "NOT_FOUND"}`. The second model looks at the winning frame once more
  and has to confirm it. This also runs without an NVIDIA GPU, which now needs the second model's 1.7 GB of
  weights too. `search --no-check` gives the checkpoint 2 answers.
- `score` is now the second model's probability of "yes" in this check. `--min-score` changes the threshold.
- `scripts/rejection.py` chooses a threshold and counts kept and rejected answers. The contact sheet can show the
  frames that were turned down.

## Checkpoint 2

- A second model (Qwen3.5-0.8B) re-orders the best 20 frames of each search. It is on by default with an
  NVIDIA GPU. `search --no-rerank` gives the checkpoint 1 answers.
- `score` is now the second model's probability of "yes". With `--no-rerank` it is still the cosine similarity.
- The index also keeps a JPEG of every sampled frame. Its format changed, so older indexes must be rebuilt.
- Less memory for the same numbers: model files are read in small pieces, and each model's word table stays
  in its file, because a question needs only a few of its rows.
- Fixed: `scripts/evaluate.py` could reuse old vectors after the videos in a folder had changed.

## Checkpoint 1

- `index` and `search` commands with a saved index.
- SigLIP 2 (GPU) or CLIP B/32 (CPU), one frame per second, full frame plus eight tiles.
- Before/after clauses are dropped from the question before searching.
- Labelled test questions, ablation scripts and contact sheet.
