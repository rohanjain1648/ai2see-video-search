# Changelog

## Checkpoint 4

- With a GPU, a question takes 28% to 58% less time, depending on the speed of the processor. The second model no longer goes through the attention loop of the
  transformers library (`videosearch/delta_rule.py`). Rounding can move an answer to another second of the same scene.
- For "X after Y" and "X before Y", `search` also looks for Y on the right side of X in the same video. The second model
  now reads only X. `search --no-order` gives the earlier behaviour.
- `--min-score` is 0.4 instead of 0.61 by default: fewer real events are rejected and more false matches get through.
- New: `scripts/benchmark.py` times indexing, a cold start and repeated questions. `scripts/rejection.py` accepts several
  files and compares thresholds for different mixes of questions with `--mix`.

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
