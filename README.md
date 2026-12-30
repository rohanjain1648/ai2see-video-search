# Find the moment

Search a folder of videos with a sentence and get back one video ID and timestamp per question, or `NOT_FOUND`
when no video shows it. Each video is embedded once; later searches only read the saved index.

![The answer to each question; frames that were turned down have a red border](results/contact_sheet.jpg)

## Run it

Python 3.10 or newer. The first run downloads the model weights from Hugging Face: 3.2 GB with an NVIDIA GPU,
2.3 GB without.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

On Windows, PyPI's torch is CPU-only. For an NVIDIA GPU, install the CUDA build first:
`pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126`

**What runs depends on the hardware.** The committed `answers.json` used the GPU setup;
[the answers without a GPU](results/checkpoint4/cpu_answers.json) are kept for comparison.

| | NVIDIA GPU | CPU only |
|---|---|---|
| First model: finds the best frames | SigLIP 2 | CLIP B/32 |
| Second model (Qwen3.5-0.8B): re-orders the best 20 | on | off |
| Second model: confirms the winner, or answers `NOT_FOUND` | on | on |
| Right answers to the 24 questions | 20 | 14 |
| Free GPU memory needed | about 2 GB | none |
| Main memory needed | 4.0 GB | 4.4 GB |
| Time per question, measured on a laptop | 3.1 s, on battery 4.5 s | 12 to 24 s |

Without a GPU, `--rerank` turns the re-ordering on as well, but one question then took 143 s.
`--no-rerank --no-check` uses the first model alone: 0.05 s per question and 1.5 GB of memory, but it is less accurate and
always answers `FOUND`.

| `index` option | Default | Meaning |
|---|---|---|
| `--fps` | `1` | frames sampled per second of video |
| `--no-tiles` | off | embed whole frames only: 9 times less work, weaker on small objects |
| `--model` | `auto` | `siglip2-b16-384` or `clip-b32` |
| `--device` | `auto` | `cuda` or `cpu` |

| `search` option | Default | Meaning |
|---|---|---|
| `--rerank`, `--no-rerank` | on with a GPU | let the second model re-order the best frames or not |
| `--shortlist` | `20` | frames per question that are re-ordered; time grows with it |
| `--check`, `--no-check` | on | let the second model confirm the winner, or always answer `FOUND` |
| `--min-score` | `0.4` | answer `NOT_FOUND` below this score |
| `--order`, `--no-order` | on | for "X after Y" or "X before Y", also look for Y on the right side of X, or ignore it |

## Output

```json
{"id": "Q11", "status": "FOUND", "video_id": "V4", "time_s": 33.0, "score": 0.6795}
{"id": "Q14", "status": "NOT_FOUND"}
```

- `time_s` is the timestamp of the frame that was scored, in seconds from the first frame of the MP4.
- `score` is from 0 to 1: how likely the second model is to say yes when it is shown the winning frame and asked
  whether it shows the question. For a question with "after" or "before" it is multiplied by how likely the order
  holds. It is the model's opinion, not a measured accuracy.
- With `--no-check`, `score` is the re-ordering score of checkpoint 2, or the cosine similarity between question and
  picture if `--no-rerank` is given too. Those only compare frames for one question and cannot tell if it is there.

## How it works

1. **Sample** one frame per second, keeping each frame's own timestamp (`videosearch/video.py`).
2. **Embed** nine views per frame: the full frame and eight overlapping square tiles, so that small and
   distant things keep more detail (`videosearch/encoder.py`).
3. **Save** the vectors, timestamps and a JPEG of each sampled frame to `index/` (`videosearch/index.py`).
   The index therefore contains footage. It is ignored by git; do not publish it.
4. **Search** by embedding the question and taking the 20 most similar frames of all videos. "X after Y" and
   "X before Y" are split first (`videosearch/text.py`). Only X is searched for, and a frame gains by how well Y is
   seen earlier or later in the same video, as the question asks (`videosearch/search.py`).
5. **Look again** with a model that reads the picture and the question together. It sees the best-matching crop
   of all 20 frames, then the whole picture of the best 5 (`videosearch/rerank.py`). Its attention is computed
   without the library's slow loop (`videosearch/delta_rule.py`).
6. **Check** the winner. The same model sees its whole picture and its crop side by side and says whether they show
   the question. If its yes is too weak, or the order is wrong, the answer is `NOT_FOUND` (`videosearch/search.py`).

**[REPORT.md](REPORT.md)** has the final measurements, the trade-offs and two failures on two pages.
[NOTES.md](NOTES.md) explains the choices of the earlier checkpoints, and [AGENT_LOG.md](AGENT_LOG.md) how the coding
agent was used.

## Check it

```bash
python -m pytest -q            # no download, GPU or footage needed
python scripts/rejection.py --labels eval/cp4_queries.json --scores results/checkpoint4/queries.json
python scripts/contact_sheet.py --videos videos --queries queries.json --answers answers.json --scores results/checkpoint4/queries.json --out results/contact_sheet.jpg
python scripts/benchmark.py --videos videos --queries queries.json --out results/checkpoint4/benchmark.json   # about 20 minutes
```

`scripts/rejection.py` counts what the rejection rule keeps and turns away; `--choose` and `--mix` compare thresholds. `scripts/before_after.py` and `scripts/before_after_sheet.py` compare the order of the frames with and
without the second model, `scripts/hide_test.py` repeats the experiment behind the Q11 explanation, and
`scripts/probe.py` searches for any text you type. `scripts/fetch_heldout.py` rebuilds the extra test clips.
`scripts/evaluate.py` and `scripts/compare.py` belong to checkpoint 1.

**Earlier versions.** The same index also gives the older answers, apart from rounding:
`search --no-order --min-score 0.61` those of checkpoint 3 (commit `c364f25`), `search --no-order --no-check` those of
checkpoint 2 (`8352e70`), and `search --no-order --no-check --no-rerank` those of checkpoint 1 (`0794531`).

Footage: MEVA, CC BY 4.0, see [CREDIT.txt](CREDIT.txt). No video is stored in this repository.
