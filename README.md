# Find the moment

Search a folder of videos with a sentence and get back one video ID and timestamp per question.
Each video is embedded once; later searches only read the saved index.

![Best frame for each question](results/contact_sheet.jpg)

## Run it

Python 3.10 or newer. The first run downloads the model weights from Hugging Face: 3.2 GB with an NVIDIA GPU,
0.6 GB without.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

On Windows, PyPI's torch is CPU-only. For an NVIDIA GPU, install the CUDA build first:
`pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126`

**What runs depends on the hardware.** The committed answers used the GPU setup.

| | NVIDIA GPU | CPU only |
|---|---|---|
| First model: finds the best frames | SigLIP 2 | CLIP B/32 |
| Second model: re-orders the best 20 | Qwen3.5-0.8B | off |
| Right answers to the 13 questions | 11 | 9 |
| Free GPU memory needed | about 2 GB | none |
| Time per question, measured on a laptop | 3 to 8 s | 0.04 s |

Without a GPU, `--rerank` still turns the second model on, but it took 143 s for one question and 4.3 GB of memory
on this laptop, for 10 right answers instead of 9.

| `index` option | Default | Meaning |
|---|---|---|
| `--fps` | `1` | frames sampled per second of video |
| `--no-tiles` | off | embed whole frames only: 9 times less work, weaker on small objects |
| `--model` | `auto` | `siglip2-b16-384` or `clip-b32` |
| `--device` | `auto` | `cuda` or `cpu` |

| `search` option | Default | Meaning |
|---|---|---|
| `--rerank`, `--no-rerank` | on with a GPU | use the second model or not |
| `--shortlist` | `20` | frames per question shown to the second model; time grows with it |

## Output

```json
{"id": "Q11", "status": "FOUND", "video_id": "V4", "time_s": 33.0, "score": 0.5503}
```

- `time_s` is the timestamp of the frame that was scored, in seconds from the first frame of the MP4.
- `score` is from 0 to 1: how likely the second model is to say yes when asked whether the picture shows the
  question. It is the model's opinion, not a measured accuracy. Without the second model, `score` is the
  cosine similarity between question and picture, which only compares frames for one question.
- `status` is always `FOUND` at this checkpoint. There is no rejection yet.

## How it works

1. **Sample** one frame per second, keeping each frame's own timestamp (`videosearch/video.py`).
2. **Embed** nine views per frame: the full frame and eight overlapping square tiles, so that small and
   distant things keep more detail (`videosearch/encoder.py`).
3. **Save** the vectors, timestamps and a JPEG of each sampled frame to `index/` (`videosearch/index.py`).
   The index therefore contains footage. It is ignored by git; do not publish it.
4. **Search** by embedding the question and taking the 20 most similar frames of all videos. A before/after
   clause is dropped first, so only the requested event is searched (`videosearch/text.py`).
5. **Look again** with a model that reads the picture and the whole question together. It sees the
   best-matching crop of all 20 frames, then the whole picture of the best 5 (`videosearch/rerank.py`).

Why each choice was made, the measurements and the known failures are in [NOTES.md](NOTES.md).

## Check it

```bash
python -m pytest -q            # no download, GPU or footage needed
python scripts/contact_sheet.py --videos videos --queries queries.json --answers answers.json --out results/contact_sheet.jpg
python scripts/before_after.py --index index --labels eval/cp2_dev.json --out results/checkpoint2/dev.json
```

`scripts/before_after_sheet.py` draws the ranked frames, `scripts/hide_test.py` repeats the experiment behind
the Q11 explanation, and `scripts/probe.py` searches for any text you type. `scripts/fetch_heldout.py` rebuilds
the extra test clips. `scripts/evaluate.py` and `scripts/compare.py` belong to checkpoint 1.

**Earlier versions.** `search --no-rerank` returns the checkpoint 1 answers from a new index. The original code is
commit `0794531`; its answers to all 13 questions are in `results/checkpoint2/baseline_answers.json`.

Footage: MEVA, CC BY 4.0, see [CREDIT.txt](CREDIT.txt). No video is stored in this repository.
