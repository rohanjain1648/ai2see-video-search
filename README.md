# Find the moment

Search a folder of videos with a sentence and get back one video ID and timestamp per question.
Each video is embedded once; later searches only read the saved index.

![Best frame for each question](results/contact_sheet.jpg)

## Run it

Python 3.10 or newer. The first run downloads the model weights from Hugging Face (1.5 GB for
SigLIP 2, 0.6 GB for CLIP).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python main.py index --videos videos --out index
python main.py search --index index --queries queries.json --out answers.json
```

On Windows, PyPI's torch is CPU-only. For an NVIDIA GPU, install the CUDA build first:
`pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126`

**The default model depends on the hardware:** SigLIP 2 with an NVIDIA GPU, CLIP B/32 without one,
because SigLIP 2 is about ten times slower on a CPU. The committed answers use SigLIP 2. To force
it anywhere, add `--model siglip2-b16-384` to the `index` command; `search` reads the model from the
index.

| `index` option | Default | Meaning |
|---|---|---|
| `--fps` | `1` | frames sampled per second of video |
| `--no-tiles` | off | embed whole frames only: 9 times less work, weaker on small objects |
| `--model` | `auto` | `siglip2-b16-384` or `clip-b32` |
| `--device` | `auto` | `cuda` or `cpu` |

## Output

```json
{"id": "Q03", "status": "FOUND", "video_id": "V2", "time_s": 34.0, "score": 0.1627}
```

- `time_s` is the timestamp of the frame that was scored, in seconds from the first frame of the MP4.
- `score` is the cosine similarity between the question and the best-matching view of that frame. Use
  it to compare frames for one question. It is not a probability and does not compare across models
  or questions. The five committed answers score 0.145 to 0.177.
- `status` is always `FOUND` at this checkpoint. There is no rejection yet.

## How it works

1. **Sample** one frame per second, keeping each frame's own timestamp (`videosearch/video.py`).
2. **Embed** nine views per frame: the full frame and eight overlapping square tiles, so that small and
   distant things keep more detail (`videosearch/encoder.py`).
3. **Save** the vectors, video IDs and timestamps to `index/` (`videosearch/index.py`).
4. **Search** by embedding the question and taking the most similar view across all videos. A
   before/after clause is dropped first, so only the requested event is searched (`videosearch/text.py`).

Why each choice was made, the measurements and the known failures are in [NOTES.md](NOTES.md).

## Check it

```bash
python -m pytest -q            # no model, GPU or footage needed
python scripts/compare.py      # reprints the comparison tables from results/
python scripts/contact_sheet.py --videos videos --queries queries.json --answers answers.json --out results/contact_sheet.jpg
```

`scripts/evaluate.py` reruns the experiments, `scripts/fetch_heldout.py` rebuilds the extra test clips,
and `scripts/probe.py` searches for any text you type.

Footage: MEVA, CC BY 4.0, see [CREDIT.txt](CREDIT.txt). No video is stored in this repository.
