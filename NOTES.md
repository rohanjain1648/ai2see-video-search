# Notes: checkpoint 1

All five questions return a frame that shows the requested evidence
([contact sheet](results/contact_sheet.jpg)). On a wider set of 38 labelled test questions, the same
setup finds the right moment for 26 and the right video for 37.

## Run record

| | GPU (committed answers) | CPU only |
|---|---|---|
| Model | `google/siglip2-base-patch16-384` | `openai/clip-vit-base-patch32` |
| Weights revision | `f775b65a79762255128c981547af89addcfe0f88` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |
| Device | RTX 4050 Laptop 6 GB, fp16 | Core i5-13420H, fp32 |
| Frames processed | 3,600 decoded, 120 embedded as 1,080 views | same |
| Indexing time | 18.7 s, plus 11.3 s model load | 77.3 s, plus 5.4 s |
| Index size | 1.68 MB | 1.12 MB |
| Warm query latency | 33.8 ms median, 35.2 ms worst of 5 | 40.7 ms, 55.5 ms |

The laptop was on battery, so expect better times on mains power. Raw values: `results/index_*.json`,
`results/search_*.json`.

## Sampling: one frame per second

An event that lasts a second or longer always gets a frame, and cost grows linearly with the rate.
Going to 2 fps doubled the work and did not help (table below). The risk is an action shorter than a
second. `time_s` is the decoded frame's own timestamp, not sample number divided by rate, so it stays
right for variable frame rates; a test covers this.

## What was measured

23 questions on V1 and V2, and 15 on four one-minute clips from other MEVA cameras, searched together with
V1 and V2. Right moment means the top frame falls inside a labelled time window. mAP scores the whole
ranking, so it is less jumpy than counting top answers.

| At 1 fps | V1, V2: moment | mAP | Other cameras: moment | right video | mAP |
|---|---|---|---|---|---|
| CLIP B/32, full frame | 12/23 | 0.52 | 6/15 | 8/15 | 0.53 |
| CLIP B/32, tiles | 16/23 | 0.62 | 9/15 | 11/15 | 0.64 |
| SigLIP 2, full frame | 12/23 | 0.60 | 9/15 | 10/15 | 0.62 |
| **SigLIP 2, tiles** | 15/23 | 0.68 | **11/15** | **15/15** | **0.75** |

| Change | mAP difference | 95% interval |
|---|---|---|
| Add tiles (SigLIP 2) | +0.10 | +0.03 to +0.18 |
| SigLIP 2 instead of CLIP | +0.08 | +0.00 to +0.17 |
| 2 fps instead of 1 | -0.01 | -0.01 to +0.00 |
| Drop "Find" or "Show" from the question | -0.01 | -0.04 to +0.02 |
| Drop the before/after clause, 5 questions that have one | +0.37 | +0.12 to +0.60 |

- **Tiles are the clearest gain.** They cost nine times the work.
- **SigLIP 2 over CLIP is a close call.** Counting right moments, they are level: 26 and 25 of 38. SigLIP 2
  was chosen for picking the right video on unfamiliar cameras.
- **CLIP is the default without a GPU** because it is nearly as accurate there and SigLIP 2 would need
  about 14 minutes for these two clips (extrapolated from 270 views in 212 s).

## A surprising result: Q05 returned the bus that was gone

Asked for "a pedestrian walking left across the foreground after the bus and bicycle are gone", the plain
search returned the bus at 15.0 s, then the bicycle at 35.0 s.

**Explanation.** The embedding behaves like a list of things mentioned. It does not encode "gone", so naming
the bus pulls the search towards frames that show it.

**Test.** Keep the sentence and change only what is gone. If the explanation holds, absent objects should
stop attracting the search.

| Text searched | Top result in V2 |
|---|---|
| ...after the **bus and bicycle** are gone | 15.0 s, the bus (wrong) |
| ...after the **rain and snow** are gone | 59.0 s, the pedestrian |
| ...after the **tent and piano** are gone | 59.0 s, the pedestrian |
| no "after" clause | 59.0 s, the pedestrian |
| a parking lot with **no** bus | 21.0 s, the bus |

Rerun with `scripts/probe.py`. The explanation held, so the search now drops before/after clauses. This finds the requested event but does
**not** check the order: if a pedestrian also appeared before the bus, either could be returned.

## Where it still fails

- **Clothing and colour on small people.** "Striped maroon leggings" returns a pedestrian in the other video.
- **Interactions.** "A person bending over the pink bench" returns 47.0 s; it happens from 57.4 s.
- **Position and distance.** "A bus on the far road" returns the bus in the foreground.
- **Nothing is ever rejected.** A question about something absent still gets an answer.

## Tried and dropped

Reusing the vector of any tile that had not changed. Measured at 2 fps, it would skip 93% of the work on a
nearly still passage, but only 5% in V1 and none in a busy gym, so it did not earn its extra code.

## Limits of these numbers

- 38 questions is a small set, and the V1 and V2 questions also guided the design.
- The questions and labels were written by the coding agent, from frames at exact timestamps, and are
  accurate to about 0.5 s. Those for the other cameras were written before any model ran on those clips.
- One of those was corrected afterwards. H14 was marked from 10 s, but people are visible from the start. Both
  models were rescored. SigLIP 2 gained one right answer, and without it the interval for SigLIP 2 over CLIP
  would include zero.
- Two near misses, D10 and D11, are 0.3 s or less outside their windows and were left as misses.
