# Notes: checkpoint 2

A second model now re-reads the 20 best frames of each search and puts them in a new order. It fixes two of
the four new misses and breaks none of the 13 questions. On labelled test questions the first answer is right for
30 of 38 instead of 23, and for 28 of 34 instead of 23 on questions kept aside. The price is time:
3 to 8 seconds per question on a laptop GPU instead of milliseconds.

## Before and after

| | Before (frozen checkpoint 1) | After |
|---|---|---|
| Q01-Q09 | all right | all right |
| Q10 red top, left of the chairs | V3 14.0 s, miss | **V3 8.0 s, right** |
| Q11 black jacket, bending over a bag | V4 47.0 s, miss | **V4 33.0 s, right** |
| Q12 light blue, reaching for the drinks | V3 55.0 s, miss | V3 54.0 s, miss |
| Q13 blue shirt, getting up | V4 54.0 s, miss | V4 13.0 s, miss |

The picture shows the best three frames for each question before and after, as the crops that matched. Green is
right, red is wrong, and `#14 > #1` means that the frame moved from place 14 to place 1.
[The same for Q01-Q09](results/checkpoint2/before_after_earlier.jpg).

![Ranked frames before and after, Q10 to Q13](results/checkpoint2/before_after.jpg)

Full answers: [before](results/checkpoint2/baseline_answers.json), [after](answers.json).

## The miss: Q11

> Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor.

The frozen baseline returns V4 at 47.0 s, where nobody is bending. The person bends from 26.0 to 35.3 s.
The best of those frames, 34.0 s, is ranked 7th of 240 (0.159 against 0.166).

**What the footage shows.** The crop that won at 47.0 s cuts the black-jacket person in half at its right
edge. What it shows in full is a black jacket hanging on a chair, a different person with tied-up hair
walking at the back, and a bag by the wall.

**Explanation.** Each crop becomes one vector before any question is known. That vector records which things
are present, not which belongs to whom. A jacket on a chair therefore counts as much as a jacket on the
person bending.

**Test.** Blur one thing at a time in the crop and score it again (`scripts/hide_test.py`). The numbers are
changes in log-odds, so the two models can be compared.

| Hidden (first / second model) | 47.0 s, wrong frame | 28.0 s, right frame |
|---|---|---|
| The jacket on the chair | **-3.3 / -0.2** | +0.1 / +1.0 |
| The black-jacket person | -0.6 / -1.3 (cut in half) | **-5.4 / -4.3** (with the bag) |
| Whoever is walking at the back | -0.7 / -0.3 | +0.2 / 0.0 |
| The person in the blue shirt | -0.2 / +0.4 | 0.0 / +0.4 |
| The snack table | -0.1 / +0.5 | -1.2 / +1.2 |

The first model lost most when the unworn jacket was hidden: that jacket won the search. The second model
hardly noticed it.

**Automated test.** `test_an_unworn_jacket_does_not_beat_a_worn_one` in `tests/test_pipeline.py` repeats this miss
in a small drawn video, where a red jacket lies apart from a blue person in every frame but one. Simple stand-ins
replace the two models. The first alone picks a wrong frame; with the second look the right frame wins. The test
checks that the pipeline can fix such a miss, not that the real models see well.

## Prediction and outcome

The left column is copied from commit `3b11f75`, made before the second model was run on any question.

| Predicted | Outcome |
|---|---|
| **Q11** moves into 26.0-35.3 s. | Yes: 33.0 s |
| **Q10, Q12 and Q13** can also be fixed, because their right frames are already ranked 2, 2 and 4. Q13 is the least certain: only one sampled frame shows the person getting up. | Q10 yes, **Q12 and Q13 no**. The frame ranked 2 for Q12 was wrongly labelled (see Limits); its best right frame was ranked 3. |
| **E06, D05 and D13** stay wrong. Their right frames are ranked 52, 30 and 69, so the second model never sees them. | Yes, all three |
| **Q01-Q09** stay right. The risk is small things, such as the hydrant in Q07, if the second model sees less detail than the crops did. | Yes, after one fix (see Regressions) |
| **If the explanation is right**, hiding the jacket on the chair will barely change the second model's score. | Yes: -0.2, against -3.3 for the first model |
| **Cost:** from 7 ms to more than a second per question, about 2 GB more GPU memory, and a 1.7 GB download. | 3 to 8 s, 0.8 GB more, 1.7 GB |

**Why Q12 failed.** The answer, 54.0 s, shows the right person with an outstretched arm, but the arm goes to a
bin beside the table. The real reach, 42.4 to 51.4 s, is ranked lower: the person faces the camera there, and the
denim jacket looks darker than from behind.

**Why Q13 failed.** The person gets up at 10 s and stands in the same place from 11 to 13 s. The right frame rose
from place 4 to place 2, only 0.07 log-odds behind 13.0 s. That gap is within the rounding noise described under
Limits.

## How the second look works

The second model, Qwen3.5-0.8B, is asked "Does this picture show the following ... yes or no". The answer is
its log-odds of yes against no. Three log-odds are added: the first model's similarity (multiplied by the
scale that comes with its weights, so nothing is tuned), the second model on the best crop, and the second
model on the whole picture. The whole picture costs twice as much, so only the best 5 get it.

Right first answers are too coarse to choose settings with 38 questions. The table shows how often a right
frame scores above a wrong one, for the 25 questions whose shortlist holds both (`scripts/variants.py`). Chance
is 0.5.

| Scores added up | Right above wrong | Difference from the one used, 95% interval |
|---|---|---|
| First model alone | 0.76 | -0.14  (-0.25 to -0.05) |
| Second model on the crop | 0.86 | -0.05  (-0.11 to -0.01) |
| Second model on the whole picture | 0.88 | -0.03  (-0.10 to +0.06) |
| First model + crop | 0.87 | -0.03  (-0.09 to +0.01) |
| **All three (used)** | **0.90** |  |
| All three, stricter prompt | 0.90 | 0.00  (-0.02 to +0.01) |
| All three, sharper crop (704 px) | 0.90 | 0.00  (-0.04 to +0.03) |

All three together score highest, but only the first model alone and the crop alone are reliably worse. A stricter
prompt and a sharper crop made no difference, so the simpler and cheaper versions stayed. A model with 2 billion
parameters might do better, but its 4.3 GB of weights do not fit in this laptop's free memory.

## Test questions

| | First answer right | Visible for under 30 s | mAP |
|---|---|---|---|
| 38 questions on V1-V4, used for design | 23 -> **30** | 12 -> 19 of 27 | 0.64 -> 0.70 |
| 34 questions kept aside, V1-V4 with six other MEVA clips | 23 -> **28** | 4 -> 7 of 12 | 0.68 -> 0.72 |

The gain holds on the questions kept aside: 15 percentage points, with a 95% interval from 3 to 26.

## Regressions

- **Q05, found and fixed during development.** The first version gave the second model the shortened question,
  "a pedestrian walking left across the foreground", and someone crossing the gym won. The second model now
  reads the whole question. The first model still needs the short one, because naming the bus attracts it.
- **Questions kept aside:** none.

## Cost

| | Before | After |
|---|---|---|
| Time per question (median) | 7 ms; 28 ms when the laptop slows down | 3.2 s; up to 7.5 s when it slows down |
| Peak GPU memory in search | 0.5 GB | 1.4 GB |
| Peak main memory reserved by search | 4.5 GB | 4.3 GB |
| Loading models before the first question | 18 s | 13 s |
| Indexing four one-minute clips | 28.9 s | 28.4 s |
| Index size | 3.3 MB | 65 MB, of which 62 MB are pictures |
| Model download | 1.5 GB | 3.2 GB |

RTX 4050 Laptop. It slows down when hot or on battery: the 38 test questions took 3.2 s each, but the run that
wrote the committed answers took 5.9 s (`results/checkpoint2/search.json`) and a repeat on battery 7.5 s. The
pictures are stored so that search does not need the videos.

The first working version reserved 5.6 GB and sometimes ran out of memory on this laptop. Copying weights in small
pieces, dropping the first tokenizer and scoring five crops at a time instead of ten saved 0.8 GB. Leaving each
model's word table in its file saved 0.5 GB more, and 0.7 GB on the GPU. The second model's output stayed the same,
bit for bit, on 100 pictures.

**Without a GPU** the second model stays off, and CLIP alone finds 9 of the 13
([answers](results/checkpoint2/cpu_answers.json)). With `--rerank` it finds 10, now with Q13
([answers](results/checkpoint2/cpu_rerank_answers.json), computed on the GPU to save time). On the CPU I timed only
Q11: 143 s and 4.3 GB of main memory, on battery, with the same frame as on the GPU.

## Where it still fails

- **Outside the best 20**, a right frame is never seen again. This limits E06, D05 and D13.
- **Movement.** One still picture hardly shows whether someone is getting up or already standing (Q13).
- **Right for the wrong reason.** The crop that matched Q06 shows a magazine on the front bench, not the
  camouflage backpack. The time counts only because the backpack is in view for the whole minute.
- **Order in time** is read by the second model but not checked against the video.
- **Nothing is ever rejected.** Every question still gets an answer.

## Limits of these numbers

- **Rounding decides close calls.** The second model computes in 16 bits. Scoring the same crops in batches of 1, 5
  or 10 should change nothing, but it moves their log-odds by about 0.14, at most 0.46. With batches of ten instead
  of five, Q13 was right, and three of the questions kept aside changed sides (27 right instead of 28). One question
  more or less therefore means nothing. Of the 13 supplied questions only Q13 is that close: for Q01-Q10 all five
  finalists are right, Q11 leads by 1.4 and Q12 trails by 4.4. Keeping the model's running sum in 32 bits
  hardly helped (0.12), and scoring one crop at a time takes three times as long.
- Questions and labels were written by the coding agent. The label of Q12 first included 53.4 to 54.3 s and was
  corrected when the answer was checked by eye, which turned one right answer into a miss.
- The settings were chosen on the first set. The second set was scored only after the design was frozen
  (`b3b49fe`), and again after each of two later changes to memory use.

---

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
