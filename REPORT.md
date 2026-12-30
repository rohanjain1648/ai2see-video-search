# Report: checkpoint 4

A question now takes 3.1 s (median, laptop GPU). The baseline took 7.4 s in the benchmark and 4.3 s in a separate run, so
the change saves 28% to 58% of the time, with the same decision on all 24 public questions. Search also uses the order
of events, and it turns down fewer real matches. Judged by labels made from the frames, 20 of the 24 answers are right;
the frozen checkpoint 3 code gets 17. The public questions helped to choose the new threshold, so 20 of 24 is not an
independent test result.

## One bottleneck, one change

Nearly all of a question's time goes to the second model (Qwen3.5-0.8B), which re-orders the 20 best frames and checks
the winner. Timing its parts showed that 2.4 of 4.0 s went into one function. In 18 of its 24 layers, every block of 64
tokens needs the solution of a triangular system of equations. The `transformers` library finds it row by row, in a
Python loop of 63 steps. [`videosearch/delta_rule.py`](videosearch/delta_rule.py) solves the same system with one call
to `torch.linalg.solve_triangular`.

The baseline is the same program with the library's function. Both versions took turns, pass by pass, in one process,
with the same GPU, index, 24 questions and picture sizes (crops of 512 x 512 pixels, whole pictures of 960 x 544).

| | Baseline | Final |
|---|---|---|
| Indexed frames | 240 (2,160 vectors) | same |
| Time to build the index, from video to saved vectors | 43 s, of which 28 s without loading the model | same |
| Index on disk | 65 MB: 62 MB of pictures, 3.3 MB of vectors | same |
| Cold start: new process to first answer, median of 3 | 24.9 s | 22.2 s |
| **Warm, median** | **7.36 s** | **3.09 s** |
| **Warm, 95th percentile** | **8.25 s** | **3.27 s** |
| Warm, fastest and slowest | 4.06 and 8.77 s | 2.90 and 3.43 s |

Measured on an RTX 4050 Laptop GPU on mains power. A warm time covers one question from its text to its answer: text
embedding, search, reading 20 pictures, re-ordering and the final check. One warm-up pass was followed by three passes
of all 24 questions, so there are 72 times per version. The GPU is synchronized before every look at the clock.
**Caching:** no result is kept between questions. The vectors stay in memory, and the operating system has the picture
file in its cache; at a cold start it also has the model files. The two models take turns on the GPU, so the text
embedding (9 ms) is timed first and added. [`scripts/benchmark.py`](scripts/benchmark.py) repeats all this;
[raw numbers](results/checkpoint4/benchmark.json).

**The baseline had two speeds.** For 14 questions in a row it took 4.1 to 5.3 s, for the other 58 it took 6.8 to 8.8 s. A
Python loop depends on the speed of the processor, which probably changed; it was not logged in this run. Separate runs
of `search` had medians of 4.3 s ([before](results/checkpoint4/baseline_search.json)) and 3.1 s
([after](results/checkpoint4/search.json)), so 28% is the safer number to expect. Without a GPU the change saves
nothing: one check took about 12 s with either version.

**Trade-off in evidence quality.** The equations are the same, but 16-bit numbers round differently. All 24 decisions
agree and 17 of 20 frames are identical. The others (Q01, Q04, Q10) show the same scene at another second and are still
right. Scores moved by up to 0.11. On 127 older questions the right decisions went from 105 to 104: two answers became
wrong and one became right.

## Event order

"X after Y" is split into the event X and the other event Y, and the first model scores every frame for Y too. A frame
ranks higher if Y is seen well on its required side in the same video: earlier for "after", later for "before". If Y is
seen better on the other side, the final score drops by that difference. This costs one more text embedding.

| Right decisions on questions with "after" or "before" | Checkpoint 3 | Final |
|---|---|---|
| 28 questions used to choose the rule (V1-V4) | 12 | 19 |
| 16 questions kept aside (three other clips) | 6 | 8 |

The gain on the questions kept aside could be chance. The rule works if the first model recognises Y, like a bus or a
cyclist, and does little for small actions like a handshake. It only compares the two sides of a frame, so it does not
notice when Y never happens in that video.

## Threshold

Checkpoint 3 rejected below 0.61, chosen on questions of which more than half were impossible. In the public questions
it is 4 of 24. Over all 192 labelled questions, **0.40** keeps 71 instead of 66 of 106 real events and rejects 70 instead
of 78 of 86 impossible ones. If 1 in 6 questions is impossible, that is 2 points better; at 1 in 3 it makes no
difference; at 1 in 2 it is 2 points worse (`scripts/rejection.py --mix`). No labelled questions are left to test it.

## Two failures

**Q22, V2 at 17.0 s; right would be 17.6 to 21.7 s.** "Show the bus crossing in front of the orange lift, before the
cyclist appears." The order is right, but at 17 s the bus has not quite reached the lift. The ranking adds up the scores
of both models. The second model prefers the crop at 18 s (log-odds 2.2 against 1.8), but the first model prefers 17 s by
1.6, and that decides. At 19 and 20 s the bus hides most of the lift, and the crop's log-odds fall to -3.3 and -3.9. So
the pictures that show the event best show the lift least. Averaging each frame with its neighbours did not help: on 34
questions kept aside at checkpoint 2, right answers fell from 28 to between 24 and 26.

**Q13, V4 at 13.0 s; right would be 9.2 to 10.1 s.** "Find a person in a blue shirt getting up from the chair behind the
snack table." At 13 s the person stands and points across the table. Getting up takes less than a second, so only the
frame at 10 s shows it, and in a still picture it looks like leaning or standing. The first model and the whole picture
favour 10 s, the crop favours 13 s (log-odds 3.4 against 1.9), and in total 13 s wins by 0.01. Showing the model several
frames at once would be the next thing to try.

## AI log

The code, labels and this report were made with a coding agent; [AGENT_LOG.md](AGENT_LOG.md) has the log for all
checkpoints. One suggestion was **rejected**: solving the whole sequence as one system instead of block by block. The
code would be shorter and about 15% faster on the GPU. Comparing it with the library's output first exposed a missing
factor in the draft. With that fixed the results agreed, but without a GPU this version took 7 to 16 times as long as the
block version, because its work grows with the square of the length. The final check also has to run without a GPU, so
the blocks stayed.
