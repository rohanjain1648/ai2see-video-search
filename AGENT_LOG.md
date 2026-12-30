# Agent log

The code, labels and notes were produced with a coding agent (Claude Code).

## Checkpoint 1

**Instruction.** Build the Stage 1 baseline from the brief and the supplied package.

**Check.** The agent labelled event times from overview sheets made with ffmpeg's `fps` filter, then compared
borderline cases with frames decoded at exact timestamps. They disagreed: the sheet showed an empty road at
38 s in V2, while the real frame at 38.0 s shows the cyclist. The filter had labelled frames up to 0.5 s early.

**Decision.** Throw the sheets away, relabel from exact frames and rescore everything. The search itself was
not affected, because it reads each frame's own timestamp. The contact sheet now re-opens the MP4 at every
answer's `time_s`, so a timestamp error would be visible.

## Checkpoint 2

**Instruction.** Run the frozen baseline on the new questions, explain one miss from the footage, predict what
one change will do, then build and measure it.

**Check.** With the second model, all 13 answers counted as right. The agent then opened each answer at full
resolution. In Q12 the outstretched arm goes to a bin beside the table, not to the drinks. The agent's own label
had counted that moment, in favour of its own result.

**Decision.** Correct the label and count Q12 as a miss, before the design was frozen and before any result on the
questions kept aside was looked at. A later repeat with a different batch size also turned Q13 from right to
wrong. The batch size was not switched back to win it; the notes report how far rounding moves the scores.

## Checkpoint 3

**Instruction.** Save the old results, then add a way to answer `NOT_FOUND`. Choose it on labelled questions and test
it once on questions kept aside.

**Check.** On the calibration questions the rule looked almost perfect: no genuine match lost, 33 of 36 impossible
questions rejected. The agent did not stop there and scored the questions kept aside, which had played no part in any
choice. All 32 impossible ones were rejected, but 7 of 28 genuine matches were lost.

**Decision.** Keep the rule and report the loss. A lower threshold would have saved Q07 but does no better on the
questions kept aside, and changing the rule after seeing them would turn the test into another calibration. The lost
matches are mostly small things that the second model does not recognise, so that is what to improve next, measured on
new questions.

## Checkpoint 4

**Instruction.** Find the slowest part of a repeated search, change one thing and measure it against a preserved baseline.
Make "after" and "before" count.

**Suggestion rejected.** The agent proposed to solve the second model's attention for the whole sequence at once, not in
blocks of 64 tokens. The code would be shorter. Its first draft was off by about 1.0 from the library's output, because a
factor was missing; the comparison showed that at once. After the fix it agreed to a millionth and was about 15% faster
than the block version on the GPU. On the processor it took 445 to 580 ms per layer instead of 35 to 63 ms. Without a GPU
the final check runs there, so the blocks stayed.

**Suggestion changed.** The first rule for event order counted the wrong side twice. On the 28 calibration questions
it was right 18 times: it found 14 of 21 real events and rejected 4 of 7 wrong orders. The simpler rule was right 19
times (13 and 6), so it is used.

**Suggestions rejected after measuring.** Larger pictures for the final check: seven settings gave 102 to 106 right
decisions on 115 questions, and the existing one already gave 106. Averaging neighbouring frames: right answers on 34
questions kept aside fell from 28 to between 24 and 26.

**Checks of the agent's own work.** One of its new questions was unfair, because the person in red still stood by the chairs at
46 s; it was removed. The first benchmark was thrown away because the laptop had been unplugged while it ran. It was
repeated on mains power, with the power source logged every 30 seconds. There the baseline took 7.4 s per question, much
more than before. Timed one after the other on four questions, the published checkpoint 3 code took 4.2 s and the
benchmark's baseline 4.1 s. So the report gives both savings, not only the larger one.
