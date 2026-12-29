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
