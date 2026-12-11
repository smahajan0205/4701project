# Running study sessions

## Design (study/protocol.py)

- **Conditions:** `keyboard`, `gesture`, `gesture_constrained` (gesture with
  elbows kept at the sides).
- **Order:** fixed per participant and counterbalanced across participants. The six
  permutations are assigned by participant number (P01 -> order 1, ..., P07 -> order 1
  again). Any block of six consecutive participants puts every condition in every
  position, and after every other condition, exactly twice (tested).
- **Sessions:** the harness supports up to three per participant, each running all
  conditions in the same order, so between-session change would reflect learning.
  **The final study uses one session per participant** (see "Revised plan" below).
- **Seeds:** seed = 100 + session number. Every participant sees the same course
  in every condition of a session, and a new course each session. Practice runs use seed 999.
- **Each condition:** 30 s practice (not analyzed), 120 s timed trial, then raw
  (unweighted) NASA-TLX, with six 0-100 subscales in steps of 5.
- **Consent** is confirmed by the experimenter at the start of session 1 and
  timestamped. Only game logs and TLX answers are stored; no video.

## Running

```bash
python -m study.run --participant P07 --session 1 --show   # print the plan
python -m study.run --participant P07 --session 1
```

Before gesture conditions, start the classifier in a second terminal (it sends
to UDP 5005). The harness prompts before each practice and trial, opens the game
window, and asks the TLX questions in the terminal after each trial; turn the
laptop to the participant for those.

If a run ends early (Esc, crash of the program), it is recorded as not counted
and the harness stops. `--resume` picks up at the first condition without a
completed trial.

## Output

```
logs/study/P07/session1.json                 order, seed, consent, git commit, per-trial results + TLX
logs/study/P07/<timestamp>_P07_<input>_seed101.jsonl   full game log per run (condition in header)
```

```bash
python -m study.summary                      # mean crashes / score / TLX by condition x session
python -m study.summary --csv results/study.csv
```

## Analysis

```bash
python -m study.summary                       # quick table: condition x session
python -m study.analyze --out results/study   # paired comparisons, markdown tables for the report
python -m study.analyze --session 1           # one session only
python -m analysis.figures study results/study/analysis.json
```

`study.analyze` averages each participant's sessions per condition, then
reports for each pair of conditions (gesture − keyboard, constrained −
gesture, constrained − keyboard) the mean and median per-participant
difference in crashes/min, distance and raw TLX, a bootstrap 95% CI, Cohen's
d_z, and a Wilcoxon signed-rank p when n ≥ 6. It also reports crashes/min by
position within the session, a check that counterbalancing was needed, and
by session when there is more than one.

## Revised plan for the final two weeks (Dec 2026)

One session per participant (not three), at least 6 participants (P01-P06:
one full counterbalancing block). About 20 minutes each: consent, 3 × (30 s
practice + 120 s trial + TLX). Report the dropped learning-curve sessions as
a limitation.

### Checklist for each session

1. `git pull`; `python -m pytest -q` passes.
2. Good, even lighting: the camera drops to 15 fps in dim light. Hand fully in frame.
3. Terminal 1: `python -m integration.model_bridge --checkpoint checkpoints/lstm_final.pt --tau <chosen>`.
   Confirm the preview shows landmarks and the processed fps matches the checkpoint's fps.
4. Have the participant try 4-5 swipes each way in the preview before starting.
5. Terminal 2: `python -m study.run --participant P0N --session 1` (consent prompt
   first). For keyboard conditions the bridge can keep running; the game ignores it.
6. If a run ends early: `python -m study.run --participant P0N --session 1 --resume`.
7. Afterwards, back up `logs/study/P0N/`. Logs are gitignored; copy them to the shared Drive.
