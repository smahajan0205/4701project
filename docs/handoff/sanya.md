# Handoff: data and capture (Sanya), as of 2026-12-05

You are helping **Sanya Mahajan (sm2588)** on a CS 4701 team project. Read this
whole file before changing anything. Repo: `github.com/smahajan0205/4701project`.

## The project in brief

"Early Gesture Classification for Low-Latency Camera-Based Game Control." A
laptop webcam + MediaPipe hand landmarks drive a three-lane endless runner
(left/right = lane change, up = jump, down = roll). The research question is
how early in a swipe the gesture can be recognised, and at what cost in
accuracy and false activations on idle motion. A simulation shows the game
breaks above ~300 ms of input latency, so the target is to commit within
~250 ms of gesture onset.

Team: Sanya (capture + data), Tanya Aravind (models + offline evaluation),
Sohan Madishetty (game, study, connecting the model to the game).

**Everything is due Thursday 2026-12-17 at 4:30pm:** 15-minute recorded
presentation, ~10-page group report, code zip, and a 1-2 page individual
report from each person. The course weights evaluation heavily and penalises
hand-wavy results, so **real data is now the critical path for the whole
team.** Also read the Ed announcement "Video presentations instructions"
(Nov 29): the video's link (YouTube or Google Drive, set to "Anyone with the
link" can view) goes at the top of the final report.

## Update 2026-12-10: the code tasks are done, recording is what's left

Sohan's Claude Code session wrote the code for tasks 1-3 below on Dec 10
(AI-written; count it that way in the AI-use section). Tested without a
camera (128 tests pass). Not yet run on a real webcam.

- `perception/record_gestures.py`: asks for 30 fps at 640x480, `--duration`
  defaults to 2.0, prints detection rate and achieved fps after every clip
  and the session median at the end, `--start-rep`, `--gestures left,up`,
  `--out`, refuses to overwrite unless `--overwrite`, draws a green dot on the
  wrist when the hand is tracked, and warns if the camera sends black frames.
  Continuous idle: `--idle-minutes 4` writes `{user}_idle_101.csv`
  (`--idle-rep` for a second one); Q stops early and keeps what was recorded.
  Run it as a module from the repo root: `python -m perception.record_gestures --user sanya`.
- **Likely cause of the empty pilot clips:** the MediaPipe model and code
  load and run fine, so probably the camera delivered black frames (macOS
  camera permission not granted to the terminal/IDE, which OpenCV does not
  report as an error) or the hand was out of frame. The new warning and
  the live "hand: OK / NOT DETECTED" line show which one it is.
- `perception/check_recordings.py`: `python -m perception.check_recordings
  data/pilot` prints the per-file table, the flags from task 3 (plus
  `small-travel`, `unloadable`), and the dataset table for the report;
  `--flagged-only`, `--csv`. Exits 1 when anything is flagged.

**What's left for you:** record (task 4), run the QA script, fix/re-record,
commit the CSVs, delete the two empty pilot CSVs, then tasks 5-6.

## Where things stand

- `perception/`: webcam capture, MediaPipe Tasks hand landmarker, landmark
  normalization, and the recorder `perception/record_gestures.py` (yours, done).
- `modeling/`: features, dataset loader, MLP and LSTM, training, window-level
  leave-one-user-out evaluation (Tanya).
- Sohan's side is finished: game, latency tools, study harness, the live model
  bridge (`integration/model_bridge.py`), and the offline streaming evaluation
  (`integration/stream_eval.py`) that replays your recordings frame by frame
  through the exact detector the game uses. See `docs/integration.md`.
- **Data: none usable.** `data/pilot/` holds only `sanya_left_001.csv` and
  `sanya_left_002.csv`, and both have `hand_detected = 0` in every frame
  (empty wrist columns). `modeling.dataset.load_recordings("data/pilot")`
  returns 0 recordings. Their timestamps are ~66 ms apart, so the camera
  delivered ~15 fps, not 30.

## Files you own, and files you don't

- Yours: `perception/`, `data/`.
- Don't edit `game/`, `integration/`, `study/`, `common/`, `analysis/`
  (Sohan) or `modeling/` (Tanya). If you need a change there, ask the owner.
- **The CSV format is a contract.** `modeling/dataset.py::load_clip` and
  `integration/stream_eval.py` read it by column name. Adding columns is safe;
  renaming or removing them, or changing the file naming, is not.
  - Filename: `{user}_{gesture}_{rep:03d}.csv`, gesture ∈ `left right up down idle`.
  - Columns: `timestamp_ms, wrist_x, wrist_y, hand_scale, hand_detected,
    landmark_{0..20}_{x,y,z}`. Keep the `hand_detected = 0` rows for frames
    with no hand (with empty values); the loaders drop them but use the timestamps.

## Tasks, in priority order

### 1. Make the recorder produce real data (today)

- Record one clip and check it: `python -c "from modeling.dataset import
  load_recordings; print(len(load_recordings('data/pilot')))"` must count it.
  Find out why the two committed clips have no detections (hand out of frame?
  lighting? camera permission? the RGB conversion?) and fix it.
- **Frame rate.** Mac webcams drop to 15 fps in dim light. Try good, even
  lighting, `camera.set(cv2.CAP_PROP_FPS, 30)`, and 640×480
  (`CAP_PROP_FRAME_WIDTH/HEIGHT`). Print the achieved fps (median timestamp
  difference) after each clip. 30 fps is better (more frames inside the
  250 ms budget), but **consistency matters more than the number**: velocity
  features are per-frame differences, so every recording should come from the
  same setup. Tell Tanya the final fps; it goes into the model checkpoint and
  the live bridge matches it.
- **Clip duration.** Use `--duration 2.0` instead of 1.5 so late gestures
  aren't cut off. The offline evaluation needs the whole swipe inside the clip.
- Delete the two empty CSVs once real ones exist.
- Nice to have: `--start-rep` and `--gestures` flags. Re-running the recorder
  for the same user currently overwrites from rep 1.

### 2. Add a continuous idle recording mode

False activations per minute is a headline metric, and it needs minutes of
continuous non-gesture behaviour, not 1.5 s idle clips. Add an option (e.g.
`--idle-minutes 4`) that records one long CSV in the same format, named
`{user}_idle_101.csv` (use reps ≥ 101 for continuous idle so the files are
distinguishable from the short idle clips; the loaders treat every `idle`
file as idle). Keep recording when the hand leaves the frame (write
`hand_detected = 0` rows). Script for the person: type, read, drink, scratch
face / adjust glasses, reach for a phone, rest the chin on the hand, let the
hand leave the frame, chat with someone off-camera. Don't perform swipes.

### 3. Quality-check script: `perception/check_recordings.py`

One row per file: frames, detection rate, fps, duration, and for gesture clips
the palm travel and its direction. Reuse Sohan's helpers rather than
re-deriving them:

```python
from modeling.dataset import load_recordings
from integration.stream_eval import record_frames, detect_onset, recording_fps
frames = record_frames(rec)          # Frame objects; frame.palm_xy, frame.hand_scale
onset = detect_onset(frames)         # None = the palm never moved 0.3 hand-lengths
```

Flag: detection rate < 80%; fps far from the session median; gesture clips
with no onset; **net palm displacement in a different direction from the
label** (catches mislabeled clips; image x grows to the right in the mirrored
frame, image y grows downward, so `up` has negative dy); idle files with large
movement. Exit nonzero when anything is flagged. The output also gives the
dataset table for the report: users, clips per class, idle minutes, fps,
detection rate.

### 4. Record (target: team data pushed by Monday night, Dec 7)

Each of Sanya, Sohan, and Tanya: 20 reps × `left right up down`, the 20 short
`idle` clips the recorder already does, and 3-5 minutes of continuous idle.
Hand still and in view when you press SPACE, wait ~0.3 s, one swipe, hold the
end position. Vary speed and size naturally.

Then **recruit 3-6 people outside the team** (by Wednesday Dec 9). More users
means more leave-one-user-out folds and a much stronger generalization claim
than 3 folds. About 10 minutes each with a reduced set (10 reps per gesture +
2 minutes of continuous idle). Use pseudonymous IDs (`p01`, `p02`, ...; no
underscores in IDs), get consent, and store only landmarks, never video. People
whose data trains the final model should ideally not also be study
participants; if some are, record who, so the report can say so.

Optional, if time allows: 10 reps per gesture with **elbows kept at the
sides** (the study's constrained condition), saved as reps 201-210 of the
normal gesture names.

Run the QA script, fix or re-record flagged clips, then commit the CSVs under
`data/pilot/` (`.gitignore` only ignores CSVs directly in `data/`) and push.
Tell Tanya and Sohan when the data has landed.

### 5. Study support (Dec 10-13)

Sohan runs the user study (6+ participants, one ~20-minute session each; see
`docs/study.md`). Help recruit and run sessions.

### 6. Writing (drafts by Monday Dec 14)

Sohan has started the group report as a Google Doc (he'll share it). Your
report sections: **data collection** (protocol, participants, consent,
dataset table, QA results, fps) and **perception system** (MediaPipe,
normalization by hand length, why wrist motion is preserved). Report your
deviations honestly: the planned 12-15 participants vs. what was collected, and
the late start of collection. Then your **individual report**: contributions,
lessons learned, and any role in other teams' projects.

AI use: Sohan says he checked with the professor and AI help with the writing
is allowed for our project. The course still requires disclosing AI use and
estimating how much of the code is AI-generated, so tell Sohan roughly what
share of your code and text an AI wrote, for the report's AI-use section.

## Working rules

- `git pull` before starting; `python -m pytest -q` must pass before every
  push (130 tests currently pass).
- Small commits, clear messages. Never commit `.venv/`, `logs/`, `results/`,
  `checkpoints/louo/`, or `data/synthetic/`.
- `python -m integration.synthetic --out data/synthetic` writes fake
  recordings in your format if you need test files. Never use them as data.
