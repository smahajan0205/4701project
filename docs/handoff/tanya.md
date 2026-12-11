# Handoff: models and offline evaluation (Tanya), as of 2026-12-05

You are helping **Tanya Aravind (ta374)** on a CS 4701 team project. Read this
whole file before changing anything. Repo: `github.com/smahajan0205/4701project`.

## The project in brief

"Early Gesture Classification for Low-Latency Camera-Based Game Control." A
laptop webcam + MediaPipe hand landmarks drive a three-lane endless runner
(left/right = lane change, jump, roll). The research question is how early in
a swipe the gesture can be recognised, and at what cost in accuracy and false
activations on idle motion. A simulation of the game shows it breaks above
~300 ms of capture-to-action latency (the 0.65 s jump window), so the target
is to **commit within ~250 ms of gesture onset**. In the same simulation,
every 5 points of accuracy cost ~1.2 crashes/min, a 10% miss rate costs ~2.7,
and 5 false activations/min cost under 1.

Team: Tanya (models + offline evaluation), Sanya Mahajan (capture + data),
Sohan Madishetty (game, study, connecting the model to the game).

**Everything is due Thursday 2026-12-17 at 4:30pm:** 15-minute recorded
presentation, ~10-page group report, code zip, and a 1-2 page individual
report from each person. Evaluation is 30% of the project grade and the course
explicitly penalises hand-wavy performance claims. Also read the Ed
announcement "Video presentations instructions" (Nov 29): the video's link
(YouTube or Google Drive, set to "Anyone with the link" can view) goes at the
top of the final report.

## Update 2026-12-10: tasks 1-3 and interfaces A-B are done, real-data runs are left

Sohan's Claude Code session wrote this on Dec 10 (AI-written; count it that
way in the AI-use section). 128 tests pass; checked on synthetic data only.

- **Early-classification training** (`modeling/dataset.py`): `PrefixDataset`
  builds samples exactly like the streaming buffer: left-padded prefixes
  (4, 6, 8, 11, 15 frames, the prefix from the clip start, and the full
  window) at every 3rd end frame (every 10th in idle recordings). Labels are
  onset-aware (`prefix_label`): idle before onset (`detect_onset`, same as
  the evaluation), idle once the buffer starts after the movement ended
  (90% of peak palm travel, `gesture_span`), the gesture otherwise. This is
  the "prefix samples" alternative from task 1, not per-timestep loss, so
  `forward()`, the bridge and stream_eval are unchanged. A test checks that
  prefix features equal `ModelDetector.features()`. Gesture clips without a
  detectable onset are skipped, with a warning.
- **`modeling.train.fit`** (interface A) is used by stream_eval, `main()` and
  `run_louo`. It trains with class-weighted CE, draws ≤ 20k samples per epoch
  (bounded time on long idle recordings), then fits **temperature scaling**
  on 15% held-out recordings. Temperature is a buffer in both models, saved in
  the state_dict; old files load with T = 1. Options: `prefixes` (default
  True for the LSTM, False for the MLP, which stream_eval/the bridge only run
  on full windows), `include_idle=False` (4-class null-class model,
  `num_classes` added to both models), `ambiguous_frames`.
- **Checkpoints** (interface B): `python -m modeling.train --data data/pilot
  --model lstm` → `checkpoints/lstm_final.pt` with model, window, classes,
  fps, temperature. `--louo-out DIR` instead saves one model per held-out user
  as `{model}_louo_{user}.pt` for `stream_eval --checkpoints DIR`; that's how
  to run the ablations: `--no-prefix`, `--no-idle`, `--ambiguous-frames N`.
- **`modeling.evaluate`**: `run_louo` compares LSTM and MLP. Window labels
  are onset-aware. Accuracy vs fraction is measured as a fraction of the swipe
  movement, not of the clip. `--out` writes JSON; `--checkpoint` evaluates
  a saved model.

On synthetic data (3 users, 8 epochs; development only, not results): the
prefix-trained LSTM commits ~67 ms after onset with 1.3-6.7 FA/min across tau,
vs ~200-270 ms and 1.3-24 FA/min when trained on full windows. One held-out
synthetic user gets wrong early commits. `--ambiguous-frames 2` fixed accuracy
at tau 0.98 but raised FA/min, so it stays off by default. Decide on real data.
The MLP's curve is no longer empty (calibrated; commits once its window fills).

**One command for all of task 4** (added later on Dec 10): `python -m
analysis.run_experiments --data data/pilot --pipeline-ms <Sohan's measured
median>` trains every fold model and ablation, runs the window-level and
streaming evaluations, makes the figures, trains `checkpoints/lstm_final.pt`
and recommends tau/margin; tables for the report land in
`results/experiments/<timestamp>/summary.md`. Try `--quick` first.

**What's left for you:** task 4 on real data once Sanya's recordings land
(the commands below work as written), the final checkpoint + recommended
tau/margin for Sohan, and task 5 (writing).

## Where things stand

- `modeling/` (yours): 130-dim features (63 normalized landmark positions +
  63 velocities + wrist displacement and velocity in hand-lengths),
  `GestureDataset` (sliding windows, left padding), `BaselineMLP` and
  `GestureLSTM` (~266k params each), `train.py`, `evaluate.py` (window-level
  LOUO, F1, confusion matrix, accuracy at 25/50/75/100% of each clip). 17 tests.
- **No usable data yet.** Sanya is recording the team plus outside
  participants; the target is team data by Dec 7 and outside participants by
  Dec 9. Until then, `python -m integration.synthetic --out data/synthetic`
  writes fake recordings in the real format. Use them to develop, never as results.
- **Built by Sohan; use these, don't rebuild them** (details in `docs/integration.md`):
  - `integration/detectors.py`: `CommitPolicy` (fire when the top non-idle
    class ≥ tau and beats the runner-up by margin; cooldown, same-class re-arm,
    return-stroke block) and `ModelDetector` (rolling window → your
    `extract_features` → your model → policy).
  - `integration/model_bridge.py`: the live classifier for the game. It loads
    your checkpoint.
  - `integration/stream_eval.py`: the offline streaming evaluation from the
    status report's protocol. Leave-one-user-out; replays each clip frame by
    frame through `ModelDetector`; outcome correct/wrong/missed; **commit
    latency in ms from detected gesture onset**; **false activations/min** on
    idle recordings; sweep over tau × margin = the accuracy-vs-latency curve;
    the velocity-threshold baseline tuned on training users only; the "FA/min
    at the tau that recovers 90%" operating point; `--simulate` turns each
    operating point into simulated crashes/min. Writes CSV/JSON and is plotted
    by `python -m analysis.figures stream <summary.json>`.
  - `integration/checkpoints.py`: `load_checkpoint` (infers architecture,
    hidden size, layers and MLP window from the weights) and `save_checkpoint`.

## What the synthetic pipeline test already shows (fix these on real data)

1. **The LSTM is never trained on prefixes, but it is used on them.**
   `GestureDataset` gives full 20-frame windows (short clips only get padded).
   Streaming, the detector predicts from 4 frames on, after every commit and
   every hand gap, and `accuracy_vs_fraction` also feeds prefixes. On synthetic
   data the LSTM makes roughly 5-55 false activations per minute on idle,
   depending on tau.
   **This is the core early-classification contribution and it is yours** (see task 1).
2. **The MLP is under-confident.** On synthetic held-out users (8 epochs of the
   minimal training loop) it gets 97% of windows right by argmax, but its mean
   top probability is 0.33, so it almost
   never clears tau ≥ 0.5 and its streaming curve is empty. Calibrate it
   (temperature scaling on a validation split) or train longer with less
   dropout. Otherwise the LSTM-vs-MLP comparison is meaningless. The tau grid
   now starts at 0.3.
3. `modeling.evaluate.run_louo` trains only the LSTM. Add the MLP so the
   window-level table compares both.

## Files you own, and files you don't

- Yours: `modeling/`, `tests/test_modeling.py`, `checkpoints/`.
- Don't edit `integration/`, `game/`, `study/`, `common/`, `analysis/` (Sohan)
  or `perception/` (Sanya). If you need a change there (e.g. a different
  padding convention), ask Sohan. `tests/test_integration.py::
  test_streaming_features_equal_training_window` guards feature parity between
  training and the live detector and must keep passing.
- The detector pads short windows with zeros **on the left** to `window`
  frames and computes features on the window it has, exactly like
  `GestureDataset`. Keep training consistent with that.

## Interfaces you must provide

**A. `modeling.train.fit`.** `stream_eval` calls it automatically when it exists:

```python
def fit(records: list[dict], model_name: str, *, window: int = 20,
        epochs: int = 30, seed: int = 0) -> torch.nn.Module:
    """Train on these records (modeling.dataset.load_recordings output) and
    return the model in eval mode. Set model.classes if the class order is not
    modeling.dataset.GESTURE_CLASSES."""
```

Make `main()` use it too. The test suite calls it with 2 synthetic users ×
3 reps and `epochs=1`, so it must work on tiny data and finish in seconds.

**B. Checkpoints with metadata.**

```python
from integration.checkpoints import save_checkpoint
from integration.stream_eval import recording_fps
save_checkpoint("checkpoints/lstm_final.pt", model, model_name="lstm", window=20,
                classes=GESTURE_CLASSES, fps=recording_fps(records))
```

`fps` matters: the live bridge drops camera frames to the training fps,
because velocity features are per-frame. Bare `state_dict`s still load, but
without fps.

**C. The final model for the game, by Wednesday Dec 9.** Train on all users and
save `checkpoints/lstm_final.pt` (commit it; it's ~1 MB). Tell Sohan the
recommended `--tau`/`--margin` from the stream_eval curve. Sohan integrates and
playtests Dec 9-10, and the study runs Dec 10-13 with that model.

## Tasks, in priority order

1. **Early-classification training (now, on synthetic data).** Train for
   prefixes. Recommended approach: per-timestep loss. Run the LSTM over the
   window and apply cross-entropy at every timestep, with label **idle for
   frames before gesture onset** and the gesture label from onset on. Get onset
   from `integration.stream_eval.detect_onset(record_frames(rec))`, the same
   definition the evaluation uses. Continuous idle recordings are idle at every
   step. Mask padded steps. A simpler alternative is to add left-padded
   prefixes (≥ 4 frames) of each window as extra samples, labelled the same
   way. Then `forward()` still reads the last step, so the bridge and
   evaluation need no change.
2. **Class imbalance.** Continuous idle recordings (minutes long) produce far
   more windows than gesture clips. Use class-weighted cross-entropy or
   subsample idle windows.
3. **MLP calibration** and **MLP in `run_louo`** (see above).
4. **Experiments on real data (Dec 8-12).**
   - `python -m modeling.evaluate --data data/pilot`: window-level LOUO
     accuracy, per-class F1, confusion matrices, accuracy vs fraction (both models).
   - `python -m integration.stream_eval --data data/pilot --simulate
     --pipeline-ms <Sohan's measured capture→display median> --save-checkpoints
     checkpoints/louo/<variant>`: **the headline result.** Accuracy vs median
     commit latency from onset, FA/min, FA at 90% recall, LSTM vs MLP vs the
     tuned velocity threshold, simulated crashes/min.
   - **Ablation that justifies the AI contribution:** prefix/per-timestep
     training vs full-window training. Save each variant's per-fold models to
     their own directory and re-run with `--checkpoints`.
   - **Null-class rejection** (proposal, section 2): discriminative idle class
     (5 outputs) vs max-softmax threshold on a 4-class model trained without
     idle. The policy and loader already handle a model whose classes lack
     `idle` (pass `classes=["left","right","jump","roll"]` to
     `save_checkpoint`). The models use the global `NUM_CLASSES`, so add a
     `num_classes` parameter.
   - Optional: feature ablation without the wrist displacement/velocity terms.
     It backs the status report's claim that they are needed for direction.
   - Cut unless time remains: per-user calibration, TCN/transformer. Say so in
     the report.
5. **Writing (drafts by Monday Dec 14).** Sohan has started the group
   report as a Google Doc (he'll share it). Your sections: **modeling**
   (features, models, early-classification training, commit policy) and
   **offline results** (headline curve, operating points, ablations, confusion
   matrices, per-fold values and ranges). With 3-9 users, report per-fold
   ranges, not significance tests. Figures: `python -m analysis.figures stream
   results/stream_eval/<run>/summary.json`. Then your **individual report**.
   AI use: Sohan says he checked with the professor and AI help with the
   writing is allowed for our project. The course still requires disclosing
   AI use and estimating how much of the code is AI-generated, so tell Sohan
   roughly what share of your code and text an AI wrote, for the report's
   AI-use section.

## Working rules

- `git pull` before starting; `python -m pytest -q` must pass before every
  push (130 tests currently pass, including stream_eval end-to-end tests that
  call your `fit` once it exists).
- Small commits, clear messages. Never commit `.venv/`, `logs/`, `results/`,
  `checkpoints/louo/`, or `data/synthetic/`.
- Results freeze on Sunday Dec 13; after that only the writing changes.
