# Model integration: live bridge, commit policy, offline streaming evaluation

How a trained model drives the game, and how we measure it offline with the
exact same code.

| Module | Role |
|---|---|
| `integration/detectors.py` | `Frame`, `CommitPolicy`, `ModelDetector`, `ThresholdDetector`. Shared by everything below. |
| `integration/model_bridge.py` | Live: webcam → MediaPipe → model → commit policy → UDP events. |
| `integration/threshold_bridge.py` | Live velocity-threshold baseline (same detector code as offline). |
| `integration/checkpoints.py` | Load and save checkpoints; infers the architecture from the weights. |
| `integration/stream_eval.py` | Offline: replay recordings frame by frame, leave-one-user-out. |
| `integration/synthetic.py` | Fake recordings in the recorder format, for pipeline tests only. |
| `analysis/figures.py` | Report figures from the tools' outputs. |

## Commit policy

The game applies every event, so the classifier side must emit each gesture
exactly once and nothing for idle. Each frame, `CommitPolicy` looks at the
model's class probabilities:

- **fire** when the top non-idle class has probability ≥ `tau` and beats the
  runner-up (any class, idle included) by ≥ `margin`;
- **cooldown**: nothing fires for `cooldown_s` (0.4 s) after an event;
- **re-arm**: the class that just fired can't fire again until its probability
  drops below `rearm_below` (0.5), because the swipe stays in the sliding window
  for a while after it is recognised;
- **return stroke**: the opposite direction (left↔right, jump↔roll) is blocked
  for `return_block_s` (0.6 s). Bringing the hand back to centre after a swipe
  looks exactly like the opposite swipe.

`ModelDetector` keeps the last `window` hand frames, computes features with
`modeling.features.extract_features` on that window (left zero-padded when
shorter, exactly like `GestureDataset`; a test checks the streaming features
equal the training window), and clears the window after each event and after
hand gaps longer than 0.25 s. The fixed-window MLP waits for a full window
(`min_frames = window`); the LSTM predicts from 4 frames on.

## Checkpoints

`modeling.train` saves metadata checkpoints (model, window, classes, fps of the
training recordings, softmax temperature):

```bash
python -m modeling.train --data data/pilot --model lstm     # -> checkpoints/lstm_final.pt
```

which is `modeling.train.save_final`, a wrapper around

```python
from integration.checkpoints import save_checkpoint
save_checkpoint("checkpoints/lstm_final.pt", model, model_name="lstm", window=20,
                classes=GESTURE_CLASSES, fps=15.0)
```

`load_checkpoint` also accepts a bare `state_dict` and infers LSTM vs MLP,
hidden size, layer count, MLP window and the number of outputs from the
tensor shapes (fps is then unknown). The models' temperature buffer is part of
the state_dict, so calibrated probabilities reach the commit policy unchanged.

`fps` is the frame rate of the training recordings. Velocity features are
per-frame differences, so the live bridge drops camera frames to match it.
`classes` lets a 4-class model (no idle class, for the max-softmax rejection
comparison) load too.

## Running the model in the game

```bash
python -m game --input gesture                                      # terminal 1
python -m integration.model_bridge --checkpoint checkpoints/lstm_final.pt   # terminal 2
python -m integration.model_bridge --checkpoint ... --dry-run       # tune without the game
python -m integration.model_bridge --checkpoint ... --tau 0.9 --margin 0.3 --trace logs/trace.jsonl
python -m game.latency_report logs/<newest>.jsonl                   # per-stage latency
```

The preview window shows the landmarks, a probability bar per class with the
`tau` line, and the last event. Every 5 s the terminal prints the processed
frame rate. The study harness (`python -m study.run`) works unchanged: start
the bridge before the gesture conditions.

Choosing `tau` for the study: `python -m analysis.run_experiments` (below)
recommends one (fewest simulated crashes/min on the held-out users). Check its
FA/min and median latency against the 250 ms target before using it.

## Offline streaming evaluation

```bash
python -m integration.stream_eval --data data/pilot                  # lstm, mlp, threshold
python -m integration.stream_eval --data data/pilot --checkpoints checkpoints/louo
python -m integration.stream_eval --data data/pilot --simulate --pipeline-ms <measured>
```

For each held-out user:

- **Gesture clips** replay from the first frame. The first event is the clip's
  outcome: correct, wrong, or missed. **Commit latency** = time of the
  committing frame − gesture onset.
- **Gesture onset** (`detect_onset`) is the first frame where the palm has
  moved more than 0.1 hand-lengths from where it rested, provided it goes on
  past 0.3. That's the earliest frame any camera-based classifier could see
  the motion, so latency is not inflated by the reaction time after the
  recorder's key press.
- **Idle recordings**: every event is a false activation. FA/min = events ÷
  idle minutes.
- **Models**: one per fold, loaded from `--checkpoints DIR/{model}_louo_{user}.pt`
  if present, otherwise trained on the other users with
  `modeling.train.fit(records, model_name, window=, epochs=, seed=)`
  (prefix training for the LSTM, class weights, temperature scaling; see
  `modeling/train.py`). `_builtin_fit` is only a fallback for a checkout
  without it. Each fold is swept over `--taus` × `--margins`, which traces the
  accuracy-versus-latency curve. Ablation models are trained with
  `python -m modeling.train --louo-out DIR` (`--no-prefix`, `--no-idle`,
  `--ambiguous-frames N`) and scored with `--checkpoints DIR`.
- **Threshold baseline**: `thresh` × `window` tuned on the training users only
  (best accuracy with training FA/min ≤ `--max-train-fa`), then applied to the
  held-out user (`threshold*` rows). The whole grid is also scored on held-out
  users (`threshold` rows) to show the baseline's own trade-off.
- **Operating point**: per fold, the highest `tau` that still recovers ≥ 90% of
  gestures, with its FA/min and latency (the protocol's "FA/min at 90%
  recall").
- **`--simulate`**: each pooled operating point (median latency +
  `--pipeline-ms`, precision, miss rate, FA/min) is played by the simulated
  player for crashes/min. This is the bridge from offline numbers to gameplay.
  Pass the measured capture→displayed median from `game.latency_report`.

Output goes to `results/stream_eval/<timestamp>/`: `summary.csv` (pooled),
`folds.csv` (per fold, for ranges), `clips.jsonl` (every clip's outcome),
`summary.json` (everything, including confusion matrices).

## All offline experiments in one command

```bash
python -m analysis.run_experiments --data data/pilot --pipeline-ms <measured>
python -m analysis.run_experiments --data data/pilot --quick    # smoke test first
```

QA (`perception.check_recordings`) → per-fold models for `lstm`, `mlp`,
`lstm_full` (no prefix training) and `lstm_noidle` (4 classes, max-softmax
rejection) in `checkpoints/louo/<variant>/` → window-level LOUO for each →
`stream_eval --simulate` (headline: lstm, mlp, tuned threshold; plus one run
per ablation) → stream figures → `checkpoints/lstm_final.pt` on all users and
the recommended tau/margin. Results in `results/experiments/<timestamp>/`,
with `summary.md` holding the tables for the report. Existing fold models are
reused, so an interrupted run can be restarted (`--retrain` to redo them).

## Pipeline test with synthetic data

```bash
python -m integration.synthetic --out data/synthetic --users 3
python -m integration.stream_eval --data data/synthetic --epochs 10
```

Synthetic recordings exist only to exercise the code. Figures made from them
are stamped "SYNTHETIC DATA". What the synthetic run already shows:

- The **MLP** gets 97% of held-out windows right by argmax but is
  under-confident (mean top probability 0.33), so it rarely clears `tau` ≥ 0.5.
  It needs calibration (temperature scaling) or more training.
- The **LSTM**, trained only on full 20-frame windows, fires often on idle
  data. After every reset it is asked about short windows it never saw in
  training. Training on prefixes, with frames before onset labelled idle, is
  the fix.

## Figures

```bash
python -m game.sweep --latencies 0,50,100,150,200,250,280,290,300,310,320,330,350,400,500,700 \
    --seeds 10 --csv results/sweep_latency.csv
python -m game.sweep --latencies 200 --accuracies 1,0.95,0.9,0.85,0.8 --fa-per-min 0,2,5 \
    --seeds 10 --csv results/sweep_accuracy.csv
python -m game.latency_report logs/<real sessions>.jsonl --csv results/latency.csv
python -m study.analyze --out results/study
python -m analysis.figures all          # -> results/figures/*.png
```
