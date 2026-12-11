# Early Gesture Classification for Low-Latency Camera-Based Game Control

CS 4701 project: Sohan Madishetty (skm254), Sanya Mahajan (sm2588), Tanya Aravind (ta374).

A webcam gesture layer (MediaPipe landmarks -> temporal model -> commit policy) that drives a
three-lane endless runner we built for the study, with a transfer arm onto Subway Surfers.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # game rules, determinism, event interface, log -> replay
```

## Layout

| Path | What |
|---|---|
| `common/events.py` | The shared event interface: classifier sends `(event_type, confidence, timestamp)` as JSON over UDP `127.0.0.1:5005`. The only module both sides import. |
| `common/send_test_events.py` | Fake classifier: send scripted, random, or typed events to a running game. |
| `game/` | The runner: deterministic seeded world, pygame renderer, keyboard/gesture/autopilot input, JSONL logging, replay, latency report, latency-budget sweep. |
| `integration/model_bridge.py` | Webcam -> MediaPipe -> trained model -> commit policy -> events. The learned classifier in the game. |
| `integration/threshold_bridge.py` | Webcam -> MediaPipe Hands -> velocity threshold -> events. Go/no-go latency check and the hand-tuned baseline. |
| `integration/detectors.py` | Commit policy and streaming detectors, shared by the live bridges and offline evaluation. |
| `integration/stream_eval.py` | Offline streaming evaluation: leave-one-user-out, commit latency from gesture onset, FA/min on idle, simulated crashes/min. |
| `integration/checkpoints.py`, `synthetic.py` | Checkpoint loading (architecture inferred) and synthetic recordings for pipeline tests. |
| `perception/` | Webcam capture, MediaPipe landmarks, the labeled recording tool and recording QA (Sanya). |
| `modeling/` | Features, datasets, MLP and LSTM, training, window-level evaluation (Tanya). |
| `integration/subway_bridge.py` | Events -> Subway Surfers (browser arrow keys or Android `adb` swipes). |
| `study/` | Study harness: counterbalanced condition order, fixed seeds, practice + timed trials, NASA-TLX, resume, summary table, paired analysis (`study.analyze`). |
| `analysis/figures.py` | Report figures from the tools' outputs. |
| `analysis/run_experiments.py` | Every offline experiment in one command: QA, per-fold models and ablations, window-level and streaming evaluation, figures, final model and recommended tau. |
| `scripts/make_submission.sh` | Code zip for the final submission. |
| `scroll/` | Scrolling prototype: the same events drive a document viewer with a target-finding task. |
| `docs/` | [Event interface](docs/event_interface.md), [model integration + offline evaluation](docs/integration.md), [game + logs + latency results](docs/game.md), [running study sessions](docs/study.md). |
| `tests/` | pytest suite. |

## Quick start

```bash
python -m game                                   # keyboard: arrows/WASD, P pause, R restart, Esc quit
python -m game --input gesture                   # terminal 1: wait for classifier events
python -m integration.threshold_bridge           # terminal 2: webcam velocity baseline
python -m integration.model_bridge --checkpoint checkpoints/lstm_final.pt   # or: the trained model
python -m perception.record_gestures --user <id>   # record clips (--idle-minutes 4: continuous idle)
python -m perception.check_recordings data/pilot   # QA the recordings
python -m analysis.run_experiments --data data/pilot --pipeline-ms <ms>   # all offline results
python -m integration.stream_eval --data data/pilot   # offline: accuracy vs commit latency, FA/min
python -m game.latency_report logs/*.jsonl       # where the milliseconds go
python -m game.replay logs/<session>.jsonl       # verify a session reproduces exactly
python -m game.sweep                             # simulated latency budget
python -m study.run --participant P01 --session 1  # one study session (see docs/study.md)
python -m study.analyze --out results/study       # paired comparisons for the report
python -m analysis.figures all                    # report figures -> results/figures/
python -m scroll --input gesture                 # scrolling prototype
python -m integration.subway_bridge --backend keys   # gestures -> browser Subway Surfers
```

## Sending events from a classifier

```python
from common.events import EventSender, now
sender = EventSender(source="lstm_v1")
t_cap = now()                      # right after cap.read()
...                                # landmarks, features, model
sender.send("left", confidence=0.93, t_capture=t_cap, t_landmarks=..., t_inference=...)
```

Event names: `left`, `right`, `jump`, `roll` (aliases `up`, `down`, `swipe_left`, ... also accepted).
Timestamps must come from `common.events.now()` so the game can decompose latency.
