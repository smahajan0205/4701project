"""Webcam -> MediaPipe Hands -> trained model -> commit policy -> game events.

The learned replacement for threshold_bridge.py. Same event interface, so it
drives the runner, the scrolling prototype, and the Subway Surfers bridge.

    python -m game --input gesture                                   # terminal 1
    python -m integration.model_bridge --checkpoint checkpoints/lstm_final.pt   # terminal 2
    python -m game.latency_report logs/<newest>.jsonl

Every frame: capture -> landmarks -> append to a rolling window of the last
`window` hand frames -> features (modeling.features, as in training) -> model
-> per-class probabilities -> CommitPolicy. An event is sent when the top
non-idle class reaches --tau and beats the runner-up by --margin; see
integration/detectors.py for the cooldown / re-arm rules that keep it to one
event per gesture.

Frame rate: features are per-frame differences, so the bridge drops camera
frames to match the frame rate the training data was recorded at (from the
checkpoint's "fps", or --fps). Pass --fps 0 to process every frame.

Useful flags:
    --dry-run           print detections, send nothing (tune without the game)
    --trace FILE.jsonl  log per-frame probabilities and events (for debugging
                        and for the report's live-trace figure)

macOS: the first run asks for camera permission for your terminal / VS Code.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common.events import DEFAULT_PORT, EventSender, EventType, now
from integration.checkpoints import load_checkpoint
from integration.detectors import CommitPolicy, Frame, ModelDetector


class FrameRateLimiter:
    """Keep frames at roughly target_fps by dropping the extras (0 = keep all)."""

    def __init__(self, target_fps: float | None):
        self.min_dt = 0.9 / target_fps if target_fps else 0.0
        self.last = -1e9

    def accept(self, t: float) -> bool:
        if t - self.last >= self.min_dt:
            self.last = t
            return True
        return False


def add_policy_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tau", type=float, default=0.8, help="confidence needed to commit")
    p.add_argument("--margin", type=float, default=0.2, help="lead over the runner-up class")
    p.add_argument("--cooldown", type=float, default=0.4, help="seconds after an event")
    p.add_argument("--rearm", type=float, default=0.5,
                   help="committed class must drop below this before it can fire again")
    p.add_argument("--return-block", type=float, default=0.6,
                   help="seconds the opposite direction is blocked after an event")
    p.add_argument("--min-frames", type=int, default=4, help="frames before the first prediction")
    p.add_argument("--no-reset", action="store_true",
                   help="keep the window after a commit instead of clearing it")


def build_detector(a: argparse.Namespace) -> tuple[ModelDetector, dict]:
    model, meta = load_checkpoint(a.checkpoint, model_name=a.model, window=a.window)
    policy = CommitPolicy(tau=a.tau, margin=a.margin, cooldown_s=a.cooldown,
                          rearm_below=a.rearm, return_block_s=a.return_block)
    # the fixed-window MLP always waits for a full window
    min_frames = meta["window"] if meta["model"] == "mlp" else a.min_frames
    det = ModelDetector(model, meta["classes"], window=meta["window"], policy=policy,
                        min_frames=min_frames, reset_on_commit=not a.no_reset)
    return det, meta


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m integration.model_bridge", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", choices=["lstm", "mlp"], help="override; normally inferred")
    p.add_argument("--window", type=int, help="override the checkpoint's window")
    p.add_argument("--fps", type=float, help="process frames at this rate (default: checkpoint fps)")
    add_policy_args(p)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--source", help="tag in the game log (default: model + checkpoint name)")
    p.add_argument("--dry-run", action="store_true", help="print detections, send nothing")
    p.add_argument("--trace", type=Path, help="write per-frame probabilities to this JSONL file")
    p.add_argument("--no-preview", action="store_true")
    return p


def main(argv=None):
    a = make_parser().parse_args(argv)

    import cv2

    from perception.landmarks import create_hand_tracker, extract_landmarks

    det, meta = build_detector(a)
    target_fps = meta.get("fps") if a.fps is None else a.fps
    limiter = FrameRateLimiter(target_fps)
    source = a.source or f"{meta['model']}:{Path(a.checkpoint).stem}"
    print(f"model {meta['model']}  window {meta['window']}  classes {meta['classes']}  "
          f"fps {target_fps or 'all frames'}  tau {a.tau}  margin {a.margin}")

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("could not open camera (check camera permission for your terminal)")
    cap.set(cv2.CAP_PROP_FPS, 30)
    sender = None if a.dry_run else EventSender(port=a.port, source=source)
    tracker = create_hand_tracker()
    trace = open(a.trace, "w") if a.trace else None
    last_ts = -1
    last = None
    n_frames, t_report = 0, time.monotonic()
    print("dry run: nothing is sent" if a.dry_run else f"sending to 127.0.0.1:{a.port}",
          "- press q in the preview window (or Ctrl-C) to quit")
    try:
        while True:
            ok, frame = cap.read()
            t_capture = now()
            if not ok:
                break
            if not limiter.accept(t_capture):
                continue
            n_frames += 1
            frame = cv2.flip(frame, 1)  # mirror, as in the recorder
            last_ts = max(int(t_capture * 1000), last_ts + 1)
            lm = extract_landmarks(tracker, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), last_ts)
            t_landmarks = now()
            hit = det.step(t_capture, None if lm is None else Frame.from_raw(t_capture, lm))
            t_inference = now()

            if hit:
                if sender:
                    sender.send(EventType(hit.label), hit.confidence, t_capture=t_capture,
                                t_landmarks=t_landmarks, t_inference=t_inference)
                last = (hit.label, hit.confidence, t_capture)
                print(f"{hit.label:5s} conf={hit.confidence:.2f}  "
                      f"landmarks {1000 * (t_landmarks - t_capture):.0f} ms  "
                      f"model {1000 * (t_inference - t_landmarks):.1f} ms")
            if trace:
                probs = det.last_probs
                trace.write(json.dumps({
                    "t": t_capture, "hand": lm is not None,
                    "probs": None if probs is None else [round(float(x), 4) for x in probs],
                    "event": hit.label if hit else None}) + "\n")

            if time.monotonic() - t_report >= 5:
                print(f"[{n_frames / (time.monotonic() - t_report):.1f} fps processed]")
                n_frames, t_report = 0, time.monotonic()

            if not a.no_preview:
                draw_preview(cv2, frame, lm, det, last, t_capture)
                cv2.imshow("model bridge (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        tracker.close()
        if sender:
            sender.close()
        if trace:
            trace.close()
        cv2.destroyAllWindows()


def draw_preview(cv2, frame, lm, det: ModelDetector, last, t_capture: float) -> None:
    h, w = frame.shape[:2]
    if lm is not None:
        for x, y, _ in lm:
            cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)
    probs = det.last_probs
    for i, cls in enumerate(det.classes):
        p = 0.0 if probs is None else float(probs[i])
        y = 30 + 24 * i
        cv2.rectangle(frame, (10, y - 14), (10 + int(160 * p), y + 4), (60, 160, 230), -1)
        cv2.putText(frame, f"{cls} {p:.2f}", (180, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)
    cv2.line(frame, (10 + int(160 * det.policy.tau), 10), (10 + int(160 * det.policy.tau),
             30 + 24 * len(det.classes)), (0, 0, 255), 1)
    if last and t_capture - last[2] < 0.6:
        cv2.putText(frame, f"{last[0]} {last[1]:.2f}", (20, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 200, 40), 3)


if __name__ == "__main__":
    main()
