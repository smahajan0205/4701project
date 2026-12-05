"""Webcam -> MediaPipe Hands -> velocity threshold -> game events.

The trivial threshold classifier for the go/no-go latency checkpoint: wire the
simplest possible detector to the game and measure capture-to-display latency
before investing in the learned model. It also serves as the hand-tuned
velocity baseline. The learned classifier replaces it by sending events the
same way (see docs/event_interface.md).

    python -m game --input gesture                  # terminal 1
    python -m integration.threshold_bridge          # terminal 2
    python -m game.latency_report logs/<newest>.jsonl

A swipe fires when the palm center travels more than --thresh hand-lengths in
--window seconds, mostly along one axis. Hand length (wrist to middle-finger
knuckle) normalizes for distance from the camera.

macOS: the first run asks for camera permission for your terminal / VS Code.
"""

from __future__ import annotations

import argparse

import cv2

from common.events import DEFAULT_PORT, EventSender, EventType, now
from integration.detectors import PALM, Frame, ThresholdDetector, detect  # noqa: F401 (re-exported)
from perception.landmarks import create_hand_tracker, extract_landmarks


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m integration.threshold_bridge", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--thresh", type=float, default=1.2, help="hand-lengths of travel")
    p.add_argument("--window", type=float, default=0.25, help="seconds")
    p.add_argument("--cooldown", type=float, default=0.4, help="seconds after a swipe")
    p.add_argument("--no-preview", action="store_true")
    a = p.parse_args(argv)

    cap = cv2.VideoCapture(a.camera)
    if not cap.isOpened():
        raise SystemExit("could not open camera (check camera permission for your terminal)")
    sender = EventSender(port=a.port, source="velocity_threshold")
    tracker = create_hand_tracker()
    detector = ThresholdDetector(thresh=a.thresh, window_s=a.window, cooldown_s=a.cooldown)
    last_ts = -1  # the tracker needs strictly increasing timestamps (ms)
    last = None
    print(f"sending to 127.0.0.1:{a.port}; press q in the preview window (or Ctrl-C) to quit")
    try:
        while True:
            ok, frame = cap.read()
            t_capture = now()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror: your left is image left
            last_ts = max(int(t_capture * 1000), last_ts + 1)
            lm = extract_landmarks(tracker, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), last_ts)
            t_landmarks = now()

            hit = detector.step(t_capture, None if lm is None else Frame.from_raw(t_capture, lm))
            t_inference = now()
            if hit:
                kind = EventType(hit.label)
                sender.send(kind, hit.confidence, t_capture=t_capture,
                            t_landmarks=t_landmarks, t_inference=t_inference)
                last = (kind.value, hit.confidence, t_capture)
                print(f"{kind.value:5s} conf={hit.confidence:.2f}  "
                      f"pipeline {1000 * (now() - t_capture):.0f} ms")

            if not a.no_preview:
                if lm is not None:
                    h, w = frame.shape[:2]
                    for x, y, _ in lm:
                        cv2.circle(frame, (int(x * w), int(y * h)), 4, (0, 255, 0), -1)
                if last and t_capture - last[2] < 0.6:
                    cv2.putText(frame, f"{last[0]} {last[1]:.2f}", (20, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 200, 40), 3)
                cv2.imshow("threshold bridge (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        tracker.close()
        sender.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
