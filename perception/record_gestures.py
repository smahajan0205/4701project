"""Record gesture clips (and continuous idle) as landmark CSVs.

    python -m perception.record_gestures --user sanya
    python -m perception.record_gestures --user p03 --reps 10 --gestures left,right,up,down
    python -m perception.record_gestures --user sanya --gestures up --start-rep 21 --reps 5
    python -m perception.record_gestures --user sanya --idle-minutes 4

Clips: press SPACE with the hand still and in view, wait ~0.3 s, do one
swipe, hold the end position until the clip ends (--duration, default 2 s).

Continuous idle (--idle-minutes): one long recording of normal non-gesture
behaviour (typing, reading, drinking, touching the face, reaching for a phone,
hand leaving the frame...). Saved as {user}_idle_{--idle-rep}.csv, rep >= 101
so it is distinguishable from the short idle clips.

Output: data/pilot/{user}_{gesture}_{rep:03d}.csv, one row per camera frame:
    timestamp_ms, wrist_x, wrist_y, hand_scale, hand_detected,
    landmark_{0..20}_{x,y,z}
Frames without a hand keep their timestamp with hand_detected = 0 and empty
values. This format is read by modeling/dataset.py and
integration/stream_eval.py: add columns if needed, never rename or remove.

Only landmarks are stored, never video.
"""

import argparse
import csv
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from perception.landmarks import (
    create_hand_tracker,
    extract_landmarks,
    normalize_landmarks,
)

GESTURES = ["left", "right", "up", "down", "idle"]
HEADER = (["timestamp_ms", "wrist_x", "wrist_y", "hand_scale", "hand_detected"]
          + [f"landmark_{i}_{a}" for i in range(21) for a in "xyz"])
WINDOW = "Gesture Recorder"
BLACK_FRAME_MEAN = 8  # mean pixel value below this = the camera is sending black frames


def frame_row(timestamp_ms: int, landmarks: np.ndarray | None) -> list:
    """One CSV row from MediaPipe's raw [21, 3] landmarks (or None: no hand)."""
    if landmarks is None:
        return [timestamp_ms, "", "", "", 0] + [""] * 63
    normalized = normalize_landmarks(landmarks)
    hand_scale = float(np.linalg.norm(landmarks[9, :2] - landmarks[0, :2]))
    return [timestamp_ms, float(landmarks[0, 0]), float(landmarks[0, 1]), hand_scale, 1,
            *normalized.flatten().tolist()]


def clip_stats(rows: list[list]) -> tuple[float, float | None]:
    """(detection rate, achieved fps) of the rows just recorded."""
    if not rows:
        return 0.0, None
    det = sum(1 for r in rows if r[4] == 1) / len(rows)
    dts = [b[0] - a[0] for a, b in zip(rows, rows[1:]) if b[0] > a[0]]
    fps = 1000.0 / statistics.median(dts) if dts else None
    return det, fps


def parse_gestures(s: str) -> list[str]:
    gestures = [g.strip() for g in s.split(",") if g.strip()]
    bad = [g for g in gestures if g not in GESTURES]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown gesture(s) {bad}; choose from {GESTURES}")
    return gestures


def open_camera(index: int, fps: float, width: int, height: int):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise RuntimeError("Could not open webcam (on macOS, allow camera access for your "
                           "terminal/IDE in System Settings > Privacy & Security > Camera)")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, fps)
    print(f"camera: {int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
          f"driver reports {camera.get(cv2.CAP_PROP_FPS):.0f} fps (requested {fps:.0f})")
    return camera


class Recorder:
    """Camera + hand tracker with monotonically increasing timestamps
    (MediaPipe's VIDEO mode requires them)."""

    def __init__(self, camera, tracker):
        self.camera = camera
        self.tracker = tracker
        self.session_start = time.monotonic()
        self.previous_timestamp = -1
        self.frames_read = 0

    def read(self):
        success, frame = self.camera.read()
        if not success:
            raise RuntimeError("Camera read failed")
        frame = cv2.flip(frame, 1)  # mirrored, so moving the hand right moves it right on screen
        self.frames_read += 1
        if self.frames_read == 30 and float(frame.mean()) < BLACK_FRAME_MEAN:
            print("WARNING: the camera is sending (nearly) black frames. On macOS this usually "
                  "means the terminal/IDE has no camera permission (System Settings > Privacy & "
                  "Security > Camera); otherwise turn on more light.")
        return frame

    def capture(self) -> tuple[np.ndarray, list]:
        """Read one frame, run the tracker, return (frame, csv row)."""
        frame = self.read()
        timestamp_ms = int((time.monotonic() - self.session_start) * 1000)
        timestamp_ms = max(timestamp_ms, self.previous_timestamp + 1)
        self.previous_timestamp = timestamp_ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = extract_landmarks(self.tracker, rgb, timestamp_ms)
        row = frame_row(timestamp_ms, landmarks)
        if landmarks is not None:  # draw the wrist so the person sees tracking works
            h, w = frame.shape[:2]
            cv2.circle(frame, (int(landmarks[0, 0] * w), int(landmarks[0, 1] * h)), 8,
                       (0, 255, 0), -1)
        return frame, row


def show(frame, lines: list[tuple[str, tuple[int, int, int]]]) -> int:
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (30, 50 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 if i == 0 else 0.6, color, 2)
    cv2.imshow(WINDOW, frame)
    return cv2.waitKey(1) & 0xFF


def wait_for_space(rec: Recorder, title: str, hint: str) -> bool:
    """Show a live preview until SPACE (True) or Q (False)."""
    while True:
        frame, row = rec.capture()
        hand = "hand: OK" if row[4] == 1 else "hand: NOT DETECTED"
        key = show(frame, [(title, (0, 255, 0)), (hint, (255, 255, 255)),
                           (hand, (0, 255, 0) if row[4] == 1 else (0, 0, 255))])
        if key == ord("q"):
            return False
        if key == 32:
            return True


def write_csv(path: Path, rows: list[list]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)


def report(path: Path, rows: list[list], all_fps: list[float]) -> None:
    det, fps = clip_stats(rows)
    if fps:
        all_fps.append(fps)
    msg = (f"Saved: {path.name}  frames={len(rows)}  detected={det:.0%}  "
           f"fps={fps:.1f}" if fps else f"Saved: {path.name}  frames={len(rows)}")
    if det < 0.8:
        msg += "  <-- LOW DETECTION: keep the hand in view / more light; consider re-recording"
    print(msg)


def record_clips(rec: Recorder, a, out_dir: Path, all_fps: list[float]) -> None:
    for gesture in a.gestures:
        for rep in range(a.start_rep, a.start_rep + a.reps):
            path = out_dir / f"{a.user}_{gesture}_{rep:03d}.csv"
            if path.exists() and not a.overwrite:
                print(f"skip {path.name}: exists (use --overwrite or --start-rep)")
                continue
            title = f"{gesture.upper()} - rep {rep} ({rep - a.start_rep + 1}/{a.reps})"
            print(f"Recording {title}")
            if not wait_for_space(rec, title, "SPACE = record | Q = quit"):
                raise KeyboardInterrupt
            rows = []
            start = time.monotonic()
            while time.monotonic() - start < a.duration:
                frame, row = rec.capture()
                rows.append(row)
                if show(frame, [(f"RECORDING: {gesture.upper()}", (0, 0, 255))]) == ord("q"):
                    raise KeyboardInterrupt
            write_csv(path, rows)
            report(path, rows, all_fps)


def record_idle(rec: Recorder, a, out_dir: Path, all_fps: list[float]) -> None:
    path = out_dir / f"{a.user}_idle_{a.idle_rep:03d}.csv"
    if path.exists() and not a.overwrite:
        raise SystemExit(f"{path} exists (use --overwrite or a different --idle-rep)")
    if a.idle_rep < 101:
        print("note: continuous idle recordings should use --idle-rep >= 101")
    print(f"Continuous idle, {a.idle_minutes:g} min: type, read, drink, touch your face, reach "
          "for your phone, rest your chin, let the hand leave the frame, chat. NO swipes.")
    if not wait_for_space(rec, f"CONTINUOUS IDLE {a.idle_minutes:g} min",
                          "SPACE = start | Q = quit (Q during recording saves what you have)"):
        raise KeyboardInterrupt
    rows = []
    total = a.idle_minutes * 60
    start = time.monotonic()
    try:
        while (elapsed := time.monotonic() - start) < total:
            frame, row = rec.capture()
            rows.append(row)
            left = int(total - elapsed)
            if show(frame, [(f"IDLE  {left // 60}:{left % 60:02d} left", (0, 0, 255)),
                            ("behave normally, no swipes", (255, 255, 255))]) == ord("q"):
                print("stopped early")
                break
    finally:
        if rows:
            write_csv(path, rows)
            report(path, rows, all_fps)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--user", required=True, help="user ID, no underscores (e.g. sanya, p01)")
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--start-rep", type=int, default=1, help="first rep number (to add clips)")
    p.add_argument("--gestures", type=parse_gestures, default=list(GESTURES),
                   help="comma-separated subset of " + ",".join(GESTURES))
    p.add_argument("--duration", type=float, default=2.0, help="seconds per clip")
    p.add_argument("--idle-minutes", type=float,
                   help="record one continuous idle CSV of this length instead of clips")
    p.add_argument("--idle-rep", type=int, default=101)
    p.add_argument("--out", type=Path, default=Path("data") / "pilot")
    p.add_argument("--overwrite", action="store_true", help="replace existing files")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--fps", type=float, default=30.0, help="requested camera fps")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    a = p.parse_args(argv)
    if "_" in a.user:
        p.error("--user must not contain underscores (the filename uses them as separators)")

    a.out.mkdir(parents=True, exist_ok=True)
    camera = open_camera(a.camera, a.fps, a.width, a.height)
    tracker = create_hand_tracker()
    rec = Recorder(camera, tracker)
    all_fps: list[float] = []
    try:
        if a.idle_minutes:
            record_idle(rec, a, a.out, all_fps)
        else:
            record_clips(rec, a, a.out, all_fps)
    except KeyboardInterrupt:
        print("quit")
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
    if all_fps:
        print(f"\nsession fps: median {statistics.median(all_fps):.1f} "
              f"(min {min(all_fps):.1f}, max {max(all_fps):.1f}) over {len(all_fps)} file(s). "
              "Keep the same camera, lighting and resolution for every recording.")


if __name__ == "__main__":
    main()
