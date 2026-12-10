"""Quality-check recorded CSVs before they are used for training or results.

    python -m perception.check_recordings data/pilot
    python -m perception.check_recordings data/pilot --flagged-only --csv results/qa.csv

One row per file: frames, hand detection rate, fps, duration, gesture onset,
net palm travel (hand-lengths) and its direction. Flags:

    low-detection   hand detected in < 80% of frames
    unloadable      fewer than 2 frames with a hand (the loaders skip it)
    fps             fps more than 20% away from the session median
    no-onset        gesture clip where the palm never moves 0.3 hand-lengths
                    (integration.stream_eval.detect_onset); it cannot be scored
    direction       net palm displacement points a different way than the label
                    (mislabeled clip?)
    small-travel    gesture clip with net travel < 1 hand-length
    idle-movement   short idle clip (rep < 101) with > 1 hand-length of travel

Then a dataset summary for the report: users, clips per class, continuous
idle minutes, fps and detection rate. Exits 1 when anything is flagged.

Image coordinates are those of the mirrored frame: x grows to the right and y
grows downward, so "up" has negative dy.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from integration.stream_eval import detect_onset, record_frames
from modeling.dataset import load_clip

GESTURE_DIRS = {"left": "left", "right": "right", "up": "up", "down": "down"}
MIN_DETECTION = 0.8
FPS_TOLERANCE = 0.2
MIN_TRAVEL_HL = 1.0
IDLE_MAX_TRAVEL_HL = 1.0
CONTINUOUS_IDLE_REP = 101


def direction(dx: float, dy: float) -> str:
    if abs(dx) >= abs(dy):
        return "right" if dx > 0 else "left"
    return "down" if dy > 0 else "up"


def raw_stats(path: Path) -> tuple[int, float, float | None, float]:
    """(frames, detection rate, fps, duration s) from every row, hand or not."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0, 0.0, None, 0.0
    t = np.array([float(r["timestamp_ms"]) for r in rows])
    det = sum(r["hand_detected"] == "1" for r in rows) / len(rows)
    dts = np.diff(t)
    dts = dts[dts > 0]
    fps = float(1000.0 / np.median(dts)) if len(dts) else None
    return len(rows), det, fps, float((t[-1] - t[0]) / 1000.0)


def check_file(path: Path) -> dict:
    user, gesture, rep = path.stem.rsplit("_", 2)
    frames, det, fps, dur = raw_stats(path)
    row = {"file": path.name, "user": user, "gesture": gesture, "rep": int(rep),
           "frames": frames, "detection": det, "fps": fps, "duration_s": dur,
           "onset_s": None, "travel_hl": None, "max_travel_hl": None, "direction": None,
           "flags": []}
    if det < MIN_DETECTION:
        row["flags"].append("low-detection")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rec = load_clip(path)
    if rec is None:
        row["flags"].append("unloadable")
        return row

    fr = record_frames(rec)
    palm = np.array([f.palm_xy for f in fr])
    scale = max(float(np.median(rec["hand_scale"])), 1e-6)
    k = min(3, len(palm))
    start, end = np.median(palm[:k], axis=0), np.median(palm[-k:], axis=0)
    dx, dy = (end - start) / scale
    row["travel_hl"] = float(np.hypot(dx, dy))
    row["max_travel_hl"] = float(np.max(np.linalg.norm(palm - start, axis=1)) / scale)
    row["direction"] = direction(dx, dy)

    if gesture == "idle":
        if row["rep"] < CONTINUOUS_IDLE_REP and row["max_travel_hl"] > IDLE_MAX_TRAVEL_HL:
            row["flags"].append("idle-movement")
        return row

    onset = detect_onset(fr)
    if onset is None:
        row["flags"].append("no-onset")
    else:
        row["onset_s"] = onset - fr[0].t
    if row["travel_hl"] < MIN_TRAVEL_HL:
        row["flags"].append("small-travel")
    elif row["direction"] != GESTURE_DIRS[gesture]:
        row["flags"].append("direction")
    return row


def check_dir(data_dir: Path) -> list[dict]:
    rows = [check_file(p) for p in sorted(Path(data_dir).glob("*.csv"))]
    fps = [r["fps"] for r in rows if r["fps"]]
    if fps:
        med = statistics.median(fps)
        for r in rows:
            if r["fps"] and abs(r["fps"] - med) > FPS_TOLERANCE * med:
                r["flags"].append("fps")
    return rows


def summarize(rows: list[dict]) -> dict:
    users = sorted({r["user"] for r in rows})
    per_user = defaultdict(lambda: defaultdict(int))
    idle_min = defaultdict(float)
    for r in rows:
        if r["gesture"] == "idle" and r["rep"] >= CONTINUOUS_IDLE_REP:
            idle_min[r["user"]] += r["duration_s"] / 60.0
        else:
            per_user[r["user"]][r["gesture"]] += 1
    fps = [r["fps"] for r in rows if r["fps"]]
    return {
        "users": users,
        "clips": {u: dict(per_user[u]) for u in users},
        "continuous_idle_min": {u: round(idle_min[u], 2) for u in users},
        "fps_median": round(statistics.median(fps), 1) if fps else None,
        "fps_range": (round(min(fps), 1), round(max(fps), 1)) if fps else None,
        "detection_mean": float(np.mean([r["detection"] for r in rows])) if rows else None,
        "n_files": len(rows),
        "n_flagged": sum(bool(r["flags"]) for r in rows),
    }


def _fmt(v, spec):
    width = int(spec.split(".")[0] or 0)
    return "-".rjust(width) if v is None else format(v, spec)


def print_report(rows: list[dict], summary: dict, flagged_only: bool) -> None:
    print(f"{'file':32s} {'frames':>6s} {'det':>5s} {'fps':>5s} {'dur':>5s} "
          f"{'onset':>5s} {'travel':>6s} {'dir':>5s}  flags")
    for r in rows:
        if flagged_only and not r["flags"]:
            continue
        print(f"{r['file']:32s} {r['frames']:6d} {r['detection']:5.0%} {_fmt(r['fps'], '5.1f')} "
              f"{r['duration_s']:5.2f} {_fmt(r['onset_s'], '5.2f')} "
              f"{_fmt(r['travel_hl'], '6.2f')} {r['direction'] or '-':>5s}  "
              f"{','.join(r['flags'])}")

    s = summary
    classes = ["left", "right", "up", "down", "idle"]
    print(f"\nDataset: {len(s['users'])} user(s), {s['n_files']} file(s), "
          f"{s['n_flagged']} flagged")
    print(f"{'user':10s} " + " ".join(f"{c:>5s}" for c in classes) + "  idle-min")
    for u in s["users"]:
        print(f"{u:10s} " + " ".join(f"{s['clips'][u].get(c, 0):5d}" for c in classes)
              + f"  {s['continuous_idle_min'][u]:8.2f}")
    if s["fps_median"]:
        print(f"fps: median {s['fps_median']} (range {s['fps_range'][0]}-{s['fps_range'][1]})")
    if s["detection_mean"] is not None:
        print(f"mean hand detection rate: {s['detection_mean']:.1%}")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "flags": ";".join(r["flags"])})


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, nargs="?", default=Path("data/pilot"))
    p.add_argument("--flagged-only", action="store_true", help="list only flagged files")
    p.add_argument("--csv", type=Path, help="also write the per-file table here")
    a = p.parse_args(argv)
    rows = check_dir(a.data)
    if not rows:
        print(f"no CSVs in {a.data}")
        return 1
    summary = summarize(rows)
    print_report(rows, summary, a.flagged_only)
    if a.csv:
        write_csv(a.csv, rows)
    return 1 if summary["n_flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
