"""Synthetic recordings in the recorder's CSV format, for testing the pipeline
before (or without) real data. NEVER use these for reported results.

    python -m integration.synthetic --out data/synthetic --users 3
    python -m integration.stream_eval --data data/synthetic --epochs 5

Each gesture clip: the hand rests for a random 0.2-0.6 s, then the palm moves
~2.5 hand-lengths in the clip's direction over ~0.3 s (smooth profile), then
holds. Idle recordings: the hand drifts and jitters without large movements,
plus short periods out of frame. Each user gets their own hand shape, size,
position, speed and noise level, so leave-one-user-out is not trivial.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DIRS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
HEADER = (["timestamp_ms", "wrist_x", "wrist_y", "hand_scale", "hand_detected"]
          + [f"landmark_{i}_{a}" for i in range(21) for a in "xyz"])


def hand_shape(rng: np.random.Generator) -> np.ndarray:
    """[21, 3] wrist-centred landmarks with |landmark 9 (middle MCP)| = 1 in xy."""
    shape = rng.uniform(-1.2, 1.2, size=(21, 3)).astype(np.float32)
    shape[:, 1] -= 1.0  # fingers above the wrist (image y grows downward)
    shape[0] = 0.0
    shape[9] = (0.0, -1.0, 0.0)
    return shape


def _rows(t_ms, wrist, scale, shape, rng, noise, detected):
    for t, (wx, wy), ok in zip(t_ms, wrist, detected):
        if not ok:
            yield [int(t), "", "", "", 0] + [""] * 63
            continue
        lm = shape + rng.normal(0, noise, size=shape.shape).astype(np.float32)
        lm[0] = 0.0
        yield [int(t), f"{wx:.6f}", f"{wy:.6f}", f"{scale:.6f}", 1] + [f"{v:.6f}" for v in lm.ravel()]


def _write(path: Path, rows) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


def gesture_clip(rng, gesture, *, fps, duration_s, shape, scale, home, speed, noise):
    n = int(duration_s * fps)
    t = np.arange(n) * 1000.0 / fps
    rest = rng.uniform(0.2, 0.6)
    move = 0.3 / speed
    s = np.clip((t / 1000.0 - rest) / move, 0, 1)
    s = s * s * (3 - 2 * s)  # smoothstep
    dx, dy = DIRS[gesture]
    dist = rng.uniform(2.0, 3.0) * scale
    wrist = home + np.outer(s, (dx * dist, dy * dist))
    wrist += rng.normal(0, noise * scale, size=wrist.shape)
    return t, wrist


def idle_stream(rng, *, fps, duration_s, scale, home, noise):
    n = int(duration_s * fps)
    t = np.arange(n) * 1000.0 / fps
    drift = np.zeros((n, 2))
    for i in range(1, n):  # mean-reverting wander around the resting position
        drift[i] = 0.95 * drift[i - 1] + rng.normal(0, 0.03 * scale, size=2)
    wrist = home + np.clip(drift, -0.25 * scale, 0.25 * scale)
    wrist += rng.normal(0, noise * scale, size=wrist.shape)
    detected = np.ones(n, dtype=bool)
    for _ in range(max(1, int(duration_s // 20))):  # hand leaves the frame now and then
        a = rng.integers(0, max(1, n - int(fps)))
        detected[a:a + int(rng.uniform(0.5, 2.0) * fps)] = False
    return t, wrist, detected


def generate(out: Path, users: int = 3, reps: int = 10, fps: float = 15.0,
             clip_s: float = 1.5, idle_s: float = 60.0, seed: int = 0) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    paths = []
    t0 = 0.0
    for u in range(users):
        user = f"synth{u + 1}"
        shape = hand_shape(rng)
        scale = rng.uniform(0.09, 0.15)
        home = np.array([rng.uniform(0.4, 0.6), rng.uniform(0.45, 0.65)])
        speed = rng.uniform(0.7, 1.4)
        noise = rng.uniform(0.01, 0.03)
        for gesture in DIRS:
            for rep in range(1, reps + 1):
                t, wrist = gesture_clip(rng, gesture, fps=fps, duration_s=clip_s, shape=shape,
                                        scale=scale, home=home, speed=speed, noise=noise)
                p = out / f"{user}_{gesture}_{rep:03d}.csv"
                _write(p, _rows(t + t0, wrist, scale, shape, rng, noise, np.ones(len(t), bool)))
                t0 += 5000
                paths.append(p)
        t, wrist, det = idle_stream(rng, fps=fps, duration_s=idle_s, scale=scale, home=home,
                                    noise=noise)
        p = out / f"{user}_idle_101.csv"
        _write(p, _rows(t + t0, wrist, scale, shape, rng, noise, det))
        t0 += idle_s * 1000 + 5000
        paths.append(p)
    return paths


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m integration.synthetic", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("data/synthetic"))
    p.add_argument("--users", type=int, default=3)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--idle-seconds", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    paths = generate(a.out, a.users, a.reps, a.fps, idle_s=a.idle_seconds, seed=a.seed)
    print(f"wrote {len(paths)} synthetic recordings to {a.out}/ (testing only, not for results)")


if __name__ == "__main__":
    main()
