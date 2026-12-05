"""Offline streaming evaluation: replay recorded clips frame by frame through
the same detectors the live bridges use (integration/detectors.py), under
leave-one-user-out splits.

    python -m integration.stream_eval --data data/pilot
    python -m integration.stream_eval --data data/pilot --detectors threshold
    python -m integration.stream_eval --data data/pilot --checkpoints checkpoints/louo
    python -m integration.stream_eval --data data/pilot --simulate

What it measures, per held-out user:

  gesture clips   each clip is replayed from its first frame; the detector's
                  first event is the clip's outcome: correct, wrong, or missed.
                  Commit latency = time of the committing frame - gesture onset.
  idle recordings every event is a false activation; FA/min = events / minutes.

Gesture onset is found from the palm trajectory (detect_onset): the first frame
where the palm has moved more than 0.1 hand-lengths from where it rested at the
start of the clip, provided it goes on past 0.3. This is the earliest frame on
which any camera-based classifier could see the motion, so latencies are
measured from there rather than from the recorder's key press.

Detectors:
  lstm, mlp   one model per fold, from --checkpoints DIR/{model}_louo_{user}.pt if
              present, else trained on the other users (modeling.train.fit if it
              exists, else a minimal loop mirroring modeling/train.py). Swept over
              the commit-policy grid (--taus x --margins): the accuracy-versus-
              latency curve.
  threshold   the velocity-threshold baseline. Its threshold and window are tuned
              on the training users only (best accuracy with training FA/min <=
              --max-train-fa), then applied to the held-out user. The whole grid is
              also scored on the held-out user, for its own trade-off curve.

--simulate feeds each pooled operating point (latency + --pipeline-ms, accuracy
among fired events, miss rate, FA/min) to the runner's simulated player
(game/autopilot.py) and reports the expected crashes per minute.

Output: results/stream_eval/<timestamp>/{summary.csv, folds.csv, clips.jsonl,
summary.json}, plus tables on stdout.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from integration.detectors import CommitPolicy, Frame, ThresholdDetector

GESTURES = ("left", "right", "jump", "roll")
ONSET_START_HL = 0.1    # hand-lengths: motion is visible
ONSET_CONFIRM_HL = 0.3  # hand-lengths: it really was a movement
ONSET_REF_FRAMES = 3


# ------------------------------------------------------------------ clip helpers


def record_frames(rec: dict) -> list[Frame]:
    """A modeling.dataset record as detector frames (hand-detected frames only)."""
    t = np.asarray(rec["timestamps_ms"], dtype=float) / 1000.0
    return [Frame(float(t[i]), rec["landmarks"][i], rec["wrist_xy"][i], float(rec["hand_scale"][i]))
            for i in range(len(t))]


def recording_fps(records: list[dict]) -> float | None:
    """Median frame rate across recordings (ignoring gaps from missed detections)."""
    dts = [d for r in records for d in np.diff(np.asarray(r["timestamps_ms"], dtype=float))
           if 0 < d < 200]
    return round(float(1000.0 / statistics.median(dts)), 1) if dts else None


def detect_onset(frames: list[Frame]) -> float | None:
    """Time of gesture onset, or None if the palm never moves ONSET_CONFIRM_HL."""
    if len(frames) <= ONSET_REF_FRAMES:
        return None
    ref = np.median([f.palm_xy for f in frames[:ONSET_REF_FRAMES]], axis=0)
    scale = max(float(np.median([f.hand_scale for f in frames])), 1e-6)
    d = [float(np.linalg.norm(f.palm_xy - ref)) / scale for f in frames]
    k = next((i for i in range(ONSET_REF_FRAMES, len(d)) if d[i] > ONSET_CONFIRM_HL), None)
    if k is None:
        return None
    j = k
    while j > 0 and d[j - 1] > ONSET_START_HL:
        j -= 1
    return frames[j].t


@dataclass
class Clip:
    path: str
    user: str
    label: str
    frames: list[Frame]
    onset: float | None


def prepare(records: list[dict]) -> tuple[dict[str, list[Clip]], dict[str, list[list[Frame]]]]:
    """Split records into gesture clips and idle streams, keyed by user."""
    gestures: dict[str, list[Clip]] = defaultdict(list)
    idles: dict[str, list[list[Frame]]] = defaultdict(list)
    for rec in records:
        frames = record_frames(rec)
        if rec["label"] == "idle":
            idles[rec["user_id"]].append(frames)
        else:
            gestures[rec["user_id"]].append(
                Clip(str(rec["path"]), rec["user_id"], rec["label"], frames, detect_onset(frames)))
    return gestures, idles


# --------------------------------------------------------------------- scoring


def first_detection(det, frames: list[Frame]):
    det.reset()
    for f in frames:
        hit = det.step(f.t, f)
        if hit:
            return hit
    return None


def count_detections(det, frames: list[Frame]) -> int:
    det.reset()
    return sum(1 for f in frames if det.step(f.t, f))


def score(det, clips: list[Clip], idle_streams: list[list[Frame]]) -> tuple[dict, list[dict]]:
    """Returns (metrics, per-clip results)."""
    per_clip = []
    for c in clips:
        hit = first_detection(det, c.frames)
        pred = hit.label if hit else None
        per_clip.append({
            "path": c.path, "label": c.label, "pred": pred,
            "outcome": "missed" if pred is None else ("correct" if pred == c.label else "wrong"),
            "t_from_start_ms": None if hit is None else round(1000 * (hit.t - c.frames[0].t), 1),
            "latency_ms": (None if hit is None or c.onset is None
                           else round(1000 * (hit.t - c.onset), 1)),
            "confidence": None if hit is None else round(hit.confidence, 4),
        })
    fa = sum(count_detections(det, s) for s in idle_streams)
    idle_min = sum(s[-1].t - s[0].t for s in idle_streams if len(s) > 1) / 60
    return summarize(per_clip, fa, idle_min), per_clip


def summarize(per_clip: list[dict], fa: int, idle_min: float) -> dict:
    n = len(per_clip)
    out = Counter(r["outcome"] for r in per_clip)
    lat = [r["latency_ms"] for r in per_clip if r["outcome"] == "correct" and r["latency_ms"] is not None]
    fired = out["correct"] + out["wrong"]
    return {
        "n_clips": n, "correct": out["correct"], "wrong": out["wrong"], "missed": out["missed"],
        "accuracy": out["correct"] / n if n else None,
        "precision": out["correct"] / fired if fired else None,
        "miss_rate": out["missed"] / n if n else None,
        "latency_median_ms": statistics.median(lat) if lat else None,
        "latency_p90_ms": float(np.percentile(lat, 90)) if lat else None,
        "n_latency": len(lat),
        "before_onset": sum(1 for x in lat if x < 0),
        "fa": fa, "idle_min": round(idle_min, 3),
        "fa_per_min": fa / idle_min if idle_min > 0 else None,
    }


def confusion(per_clip: list[dict]) -> dict[str, dict[str, int]]:
    cm: dict[str, Counter] = defaultdict(Counter)
    for r in per_clip:
        cm[r["label"]][r["pred"] or "none"] += 1
    return {k: dict(v) for k, v in cm.items()}


# ------------------------------------------------------------------- detectors


def tune_threshold(clips: list[Clip], idles: list[list[Frame]], grid: list[tuple[float, float]],
                   max_fa: float) -> tuple[tuple[float, float], dict]:
    """Best accuracy on these (training) users among settings within max_fa."""
    scored = []
    for thresh, win in grid:
        m, _ = score(ThresholdDetector(thresh=thresh, window_s=win), clips, idles)
        scored.append(((thresh, win), m))
    ok = [s for s in scored if s[1]["fa_per_min"] is None or s[1]["fa_per_min"] <= max_fa] or scored
    return max(ok, key=lambda s: (s[1]["accuracy"] or 0, -(s[1]["fa_per_min"] or 0)))


def _builtin_fit(records: list[dict], model_name: str, *, window: int = 20, epochs: int = 30,
                 seed: int = 0, stride: int = 5, lr: float = 1e-3, batch: int = 32):
    """Minimal training loop mirroring modeling/train.py (class-weighted, since
    continuous idle recordings yield many more windows than gesture clips)."""
    import torch
    from torch.utils.data import DataLoader

    from modeling.dataset import GESTURE_CLASSES, GestureDataset
    from modeling.models import BaselineMLP, GestureLSTM

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ds = GestureDataset(records, window=window, stride=stride)
    labels = np.array([ds[i][1] for i in range(len(ds))])
    counts = np.bincount(labels, minlength=len(GESTURE_CLASSES))
    weights = torch.tensor(len(labels) / (len(GESTURE_CLASSES) * np.maximum(counts, 1)),
                           dtype=torch.float32)
    model = GestureLSTM() if model_name == "lstm" else BaselineMLP(window=window)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(ds, batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            opt.zero_grad()
            loss_fn(model(x), torch.as_tensor(y, dtype=torch.long)).backward()
            opt.step()
    return model.eval()


def fit_model(records: list[dict], model_name: str, *, window: int, epochs: int, seed: int):
    """Use the modeling track's training (modeling.train.fit) when it exists."""
    try:
        from modeling.train import fit
    except ImportError:
        fit = _builtin_fit
    return fit(records, model_name, window=window, epochs=epochs, seed=seed)


def fold_model(model_name: str, user: str, train_recs: list[dict], a, fps: float | None):
    """(model, classes, window, source) for one fold."""
    from modeling.dataset import GESTURE_CLASSES

    from integration.checkpoints import load_checkpoint, save_checkpoint

    if a.checkpoints:
        path = Path(a.checkpoints) / f"{model_name}_louo_{user}.pt"
        if path.exists():
            model, meta = load_checkpoint(path)
            return model, meta["classes"], meta["window"], str(path)
    model = fit_model(train_recs, model_name, window=a.window, epochs=a.epochs, seed=a.seed)
    classes = list(getattr(model, "classes", GESTURE_CLASSES))
    if a.save_checkpoints:
        save_checkpoint(Path(a.save_checkpoints) / f"{model_name}_louo_{user}.pt", model,
                        model_name=model_name, window=a.window, classes=classes, fps=fps,
                        heldout_user=user)
    return model, classes, a.window, "trained"


# ------------------------------------------------------------------ simulation


def simulate(m: dict, pipeline_ms: float, seeds: int) -> float | None:
    """Expected crashes/min in the runner at this operating point."""
    from game.sweep import run_one

    if m["latency_median_ms"] is None:
        return None
    latency = max(0.0, m["latency_median_ms"]) + pipeline_ms
    acc = m["precision"] if m["precision"] is not None else 1.0
    runs = [run_one(s, latency, acc, m["fa_per_min"] or 0.0, 120.0, 1.0, m["miss_rate"] or 0.0)
            for s in range(seeds)]
    return statistics.fmean(r["crashes_per_min"] for r in runs)


# ------------------------------------------------------------------------ main


def floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x]


def main(argv=None):
    from integration.model_bridge import add_policy_args

    p = argparse.ArgumentParser(prog="python -m integration.stream_eval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="directory of recorder CSVs")
    p.add_argument("--detectors", default="lstm,mlp,threshold")
    p.add_argument("--checkpoints", help="directory with per-fold {model}_louo_{user}.pt")
    p.add_argument("--save-checkpoints", help="save the per-fold models trained here")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--taus", type=floats, default=floats("0.3,0.4,0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.98"))
    p.add_argument("--margins", type=floats, default=floats("0.2"))
    add_policy_args(p)
    p.add_argument("--thresholds", type=floats, default=floats("0.6,0.8,1.0,1.2,1.5,1.8,2.2"))
    p.add_argument("--threshold-windows", type=floats, default=floats("0.25,0.4"))
    p.add_argument("--max-train-fa", type=float, default=3.0,
                   help="FA/min allowed when tuning the threshold on training users")
    p.add_argument("--recall-target", type=float, default=0.9)
    p.add_argument("--simulate", action="store_true", help="estimate crashes/min in the runner")
    p.add_argument("--sim-seeds", type=int, default=5)
    p.add_argument("--pipeline-ms", type=float, default=35.0,
                   help="capture->display overhead added to commit latency for --simulate "
                        "(use your measured game.latency_report median)")
    p.add_argument("--out", default="results/stream_eval")
    a = p.parse_args(argv)

    from modeling.dataset import load_recordings

    records = load_recordings(a.data)
    gestures, idles = prepare(records)
    users = sorted(set(gestures) | set(idles))
    if len(users) < 2:
        raise SystemExit(f"need recordings from at least 2 users for leave-one-user-out; got {users}")
    fps = recording_fps(records)
    dets = [d.strip() for d in a.detectors.split(",") if d.strip()]
    no_onset = [c.path for cs in gestures.values() for c in cs if c.onset is None]
    print(f"{len(records)} recordings, users {users}, ~{fps} fps; "
          f"{sum(map(len, gestures.values()))} gesture clips "
          f"({len(no_onset)} without a detectable onset), "
          f"{sum(len(s) for v in idles.values() for s in v) / max(fps or 15, 1) / 60:.1f} idle min")

    out_dir = Path(a.out) / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_rows, clip_rows = [], []
    pooled: dict[tuple, dict] = defaultdict(lambda: {"clips": [], "fa": 0, "idle_min": 0.0,
                                                     "folds": []})

    def record(user, det_name, params, metrics, per_clip, extra=None):
        row = {"fold": user, "detector": det_name, "params": params, **(extra or {}), **metrics}
        fold_rows.append(row)
        key = ("threshold*", "tuned") if det_name == "threshold*" else (det_name, params)
        pooled[key]["clips"] += per_clip
        pooled[key]["fa"] += metrics["fa"]
        pooled[key]["idle_min"] += metrics["idle_min"]
        pooled[key]["folds"].append(metrics["accuracy"])
        for r in per_clip:
            clip_rows.append({"fold": user, "detector": det_name, "params": params, **r})

    grid = [(t, w) for t in a.thresholds for w in a.threshold_windows]
    for user in users:
        test_c, test_i = gestures.get(user, []), idles.get(user, [])
        train_c = [c for u in users if u != user for c in gestures.get(u, [])]
        train_i = [s for u in users if u != user for s in idles.get(u, [])]
        train_recs = [r for r in records if r["user_id"] != user]
        print(f"\n--- held out {user}: {len(test_c)} clips, {len(test_i)} idle recordings ---")

        for det_name in dets:
            if det_name == "threshold":
                (bt, bw), train_m = tune_threshold(train_c, train_i, grid, a.max_train_fa)
                for thresh, win in grid:
                    m, per_clip = score(ThresholdDetector(thresh=thresh, window_s=win), test_c, test_i)
                    params = f"thresh={thresh:g} win={win:g}"
                    record(user, "threshold", params, m, per_clip,
                           extra={"thresh": thresh, "window_s": win})
                    if (thresh, win) == (bt, bw):
                        record(user, "threshold*", params, m, per_clip,
                               extra={"thresh": thresh, "window_s": win,
                                      "train_accuracy": train_m["accuracy"]})
                        print(f"  threshold tuned on training users: {params} "
                              f"(train acc {_f(train_m['accuracy'], '.3f')}) -> test {fmt(m)}")
            elif det_name in ("lstm", "mlp"):
                from integration.detectors import ModelDetector

                model, classes, window, src = fold_model(det_name, user, train_recs, a, fps)
                for tau in a.taus:
                    for margin in a.margins:
                        policy = CommitPolicy(tau=tau, margin=margin, cooldown_s=a.cooldown,
                                              rearm_below=a.rearm, return_block_s=a.return_block)
                        # the fixed-window MLP always waits for a full window
                        det = ModelDetector(model, classes, window=window, policy=policy,
                                            min_frames=window if det_name == "mlp" else a.min_frames,
                                            reset_on_commit=not a.no_reset)
                        m, per_clip = score(det, test_c, test_i)
                        params = f"tau={tau:g} m={margin:g}"
                        record(user, det_name, params, m, per_clip,
                               extra={"tau": tau, "margin": margin})
                print(f"  {det_name} ({src}): " + "  ".join(
                    f"tau={r['tau']:g}: acc {_f(r['accuracy'], '.2f')}"
                    for r in fold_rows if r["fold"] == user and r["detector"] == det_name
                    and r["margin"] == a.margins[0]))
            else:
                raise SystemExit(f"unknown detector {det_name!r}")

    summary = []
    for (det_name, params), agg in pooled.items():
        m = summarize(agg["clips"], agg["fa"], agg["idle_min"])
        accs = [x for x in agg["folds"] if x is not None]
        row = {"detector": det_name, "params": params, **m,
               "fold_acc_min": min(accs) if accs else None,
               "fold_acc_max": max(accs) if accs else None}
        if a.simulate:
            row["sim_crashes_per_min"] = simulate(m, a.pipeline_ms, a.sim_seeds)
        summary.append(row)
    summary.sort(key=lambda r: (r["detector"], r["params"]))

    operating = operating_points(fold_rows, a.recall_target)
    print_summary(summary, operating, a)
    write_outputs(out_dir, a, users, fps, fold_rows, summary, clip_rows, operating, no_onset)
    print(f"\nwrote {out_dir}/")
    return out_dir


def operating_points(fold_rows: list[dict], target: float) -> list[dict]:
    """Per fold and model: the highest tau that still gets >= target of clips right."""
    out = []
    for (user, det_name), rows in _group(fold_rows, ("fold", "detector")).items():
        if det_name not in ("lstm", "mlp"):
            continue
        ok = [r for r in rows if (r["accuracy"] or 0) >= target]
        best = max(ok, key=lambda r: (r["tau"], -r["margin"])) if ok else None
        out.append({"fold": user, "detector": det_name, "target": target,
                    "params": best["params"] if best else None,
                    "fa_per_min": best["fa_per_min"] if best else None,
                    "latency_median_ms": best["latency_median_ms"] if best else None,
                    "best_accuracy": max((r["accuracy"] or 0) for r in rows)})
    return out


def _group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def fmt(m: dict) -> str:
    lat = m["latency_median_ms"]
    fa = m["fa_per_min"]
    return (f"acc {_f(m['accuracy'], '.3f')} (wrong {m['wrong']}, missed {m['missed']}), "
            f"median latency {'n/a' if lat is None else f'{lat:.0f} ms'}, "
            f"FA/min {'n/a' if fa is None else f'{fa:.2f}'}")


def _f(x, spec):
    return "   n/a" if x is None else format(x, spec)


def print_summary(summary: list[dict], operating: list[dict], a) -> None:
    sim = a.simulate
    print("\nPooled over held-out users (fold range in brackets):")
    print(f"  {'detector':10s} {'params':22s} {'acc':>6s} {'[min-max]':>13s} {'wrong':>6s} "
          f"{'miss':>6s} {'lat med':>8s} {'lat p90':>8s} {'FA/min':>7s}" + ("  sim crash/min" if sim else ""))
    for r in summary:
        rng = (f"[{r['fold_acc_min']:.2f}-{r['fold_acc_max']:.2f}]"
               if r["fold_acc_min"] is not None else "")
        line = (f"  {r['detector']:10s} {r['params']:22s} {_f(r['accuracy'], '6.3f')} {rng:>13s} "
                f"{r['wrong']:6d} {r['missed']:6d} {_f(r['latency_median_ms'], '8.0f')} "
                f"{_f(r['latency_p90_ms'], '8.0f')} {_f(r['fa_per_min'], '7.2f')}")
        if sim:
            line += f"  {_f(r.get('sim_crashes_per_min'), '13.2f')}"
        print(line)
    if operating:
        print(f"\nOperating point recovering >= {a.recall_target:.0%} of gestures (per fold):")
        for o in operating:
            if o["params"]:
                print(f"  {o['detector']:5s} {o['fold']:10s} {o['params']:18s} "
                      f"FA/min {_f(o['fa_per_min'], '.2f')}  latency {_f(o['latency_median_ms'], '.0f')} ms")
            else:
                print(f"  {o['detector']:5s} {o['fold']:10s} not reached "
                      f"(best accuracy {o['best_accuracy']:.2f})")
    print("\n'threshold*' = threshold tuned on training users only (the baseline's fair "
          "operating point); plain 'threshold' rows trace its curve on the held-out users.")


def write_outputs(out_dir, a, users, fps, fold_rows, summary, clip_rows, operating, no_onset):
    def write_csv(path, rows):
        if not rows:
            return
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write_csv(out_dir / "folds.csv", fold_rows)
    write_csv(out_dir / "summary.csv", summary)
    with open(out_dir / "clips.jsonl", "w") as f:
        for r in clip_rows:
            f.write(json.dumps(r) + "\n")
    cms = {f"{d}|{p}": confusion([c for c in clip_rows if c["detector"] == d and c["params"] == p])
           for d, p in {(c["detector"], c["params"]) for c in clip_rows}}
    (out_dir / "summary.json").write_text(json.dumps({
        "args": {k: v for k, v in vars(a).items()}, "users": users, "fps": fps,
        "clips_without_onset": no_onset, "summary": summary, "operating_points": operating,
        "confusion": cms}, indent=2, default=str))


if __name__ == "__main__":
    main()
