"""Figures for the final report (PNG, 200 dpi, light background for print).

    python -m analysis.figures sweep    results/sweep_latency.csv results/sweep_accuracy.csv
    python -m analysis.figures latency  results/latency.csv
    python -m analysis.figures stream   results/stream_eval/<run>/summary.json
    python -m analysis.figures study    results/study/analysis.json
    python -m analysis.figures all      # every input that exists under results/

Inputs come from the tools that measure them:
    python -m game.sweep --seeds 10 --csv results/sweep_latency.csv
    python -m game.sweep --latencies 200 --accuracies 1,0.95,0.9,0.85,0.8 \\
        --fa-per-min 0,2,5 --seeds 10 --csv results/sweep_accuracy.csv
    python -m game.latency_report logs/<real-webcam sessions>.jsonl --csv results/latency.csv
    python -m integration.stream_eval --data data/pilot          (writes summary.json)
    python -m study.analyze --out results/study                  (writes analysis.json)

Output: results/figures/*.png. Figures built from synthetic recordings are
stamped "SYNTHETIC DATA" so they can't be mistaken for results.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated reference palette (light mode): first three slots pass all-pairs CVD
# checks; slots 1-6 pass the adjacent checks used for stacked bars. Several sit
# below 3:1 contrast on white, so every series is also direct-labeled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MUTED = "#c2c2c2"
OUT = Path("results/figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0,
    "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8,
    "legend.labelcolor": INK2, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "lines.linewidth": 1.6, "lines.markersize": 5.5,
})


def _save(fig, name: str, note: str | None = None, note_y: float = -0.02) -> Path:
    if note:
        fig.text(0.01, note_y, note, fontsize=7.5, color=INK2, ha="left", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")
    return path


def _stamp_synthetic(fig) -> None:
    fig.text(0.99, 0.99, "SYNTHETIC DATA — pipeline test, not results", ha="right", va="top",
             fontsize=9, color="#ec4647", weight="bold")


def _label_end(ax, x, y, text, color_idx):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=8, color=INK)
    ax.plot([x], [y], "o", color=SERIES[color_idx], markersize=5.5,
            markeredgecolor="white", markeredgewidth=1.2, zorder=4)


def _tau(row: dict) -> float:
    """Commit threshold from a stream_eval params string ("tau=0.8 m=0.2")."""
    try:
        return float(row["params"].split()[0].split("=")[1])
    except (IndexError, ValueError):
        return row.get("latency_median_ms") or 0.0


def _read_csv(path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ latency budget


def fig_sweep(latency_csv: Path, accuracy_csv: Path | None = None) -> list[Path]:
    out = []
    rows = [r for r in _read_csv(latency_csv)
            if float(r["accuracy"]) == 1.0 and float(r["fa_per_min"]) == 0
            and float(r.get("miss_rate") or 0) == 0]
    by_lat = defaultdict(list)
    for r in rows:
        by_lat[float(r["latency_ms"])].append(float(r["crashes_per_min"]))
    xs = sorted(by_lat)
    mean = [statistics.fmean(by_lat[x]) for x in xs]
    sd = [statistics.stdev(by_lat[x]) if len(by_lat[x]) > 1 else 0 for x in xs]
    n_seeds = max(len(v) for v in by_lat.values())

    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.fill_between(xs, [m - s for m, s in zip(mean, sd)], [m + s for m, s in zip(mean, sd)],
                    color=SERIES[0], alpha=0.15, linewidth=0)
    ax.plot(xs, mean, color=SERIES[0], marker="o", markeredgecolor="white", markeredgewidth=1)
    ax.axvline(250, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.annotate("250 ms target", (250, max(mean) * 0.92), xytext=(-4, 0),
                textcoords="offset points", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("Capture-to-action latency (ms)")
    ax.set_ylabel("Crashes per minute")
    ax.set_ylim(bottom=0)
    ax.set_title("Simulated player: crashes vs. input latency (100% accuracy)")
    out.append(_save(fig, "sweep_latency",
                     f"Mean ± SD over {n_seeds} seeds × 120 s, timed mode. The cliff near 300 ms "
                     "is half the 0.65 s jump/roll window."))

    if accuracy_csv and Path(accuracy_csv).exists():
        rows = _read_csv(accuracy_csv)
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            groups[float(r["fa_per_min"])][float(r["accuracy"])].append(float(r["crashes_per_min"]))
        lat = rows[0]["latency_ms"]
        fig, ax = plt.subplots(figsize=(5.2, 2.9))
        ends = []
        for i, fa in enumerate(sorted(groups)[:3]):
            acc = sorted(groups[fa])
            ys = [statistics.fmean(groups[fa][a]) for a in acc]
            xs_pct = [100 * a for a in acc]
            ax.plot(xs_pct, ys, color=SERIES[i], marker="o", markeredgecolor="white",
                    markeredgewidth=1, label=f"{fa:g} false activations/min")
            ends.append([ys[0], xs_pct[0], f"{fa:g} FA/min"])
        # direct labels just past the low-accuracy end, nudged apart vertically
        top = max(e[0] for e in ends)
        gap = 0.08 * top
        ends.sort()
        for k in range(1, len(ends)):
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + gap)
        for y, x, text in ends:
            ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8, color=INK)
        lo = min(e[1] for e in ends)
        ax.set_xlim(101, lo - 0.28 * (101 - lo))
        ax.set_xticks([t for t in range(100, int(lo) - 1, -5)])
        ax.set_xlabel("Classifier accuracy (%)")
        ax.set_ylabel("Crashes per minute")
        ax.set_ylim(bottom=0)
        ax.set_title(f"Simulated player at {float(lat):.0f} ms: accuracy vs. false activations")
        ax.legend(loc="upper left")
        out.append(_save(fig, "sweep_accuracy", "Mean over seeds, 120 s timed runs."))
    return out


# ------------------------------------------------------------ latency breakdown


def fig_latency(latency_csv: Path) -> Path:
    rows = _read_csv(latency_csv)
    segs = defaultdict(lambda: defaultdict(list))
    order: list[str] = []
    for r in rows:
        if r["segment"].startswith("TOTAL"):
            continue
        segs[r["source"]][r["segment"]].append(float(r["ms"]))
        if r["segment"] not in order:
            order.append(r["segment"])
    sources = sorted(segs)
    fig, ax = plt.subplots(figsize=(6.2, 1.1 + 0.4 * len(sources)))
    for y, src in enumerate(sources):
        left = 0.0
        for i, seg in enumerate(order):
            vals = segs[src].get(seg)
            if not vals:
                continue
            w = statistics.median(vals)
            ax.barh(y, w, left=left, height=0.38, color=SERIES[i % len(SERIES)],
                    edgecolor="white", linewidth=1.5)
            left += w
        ax.annotate(f"{left:.0f} ms", (left, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i % len(SERIES)]) for i in range(len(order))]
    labels = []
    for seg in order:
        meds = [statistics.median(segs[s][seg]) for s in sources if segs[s].get(seg)]
        labels.append(f"{seg.replace('->', ' to ')}  {' / '.join(f'{m:.1f}' for m in meds)} ms")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.35 if len(sources) < 3
              else -0.2), ncol=2, fontsize=7.5)
    ax.set_yticks(range(len(sources)), sources)
    ax.set_ylim(-0.6, len(sources) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Median time per stage (ms)")
    ax.set_title("Where the milliseconds go: camera capture to pixels on screen")
    return _save(fig, "latency_breakdown")


# ---------------------------------------------------------- stream evaluation


def fig_stream(summary_json: Path) -> list[Path]:
    s = json.loads(Path(summary_json).read_text())
    synthetic = any(str(u).startswith("synth") for u in s.get("users", []))
    curves = defaultdict(list)
    tuned = None
    for r in s["summary"]:
        if r["detector"] == "threshold*":
            tuned = r
        elif r["latency_median_ms"] is not None and r["accuracy"] is not None:
            curves[r["detector"]].append(r)
    names = {"lstm": "LSTM (commit-policy sweep)", "mlp": "Fixed-window MLP",
             "threshold": "Velocity threshold (all settings)"}
    order = [d for d in ("lstm", "mlp", "threshold") if d in curves]
    out = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.2), sharex=True)
    short = {"lstm": "LSTM", "mlp": "MLP", "threshold": "threshold"}
    for i, det in enumerate(order):
        # models: connect in commit-threshold order (the policy sweep); threshold: points only
        pts = sorted(curves[det], key=_tau if det != "threshold" else
                     (lambda r: r["latency_median_ms"]))
        xs = [r["latency_median_ms"] for r in pts]
        acc = [100 * r["accuracy"] for r in pts]
        fa = [r["fa_per_min"] or 0 for r in pts]
        style = dict(color=SERIES[i], marker="o", markeredgecolor="white", markeredgewidth=1,
                     linestyle="-" if det != "threshold" else "none", label=names[det],
                     clip_on=False, zorder=3)
        ax1.plot(xs, acc, **style)
        ax2.plot(xs, fa, **style)
        k = max(range(len(xs)), key=lambda j: xs[j])
        ax1.annotate(short[det], (xs[k], acc[k]), xytext=(6, 0), textcoords="offset points",
                     ha="left", va="center", fontsize=8, color=INK)
    if tuned and tuned["latency_median_ms"] is not None:
        for ax, y in ((ax1, 100 * tuned["accuracy"]), (ax2, tuned["fa_per_min"] or 0)):
            ax.plot([tuned["latency_median_ms"]], [y], marker="D", color=INK, markersize=6,
                    markeredgecolor="white", linestyle="none", clip_on=False, zorder=4,
                    label="Threshold tuned on training users")
        ax1.annotate("tuned threshold", (tuned["latency_median_ms"], 100 * tuned["accuracy"]),
                     xytext=(6, -11), textcoords="offset points", fontsize=8, color=INK)
    for ax in (ax1, ax2):
        ax.axvline(250, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xlabel("Median commit latency after gesture onset (ms)")
    ax1.set_ylabel("Gestures correct (%)")
    ax1.set_ylim(0, 105)
    ax2.set_ylabel("False activations per idle minute")
    ax2.set_ylim(bottom=0)
    ax1.set_title("Accuracy vs. commit latency")
    ax2.set_title("False activations on idle recordings")
    ax1.set_xlim(left=0)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
               fontsize=7.5)
    if synthetic:
        _stamp_synthetic(fig)
    users = s.get("users", [])
    out.append(_save(fig, "stream_accuracy_latency",
                     f"Leave-one-user-out over {len(users)} users, pooled. Each point is one "
                     "commit-policy setting (tau); dashed line = 250 ms working target.",
                     note_y=-0.08))

    sim = [r for r in s["summary"] if r.get("sim_crashes_per_min") is not None
           and r["detector"] in ("lstm", "mlp", "threshold*")]
    if sim:
        fig, ax = plt.subplots(figsize=(5.2, 2.9))
        for i, det in enumerate(("lstm", "mlp", "threshold*")):
            pts = sorted((r for r in sim if r["detector"] == det), key=_tau)
            if not pts:
                continue
            xs = [r["latency_median_ms"] for r in pts]
            ys = [r["sim_crashes_per_min"] for r in pts]
            ax.plot(xs, ys, color=SERIES[i] if det != "threshold*" else INK,
                    marker="o" if det != "threshold*" else "D", markeredgecolor="white",
                    linestyle="-" if len(xs) > 1 else "none", clip_on=False, zorder=3,
                    label={"lstm": "LSTM", "mlp": "MLP", "threshold*": "Tuned threshold"}[det])
        ax.axvline(250, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xlabel("Median commit latency after gesture onset (ms)")
        ax.set_xlim(left=0)
        ax.set_ylabel("Simulated crashes per minute")
        ax.set_ylim(bottom=0)
        ax.set_title("Expected game outcome at each operating point")
        ax.legend(loc="upper left")
        if synthetic:
            _stamp_synthetic(fig)
        pipeline = s.get("args", {}).get("pipeline_ms")
        out.append(_save(fig, "stream_simulated_crashes",
                         f"Each operating point (latency + {pipeline} ms pipeline, precision, miss "
                         "rate, FA/min) played by the simulated player."))
    return out


# ------------------------------------------------------------------------ study


def fig_study(analysis_json: Path) -> Path:
    a = json.loads(Path(analysis_json).read_text())
    pp = a["per_participant"]
    conds = [c for c in ("keyboard", "gesture", "gesture_constrained")
             if any(c in v for v in pp.values())]
    labels = {"keyboard": "Keyboard", "gesture": "Gesture", "gesture_constrained": "Gesture,\nelbows in"}
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, key, title, ylabel in ((axes[0], "crashes_per_min", "Crashes per minute (lower is better)",
                                    "Crashes / min"),
                                   (axes[1], "raw_tlx", "Workload, raw NASA-TLX (lower is better)",
                                    "Raw TLX (0-100)")):
        for u, v in sorted(pp.items()):
            ys = [v[c][key] if c in v else None for c in conds]
            xs = [i for i, y in enumerate(ys) if y is not None]
            ax.plot(xs, [ys[i] for i in xs], color=MUTED, linewidth=0.9, marker="o",
                    markersize=3.5, zorder=2)
        for i, c in enumerate(conds):
            vals = [v[c][key] for v in pp.values() if c in v]
            m = statistics.fmean(vals)
            ax.plot([i - 0.18, i + 0.18], [m, m], color=SERIES[i], linewidth=2.6, zorder=3)
            ax.annotate(f"{m:.1f}", (i + 0.18, m), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
        ax.set_xticks(range(len(conds)), [labels[c] for c in conds])
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(conds) - 0.5)
        ax.set_ylim(bottom=0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    return _save(fig, "study_outcomes",
                 f"{len(pp)} participants; grey lines join each participant's conditions, "
                 "colored bars are means.")


# ------------------------------------------------------------------------- main


def main(argv=None):
    global OUT
    p = argparse.ArgumentParser(prog="python -m analysis.figures", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figure", choices=["sweep", "latency", "stream", "study", "all"])
    p.add_argument("inputs", nargs="*", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args(argv)
    OUT = a.out

    if a.figure == "sweep":
        return fig_sweep(a.inputs[0], a.inputs[1] if len(a.inputs) > 1 else None)
    if a.figure == "latency":
        return fig_latency(a.inputs[0])
    if a.figure == "stream":
        return fig_stream(a.inputs[0])
    if a.figure == "study":
        return fig_study(a.inputs[0])

    made = []
    res = Path("results")
    if (res / "sweep_latency.csv").exists():
        made += fig_sweep(res / "sweep_latency.csv", res / "sweep_accuracy.csv")
    if (res / "latency.csv").exists():
        made.append(fig_latency(res / "latency.csv"))
    runs = sorted((res / "stream_eval").glob("*/summary.json"))
    if runs:
        made += fig_stream(runs[-1])
    if (res / "study" / "analysis.json").exists():
        made.append(fig_study(res / "study" / "analysis.json"))
    if not made:
        raise SystemExit("nothing under results/ yet; see the module docstring for the inputs")
    return made


if __name__ == "__main__":
    main()
