"""Every offline experiment for the report, from recorded data, in one command.

    python -m analysis.run_experiments --data data/pilot --pipeline-ms <measured>
    python -m analysis.run_experiments --data data/pilot --quick      # smoke test, minutes

Steps (output in results/experiments/<timestamp>/, the per-fold models in
checkpoints/louo/<variant>/):

  1. qa        perception.check_recordings: per-file table + dataset table.
               Flagged files are reported, not removed: fix or re-record them
               and run again.
  2. train     one model per held-out user and variant (modeling.train.fit):
                 lstm         prefix-trained LSTM (the main model)
                 mlp          fixed-window MLP baseline (calibrated)
                 lstm_full    ablation: LSTM trained on full windows only
                 lstm_noidle  ablation: 4-class LSTM without the idle class
                              (null-class rejection by max-softmax tau only)
  3. window    window-level accuracy / F1 / confusion and accuracy at 25-100%
               of each swipe, for every variant (modeling.evaluate.window_eval)
  4. stream    integration.stream_eval on the same fold models: the headline
               run (lstm, mlp, tuned threshold, --simulate) and one run per
               ablation
  5. figures   analysis.figures stream for the headline run
  6. final     checkpoints/lstm_final.pt trained on every user, and the
               recommended tau / margin for the live bridge and the study

Everything lands in summary.md (tables ready to paste into the report) and
summary.json. Step 2 is skipped for a variant whose fold models already exist
(--retrain to redo them), so a crashed run can be restarted.

--pipeline-ms is the capture->displayed median from game.latency_report on a
real-webcam run; it only affects the simulated crashes/min. Without it the
default 35 ms is used and summary.md says so.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import time
import warnings
from pathlib import Path

VARIANTS = {
    # name: (model, fit kwargs)
    "lstm": ("lstm", {}),
    "mlp": ("mlp", {}),
    "lstm_full": ("lstm", {"prefixes": False}),
    "lstm_noidle": ("lstm", {"include_idle": False}),
}
TARGET_LATENCY_MS = 250.0


def _fold_path(ck_root: Path, variant: str, user: str) -> Path:
    model = VARIANTS[variant][0]
    return ck_root / variant / f"{model}_louo_{user}.pt"


def train_folds(records, variants, ck_root: Path, a) -> None:
    from modeling.dataset import louo_splits
    from modeling.train import fit, save_final

    for train_recs, _test, user in louo_splits(records):
        for v in variants:
            path = _fold_path(ck_root, v, user)
            if path.exists() and not a.retrain:
                print(f"  {v:11s} {user}: exists, reusing {path}")
                continue
            model_name, kw = VARIANTS[v]
            t0 = time.monotonic()
            model = fit(train_recs, model_name, window=a.window, epochs=a.epochs, seed=a.seed, **kw)
            save_final(path, model, model_name, a.window, train_recs, heldout_user=user,
                       variant=v, **kw)
            print(f"  {v:11s} {user}: trained in {time.monotonic() - t0:.0f} s -> {path}")


def window_results(records, variants, ck_root: Path) -> dict:
    import torch

    from integration.checkpoints import load_checkpoint
    from modeling.dataset import louo_splits
    from modeling.evaluate import window_eval

    out = {}
    for v in variants:
        folds = []
        for _train, test_recs, user in louo_splits(records):
            model, meta = load_checkpoint(_fold_path(ck_root, v, user))
            model.classes = meta["classes"]
            if "idle" not in meta["classes"]:  # 4-class model: window labels need idle
                continue
            folds.append({"user": user, **window_eval(model, test_recs, meta["window"],
                                                      torch.device("cpu"))})
        out[v] = folds
    return out


def run_stream(data, detectors, ck_dir: Path, out: Path, a, simulate: bool) -> dict:
    from integration import stream_eval

    argv = ["--data", str(data), "--detectors", detectors, "--checkpoints", str(ck_dir),
            "--out", str(out), "--window", str(a.window), "--epochs", str(a.epochs)]
    if simulate:
        argv += ["--simulate", "--sim-seeds", str(a.sim_seeds)]
    if a.pipeline_ms is not None:
        argv += ["--pipeline-ms", str(a.pipeline_ms)]
    run_dir = stream_eval.main(argv)
    return json.loads((run_dir / "summary.json").read_text()) | {"dir": str(run_dir)}


def recommend(summary: list[dict]) -> dict | None:
    """Commit policy for the live LSTM: fewest simulated crashes/min when the
    run was simulated, else the most accurate setting whose median commit
    latency is within TARGET_LATENCY_MS. Ties go to the higher tau (fewer
    false activations)."""
    rows = [r for r in summary if r["detector"] == "lstm" and r["accuracy"] is not None]
    if not rows:
        return None

    def tau(r):
        return float(r["params"].split()[0].split("=")[1])

    if any(r.get("sim_crashes_per_min") is not None for r in rows):
        best = min((r for r in rows if r.get("sim_crashes_per_min") is not None),
                   key=lambda r: (r["sim_crashes_per_min"], -tau(r)))
        why = "fewest simulated crashes/min"
    else:
        ok = [r for r in rows if (r["latency_median_ms"] or 1e9) <= TARGET_LATENCY_MS] or rows
        best = max(ok, key=lambda r: (r["accuracy"], tau(r)))
        why = f"most accurate with median latency <= {TARGET_LATENCY_MS:.0f} ms"
    params = dict(p.split("=") for p in best["params"].split())
    if tau(best) == max(map(tau, rows)):
        why += "; at the top of the tau grid, so try higher --taus in stream_eval"
    return {"tau": float(params["tau"]), "margin": float(params["m"]), "why": why, "row": best}


# ------------------------------------------------------------------ summary.md


def _f(x, spec=".3f"):
    return "n/a" if x is None else format(x, spec)


def _md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _stream_rows(summary: list[dict], detectors: tuple[str, ...]) -> list[list]:
    sim = any("sim_crashes_per_min" in r for r in summary)
    rows = []
    for r in summary:
        if r["detector"] not in detectors:
            continue
        rng = (f"{r['fold_acc_min']:.2f}-{r['fold_acc_max']:.2f}"
               if r.get("fold_acc_min") is not None else "")
        row = [r["detector"], r["params"], _f(r["accuracy"]), rng, _f(r["miss_rate"], ".2f"),
               _f(r["latency_median_ms"], ".0f"), _f(r["latency_p90_ms"], ".0f"),
               _f(r["fa_per_min"], ".2f")]
        if sim:
            row.append(_f(r.get("sim_crashes_per_min"), ".2f"))
        rows.append(row)
    return rows


STREAM_HEADER = ["detector", "params", "accuracy", "fold range", "miss rate",
                 "latency median (ms)", "latency p90 (ms)", "FA/min"]


def write_summary(out: Path, a, qa: dict, window: dict, headline: dict, ablations: dict,
                  rec: dict | None, final_path: Path | None) -> None:
    from modeling.dataset import GESTURE_CLASSES

    md = [f"# Offline results ({dt.datetime.now():%Y-%m-%d %H:%M})", "",
          f"Data: `{a.data}`, {a.epochs} epochs per model, window {a.window}, seed {a.seed}."]
    if a.quick:
        md.append("**QUICK RUN (few epochs): smoke test only, not results.**")
    if a.pipeline_ms is None:
        md.append("Simulated crashes use the default 35 ms pipeline latency; rerun with "
                  "`--pipeline-ms <measured capture->displayed median>`.")

    s = qa["summary"]
    classes = ["left", "right", "up", "down", "idle"]
    md += ["", "## Dataset", "",
           _md_table(["user"] + classes + ["continuous idle (min)"],
                     [[u] + [s["clips"][u].get(c, 0) for c in classes]
                      + [f"{s['continuous_idle_min'][u]:.1f}"] for u in s["users"]]),
           "", f"fps median {s['fps_median']} (range {s['fps_range']}), mean hand detection "
           f"{_f(s['detection_mean'], '.1%')}; {s['n_flagged']} of {s['n_files']} files flagged "
           f"by QA (see qa.csv)."]

    md += ["", "## Window-level LOUO (onset-aware labels)", "",
           "Per held-out user; mean and range over folds.", ""]
    rows = []
    for v, folds in window.items():
        if not folds:
            continue
        accs = [f["accuracy"] for f in folds]
        fr = {k: statistics.fmean(f["accuracy_vs_fraction"][k] for f in folds)
              for k in folds[0]["accuracy_vs_fraction"]}
        f1 = [statistics.fmean(f["f1"][i] for f in folds) for i in range(len(GESTURE_CLASSES))]
        rows.append([v, f"{statistics.fmean(accs):.3f}", f"{min(accs):.3f}-{max(accs):.3f}"]
                    + [f"{x:.2f}" for x in f1] + [f"{x:.2f}" for x in fr.values()])
    md.append(_md_table(["variant", "acc", "fold range"] + [f"F1 {c}" for c in GESTURE_CLASSES]
                        + ["acc @25%", "@50%", "@75%", "@100% of swipe"], rows))

    sim = any("sim_crashes_per_min" in r for r in headline["summary"])
    header = STREAM_HEADER + (["sim crashes/min"] if sim else [])
    md += ["", "## Streaming evaluation (headline)", "",
           f"Run: `{headline['dir']}`. Users {headline['users']}, ~{headline['fps']} fps. "
           f"{len(headline['clips_without_onset'])} gesture clips without a detectable onset "
           "(not scored).", "",
           _md_table(header, _stream_rows(headline["summary"], ("lstm", "mlp", "threshold*")))]
    ops = headline["operating_points"]
    if ops:
        md += ["", f"Highest tau recovering >= {headline['args']['recall_target']:.0%} of the "
               "held-out user's gestures:", "",
               _md_table(["detector", "fold", "params", "FA/min", "latency median (ms)",
                          "best accuracy"],
                         [[o["detector"], o["fold"], o["params"] or "not reached",
                           _f(o["fa_per_min"], ".2f"), _f(o["latency_median_ms"], ".0f"),
                           _f(o["best_accuracy"], ".2f")] for o in ops])]

    for v, res in ablations.items():
        md += ["", f"## Ablation: {v}", "", f"Run: `{res['dir']}`.", "",
               _md_table(STREAM_HEADER + (["sim crashes/min"] if sim else []),
                         _stream_rows(res["summary"], ("lstm",)))]

    md += ["", "## Final model", ""]
    if final_path:
        md.append(f"`{final_path}` trained on all {len(s['users'])} users.")
    if rec:
        r = rec["row"]
        md.append(f"Recommended commit policy: **tau = {rec['tau']:g}, margin = {rec['margin']:g}** "
                  f"({rec['why']}): accuracy {_f(r['accuracy'])}, median latency "
                  f"{_f(r['latency_median_ms'], '.0f')} ms, {_f(r['fa_per_min'], '.2f')} FA/min.")
        md.append("")
        md.append(f"    python -m integration.model_bridge --checkpoint {final_path} "
                  f"--tau {rec['tau']:g} --margin {rec['margin']:g}")
    md += ["", "Figures: `figures/` (from the headline run)."]
    (out / "summary.md").write_text("\n".join(md) + "\n")


# ------------------------------------------------------------------------ main


def main(argv=None) -> Path:
    p = argparse.ArgumentParser(prog="python -m analysis.run_experiments", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/pilot"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pipeline-ms", type=float, help="measured capture->displayed median (ms)")
    p.add_argument("--sim-seeds", type=int, default=5)
    p.add_argument("--variants", default=",".join(VARIANTS),
                   help="subset of " + ",".join(VARIANTS) + " (lstm is required)")
    p.add_argument("--checkpoints", type=Path, default=Path("checkpoints/louo"),
                   help="root for the per-fold models")
    p.add_argument("--final", type=Path, default=Path("checkpoints/lstm_final.pt"))
    p.add_argument("--no-final", action="store_true", help="skip training the final model")
    p.add_argument("--retrain", action="store_true", help="retrain fold models that exist")
    p.add_argument("--out", type=Path, default=Path("results/experiments"))
    p.add_argument("--quick", action="store_true",
                   help="smoke test: 2 epochs, 1 simulation seed, separate output folders")
    a = p.parse_args(argv)
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    if "lstm" not in variants or set(variants) - set(VARIANTS):
        p.error(f"--variants must include lstm and be a subset of {list(VARIANTS)}")
    if a.quick:
        a.epochs, a.sim_seeds = 2, 1
        a.checkpoints = a.checkpoints.parent / (a.checkpoints.name + "_quick")
        a.final = a.final.with_name(a.final.stem + "_quick.pt")

    from modeling.dataset import load_recordings
    from perception import check_recordings

    out = a.out / (dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ("_quick" if a.quick else ""))
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    print("== 1/6 QA")
    qa_rows = check_recordings.check_dir(a.data)
    if not qa_rows:
        raise SystemExit(f"no CSVs in {a.data}")
    qa_sum = check_recordings.summarize(qa_rows)
    check_recordings.print_report(qa_rows, qa_sum, flagged_only=True)
    check_recordings.write_csv(out / "qa.csv", qa_rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        records = load_recordings(a.data)
    users = sorted({r["user_id"] for r in records})
    if len(users) < 2:
        raise SystemExit(f"need at least 2 users with usable recordings; got {users}")

    print(f"\n== 2/6 train fold models ({len(users)} folds x {len(variants)} variants)")
    train_folds(records, variants, a.checkpoints, a)

    print("\n== 3/6 window-level evaluation")
    window = window_results(records, variants, a.checkpoints)

    print("\n== 4/6 streaming evaluation")
    # stream_eval reads {model}_louo_{user}.pt from one folder: the headline run
    # needs lstm and mlp side by side
    main_dir = a.checkpoints / "headline"
    main_dir.mkdir(parents=True, exist_ok=True)
    for v in ("lstm", "mlp"):
        for user in users if v in variants else []:
            src = _fold_path(a.checkpoints, v, user)
            (main_dir / src.name).write_bytes(src.read_bytes())
    dets = "threshold,lstm" + (",mlp" if "mlp" in variants else "")
    headline = run_stream(a.data, dets, main_dir, out / "stream", a, simulate=True)
    ablations = {v: run_stream(a.data, "lstm", a.checkpoints / v, out / "stream", a,
                               simulate=True)
                 for v in variants if v.startswith("lstm_")}

    print("\n== 5/6 figures")
    from analysis import figures

    try:
        figures.main(["stream", str(Path(headline["dir"]) / "summary.json"),
                      "--out", str(out / "figures")])
    except Exception as e:  # figures are nice to have; keep the numbers
        print(f"figures failed: {e!r}")

    print("\n== 6/6 final model")
    rec = recommend(headline["summary"])
    final_path = None
    if not a.no_final:
        from modeling.train import fit, save_final

        model = fit(records, "lstm", window=a.window, epochs=a.epochs, seed=a.seed)
        final_path = save_final(a.final, model, "lstm", a.window, records, users=users,
                                recommended_tau=rec["tau"] if rec else None,
                                recommended_margin=rec["margin"] if rec else None)
        print(f"saved {final_path}")

    (out / "summary.json").write_text(json.dumps(
        {"args": {k: str(v) for k, v in vars(a).items()}, "qa": qa_sum, "window": window,
         "headline": headline, "ablations": ablations, "recommendation": rec,
         "final": str(final_path) if final_path else None}, indent=1, default=str))
    write_summary(out, a, {"summary": qa_sum}, window, headline, ablations, rec, final_path)
    print(f"\ndone in {(time.monotonic() - t_start) / 60:.1f} min -> {out}/summary.md")
    if rec:
        print(f"recommended: --tau {rec['tau']:g} --margin {rec['margin']:g} ({rec['why']})")
    return out


if __name__ == "__main__":
    main()
