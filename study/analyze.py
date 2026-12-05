"""Analyze the user study: outcomes per condition and paired, within-participant
comparisons.

    python -m study.analyze
    python -m study.analyze --session 1 --out results/study

Primary outcome: crashes per minute in the timed trial (lower is better).
Secondary: distance (score) and raw NASA-TLX workload (0-100, lower is better).

Each participant contributes one value per condition (the mean over the
sessions included). For each pair of conditions, over participants who
completed both, it reports the mean and median per-participant difference, a
bootstrap 95% CI of the mean difference (participants resampled), Cohen's d_z,
and a two-sided Wilcoxon signed-rank p-value when n >= 6. With fewer
participants, report the per-participant values and the CI, not a p-value.

Also reported: crashes/min by position within the session (learning or fatigue
within a session; counterbalancing spreads it evenly across conditions) and,
when there is more than one session, by session.

Markdown tables go to stdout for the report; CSV and JSON go to --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .protocol import CONDITIONS, TLX_SCALES
from .run import STUDY_DIR
from .summary import rows as trial_rows

PAIRS = [("gesture", "keyboard"), ("gesture_constrained", "gesture"),
         ("gesture_constrained", "keyboard")]
OUTCOMES = [("crashes_per_min", "crashes/min"), ("score", "distance (m)"),
            ("raw_tlx", "raw TLX")]


def load(study_dir: Path, sessions: list[int] | None = None) -> list[dict]:
    out = []
    for r in trial_rows(study_dir):
        if sessions and r["session"] not in sessions:
            continue
        r = dict(r)
        r["crashes_per_min"] = r["crashes"] / ((r.get("trial_s") or 120.0) / 60)
        out.append(r)
    return out


def per_participant(data: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    """participant -> condition -> outcome -> mean over that participant's sessions."""
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in data:
        for key, _ in OUTCOMES + [(k, k) for k, *_ in TLX_SCALES]:
            acc[r["participant"]][r["condition"]][key].append(float(r[key]))
    return {p: {c: {k: statistics.fmean(v) for k, v in outs.items()} for c, outs in conds.items()}
            for p, conds in acc.items()}


def bootstrap_ci(d: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float] | None:
    if len(d) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired(pp: dict, a: str, b: str, outcome: str) -> dict:
    users = sorted(u for u, c in pp.items() if a in c and b in c)
    d = np.array([pp[u][a][outcome] - pp[u][b][outcome] for u in users])
    res = {"a": a, "b": b, "outcome": outcome, "n": len(users), "participants": users,
           "diffs": d.round(3).tolist(), "mean_diff": None, "median_diff": None, "ci95": None,
           "dz": None, "wilcoxon_p": None}
    if not len(d):
        return res
    res["mean_diff"] = float(d.mean())
    res["median_diff"] = float(np.median(d))
    res["ci95"] = bootstrap_ci(d)
    if len(d) > 1 and d.std(ddof=1) > 0:
        res["dz"] = float(d.mean() / d.std(ddof=1))
    if len(d) >= 6 and np.any(d != 0):
        from scipy.stats import wilcoxon
        res["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    return res


def condition_table(pp: dict) -> list[dict]:
    out = []
    for c in CONDITIONS:
        vals = {k: [pp[u][c][k] for u in pp if c in pp[u]] for k, _ in OUTCOMES}
        if not vals["crashes_per_min"]:
            continue
        row = {"condition": c, "n": len(vals["crashes_per_min"])}
        for k, _ in OUTCOMES:
            row[f"{k}_mean"] = statistics.fmean(vals[k])
            row[f"{k}_sd"] = statistics.stdev(vals[k]) if len(vals[k]) > 1 else 0.0
            row[f"{k}_median"] = statistics.median(vals[k])
        for k, *_ in TLX_SCALES:
            row[f"tlx_{k}"] = statistics.fmean(pp[u][c][k] for u in pp if c in pp[u])
        out.append(row)
    return out


def by_key(data: list[dict], key: str) -> dict:
    g = defaultdict(list)
    for r in data:
        g[r[key]].append(r["crashes_per_min"])
    return {k: (statistics.fmean(v), len(v)) for k, v in sorted(g.items())}


def _f(x, spec=".2f"):
    return "n/a" if x is None else format(x, spec)


def report(data: list[dict]) -> dict:
    pp = per_participant(data)
    conds = condition_table(pp)
    comps = [paired(pp, a, b, k) for a, b in PAIRS for k, _ in OUTCOMES]
    positions = by_key(data, "position")
    sessions = by_key(data, "session")
    session_cond = defaultdict(dict)
    for (c, s), v in _group(data, ("condition", "session")).items():
        session_cond[c][s] = statistics.fmean(r["crashes_per_min"] for r in v)

    print(f"{len(data)} completed trials, {len(pp)} participants\n")
    print("### Outcomes by condition (per-participant means)\n")
    print("| Condition | n | Crashes/min mean ± SD | median | Distance (m) | Raw TLX |")
    print("|---|---|---|---|---|---|")
    for r in conds:
        print(f"| {r['condition']} | {r['n']} | {r['crashes_per_min_mean']:.2f} ± "
              f"{r['crashes_per_min_sd']:.2f} | {r['crashes_per_min_median']:.2f} | "
              f"{r['score_mean']:.0f} ± {r['score_sd']:.0f} | {r['raw_tlx_mean']:.1f} ± "
              f"{r['raw_tlx_sd']:.1f} |")
    print("\n### Paired differences (first minus second condition)\n")
    print("| Comparison | Outcome | n | Mean diff [95% CI] | Median diff | d_z | Wilcoxon p |")
    print("|---|---|---|---|---|---|---|")
    labels = dict(OUTCOMES)
    for c in comps:
        ci = c["ci95"]
        ci_s = f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else ""
        print(f"| {c['a']} − {c['b']} | {labels[c['outcome']]} | {c['n']} | "
              f"{_f(c['mean_diff'])}{ci_s} | {_f(c['median_diff'])} | {_f(c['dz'])} | "
              f"{_f(c['wilcoxon_p'], '.3f')} |")
    print("\n### NASA-TLX subscales by condition (mean, 0-100)\n")
    print("| Condition | " + " | ".join(name for _, name, *_ in TLX_SCALES) + " |")
    print("|---|" + "---|" * len(TLX_SCALES))
    for r in conds:
        print(f"| {r['condition']} | " + " | ".join(f"{r[f'tlx_{k}']:.1f}" for k, *_ in TLX_SCALES)
              + " |")
    print("\n### Crashes/min by position in the session (all conditions)\n")
    print("| Position | mean | trials |\n|---|---|---|")
    for pos, (m, n) in positions.items():
        print(f"| {pos} | {m:.2f} | {n} |")
    if len(sessions) > 1:
        print("\n### Crashes/min by session\n")
        print("| Condition | " + " | ".join(f"S{s}" for s in sessions) + " |")
        print("|---|" + "---|" * len(sessions))
        for c in CONDITIONS:
            if c in session_cond:
                print(f"| {c} | " + " | ".join(_f(session_cond[c].get(s)) for s in sessions) + " |")
    return {"n_trials": len(data), "participants": sorted(pp), "per_participant": pp,
            "conditions": conds, "comparisons": comps,
            "by_position": {str(k): v for k, v in positions.items()},
            "by_session": {str(k): v for k, v in sessions.items()},
            "by_condition_session": {c: {str(s): v for s, v in d.items()}
                                     for c, d in session_cond.items()}}


def _group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m study.analyze", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    p.add_argument("--session", type=int, action="append",
                   help="only these sessions (repeatable); default all")
    p.add_argument("--out", type=Path, help="write trials.csv, participants.csv, analysis.json")
    a = p.parse_args(argv)

    data = load(a.study_dir, a.session)
    if not data:
        raise SystemExit(f"no completed trials under {a.study_dir}")
    result = report(data)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "trials.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        with open(a.out / "participants.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["participant", "condition"] + [k for k, _ in OUTCOMES])
            for u, conds in sorted(result["per_participant"].items()):
                for c, v in conds.items():
                    w.writerow([u, c] + [round(v[k], 3) for k, _ in OUTCOMES])
        (a.out / "analysis.json").write_text(json.dumps(result, indent=2))
        print(f"\nwrote {a.out}/")
    return result


if __name__ == "__main__":
    main()
