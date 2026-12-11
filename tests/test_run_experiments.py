"""End-to-end smoke test of the one-command experiment pipeline (synthetic data)."""

import json

from analysis import run_experiments
from integration.synthetic import generate


def test_recommend_prefers_fewest_simulated_crashes():
    rows = [{"detector": "lstm", "params": f"tau={t} m=0.2", "accuracy": 0.9,
             "latency_median_ms": 100, "sim_crashes_per_min": c}
            for t, c in ((0.5, 3.0), (0.8, 1.0), (0.9, 1.0), (0.98, 2.0))]
    rec = run_experiments.recommend(rows + [{"detector": "mlp", "params": "tau=0.3 m=0.2",
                                             "accuracy": 1.0, "sim_crashes_per_min": 0.0}])
    assert (rec["tau"], rec["margin"]) == (0.9, 0.2)   # tie -> higher tau
    assert "top of the tau grid" not in rec["why"]


def test_pipeline_runs_end_to_end(tmp_path):
    data = tmp_path / "data"
    generate(data, users=2, reps=2, idle_s=10, seed=0)
    out = run_experiments.main(["--data", str(data), "--quick", "--variants", "lstm,mlp,lstm_full",
                                "--checkpoints", str(tmp_path / "ck"),
                                "--final", str(tmp_path / "final.pt"),
                                "--out", str(tmp_path / "res")])
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary["window"]) == {"lstm", "mlp", "lstm_full"}
    assert set(summary["ablations"]) == {"lstm_full"}
    assert (tmp_path / "final_quick.pt").exists() and summary["recommendation"]
    md = (out / "summary.md").read_text()
    assert "QUICK RUN" in md and "Recommended commit policy" in md
