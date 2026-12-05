"""Smoke tests: every report figure renders from its tool's real output format."""

import json

from analysis import figures
from game import sweep
from integration import stream_eval
from integration.synthetic import generate
from study.analyze import load, report

from test_study import fake_session


def test_all_figures_render(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "OUT", tmp_path / "fig")
    lat, acc = tmp_path / "lat.csv", tmp_path / "acc.csv"
    sweep.main(["--latencies", "0,300,350", "--seeds", "2", "--duration", "20", "--csv", str(lat)])
    sweep.main(["--latencies", "200", "--accuracies", "1,0.9", "--fa-per-min", "0,2", "--seeds", "2",
                "--duration", "20", "--csv", str(acc)])
    assert len(figures.fig_sweep(lat, acc)) == 2

    latency_csv = tmp_path / "latency.csv"
    latency_csv.write_text("log,f,source,segment,ms\n"
                           "a,1,lstm,capture->landmarks,20\na,1,lstm,landmarks->inference,2\n"
                           "a,1,lstm,TOTAL capture->displayed,40\n"
                           "b,1,velocity_threshold,capture->landmarks,18\n")
    figures.fig_latency(latency_csv)

    data = tmp_path / "data"
    generate(data, users=2, reps=2, idle_s=10, seed=2)
    out = stream_eval.main(["--data", str(data), "--detectors", "threshold,lstm", "--epochs", "1",
                            "--taus", "0.3,0.5", "--out", str(tmp_path / "se"), "--simulate",
                            "--sim-seeds", "1"])
    figures.fig_stream(out / "summary.json")

    for n in range(1, 4):
        fake_session(tmp_path / "study", f"P{n:02d}", 1,
                     {"keyboard": 0, "gesture": n, "gesture_constrained": n + 1})
    res = report(load(tmp_path / "study"))
    (tmp_path / "analysis.json").write_text(json.dumps(res))
    figures.fig_study(tmp_path / "analysis.json")

    names = sorted(p.name for p in (tmp_path / "fig").iterdir())
    assert names == ["latency_breakdown.png", "stream_accuracy_latency.png",
                     "stream_simulated_crashes.png", "study_outcomes.png", "sweep_accuracy.png",
                     "sweep_latency.png"]
