"""Recorder row format and the recording QA script (no camera needed)."""

import csv
import shutil

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mediapipe")

from integration.synthetic import generate  # noqa: E402
from modeling.dataset import load_clip  # noqa: E402
from perception import check_recordings  # noqa: E402
from perception.record_gestures import HEADER, clip_stats, frame_row, write_csv  # noqa: E402


def test_recorder_rows_are_read_by_the_loader(tmp_path):
    rng = np.random.default_rng(0)
    raw = [rng.random((21, 3)).astype(np.float32) for _ in range(5)]
    rows = [frame_row(33 * i, lm) for i, lm in enumerate(raw)] + [frame_row(200, None)]
    assert all(len(r) == len(HEADER) for r in rows)
    path = tmp_path / "u1_left_001.csv"
    write_csv(path, rows)
    rec = load_clip(path)
    assert rec["landmarks"].shape == (5, 21, 3)               # no-hand row dropped
    np.testing.assert_allclose(rec["wrist_xy"][0], raw[0][0, :2], atol=1e-6)
    det, fps = clip_stats(rows)
    assert det == pytest.approx(5 / 6) and fps == pytest.approx(1000 / 33)


@pytest.fixture
def synth_dir(tmp_path):
    generate(tmp_path, users=2, reps=2, idle_s=10, seed=0)
    return tmp_path


def test_clean_synthetic_data_passes(synth_dir):
    rows = check_recordings.check_dir(synth_dir)
    assert not [r for r in rows if r["flags"]]
    s = check_recordings.summarize(rows)
    assert s["users"] == ["synth1", "synth2"] and s["clips"]["synth1"]["left"] == 2
    assert s["continuous_idle_min"]["synth1"] > 0.1
    assert check_recordings.main([str(synth_dir)]) == 0


def test_flags_mislabeled_and_empty_clips(synth_dir):
    shutil.copy(synth_dir / "synth1_left_001.csv", synth_dir / "synth1_right_009.csv")
    src = synth_dir / "synth1_up_001.csv"
    with open(src) as f:
        rows = list(csv.reader(f))
    with open(synth_dir / "synth1_up_010.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        for r in rows[1:]:
            w.writerow([r[0], "", "", "", 0] + [""] * 63)
    by_file = {r["file"]: r["flags"] for r in check_recordings.check_dir(synth_dir)}
    assert by_file["synth1_right_009.csv"] == ["direction"]
    assert set(by_file["synth1_up_010.csv"]) == {"low-detection", "unloadable"}
    assert check_recordings.main([str(synth_dir), "--flagged-only"]) == 1
