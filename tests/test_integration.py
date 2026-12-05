"""Model integration: detectors, commit policy, checkpoints, live bridge setup,
offline streaming evaluation, and the simulated-player miss rate."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from game.sweep import run_one
from integration import stream_eval
from integration.checkpoints import load_checkpoint, save_checkpoint
from integration.detectors import PALM, CommitPolicy, Frame, ModelDetector, ThresholdDetector
from integration.model_bridge import FrameRateLimiter, build_detector, make_parser
from integration.synthetic import generate
from modeling.dataset import GESTURE_CLASSES, GestureDataset, load_recordings
from modeling.features import FEAT_DIM
from modeling.models import BaselineMLP, GestureLSTM

CLASSES = list(GESTURE_CLASSES)  # left right jump roll idle


def probs(**kw):
    p = np.full(len(CLASSES), 0.0)
    for k, v in kw.items():
        p[CLASSES.index(k)] = v
    p[CLASSES.index("idle")] += max(0.0, 1 - p.sum())
    return p


# ----------------------------------------------------------------------- frames


def test_frame_matches_recorder_normalization():
    from perception.landmarks import normalize_landmarks

    raw = np.random.default_rng(0).uniform(0.2, 0.8, size=(21, 3)).astype(np.float32)
    f = Frame.from_raw(1.0, raw)
    assert np.allclose(f.landmarks, normalize_landmarks(raw), atol=1e-6)
    assert np.isclose(f.hand_scale, np.linalg.norm(raw[9, :2] - raw[0, :2]))  # recorder's hand_scale
    assert np.allclose(f.palm_xy, raw[list(PALM), :2].mean(axis=0), atol=1e-6)  # threshold bridge's palm


# ---------------------------------------------------------------- commit policy


def test_policy_needs_tau_and_margin():
    pol = CommitPolicy(tau=0.7, margin=0.2)
    assert pol.step(probs(left=0.65), 0.0, CLASSES) is None            # below tau
    assert pol.step(probs(left=0.72, right=0.6), 0.0, CLASSES) is None  # sums >1 is fine; margin fails
    assert pol.step(probs(left=0.75), 0.0, CLASSES) == (0, 0.75)


def test_policy_never_fires_idle():
    pol = CommitPolicy(tau=0.5, margin=0.0)
    assert pol.step(probs(), 0.0, CLASSES) is None  # idle = 1.0


def test_policy_one_event_per_gesture_then_rearms():
    pol = CommitPolicy(tau=0.7, margin=0.1, cooldown_s=0.2, rearm_below=0.5, return_block_s=0.0)
    assert pol.step(probs(left=0.9), 0.0, CLASSES)
    assert pol.step(probs(left=0.9), 0.1, CLASSES) is None   # cooldown
    assert pol.step(probs(left=0.9), 0.5, CLASSES) is None   # same swipe still in the window
    assert pol.step(probs(left=0.3), 0.6, CLASSES) is None   # drops: re-armed
    assert pol.step(probs(left=0.9), 0.7, CLASSES)           # a new left swipe fires


def test_policy_blocks_return_stroke_but_not_other_directions():
    pol = CommitPolicy(tau=0.7, margin=0.1, cooldown_s=0.1, return_block_s=0.6)
    assert pol.step(probs(left=0.9), 0.0, CLASSES)
    assert pol.step(probs(right=0.9), 0.3, CLASSES) is None  # opposite of left, blocked
    assert pol.step(probs(jump=0.9), 0.35, CLASSES)          # different axis is fine
    pol.reset()
    assert pol.step(probs(left=0.9), 0.0, CLASSES)
    assert pol.step(probs(right=0.9), 0.7, CLASSES)          # block expired


def test_policy_without_idle_class():
    classes = ["left", "right", "jump", "roll"]
    pol = CommitPolicy(tau=0.6, margin=0.2)
    assert pol.step(np.array([0.1, 0.8, 0.05, 0.05]), 0.0, classes) == (1, 0.8)


# ----------------------------------------------------------------- detectors


def swipe_frames(dx, dy, n=12, fps=30.0, rest=3, scale=0.1):
    shape = np.zeros((21, 3), dtype=np.float32)
    shape[9] = (0, -1, 0)
    frames = []
    for i in range(n):
        s = min(1.0, max(0.0, (i - rest) / 4))
        wrist = np.array([0.5 + dx * s, 0.5 + dy * s], dtype=np.float32)
        frames.append(Frame(i / fps, shape, wrist, scale))
    return frames


@pytest.mark.parametrize("dx,dy,want", [(0.25, 0, "right"), (-0.25, 0, "left"),
                                        (0, -0.25, "jump"), (0, 0.25, "roll")])
def test_threshold_detector_fires_once_per_swipe(dx, dy, want):
    det = ThresholdDetector(thresh=1.2, window_s=0.25, cooldown_s=0.4)
    hits = [h for f in swipe_frames(dx, dy) if (h := det.step(f.t, f))]
    assert [h.label for h in hits] == [want]


def test_threshold_detector_clears_on_lost_hand():
    det = ThresholdDetector()
    frames = swipe_frames(0.25, 0)
    for f in frames[:5]:
        det.step(f.t, f)
    det.step(frames[5].t, None)
    assert len(det.track) == 0


class FixedLogits(nn.Module):
    """Stub model: returns whatever logits are set; records input shapes."""

    def __init__(self, n=len(CLASSES)):
        super().__init__()
        self.logits = torch.zeros(n)
        self.shapes = []

    def forward(self, x):
        self.shapes.append(tuple(x.shape))
        return self.logits.expand(x.shape[0], -1)


def onehot_logits(cls, strength=10.0):
    v = torch.zeros(len(CLASSES))
    v[CLASSES.index(cls)] = strength
    return v


def test_model_detector_waits_pads_commits_and_resets():
    stub = FixedLogits()
    det = ModelDetector(stub, CLASSES, window=8, policy=CommitPolicy(tau=0.8, margin=0.2),
                        min_frames=3)
    frames = swipe_frames(0.25, 0, n=10)
    stub.logits = onehot_logits("idle")
    assert det.step(frames[0].t, frames[0]) is None and det.last_probs is None  # < min_frames
    det.step(frames[1].t, frames[1])
    det.step(frames[2].t, frames[2])
    assert stub.shapes[-1] == (1, 8, FEAT_DIM)                                    # left-padded
    stub.logits = onehot_logits("right")
    hit = det.step(frames[3].t, frames[3])
    assert hit.label == "right" and hit.t == frames[3].t
    assert len(det.buf) == 0                                                     # reset on commit


def test_model_detector_gap_clears_window():
    stub = FixedLogits()
    stub.logits = onehot_logits("idle")
    det = ModelDetector(stub, CLASSES, window=8, min_frames=1, gap_s=0.25)
    frames = swipe_frames(0, 0, n=4)
    for f in frames[:3]:
        det.step(f.t, f)
    assert len(det.buf) == 3
    late = Frame(frames[2].t + 0.5, frames[3].landmarks, frames[3].wrist_xy, 0.1)
    det.step(late.t, late)
    assert len(det.buf) == 1


def test_streaming_features_equal_training_window(tmp_path):
    generate(tmp_path, users=1, reps=1, idle_s=5)
    rec = [r for r in load_recordings(tmp_path) if r["label"] == "left"][0]
    frames = stream_eval.record_frames(rec)
    det = ModelDetector(FixedLogits(), CLASSES, window=20, policy=CommitPolicy(tau=2.0), min_frames=20)
    for f in frames[:20]:
        det.step(f.t, f)
    train_window = GestureDataset([rec], window=20, stride=5)[0][0].numpy()
    assert np.allclose(det.features(), train_window, atol=1e-5)


# ----------------------------------------------------------------- checkpoints


def test_load_bare_lstm_state_dict_infers_architecture(tmp_path):
    torch.save(GestureLSTM(hidden=32, layers=1).state_dict(), tmp_path / "a.pt")
    model, meta = load_checkpoint(tmp_path / "a.pt")
    assert isinstance(model, GestureLSTM) and model.lstm.hidden_size == 32
    assert model.lstm.num_layers == 1
    assert meta["model"] == "lstm" and meta["window"] == 20 and meta["classes"] == CLASSES
    assert meta["fps"] is None


def test_load_bare_mlp_infers_window(tmp_path):
    torch.save(BaselineMLP(window=12).state_dict(), tmp_path / "m.pt")
    model, meta = load_checkpoint(tmp_path / "m.pt")
    assert isinstance(model, BaselineMLP) and meta["window"] == 12
    assert model(torch.zeros(2, 12, FEAT_DIM)).shape == (2, len(CLASSES))


def test_metadata_checkpoint_round_trip_and_four_class_model(tmp_path):
    m = GestureLSTM()
    m.classifier = nn.Linear(128, 4)
    save_checkpoint(tmp_path / "c.pt", m, model_name="lstm", window=16,
                    classes=["left", "right", "jump", "roll"], fps=15.0)
    model, meta = load_checkpoint(tmp_path / "c.pt")
    assert meta["window"] == 16 and meta["fps"] == 15.0 and len(meta["classes"]) == 4
    x = torch.randn(1, 16, FEAT_DIM)
    assert torch.allclose(model(x), m.eval()(x))


def test_class_count_mismatch_is_an_error(tmp_path):
    save_checkpoint(tmp_path / "bad.pt", GestureLSTM(), model_name="lstm", window=20,
                    classes=["left", "right"])
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "bad.pt")


# ----------------------------------------------------------------- live bridge


def test_bridge_builds_detector_from_checkpoint(tmp_path):
    save_checkpoint(tmp_path / "lstm.pt", GestureLSTM(), model_name="lstm", window=20, fps=15.0)
    a = make_parser().parse_args(["--checkpoint", str(tmp_path / "lstm.pt"), "--tau", "0.9"])
    det, meta = build_detector(a)
    assert det.policy.tau == 0.9 and det.window == 20 and meta["fps"] == 15.0
    assert det.min_frames == 4
    torch.save(BaselineMLP().state_dict(), tmp_path / "mlp.pt")
    det, _ = build_detector(make_parser().parse_args(["--checkpoint", str(tmp_path / "mlp.pt")]))
    assert det.min_frames == 20  # fixed window waits for a full window


def test_frame_rate_limiter_halves_30fps_to_15():
    lim = FrameRateLimiter(15)
    kept = sum(lim.accept(i / 30) for i in range(60))
    assert 29 <= kept <= 31
    assert all(FrameRateLimiter(0).accept(i / 30) for i in range(10))


# ------------------------------------------------------------ stream evaluation


def test_onset_found_near_true_onset():
    frames = swipe_frames(0.25, 0, n=12, fps=30, rest=3)  # starts moving after frame 3
    onset = stream_eval.detect_onset(frames)
    assert onset == pytest.approx(frames[4].t)            # first frame past 0.1 hand-lengths
    assert stream_eval.detect_onset(swipe_frames(0, 0)) is None


def test_scoring_outcomes_latency_and_false_activations():
    det = ThresholdDetector(thresh=1.2, window_s=0.25)
    clips = [stream_eval.Clip("a", "u", "right", swipe_frames(0.25, 0), None),
             stream_eval.Clip("b", "u", "left", swipe_frames(0.25, 0), None),   # wrong
             stream_eval.Clip("c", "u", "jump", swipe_frames(0, 0), None)]      # missed
    for c in clips:
        c.onset = stream_eval.detect_onset(c.frames)
    still = swipe_frames(0, 0, n=300)                 # 10 s idle, no motion
    moving = [swipe_frames(0.25, 0, n=30)]            # one swipe-like movement during "idle"
    m, per_clip = stream_eval.score(det, clips, [still] + moving)
    assert (m["correct"], m["wrong"], m["missed"]) == (1, 1, 1)
    assert m["accuracy"] == pytest.approx(1 / 3) and m["precision"] == 0.5
    assert m["fa"] == 1 and m["fa_per_min"] == pytest.approx(1 / ((299 + 29) / 30 / 60))
    assert per_clip[0]["latency_ms"] is not None and per_clip[0]["latency_ms"] >= 0


def test_stream_eval_end_to_end_on_synthetic_data(tmp_path):
    data = tmp_path / "data"
    generate(data, users=2, reps=3, idle_s=20, seed=1)
    out = stream_eval.main(["--data", str(data), "--detectors", "threshold,lstm", "--epochs", "1",
                            "--taus", "0.5,0.9", "--out", str(tmp_path / "out"),
                            "--save-checkpoints", str(tmp_path / "ck"), "--simulate",
                            "--sim-seeds", "1"])
    summary = json.loads((out / "summary.json").read_text())
    tuned = [r for r in summary["summary"] if r["detector"] == "threshold*"][0]
    assert tuned["n_clips"] == 24 and tuned["accuracy"] >= 0.9   # clean synthetic swipes
    assert {"lstm", "threshold", "threshold*"} <= {r["detector"] for r in summary["summary"]}
    assert (out / "folds.csv").exists() and (out / "clips.jsonl").exists()
    assert sorted(p.name for p in (tmp_path / "ck").iterdir()) == ["lstm_louo_synth1.pt",
                                                                   "lstm_louo_synth2.pt"]
    # saved per-fold checkpoints are picked up instead of retraining
    out2 = stream_eval.main(["--data", str(data), "--detectors", "lstm", "--taus", "0.5",
                             "--checkpoints", str(tmp_path / "ck"), "--out", str(tmp_path / "o2")])
    assert json.loads((out2 / "summary.json").read_text())["summary"]


def test_stream_eval_needs_two_users(tmp_path):
    generate(tmp_path, users=1, reps=1, idle_s=5)
    with pytest.raises(SystemExit):
        stream_eval.main(["--data", str(tmp_path), "--detectors", "threshold",
                          "--out", str(tmp_path / "o")])


# ------------------------------------------------------------- simulated player


def test_miss_rate_zero_is_unchanged_and_misses_cost_crashes():
    base = run_one(3, 200, 1.0, 0.0, 60, 1.0)
    assert run_one(3, 200, 1.0, 0.0, 60, 1.0, miss_rate=0.0) == {**base, "miss_rate": 0.0}
    assert run_one(3, 200, 1.0, 0.0, 60, 1.0, miss_rate=0.5)["crashes"] > base["crashes"]
