"""Gesture dataset: loading recorded clips, windowing, and LOUO splits.

Reads the per-clip CSVs written by perception/record_gestures.py, named
{user}_{gesture}_{rep:03d}.csv, one row per frame with columns:
    timestamp_ms, wrist_x, wrist_y, hand_scale, hand_detected,
    landmark_{0..20}_{x,y,z}

Frames with hand_detected == 0 are dropped.  The recorder's gesture names
are mapped onto the game's event names (up -> jump, down -> roll), matching
common/events.py.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from modeling.features import extract_features

GESTURE_CLASSES = ["left", "right", "jump", "roll", "idle"]
CLASS_TO_IDX = {c: i for i, c in enumerate(GESTURE_CLASSES)}
RECORDER_TO_CLASS = {"left": "left", "right": "right", "up": "jump",
                     "down": "roll", "idle": "idle"}
LANDMARK_COLS = [f"landmark_{i}_{a}" for i in range(21) for a in "xyz"]
MIN_FRAMES = 2


def load_clip(path: str | Path) -> dict | None:
    """Load one recorder CSV.  Returns None if fewer than MIN_FRAMES frames
    had a detected hand."""
    path = Path(path)
    user_id, gesture, _rep = path.stem.rsplit("_", 2)
    if gesture not in RECORDER_TO_CLASS:
        raise ValueError(f"{path.name}: unknown gesture {gesture!r}")

    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["hand_detected"] == "1"]
    if len(rows) < MIN_FRAMES:
        return None

    def col(names):
        return np.array([[float(r[n]) for n in names] for r in rows], dtype=np.float32)

    return {
        "landmarks": col(LANDMARK_COLS).reshape(-1, 21, 3),
        "wrist_xy": col(["wrist_x", "wrist_y"]),
        "hand_scale": col(["hand_scale"])[:, 0],
        "timestamps_ms": col(["timestamp_ms"])[:, 0],
        "label": RECORDER_TO_CLASS[gesture],
        "user_id": user_id,
        "path": path,
    }


def load_recordings(data_dir: str | Path) -> list[dict]:
    """Load all recorder CSVs from *data_dir*, skipping clips with no hand.

    Returns a list of dicts with keys: landmarks [T,21,3], wrist_xy [T,2],
    hand_scale [T], timestamps_ms [T], label, user_id, path.
    """
    records, empty = [], []
    for path in sorted(Path(data_dir).glob("*.csv")):
        rec = load_clip(path)
        if rec is None:
            empty.append(path.name)
        else:
            records.append(rec)
    if empty:
        warnings.warn(f"skipped {len(empty)} clip(s) with < {MIN_FRAMES} detected "
                      f"frames: {', '.join(empty[:5])}{' ...' if len(empty) > 5 else ''}")
    return records


def louo_splits(records: list[dict]) -> Iterator[tuple[list[dict], list[dict], str]]:
    """Leave-one-user-out cross-validation splits.

    Yields (train_records, test_records, held_out_user_id) for each user.
    Holding out by user avoids the inflated accuracy that results when the
    same person's clips appear in both train and test.
    """
    for user in sorted({r["user_id"] for r in records}):
        train = [r for r in records if r["user_id"] != user]
        test = [r for r in records if r["user_id"] == user]
        yield train, test, user


class GestureDataset(Dataset):
    """PyTorch Dataset of fixed-length landmark windows.

    Each item is (features_tensor, label_idx) where features_tensor has
    shape [window, feat_dim].  Long recordings are sliced into overlapping
    windows; short ones are zero-padded on the left, so that models reading
    the final timestep (GestureLSTM) see real frames rather than padding.

    Features are computed per window, not per recording, so window-relative
    terms (wrist displacement) match what live inference will see.
    """

    def __init__(
        self,
        records: list[dict],
        window: int = 20,
        stride: int = 5,
        feature_fn=extract_features,
    ):
        """
        Args:
            records   : output of load_recordings()
            window    : number of frames per sample
            stride    : step between sliding windows (< window → overlap)
            feature_fn: callable (landmarks, wrist_xy, hand_scale) -> [T, F]
        """
        self.window = window
        self.feature_fn = feature_fn
        self._items: list[tuple[np.ndarray, int]] = []

        for rec in records:
            lm, wr, sc = rec["landmarks"], rec["wrist_xy"], rec["hand_scale"]
            label_idx = CLASS_TO_IDX[rec["label"]]
            T = len(lm)

            if T < window:
                feats = feature_fn(lm, wr, sc)
                pad = np.zeros((window - T, feats.shape[1]), dtype=np.float32)
                self._items.append((np.concatenate([pad, feats], axis=0), label_idx))
            else:
                for s in range(0, T - window + 1, stride):
                    e = s + window
                    self._items.append((feature_fn(lm[s:e], wr[s:e], sc[s:e]), label_idx))

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        feats, label = self._items[idx]
        return torch.tensor(feats, dtype=torch.float32), label


# ------------------------------------------------------- early-classification data

MOVE_END_FRAC = 0.9  # the movement has ended once the palm covers 90% of its peak travel
PREFIX_LENGTHS = (4, 6, 8, 11, 15)


def gesture_span(rec: dict) -> tuple[int, int] | None:
    """(onset, end) frame indices of the swipe in a gesture clip, or None.

    Onset is integration.stream_eval.detect_onset, the same definition the
    streaming evaluation measures latency from. End is the first frame after
    onset where the palm has covered MOVE_END_FRAC of its peak distance from
    the resting position. None for idle records and for clips whose palm
    never moves (detect_onset returns None).
    """
    if rec["label"] == "idle":
        return None
    from integration.stream_eval import ONSET_REF_FRAMES, detect_onset, record_frames

    frames = record_frames(rec)
    t_on = detect_onset(frames)
    if t_on is None:
        return None
    onset = next(i for i, f in enumerate(frames) if f.t >= t_on)
    palm = np.array([f.palm_xy for f in frames])
    ref = np.median(palm[:ONSET_REF_FRAMES], axis=0)
    d = np.linalg.norm(palm - ref, axis=1)
    peak = d[onset:].max()
    end = onset + int(np.argmax(d[onset:] >= MOVE_END_FRAC * peak))
    return onset, end


def prefix_label(label: str, span: tuple[int, int] | None, start: int, end: int,
                 ambiguous: int = 0) -> str | None:
    """Label of the frames [start, end] (inclusive) of a record, as the streaming
    detector would see them in its buffer.

    Idle before the swipe has begun (end < onset) and once the buffer starts
    after the movement has finished (start > movement end: the hand is only
    holding). Otherwise the gesture: from the onset frame on, so the model is
    pushed to commit as early as the evidence allows.

    `ambiguous` > 0 returns None (= leave out of training) for buffers that
    end in the first `ambiguous` frames from onset, where the direction may
    not be visible yet: a knob trading latency for fewer wrong early commits.
    """
    if label == "idle" or span is None:
        return label
    onset, move_end = span
    if end < onset or start > move_end:
        return "idle"
    if end < onset + ambiguous:
        return None
    return label


class PrefixDataset(Dataset):
    """Training/evaluation samples that look exactly like the streaming buffer.

    The live detector (integration.detectors.ModelDetector) classifies the last
    <= `window` frames after every frame, starting from 4 frames after each
    reset (clip start, every commit, every hand gap): features are computed on
    the frames it has and zero-padded on the left. GestureDataset only gives
    full windows labelled with the clip label, so the model never sees short
    prefixes in training and learns that a window of resting hand from a
    "left" clip is "left". Here each sample is a (record, end frame, length)
    triple:

      * ends every `stride` frames (`idle_stride` in idle recordings, which
        are minutes long);
      * lengths: the full window, the prefix from the start of the record
        (what the detector sees at clip start), and PREFIX_LENGTHS (what it
        sees after a commit or hand gap);
      * labels from prefix_label (idle before onset and after the movement).

    Gesture clips whose onset cannot be found are skipped (`skipped` lists
    them; perception/check_recordings.py flags them as no-onset).
    With prefixes=False it reduces to full windows only, still onset-labelled.
    `ambiguous` drops samples right after onset (see prefix_label).
    `classes` restricts the samples to those labels (e.g. the 4-class null-class
    ablation drops every idle sample).
    """

    def __init__(self, records: list[dict], window: int = 20, stride: int = 3,
                 idle_stride: int = 10, prefixes: bool = True, min_frames: int = 4,
                 classes: list[str] = GESTURE_CLASSES, ambiguous: int = 0,
                 feature_fn=extract_features):
        self.window = window
        self.feature_fn = feature_fn
        self.records = records
        self.classes = list(classes)
        cls_idx = {c: i for i, c in enumerate(self.classes)}
        self.items: list[tuple[int, int, int, int]] = []  # (record, start, end, label)
        self.skipped: list[str] = []
        for r_i, rec in enumerate(records):
            span = gesture_span(rec)
            if rec["label"] != "idle" and span is None:
                self.skipped.append(str(rec["path"]))
                continue
            T = len(rec["landmarks"])
            step = idle_stride if rec["label"] == "idle" else stride
            ends = list(range(min(min_frames, T) - 1, T, step))
            if T - 1 not in ends:
                ends.append(T - 1)
            for e in ends:
                lengths = {min(window, e + 1)}
                if prefixes:
                    lengths |= {L for L in PREFIX_LENGTHS if min_frames <= L <= e + 1
                                and L < window}
                for L in sorted(lengths):
                    s = e - L + 1
                    lab = prefix_label(rec["label"], span, s, e, ambiguous)
                    if lab in cls_idx:
                        self.items.append((r_i, s, e, cls_idx[lab]))

    def labels(self) -> np.ndarray:
        return np.array([it[3] for it in self.items], dtype=int)

    def __len__(self) -> int:
        return len(self.items)

    def features(self, idx: int) -> np.ndarray:
        r_i, s, e, _ = self.items[idx]
        rec = self.records[r_i]
        sl = slice(s, e + 1)
        feats = self.feature_fn(rec["landmarks"][sl], rec["wrist_xy"][sl], rec["hand_scale"][sl])
        if len(feats) < self.window:
            pad = np.zeros((self.window - len(feats), feats.shape[1]), dtype=np.float32)
            feats = np.concatenate([pad, feats], axis=0)
        return feats

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        return torch.tensor(self.features(idx), dtype=torch.float32), self.items[idx][3]
