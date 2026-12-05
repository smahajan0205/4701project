"""Streaming gesture detectors, shared by the live bridges and offline evaluation.

A detector is fed one frame at a time and returns a Detection when it commits
to a gesture. The live bridges (threshold_bridge.py, model_bridge.py) and the
offline evaluator (stream_eval.py) use these same classes, so the numbers we
report offline come from exactly the logic that drives the game.

    Frame           one hand observation, in the recorder's CSV representation
    CommitPolicy    turns per-frame class probabilities into at most one event
                    per gesture (confidence tau, margin m, cooldown, re-arm)
    ModelDetector   rolling window -> features -> model -> CommitPolicy
    ThresholdDetector   the hand-tuned velocity-threshold baseline

Nothing here imports OpenCV or MediaPipe; torch is imported only by
ModelDetector, so the threshold path and the tests stay light.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from common.events import EventType

PALM = (0, 5, 9, 13, 17)  # wrist + finger bases: a stable palm center

# Opposite directions: the hand's return stroke after a swipe looks like the
# opposite swipe, so CommitPolicy can block it for a moment after a commit.
OPPOSITE = {"left": "right", "right": "left", "jump": "roll", "roll": "jump"}


@dataclass(frozen=True)
class Frame:
    """One frame with a detected hand, as perception/record_gestures.py stores it.

    t           seconds (common.events.now() live; recording timestamp offline)
    landmarks   [21, 3] wrist-centred, divided by hand_scale
    wrist_xy    [2] raw wrist position in mirrored image coordinates (0-1)
    hand_scale  raw wrist -> middle-finger-MCP distance (image coordinates)
    """

    t: float
    landmarks: np.ndarray
    wrist_xy: np.ndarray
    hand_scale: float

    @classmethod
    def from_raw(cls, t: float, raw: np.ndarray) -> "Frame":
        """From MediaPipe's [21, 3] output on the mirrored frame, normalized
        exactly as perception.landmarks.normalize_landmarks does."""
        raw = np.asarray(raw, dtype=np.float32)
        centered = raw - raw[0]
        scale = max(float(np.linalg.norm(centered[9, :2])), 1e-6)
        return cls(t, centered / scale, raw[0, :2].copy(), scale)

    @property
    def palm_xy(self) -> np.ndarray:
        """Raw palm center, recovered from the normalized landmarks."""
        return self.wrist_xy + self.landmarks[list(PALM), :2].mean(axis=0) * self.hand_scale


@dataclass
class Detection:
    label: str            # game event name: left / right / jump / roll
    confidence: float
    t: float              # time of the frame that triggered the commit
    probs: np.ndarray | None = None


# ----------------------------------------------------------------- commit policy


@dataclass
class CommitPolicy:
    """Decide, frame by frame, whether to emit an event.

    Fires when the top non-idle class has probability >= tau and beats the
    runner-up (any other class, idle included) by >= margin. After a commit:
      * nothing fires for cooldown_s;
      * the committed class cannot fire again until its probability has
        dropped below rearm_below (one swipe -> one event, even though the
        swipe stays in the sliding window for a while);
      * the opposite direction is blocked for return_block_s (the hand's
        return stroke).
    """

    tau: float = 0.8
    margin: float = 0.2
    cooldown_s: float = 0.4
    rearm_below: float = 0.5
    return_block_s: float = 0.6

    def __post_init__(self):
        self.reset()

    def reset(self) -> None:
        self._cooldown_until = -math.inf
        self._disarmed: int | None = None
        self._blocked: int | None = None
        self._blocked_until = -math.inf

    def step(self, probs: np.ndarray, t: float, classes: list[str]) -> tuple[int, float] | None:
        probs = np.asarray(probs, dtype=float)
        if self._disarmed is not None and probs[self._disarmed] < self.rearm_below:
            self._disarmed = None
        if t < self._cooldown_until:
            return None
        candidates = [i for i, c in enumerate(classes) if c != "idle"]
        top = max(candidates, key=lambda i: probs[i])
        p_top = float(probs[top])
        runner_up = max((probs[i] for i in range(len(probs)) if i != top), default=0.0)
        if p_top < self.tau or p_top - runner_up < self.margin:
            return None
        if top == self._disarmed or (top == self._blocked and t < self._blocked_until):
            return None
        self._cooldown_until = t + self.cooldown_s
        self._disarmed = top
        opp = OPPOSITE.get(classes[top])
        self._blocked = classes.index(opp) if opp in classes else None
        self._blocked_until = t + self.return_block_s
        return top, p_top


# ---------------------------------------------------------------- model detector


class ModelDetector:
    """Sliding window of the last `window` hand frames -> features -> model.

    Features are computed on the window exactly as modeling.dataset.GestureDataset
    does for training (window-relative wrist displacement, left zero-padding
    when fewer than `window` frames are available).

    min_frames       frames needed before the first prediction
    gap_s            a hand gap longer than this clears the window
    reset_on_commit  clear the window after each event, so the next gesture
                     starts from a clean window (like the threshold bridge)
    """

    def __init__(self, model, classes: list[str], window: int = 20,
                 policy: CommitPolicy | None = None, feature_fn=None, min_frames: int = 4,
                 gap_s: float = 0.25, reset_on_commit: bool = True, device: str = "cpu"):
        import torch

        if feature_fn is None:
            from modeling.features import extract_features as feature_fn
        self._torch = torch
        self.model = model.to(device).eval()
        self.classes = list(classes)
        self.window = window
        self.policy = policy or CommitPolicy()
        self.feature_fn = feature_fn
        self.min_frames = max(1, min_frames)
        self.gap_s = gap_s
        self.reset_on_commit = reset_on_commit
        self.device = device
        self.buf: deque[Frame] = deque(maxlen=window)
        self.last_probs: np.ndarray | None = None
        self._last_hand_t: float | None = None

    def reset(self) -> None:
        self.buf.clear()
        self.policy.reset()
        self.last_probs = None
        self._last_hand_t = None

    def features(self) -> np.ndarray:
        lm = np.stack([f.landmarks for f in self.buf])
        wr = np.stack([f.wrist_xy for f in self.buf])
        sc = np.array([f.hand_scale for f in self.buf], dtype=np.float32)
        feats = self.feature_fn(lm, wr, sc)
        if len(feats) < self.window:
            pad = np.zeros((self.window - len(feats), feats.shape[1]), dtype=np.float32)
            feats = np.concatenate([pad, feats], axis=0)
        return feats

    def predict(self) -> np.ndarray:
        torch = self._torch
        x = torch.as_tensor(self.features(), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1)[0].cpu().numpy()

    def step(self, t: float, frame: Frame | None) -> Detection | None:
        if frame is None:  # no hand this frame
            if self._last_hand_t is not None and t - self._last_hand_t > self.gap_s:
                self.buf.clear()
            self.last_probs = None
            return None
        if self._last_hand_t is not None and frame.t - self._last_hand_t > self.gap_s:
            self.buf.clear()
        self._last_hand_t = frame.t
        self.buf.append(frame)
        if len(self.buf) < self.min_frames:
            self.last_probs = None
            return None
        probs = self.predict()
        self.last_probs = probs
        hit = self.policy.step(probs, frame.t, self.classes)
        if hit is None:
            return None
        idx, conf = hit
        if self.reset_on_commit:
            self.buf.clear()
        return Detection(self.classes[idx], conf, frame.t, probs)


# ------------------------------------------------------------ threshold baseline


def detect(track: deque, thresh: float) -> tuple[EventType, float] | None:
    """track holds (t, x, y, hand_len) in mirrored image coords (x right, y down)."""
    if len(track) < 3:
        return None
    _, x0, y0, _ = track[0]
    _, x1, y1, _ = track[-1]
    scale = sum(h for *_, h in track) / len(track)
    dx, dy = (x1 - x0) / scale, (y1 - y0) / scale
    mag = math.hypot(dx, dy)
    if mag < thresh:
        return None
    if abs(dx) > 1.5 * abs(dy):
        kind = EventType.RIGHT if dx > 0 else EventType.LEFT
    elif abs(dy) > 1.5 * abs(dx):
        kind = EventType.ROLL if dy > 0 else EventType.JUMP
    else:
        return None  # diagonal: ambiguous, don't fire
    return kind, min(1.0, mag / (2 * thresh))


@dataclass
class ThresholdDetector:
    """Fire when the palm center travels > thresh hand-lengths within window_s,
    mostly along one axis; then wait cooldown_s."""

    thresh: float = 1.2
    window_s: float = 0.25
    cooldown_s: float = 0.4
    track: deque = field(default_factory=deque, init=False, repr=False)
    _cooldown_until: float = field(default=-math.inf, init=False, repr=False)

    def reset(self) -> None:
        self.track.clear()
        self._cooldown_until = -math.inf

    def step(self, t: float, frame: Frame | None) -> Detection | None:
        if frame is None:
            self.track.clear()
            return None
        cx, cy = frame.palm_xy
        self.track.append((t, float(cx), float(cy), max(frame.hand_scale, 1e-3)))
        while self.track and t - self.track[0][0] > self.window_s:
            self.track.popleft()
        if t < self._cooldown_until:
            return None
        hit = detect(self.track, self.thresh)
        if hit is None:
            return None
        kind, conf = hit
        self._cooldown_until = t + self.cooldown_s
        self.track.clear()
        return Detection(kind.value, conf, t)
