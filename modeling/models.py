"""Baseline gesture classifiers.

BaselineMLP  — fixed-window approach: flatten the window, classify with MLP.
               Corresponds to the "always wait k frames" baseline in the paper.
GestureLSTM  — processes the sequence left-to-right; supports partial-window
               inference (forward_partial) for accuracy-vs-latency curves.

Both return logits divided by a `temperature` buffer (1.0 unless
modeling.train.calibrate_temperature fitted one), so anything that applies a
softmax to the output (the live ModelDetector, stream_eval) gets calibrated
probabilities. The buffer is saved in the state_dict; older state_dicts without
it still load (temperature 1).

num_classes defaults to the 5 GESTURE_CLASSES; pass 4 for the null-class
ablation model trained without idle.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from modeling.dataset import GESTURE_CLASSES
from modeling.features import FEAT_DIM

NUM_CLASSES = len(GESTURE_CLASSES)


class _Calibrated(nn.Module):
    """Adds a temperature buffer that scales the logits."""

    def _init_temperature(self):
        self.register_buffer("temperature", torch.ones(()))

    def _scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.setdefault(prefix + "temperature", torch.ones(()))  # pre-calibration files
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class BaselineMLP(_Calibrated):
    """Fixed-window MLP: flatten window × features, then classify.

    hidden=100 matches GestureLSTM's default parameter count (~266k) at the
    default window of 20, so the comparison isolates waiting-for-the-window
    vs. classifying a prefix rather than model size.
    """

    def __init__(self, window: int = 20, feat_dim: int = FEAT_DIM, hidden: int = 100,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self._init_temperature()
        self.net = nn.Sequential(
            nn.Linear(window * feat_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, window, feat_dim]
        return self._scale(self.net(x.flatten(1)))


class GestureLSTM(_Calibrated):
    """Sequence-to-label LSTM for gesture classification and early commitment.

    forward()          — classify using the full window (training / full eval)
    forward_partial()  — classify using only the first *fraction* of each window
                         (accuracy-vs-latency curve)
    """

    def __init__(self, feat_dim: int = FEAT_DIM, hidden: int = 128, layers: int = 2,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self._init_temperature()
        self.lstm = nn.LSTM(
            input_size=feat_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=0.2 if layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, feat_dim] — classify from last LSTM output
        out, _ = self.lstm(x)
        return self._scale(self.classifier(out[:, -1, :]))

    def forward_partial(self, x: torch.Tensor, fraction: float) -> torch.Tensor:
        """Classify using only the first `fraction` of each sequence (0 < fraction ≤ 1)."""
        T = x.size(1)
        cutoff = max(1, int(T * fraction))
        return self.forward(x[:, :cutoff, :])
