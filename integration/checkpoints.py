"""Load and save model checkpoints for the live bridge and offline evaluation.

Two formats load:

  * a bare state_dict, as modeling/train.py saves today
    (torch.save(model.state_dict(), path)); architecture, hidden size, layer
    count and (for the MLP) window are inferred from the tensor shapes;
  * a dict with metadata, which is preferred because it also records the
    window, class order and the frame rate the training data was recorded at:

        save_checkpoint(path, model, model_name="lstm", window=20,
                        classes=GESTURE_CLASSES, fps=15.0)

    i.e. {"state_dict": ..., "model": "lstm", "window": 20,
          "classes": [...], "fps": 15.0, ...any extra keys}

The frame rate matters: velocity features are per-frame differences, so a
model trained on 15 fps recordings sees half-size velocities at 30 fps. The
live bridge drops frames to match the checkpoint's fps.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn

from modeling.dataset import GESTURE_CLASSES
from modeling.models import BaselineMLP, GestureLSTM


def infer_architecture(state_dict: dict) -> str:
    if any(k.startswith("lstm.") for k in state_dict):
        return "lstm"
    if any(k.startswith("net.") for k in state_dict):
        return "mlp"
    raise ValueError("unrecognised checkpoint: expected GestureLSTM or BaselineMLP weights")


def build_model(name: str, state_dict: dict, window: int | None = None) -> tuple[nn.Module, int | None]:
    """Instantiate the right modeling.models class for these weights.
    Returns (model, window); window is None for the LSTM unless given."""
    if name == "lstm":
        feat_dim = state_dict["lstm.weight_ih_l0"].shape[1]
        hidden = state_dict["lstm.weight_hh_l0"].shape[1]
        layers = 1 + max(int(m.group(1)) for k in state_dict
                         if (m := re.fullmatch(r"lstm\.weight_ih_l(\d+)", k)))
        model = GestureLSTM(feat_dim=feat_dim, hidden=hidden, layers=layers)
        n_out = state_dict["classifier.weight"].shape[0]
        if model.classifier.out_features != n_out:  # e.g. a 4-class model without idle
            model.classifier = nn.Linear(hidden, n_out)
    elif name == "mlp":
        first = state_dict["net.0.weight"]
        hidden = first.shape[0]
        last = max((k for k in state_dict if k.endswith(".weight")),
                   key=lambda k: int(k.split(".")[1]))
        n_out = state_dict[last].shape[0]
        # infer feat_dim * window from the first layer; FEAT_DIM is fixed by modeling.features
        from modeling.features import FEAT_DIM
        if window is None:
            window = first.shape[1] // FEAT_DIM
        model = BaselineMLP(window=window, feat_dim=first.shape[1] // window, hidden=hidden)
        idx = int(last.split(".")[1])
        if model.net[idx].out_features != n_out:
            model.net[idx] = nn.Linear(model.net[idx].in_features, n_out)
    else:
        raise ValueError(f"unknown model: {name!r}")
    model.load_state_dict(state_dict)
    return model.eval(), window


def load_checkpoint(path: str | Path, model_name: str | None = None, window: int | None = None,
                    device: str = "cpu") -> tuple[nn.Module, dict]:
    """Returns (model in eval mode, metadata). Metadata always has model,
    window, classes and fps (fps may be None for bare state_dicts)."""
    obj = torch.load(path, map_location=device)
    if isinstance(obj, dict) and "state_dict" in obj:
        state_dict = obj["state_dict"]
        meta = {k: v for k, v in obj.items() if k != "state_dict"}
    else:
        state_dict, meta = obj, {}
    name = model_name or meta.get("model") or infer_architecture(state_dict)
    model, inferred_window = build_model(name, state_dict, window or meta.get("window"))
    classes = list(meta.get("classes") or GESTURE_CLASSES)
    n_out = (model.classifier.out_features if name == "lstm"
             else [m for m in model.net if isinstance(m, nn.Linear)][-1].out_features)
    if len(classes) != n_out:
        raise ValueError(f"{path}: model has {n_out} outputs but classes are {classes}")
    meta.update(model=name, classes=classes, fps=meta.get("fps"),
                window=window or meta.get("window") or inferred_window or 20)
    return model.to(device), meta


def save_checkpoint(path: str | Path, model: nn.Module, *, model_name: str, window: int,
                    classes: list[str] = GESTURE_CLASSES, fps: float | None = None,
                    **extra) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(v):  # numpy scalars would make torch.load(weights_only=True) refuse the file
        return v.item() if hasattr(v, "item") and not isinstance(v, torch.Tensor) else v

    torch.save({"state_dict": model.state_dict(), "model": model_name, "window": int(window),
                "classes": [str(c) for c in classes], "fps": None if fps is None else float(fps),
                **{k: plain(v) for k, v in extra.items()}}, path)
    return path
