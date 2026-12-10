"""Evaluation utilities for gesture classifiers.

Provides:
    predict_all()           — collect all predictions from a DataLoader
    confusion_matrix()      — compute [C, C] confusion matrix
    per_class_f1()          — per-class F1 scores from confusion matrix
    accuracy_vs_fraction()  — accuracy at 25/50/75/100% of each swipe's movement
    window_eval()           — window-level metrics with onset-aware labels
    run_louo()              — leave-one-user-out loop, LSTM and MLP

CLI usage:
    python -m modeling.evaluate --data data/pilot --out results/window_louo.json
    python -m modeling.evaluate --data data/pilot --checkpoint checkpoints/lstm_final.pt

The headline streaming results (latency from onset, false activations/min)
come from integration.stream_eval, not from here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from modeling.dataset import (
    GESTURE_CLASSES,
    PrefixDataset,
    gesture_span,
    load_recordings,
    louo_splits,
)
from modeling.features import extract_features

NUM_CLASSES = len(GESTURE_CLASSES)
FRACTIONS = (0.25, 0.50, 0.75, 1.00)


@torch.no_grad()
def predict_all(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, y_pred) arrays over the entire loader."""
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        x = x.to(device)
        preds = model(x).argmax(1).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(y if isinstance(y, list) else y.numpy())
    return np.array(y_true, dtype=int), np.array(y_pred, dtype=int)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return a [NUM_CLASSES, NUM_CLASSES] confusion matrix."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def per_class_f1(cm: np.ndarray) -> list[float]:
    """Compute per-class F1 from a confusion matrix."""
    f1s = []
    for i in range(NUM_CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return f1s


@torch.no_grad()
def accuracy_vs_fraction(
    model: torch.nn.Module,
    records: list[dict],
    device: torch.device,
    fractions: tuple[float, ...] = FRACTIONS,
    feature_fn=extract_features,
    window: int = 20,
) -> dict[float, float]:
    """Accuracy when the model has seen the swipe up to *frac* of its movement.

    For each gesture clip with a detectable onset (modeling.dataset.gesture_span),
    the input is the last `window` frames up to onset + frac * (movement end -
    onset), featurised and left-padded exactly as the streaming detector does.
    The prediction is the argmax over the model's classes. Fractions of the
    movement rather than of the clip, because recorded clips start with a
    resting hand of varying length. Works for the LSTM and the MLP.
    """
    model.eval()
    classes = list(getattr(model, "classes", GESTURE_CLASSES))
    correct = {f: 0 for f in fractions}
    n = 0
    for rec in records:
        span = gesture_span(rec) if rec["label"] in classes else None
        if span is None:
            continue
        onset, end = span
        label = classes.index(rec["label"])
        n += 1
        for frac in fractions:
            e = onset + int(round(frac * (end - onset)))
            s = max(0, e - window + 1)
            sl = slice(s, e + 1)
            feats = feature_fn(rec["landmarks"][sl], rec["wrist_xy"][sl], rec["hand_scale"][sl])
            if len(feats) < window:
                feats = np.concatenate(
                    [np.zeros((window - len(feats), feats.shape[1]), dtype=np.float32), feats])
            x = torch.as_tensor(feats, dtype=torch.float32, device=device).unsqueeze(0)
            correct[frac] += int(model(x).argmax(1).item() == label)
    return {f: correct[f] / n if n else 0.0 for f in fractions}


def window_eval(model: torch.nn.Module, records: list[dict], window: int,
                device: torch.device, batch: int = 256) -> dict:
    """Window-level accuracy / F1 / confusion on every full window (stride 1),
    labelled onset-aware (idle before the swipe and after it has finished,
    modeling.dataset.prefix_label), so a window of resting hand from a "left"
    clip counts as idle, as it should for a streaming detector."""
    ds = PrefixDataset(records, window=window, stride=1, idle_stride=1, prefixes=False)
    y_true, y_pred = predict_all(model, DataLoader(ds, batch_size=batch), device)
    cm = confusion_matrix(y_true, y_pred)
    return {"accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
            "f1": per_class_f1(cm), "confusion_matrix": cm.tolist(), "n_windows": len(y_true),
            "accuracy_vs_fraction": {str(f): v for f, v in
                                     accuracy_vs_fraction(model, records, device,
                                                          window=window).items()}}


def run_louo(
    data_dir: str,
    window: int = 20,
    epochs: int = 30,
    models: tuple[str, ...] = ("lstm", "mlp"),
    seed: int = 0,
    prefixes: bool | None = None,
    records: list[dict] | None = None,
) -> list[dict]:
    """Train (modeling.train.fit) and evaluate each model with leave-one-user-out.

    Returns one dict per (model, held-out user) with keys: model, user,
    accuracy, f1, confusion_matrix, n_windows, accuracy_vs_fraction.
    """
    from modeling.train import fit

    device = torch.device("cpu")
    records = records if records is not None else load_recordings(data_dir)
    results = []
    for train_recs, test_recs, user in louo_splits(records):
        print(f"\n--- held out: {user} (train {len(train_recs)}, test {len(test_recs)}) ---")
        for name in models:
            model = fit(train_recs, name, window=window, epochs=epochs, seed=seed,
                        prefixes=prefixes)
            r = {"model": name, "user": user, **window_eval(model, test_recs, window, device)}
            print(f"  {name:4s} window acc={r['accuracy']:.3f}  F1 " + " ".join(
                f"{c}={f:.2f}" for c, f in zip(GESTURE_CLASSES, r["f1"])) + "  acc@swipe " +
                " ".join(f"{float(f):.0%}={v:.2f}" for f, v in r["accuracy_vs_fraction"].items()))
            results.append(r)

    for name in models:
        accs = [r["accuracy"] for r in results if r["model"] == name]
        if accs:
            print(f"LOUO {name}: mean window acc {np.mean(accs):.3f} "
                  f"(range {min(accs):.3f}-{max(accs):.3f}, {len(accs)} folds)")
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True,
                   help="directory of recorder CSVs (perception/record_gestures.py)")
    p.add_argument("--checkpoint",
                   help="evaluate this saved checkpoint on --data instead of running LOUO")
    p.add_argument("--models", default="lstm,mlp", help="models to compare in LOUO")
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--epochs", type=int, default=30,
                   help="epochs per LOUO fold (ignored with --checkpoint)")
    p.add_argument("--no-prefix", action="store_true", help="ablation: full-window training")
    p.add_argument("--out", help="write the per-fold results as JSON here")
    a = p.parse_args(argv)

    if a.checkpoint:
        from integration.checkpoints import load_checkpoint

        model, meta = load_checkpoint(a.checkpoint)
        model.classes = meta["classes"]
        r = window_eval(model, load_recordings(a.data), meta["window"], torch.device("cpu"))
        print(f"accuracy: {r['accuracy']:.3f} over {r['n_windows']} windows")
        print("per-class F1:")
        for cls, f in zip(GESTURE_CLASSES, r["f1"]):
            print(f"  {cls:6s}: {f:.3f}")
        print("confusion matrix (rows = true):")
        _print_cm(np.array(r["confusion_matrix"]))
        print("accuracy vs fraction of the swipe:")
        for frac, v in r["accuracy_vs_fraction"].items():
            print(f"  {float(frac):.0%}: {v:.3f}")
        results = [r]
    else:
        results = run_louo(a.data, window=a.window, epochs=a.epochs,
                           models=tuple(a.models.split(",")),
                           prefixes=False if a.no_prefix else None)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1))
        print(f"wrote {a.out}")


def _print_cm(cm: np.ndarray) -> None:
    header = "       " + "  ".join(f"{c[:4]:>5}" for c in GESTURE_CLASSES)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {GESTURE_CLASSES[i]:5s}  " + "  ".join(f"{v:5d}" for v in row))


if __name__ == "__main__":
    main()
