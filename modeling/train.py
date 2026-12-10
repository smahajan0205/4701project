"""Training for the gesture classifiers.

Usage:
    python -m modeling.train --data data/pilot --model lstm        # -> checkpoints/lstm_final.pt
    python -m modeling.train --data data/pilot --model mlp
    python -m modeling.train --data data/pilot --model lstm --no-prefix \
        --louo-out checkpoints/louo/full_window                     # per-fold ablation models

fit() is the single training routine: the CLI, modeling.evaluate.run_louo and
integration.stream_eval all call it. By default it does early-classification
training (left-padded prefixes with onset-aware labels, see
modeling.dataset.PrefixDataset), class-weighted cross-entropy, and temperature
scaling on held-out recordings. Checkpoints carry metadata (model, window,
classes, fps of the recordings, temperature) via integration.checkpoints.
"""

from __future__ import annotations

import argparse
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler

from modeling.dataset import GESTURE_CLASSES, PrefixDataset, load_recordings, louo_splits
from modeling.models import BaselineMLP, GestureLSTM


def _train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = correct = n = 0
    for x, y in loader:
        x = x.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def _eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = correct = n = 0
    for x, y in loader:
        x = x.to(device)
        y = torch.as_tensor(y, dtype=torch.long, device=device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def split_by_recording(records: list[dict], val_frac: float,
                       seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Hold out whole recordings for validation (seeded, deterministic)."""
    if len(records) < 2:
        raise SystemExit("need at least 2 recordings to make a train/val split")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    n_val = min(len(shuffled) - 1, max(1, int(val_frac * len(shuffled))))
    return shuffled[n_val:], shuffled[:n_val]


def _build_model(name: str, window: int, num_classes: int = len(GESTURE_CLASSES)) -> nn.Module:
    if name == "lstm":
        return GestureLSTM(num_classes=num_classes)
    if name == "mlp":
        return BaselineMLP(window=window, num_classes=num_classes)
    raise ValueError(f"unknown model: {name!r}")


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights: continuous idle recordings (and the pre-onset
    part of every clip) produce far more idle samples than gesture samples."""
    counts = np.bincount(labels, minlength=n_classes)
    w = len(labels) / (n_classes * np.maximum(counts, 1))
    w[counts == 0] = 0.0
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def _logits(model: nn.Module, ds, batch: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=batch):
        xs.append(model(x))
        ys.append(torch.as_tensor(y, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


def calibrate_temperature(model: nn.Module, val_ds) -> float:
    """Temperature scaling (Guo et al. 2017): fit one scalar T > 0 that
    minimises the NLL of softmax(logits / T) on held-out data, and store it in
    the model's `temperature` buffer. Argmax predictions do not change; the
    confidences do, which is what the commit policy's tau thresholds."""
    model.temperature.fill_(1.0)
    logits, y = _logits(model, val_ds)
    if len(y) == 0:
        return 1.0
    log_t = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=1.0, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.detach().exp().clamp(0.01, 100.0))
    model.temperature.fill_(t)
    return t


def fit(records: list[dict], model_name: str, *, window: int = 20, epochs: int = 30,
        seed: int = 0, prefixes: bool | None = None, include_idle: bool = True,
        calibrate: bool = True, val_frac: float = 0.15, stride: int = 3,
        idle_stride: int = 10, lr: float = 1e-3, batch: int = 64,
        max_samples_per_epoch: int = 20000, ambiguous_frames: int = 0,
        verbose: bool = False) -> nn.Module:
    """Train a classifier on these records and return it in eval mode.

    records        modeling.dataset.load_recordings output
    model_name     "lstm" or "mlp"
    prefixes       early-classification training: train on the left-padded
                   prefixes the streaming detector actually sees, with onset-
                   aware labels (modeling.dataset.PrefixDataset). False = full
                   windows only (still onset-labelled; the ablation baseline).
                   Default: True for the LSTM, False for the MLP, which the
                   bridge and stream_eval only run on full windows
                   (min_frames = window: the fixed-window baseline).
    include_idle   False trains the 4-class null-class-ablation model (no idle
                   output; rejection is left to the commit policy's tau).
    ambiguous_frames  leave out buffers ending in the first N frames after
                   onset (direction not visible yet); trades latency for
                   fewer wrong early commits. 0 = label from the onset frame.
    calibrate      hold out val_frac of the recordings (whole recordings) and
                   fit a softmax temperature on them; otherwise train on all.

    Class-weighted cross-entropy; each epoch draws at most
    max_samples_per_epoch samples so training time stays bounded on long
    idle recordings. Sets model.classes (the output order) and
    model.temperature.
    """
    if prefixes is None:
        prefixes = model_name == "lstm"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    classes = list(GESTURE_CLASSES) if include_idle else [c for c in GESTURE_CLASSES
                                                         if c != "idle"]
    train_recs, val_recs = records, []
    if calibrate and len(records) >= 10:
        train_recs, val_recs = split_by_recording(records, val_frac, seed=seed)

    def make(recs):
        return PrefixDataset(recs, window=window, stride=stride, idle_stride=idle_stride,
                             prefixes=prefixes, classes=classes, ambiguous=ambiguous_frames)

    train_ds = make(train_recs)
    if len(train_ds) == 0:
        raise ValueError("no training samples (are there gesture clips with a detectable onset?)")
    if train_ds.skipped:
        warnings.warn(f"skipped {len(train_ds.skipped)} gesture clip(s) with no detectable "
                      f"onset: {', '.join(Path(p).name for p in train_ds.skipped[:5])}")
    labels = train_ds.labels()
    model = _build_model(model_name, window, len(classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(weight=class_weights(labels, len(classes)))
    gen = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(train_ds, num_samples=min(len(train_ds), max_samples_per_epoch),
                            generator=gen)
    loader = DataLoader(train_ds, batch_size=batch, sampler=sampler)
    device = torch.device("cpu")
    if verbose:
        print(f"  {model_name}: {len(train_recs)} recordings, {len(train_ds)} samples "
              f"({dict(zip(classes, np.bincount(labels, minlength=len(classes)).tolist()))}), "
              f"prefixes={prefixes}")
    for epoch in range(1, epochs + 1):
        loss, acc = _train_epoch(model, loader, optimizer, criterion, device)
        if verbose and (epoch == epochs or epoch % 5 == 0):
            print(f"  epoch {epoch:3d}  loss={loss:.4f}  acc={acc:.3f}")

    model.eval()
    if val_recs:
        val_ds = make(val_recs)
        t = calibrate_temperature(model, val_ds)
        if verbose:
            logits, y = _logits(model, val_ds)
            p = torch.softmax(logits, 1)
            print(f"  calibration on {len(val_recs)} held-out recordings: T={t:.2f}  "
                  f"val acc={(p.argmax(1) == y).float().mean():.3f}  "
                  f"mean top prob={p.max(1).values.mean():.3f}")
    model.classes = classes
    return model.eval()


def save_final(path: str | Path, model: nn.Module, model_name: str, window: int,
               records: list[dict], **extra) -> Path:
    from integration.checkpoints import save_checkpoint
    from integration.stream_eval import recording_fps

    return save_checkpoint(path, model, model_name=model_name, window=window,
                           classes=list(getattr(model, "classes", GESTURE_CLASSES)),
                           fps=recording_fps(records),
                           temperature=float(model.temperature), **extra)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True,
                   help="directory of recorder CSVs (perception/record_gestures.py)")
    p.add_argument("--model", choices=["lstm", "mlp"], default="lstm")
    p.add_argument("--window", type=int, default=20,
                   help="frames per sample (default 20 ≈ 0.67 s at 30 fps)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-prefix", action="store_true",
                   help="ablation: train on full windows only (no prefix samples)")
    p.add_argument("--no-idle", action="store_true",
                   help="ablation: 4-class model without the idle class")
    p.add_argument("--ambiguous-frames", type=int, default=0,
                   help="leave out samples ending in the first N frames after onset")
    p.add_argument("--no-calibrate", action="store_true",
                   help="train on all recordings, skip temperature scaling")
    p.add_argument("--out", help="checkpoint path (default checkpoints/{model}_final.pt)")
    p.add_argument("--louo-out",
                   help="instead of one final model, train one model per held-out user and "
                        "save {model}_louo_{user}.pt here (for stream_eval --checkpoints)")
    a = p.parse_args(argv)

    records = load_recordings(a.data)
    if not records:
        raise SystemExit(f"no usable clips in {a.data!r} — record gestures first")
    users = sorted({r["user_id"] for r in records})
    print(f"loaded {len(records)} recordings from {len(users)} user(s) ({a.data})")
    prefixes = False if a.no_prefix else None  # None = the model's default
    opts = dict(window=a.window, epochs=a.epochs, seed=a.seed, lr=a.lr, prefixes=prefixes,
                include_idle=not a.no_idle, calibrate=not a.no_calibrate,
                ambiguous_frames=a.ambiguous_frames, verbose=True)
    variant = {"prefixes": a.model == "lstm" and not a.no_prefix,
               "include_idle": not a.no_idle, "ambiguous_frames": a.ambiguous_frames}

    if a.louo_out:
        for train_recs, _test, user in louo_splits(records):
            print(f"--- fold: held out {user}")
            model = fit(train_recs, a.model, **opts)
            path = save_final(Path(a.louo_out) / f"{a.model}_louo_{user}.pt", model, a.model,
                              a.window, train_recs, heldout_user=user, **variant)
            print(f"  saved {path}")
        return

    model = fit(records, a.model, **opts)
    path = save_final(a.out or f"checkpoints/{a.model}_final.pt", model, a.model, a.window,
                      records, users=users, **variant)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
