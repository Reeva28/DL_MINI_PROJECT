"""
train_utils.py
==============
Dataset loader, training loop, evaluation utilities.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report,
)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DeadlockDataset(Dataset):
    """
    PyTorch Dataset wrapping the numpy arrays produced by generate_data.py.

    Parameters
    ----------
    X : np.ndarray  (N, seq_len, features)
    y : np.ndarray  (N,) — int64 labels {0, 1}
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)   # BCE expects float

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_split(data_dir: str, split: str):
    """Load a train/val/test split from .npy files."""
    X = np.load(os.path.join(data_dir, f"X_{split}.npy"))
    y = np.load(os.path.join(data_dir, f"y_{split}.npy"))
    return X, y


def make_dataloaders(data_dir: str, batch_size: int = 64):
    """Returns (train_loader, val_loader, test_loader)."""
    loaders = {}
    for split in ("train", "val", "test"):
        X, y = load_split(data_dir, split)
        ds   = DeadlockDataset(X, y)
        shuffle = (split == "train")
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                    num_workers=0, pin_memory=False)
    return loaders["train"], loaders["val"], loaders["test"]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        logits = model(X_b)
        loss   = criterion(logits, y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_b)
        preds       = (torch.sigmoid(logits) >= 0.5).long()
        correct    += (preds == y_b.long()).sum().item()
        total      += len(y_b)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        logits = model(X_b)
        loss   = criterion(logits, y_b)
        total_loss += loss.item() * len(y_b)
        probs  = torch.sigmoid(logits)
        preds  = (probs >= 0.5).long()
        correct += (preds == y_b.long()).sum().item()
        total   += len(y_b)
        all_probs.extend(probs.cpu().numpy())
        all_labels.extend(y_b.cpu().numpy())
    avg_loss = total_loss / total
    avg_acc  = correct / total
    return avg_loss, avg_acc, np.array(all_probs), np.array(all_labels)


def compute_metrics(probs, labels, threshold=0.5):
    """Returns a dict of classification metrics."""
    preds = (probs >= threshold).astype(int)
    return {
        "accuracy" : accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall"   : recall_score(labels, preds, zero_division=0),
        "f1"       : f1_score(labels, preds, zero_division=0),
        "roc_auc"  : roc_auc_score(labels, probs),
        "confusion_matrix": confusion_matrix(labels, preds).tolist(),
    }


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    epochs: int = 30,
    lr: float = 1e-3,
    patience: int = 7,
    save_path: str = None,
):
    """
    Trains model with early stopping on validation loss.

    Returns
    -------
    history : dict with lists of per-epoch metrics
    best_val_loss : float
    """
    model = model.to(device)
    # Slightly down-weight majority class if needed (class 1 = deadlock)
    pos_weight = torch.tensor([1.3], device=device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss"  : [], "val_acc"  : [],
    }
    best_val_loss = float("inf")
    best_state    = None
    no_improve    = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        elapsed = time.time() - t0

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve    = 0
            if save_path:
                torch.save(best_state, save_path)
        else:
            no_improve += 1

        print(
            f"  Epoch {epoch:03d}/{epochs} | "
            f"Train loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"Val loss={va_loss:.4f} acc={va_acc:.4f} | "
            f"{elapsed:.1f}s | patience={no_improve}/{patience}"
        )

        if no_improve >= patience:
            print(f"  Early stopping at epoch {epoch}.")
            break

    # restore best weights
    if best_state:
        model.load_state_dict(best_state)

    return history, best_val_loss
