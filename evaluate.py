"""
evaluate.py
===========
Load trained checkpoints, run evaluation, and generate:
  • Confusion matrices
  • ROC curves
  • Training history plots
  • Per-feature importance (gradient-based saliency)

Usage
-----
  python evaluate.py               # evaluate both models
  python evaluate.py --model rnn   # evaluate RNN only
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend (works in headless envs)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
from sklearn.metrics import roc_curve, auc, confusion_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.generate_data import save_datasets
from models.rnn_model   import DeadlockRNN
from models.lstm_model  import DeadlockLSTM
from utils.train_utils  import make_dataloaders, evaluate, compute_metrics

DATA_DIR    = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURE_NAMES = [
    "num_processes", "num_resources", "avg_wait_time",
    "resource_utilization", "hold_and_wait", "circular_dependency",
    "preemption_rate", "request_rate", "release_rate", "blocked_fraction",
]


# ---------------------------------------------------------------------------
# Gradient-based feature importance (input × gradient)
# ---------------------------------------------------------------------------
def saliency_importance(model, loader, device, n_samples=200):
    """
    Approximate feature importance via |grad(loss) * input|, averaged across
    all timesteps and samples.  Returns (n_features,) array.
    """
    model.eval()
    model.to(device)
    importances = []
    seen = 0
    criterion = torch.nn.BCEWithLogitsLoss()

    for X_b, y_b in loader:
        if seen >= n_samples:
            break
        X_b = X_b.to(device).requires_grad_(True)
        y_b = y_b.to(device)
        logits = model(X_b)
        loss   = criterion(logits, y_b)
        loss.backward()
        # |input * gradient|, mean over (batch, seq)
        sal = (X_b * X_b.grad).abs().mean(dim=(0, 1))   # (features,)
        importances.append(sal.detach().cpu().numpy())
        seen += len(y_b)

    return np.stack(importances).mean(axis=0)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_training_history(history_rnn, history_lstm, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    for ax, metric, label in [
        (axes[0], "loss", "Loss"),
        (axes[1], "acc",  "Accuracy"),
    ]:
        for name, h, color in [
            ("RNN train",  history_rnn,  "#E07B54"),
            ("RNN val",    history_rnn,  "#E07B54"),
            ("LSTM train", history_lstm, "#5B8DB8"),
            ("LSTM val",   history_lstm, "#5B8DB8"),
        ]:
            is_val = "val" in name
            key    = f"{'val' if is_val else 'train'}_{metric}"
            ls     = "--" if is_val else "-"
            alpha  = 0.7 if is_val else 1.0
            lbl    = name
            ax.plot(h[key], linestyle=ls, color=color, alpha=alpha, label=lbl, linewidth=2)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"Training & Validation {label}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  History plot saved → {out_path}")


def plot_roc_curves(rnn_probs, rnn_labels, lstm_probs, lstm_labels, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for probs, labels, name, color in [
        (rnn_probs,  rnn_labels,  "RNN",  "#E07B54"),
        (lstm_probs, lstm_labels, "LSTM", "#5B8DB8"),
    ]:
        fpr, tpr, _ = roc_curve(labels, probs)
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curves — Deadlock Prediction", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC curve saved    → {out_path}")


def plot_confusion_matrices(rnn_p, rnn_l, lstm_p, lstm_l, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
    for ax, probs, labels, name, cmap in [
        (axes[0], rnn_p,  rnn_l,  "RNN",  "Oranges"),
        (axes[1], lstm_p, lstm_l, "LSTM", "Blues"),
    ]:
        preds = (probs >= 0.5).astype(int)
        cm    = confusion_matrix(labels, preds)
        im    = ax.imshow(cm, interpolation="nearest", cmap=cmap)
        ax.figure.colorbar(im, ax=ax)
        classes = ["No Deadlock (0)", "Deadlock (1)"]
        ax.set(xticks=range(2), yticks=range(2),
               xticklabels=classes, yticklabels=classes,
               ylabel="True label", xlabel="Predicted label",
               title=f"{name} Confusion Matrix")
        ax.tick_params(axis="x", rotation=15)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i,j]}", ha="center", va="center",
                        color="white" if cm[i,j] > thresh else "black",
                        fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix   → {out_path}")


def plot_feature_importance(imp_rnn, imp_lstm, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Feature Importance (Gradient × Input Saliency)",
                 fontsize=13, fontweight="bold")
    for ax, imp, name, color in [
        (axes[0], imp_rnn,  "RNN",  "#E07B54"),
        (axes[1], imp_lstm, "LSTM", "#5B8DB8"),
    ]:
        sorted_idx = np.argsort(imp)
        ax.barh(range(len(imp)), imp[sorted_idx], color=color, alpha=0.85)
        ax.set_yticks(range(len(imp)))
        ax.set_yticklabels([FEATURE_NAMES[i] for i in sorted_idx], fontsize=9)
        ax.set_xlabel("Mean |Input × Gradient|")
        ax.set_title(f"{name} Feature Importance")
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Feature importance → {out_path}")


# ---------------------------------------------------------------------------
# Metric bar chart
# ---------------------------------------------------------------------------
def plot_metrics_comparison(metrics_rnn, metrics_lstm, out_path):
    keys   = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x      = np.arange(len(keys))
    w      = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars_rnn  = ax.bar(x - w/2, [metrics_rnn[k]  for k in keys], w,
                       label="RNN",  color="#E07B54", alpha=0.85)
    bars_lstm = ax.bar(x + w/2, [metrics_lstm[k] for k in keys], w,
                       label="LSTM", color="#5B8DB8", alpha=0.85)

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Score")
    ax.set_title("RNN vs LSTM — Test Metrics", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for bar in [*bars_rnn, *bars_lstm]:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Metrics comparison → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="both",
                        choices=["rnn","lstm","both"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure data exists
    if not os.path.exists(os.path.join(DATA_DIR, "X_test.npy")):
        save_datasets(out_dir=DATA_DIR)

    _, _, test_loader = make_dataloaders(DATA_DIR, batch_size=128)

    results = {}

    def load_and_eval(ModelClass, name, hidden=128, layers=2):
        ckpt = os.path.join(RESULTS_DIR, f"{name}_best.pt")
        if not os.path.exists(ckpt):
            print(f"  Checkpoint not found: {ckpt} — skipping.")
            return None, None

        model = ModelClass(hidden_size=hidden, num_layers=layers)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device)

        criterion = torch.nn.BCEWithLogitsLoss()
        _, _, probs, labels = evaluate(model, test_loader, criterion, device)
        metrics = compute_metrics(probs, labels)
        print(f"\n  {name} Test Metrics:")
        for k, v in metrics.items():
            if k != "confusion_matrix":
                print(f"    {k:12s}: {v:.4f}")
        return probs, labels, metrics, model

    # ── Load JSON histories ───────────────────────────────────────────────
    def load_history(name):
        path = os.path.join(RESULTS_DIR, f"{name}_results.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)["history"]
        return None

    rnn_out  = None
    lstm_out = None

    if args.model in ("rnn", "both"):
        rnn_out = load_and_eval(DeadlockRNN, "RNN")

    if args.model in ("lstm", "both"):
        lstm_out = load_and_eval(DeadlockLSTM, "LSTM")

    if rnn_out is None and lstm_out is None:
        print("No trained models found. Run train.py first.")
        return

    # ── Plots ─────────────────────────────────────────────────────────────
    if rnn_out and lstm_out:
        rnn_probs,  rnn_labels,  m_rnn,  rnn_model  = rnn_out
        lstm_probs, lstm_labels, m_lstm, lstm_model = lstm_out

        h_rnn  = load_history("RNN")
        h_lstm = load_history("LSTM")

        if h_rnn and h_lstm:
            plot_training_history(h_rnn, h_lstm,
                                  os.path.join(RESULTS_DIR, "training_history.png"))

        plot_roc_curves(rnn_probs, rnn_labels, lstm_probs, lstm_labels,
                        os.path.join(RESULTS_DIR, "roc_curves.png"))

        plot_confusion_matrices(rnn_probs, rnn_labels, lstm_probs, lstm_labels,
                                os.path.join(RESULTS_DIR, "confusion_matrices.png"))

        plot_metrics_comparison(m_rnn, m_lstm,
                                os.path.join(RESULTS_DIR, "metrics_comparison.png"))

        print("\nComputing feature importance (may take a moment) …")
        _, train_loader, _ = make_dataloaders(DATA_DIR, batch_size=64)   # use val as proxy
        imp_rnn  = saliency_importance(rnn_model,  train_loader, device)
        imp_lstm = saliency_importance(lstm_model, train_loader, device)
        plot_feature_importance(imp_rnn, imp_lstm,
                                os.path.join(RESULTS_DIR, "feature_importance.png"))

    print("\nAll plots saved to results/ directory.")


if __name__ == "__main__":
    main()
