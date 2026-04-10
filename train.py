"""
train.py
========
Entry point: trains both RNN and LSTM models, saves checkpoints, logs results.

Usage
-----
  python train.py                        # default settings
  python train.py --epochs 50 --lr 5e-4 # custom hyperparameters
  python train.py --model rnn            # train only RNN
  python train.py --model lstm           # train only LSTM
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

# Make sure sibling packages are importable when running from project root
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from data.generate_data import save_datasets
from models.rnn_model   import DeadlockRNN
from models.lstm_model  import DeadlockLSTM
from utils.train_utils  import make_dataloaders, evaluate, compute_metrics, train_model

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        d = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        d = torch.device("cpu")
        print("Using CPU (no CUDA found)")
    return d


def ensure_data():
    """Generate data files if they don't already exist."""
    marker = os.path.join(DATA_DIR, "X_train.npy")
    if not os.path.exists(marker):
        print("Data not found — generating synthetic dataset …")
        save_datasets(out_dir=DATA_DIR)
    else:
        print("Data found, skipping generation.")


def run_experiment(model, model_name, train_loader, val_loader, test_loader,
                   device, args):
    print(f"\n{'='*60}")
    print(f"  Training : {model_name}")
    print(f"  {model}")
    print(f"{'='*60}")

    save_path = os.path.join(RESULTS_DIR, f"{model_name}_best.pt")
    history, best_val_loss = train_model(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        device       = device,
        epochs       = args.epochs,
        lr           = args.lr,
        patience     = args.patience,
        save_path    = save_path,
    )

    # Load best weights for final evaluation
    model.load_state_dict(torch.load(save_path, map_location=device))
    criterion = torch.nn.BCEWithLogitsLoss()
    _, _, test_probs, test_labels = evaluate(model, test_loader, criterion, device)
    metrics = compute_metrics(test_probs, test_labels)

    print(f"\n  ── Test results for {model_name} ──")
    for k, v in metrics.items():
        if k != "confusion_matrix":
            print(f"     {k:12s}: {v:.4f}")
    print(f"     confusion_matrix: {metrics['confusion_matrix']}")

    # Save history + metrics
    result = {
        "model"     : model_name,
        "params"    : model.count_parameters(),
        "history"   : history,
        "test_metrics": metrics,
    }
    out_file = os.path.join(RESULTS_DIR, f"{model_name}_results.json")
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Results saved → {out_file}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Train RNN/LSTM deadlock predictor")
    parser.add_argument("--model",    type=str, default="both",
                        choices=["rnn","lstm","both"],
                        help="Which model to train (default: both)")
    parser.add_argument("--epochs",   type=int, default=40)
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--batch",    type=int, default=64)
    parser.add_argument("--hidden",   type=int, default=128)
    parser.add_argument("--layers",   type=int, default=2)
    parser.add_argument("--dropout",  type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    ensure_data()
    device = get_device()

    print("\nLoading data …")
    train_loader, val_loader, test_loader = make_dataloaders(
        DATA_DIR, batch_size=args.batch
    )
    print(f"  Batches — train: {len(train_loader)}, "
          f"val: {len(val_loader)}, test: {len(test_loader)}")

    all_results = {}

    if args.model in ("rnn", "both"):
        rnn = DeadlockRNN(
            hidden_size=args.hidden, num_layers=args.layers, dropout=args.dropout
        )
        all_results["RNN"] = run_experiment(
            rnn, "RNN", train_loader, val_loader, test_loader, device, args
        )

    if args.model in ("lstm", "both"):
        lstm = DeadlockLSTM(
            hidden_size=args.hidden, num_layers=args.layers, dropout=args.dropout
        )
        all_results["LSTM"] = run_experiment(
            lstm, "LSTM", train_loader, val_loader, test_loader, device, args
        )

    # ── Side-by-side comparison ───────────────────────────────────────────
    if len(all_results) == 2:
        print("\n" + "="*60)
        print("  MODEL COMPARISON")
        print("="*60)
        header = f"  {'Metric':<16} {'RNN':>10} {'LSTM':>10}"
        print(header)
        print("  " + "-"*44)
        keys = ["accuracy","precision","recall","f1","roc_auc"]
        for k in keys:
            rnn_v  = all_results["RNN"]["test_metrics"][k]
            lstm_v = all_results["LSTM"]["test_metrics"][k]
            winner = "<--" if lstm_v > rnn_v else (">" if rnn_v > lstm_v else "")
            print(f"  {k:<16} {rnn_v:>10.4f} {lstm_v:>10.4f}  {winner}")
        print(f"  {'Parameters':<16} "
              f"{all_results['RNN']['params']:>10,} "
              f"{all_results['LSTM']['params']:>10,}")
        print("="*60)

        # save combined
        with open(os.path.join(RESULTS_DIR, "comparison.json"), "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nCombined results → {RESULTS_DIR}/comparison.json")

    print("\nDone.")


if __name__ == "__main__":
    main()
