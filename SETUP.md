# SETUP & RUN GUIDE

## Requirements

- **Python** 3.8 or higher
- **pip** package manager
- ~300 MB disk space (mostly for PyTorch)
- No GPU required — everything runs fine on CPU

---

## Step 1: Clone or Download the Project

If you have the zip file, extract it. You should see the `deadlock_prediction/` folder.

```bash
cd deadlock_prediction
```

---

## Step 2: (Optional) Create a Virtual Environment

Recommended so dependencies don't conflict with other projects:

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
| Package | Purpose |
|---|---|
| `torch` | PyTorch — neural network framework |
| `numpy` | Numerical arrays |
| `pandas` | CSV handling for data preview |
| `scikit-learn` | Metrics (F1, ROC-AUC, confusion matrix) |
| `matplotlib` | Plotting training curves and results |
| `tqdm` | Progress bars |

> **Note:** PyTorch installation can be slow (~5 mins on a slow connection). Be patient.

---

## Step 4: Generate the Dataset

This creates synthetic system-state time series data and saves `.npy` files under `data/`.

```bash
python data/generate_data.py
```

Expected output:
```
[train] X=(4000, 20, 10), y=(4000,), deadlock%=45.0%
[val]   X=(800, 20, 10),  y=(800,),  deadlock%=45.0%
[test]  X=(800, 20, 10),  y=(800,),  deadlock%=45.0%
CSV preview saved → data/sample_snapshot.csv
```

> **Note:** `train.py` also calls this automatically if the data files are missing.

---

## Step 5: Train the Models

### Train both RNN and LSTM (default, recommended):
```bash
python train.py
```

### Train only one model:
```bash
python train.py --model rnn
python train.py --model lstm
```

### Custom hyperparameters:
```bash
python train.py --epochs 60 --lr 5e-4 --hidden 64 --layers 1
```

Available flags:
| Flag | Default | Description |
|---|---|---|
| `--model` | `both` | `rnn`, `lstm`, or `both` |
| `--epochs` | `40` | Maximum training epochs |
| `--lr` | `0.001` | Learning rate |
| `--batch` | `64` | Batch size |
| `--hidden` | `128` | Hidden units per RNN/LSTM layer |
| `--layers` | `2` | Number of stacked layers |
| `--dropout` | `0.3` | Dropout probability |
| `--patience` | `8` | Early stopping patience |

**Typical training time:**
- RNN: ~2–4 minutes on CPU
- LSTM: ~4–7 minutes on CPU

Trained checkpoints are saved to `results/RNN_best.pt` and `results/LSTM_best.pt`.

---

## Step 6: Evaluate and Generate Plots

```bash
python evaluate.py
```

This generates 5 plots in `results/`:

| File | What it shows |
|---|---|
| `training_history.png` | Loss & accuracy curves for both models |
| `roc_curves.png` | ROC curve with AUC for RNN and LSTM |
| `confusion_matrices.png` | True/False positives and negatives |
| `metrics_comparison.png` | Bar chart: accuracy, precision, recall, F1, ROC-AUC |
| `feature_importance.png` | Which features each model finds most predictive |

---

## Step 7: Run Predictions

### Demo mode (automatic — uses synthetic samples):
```bash
python predict.py --demo
python predict.py --demo --model rnn   # use RNN instead of LSTM
```

Sample output:
```
  Ground truth : SAFE (no deadlock)
  Probability  : 0.0031
  Risk level   : 🟢 LOW — System appears healthy

  Ground truth : DEADLOCK scenario
  Probability  : 0.9982
  Risk level   : 🔴 CRITICAL — Deadlock highly likely, take action NOW
```

### From a JSON file:
Create a JSON file with 20 observations (20 timesteps × 10 features), all values normalised to [0, 1]:

```json
{
  "observations": [
    [0.3, 0.4, 0.1, 0.5, 0.2, 0.05, 0.6, 0.5, 0.55, 0.1],
    [0.3, 0.4, 0.12, 0.52, 0.22, 0.06, 0.58, 0.52, 0.52, 0.12],
    ...
  ]
}
```

Then run:
```bash
python predict.py --input my_observations.json --model lstm
```

Feature order (all normalised 0–1):
1. `num_processes` ÷ 50
2. `num_resources` ÷ 20
3. `avg_wait_time` ÷ 100 ms
4. `resource_utilization`
5. `hold_and_wait_fraction`
6. `circular_dependency_prob`
7. `preemption_rate`
8. `request_rate`
9. `release_rate`
10. `blocked_fraction`

### Interactive mode (enter values manually):
```bash
python predict.py --interactive
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'torch'`**
→ Make sure you ran `pip install -r requirements.txt` and your virtual environment is activated.

**`FileNotFoundError: Checkpoint not found`**
→ You need to run `python train.py` before running `evaluate.py` or `predict.py`.

**Training is very slow**
→ The project runs on CPU by default. If you have an NVIDIA GPU, PyTorch will detect and use it automatically. Install the CUDA version of PyTorch from https://pytorch.org for a ~10× speedup.

**Out of memory errors**
→ Reduce batch size: `python train.py --batch 32`

**Matplotlib display errors in a headless environment**
→ The `evaluate.py` script uses `Agg` backend which writes files without needing a display. This is already configured.

---

## File Structure After Full Run

```
deadlock_prediction/
├── data/
│   ├── generate_data.py
│   ├── X_train.npy  (4000 × 20 × 10 float32)
│   ├── y_train.npy  (4000,)
│   ├── X_val.npy    (800 × 20 × 10)
│   ├── y_val.npy    (800,)
│   ├── X_test.npy   (800 × 20 × 10)
│   ├── y_test.npy   (800,)
│   └── sample_snapshot.csv
├── models/
│   ├── rnn_model.py
│   └── lstm_model.py
├── utils/
│   └── train_utils.py
├── results/
│   ├── RNN_best.pt
│   ├── LSTM_best.pt
│   ├── RNN_results.json
│   ├── LSTM_results.json
│   ├── comparison.json
│   ├── training_history.png
│   ├── roc_curves.png
│   ├── confusion_matrices.png
│   ├── metrics_comparison.png
│   └── feature_importance.png
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
├── README.md
└── SETUP.md
```
