"""
predict.py
==========
Real-time inference interface.

Given a sequence of system-state observations, predicts whether the system
is heading toward a deadlock.

Usage (CLI)
-----------
  # Use a random synthetic sample (for demo)
  python predict.py --demo

  # Provide a JSON file with a 20x10 observation matrix
  python predict.py --input my_observations.json --model lstm

  # Interactive mode: enter feature values one tick at a time
  python predict.py --interactive

  # Quick mode: auto-generated scenario with feature importance
  python predict.py --quick

JSON input format
-----------------
{
  "observations": [
    [0.3, 0.4, 0.1, 0.5, 0.2, 0.05, 0.6, 0.5, 0.55, 0.1],  // tick 1
    ...                                                         // tick 2-20
  ]
}
All values should be normalised to [0,1] following the same convention as
the training data (see data/generate_data.py).
"""

import os
import sys
import json
import argparse
import numpy as np
import torch

# Force UTF-8 encoding for Windows console
if sys.platform == "win32":
    try:
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    except:
        pass

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from models.rnn_model  import DeadlockRNN
from models.lstm_model import DeadlockLSTM

RESULTS_DIR = os.path.join(ROOT, "results")

FEATURE_NAMES = [
    "num_processes (÷50)",
    "num_resources (÷20)",
    "avg_wait_time (÷100ms)",
    "resource_utilization",
    "hold_and_wait_fraction",
    "circular_dependency_prob",
    "preemption_rate",
    "request_rate",
    "release_rate",
    "blocked_fraction",
]

RISK_THRESHOLDS = [
    (0.75, ">> CRITICAL  - Deadlock highly likely, take action NOW"),
    (0.50, ">> HIGH      - Deadlock probable, prepare mitigation"),
    (0.30, ">> MODERATE  - Signs of resource contention"),
    (0.00, ">> LOW       - System appears healthy"),
]


def load_model(model_name: str, device):
    ModelClass = DeadlockRNN if model_name.lower() == "rnn" else DeadlockLSTM
    ckpt_path  = os.path.join(RESULTS_DIR, f"{model_name.upper()}_best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Run `python train.py` first."
        )
    model = ModelClass()
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    model.to(device)
    return model


def predict(model, observations: np.ndarray, device) -> dict:
    """
    observations : np.ndarray of shape (seq_len, 10)
    Returns dict with probability, risk level, and raw logit.
    """
    x = torch.tensor(observations[np.newaxis, :, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        logit = model(x).item()
    prob = 1.0 / (1.0 + np.exp(-logit))

    risk = RISK_THRESHOLDS[-1][1]
    for threshold, label in RISK_THRESHOLDS:
        if prob >= threshold:
            risk = label
            break

    return {"probability": prob, "logit": logit, "risk": risk}


def demo_predict(model_name: str, device):
    """Run prediction on two synthetic samples: one safe, one deadlock."""
    from data.generate_data import _safe_sequence, _deadlock_sequence

    model = load_model(model_name, device)
    print(f"\n{'='*58}")
    print(f"  DEMO Inference - model: {model_name.upper()}")
    print(f"{'='*58}")

    for label, gen_fn in [("SAFE (no deadlock)", _safe_sequence),
                           ("DEADLOCK scenario",  _deadlock_sequence)]:
        obs    = gen_fn(seq_len=20)
        result = predict(model, obs, device)
        print(f"\n  Ground truth : {label}")
        print(f"  Probability  : {result['probability']:.4f}")
        print(f"  Risk level   : {result['risk']}")


def compute_feature_importance(model, observations: np.ndarray, device) -> np.ndarray:
    """
    Compute gradient-based feature importance (sensitivity analysis).
    Returns shape (seq_len, n_features) - importance of each feature over time.
    """
    x = torch.tensor(observations[np.newaxis, :, :], dtype=torch.float32, 
                     device=device, requires_grad=True)
    logit = model(x)
    logit.backward()
    importance = x.grad.data.cpu().numpy()[0]
    return importance


def analyze_risk_drivers(observations: np.ndarray, feature_names, importance: np.ndarray):
    """
    Identify which features and timesteps are driving the deadlock risk.
    Returns a summary string, top risk features, and temporal changes.
    """
    # Temporal trend analysis
    early_avg = np.mean(observations[:5], axis=0)
    late_avg = np.mean(observations[15:], axis=0)
    temporal_change = late_avg - early_avg
    
    # Feature risk ranking (max absolute importance)
    feature_risk = np.abs(importance).max(axis=0)
    top_risk_features = np.argsort(feature_risk)[::-1][:3]
    
    analysis = []
    analysis.append("=== FEATURE IMPORTANCE ===")
    for rank, feat_idx in enumerate(top_risk_features, 1):
        change = temporal_change[feat_idx]
        if change > 0.05:
            direction = "[UP]     worsening"
        elif change < -0.05:
            direction = "[DOWN]   improving"
        else:
            direction = "[STABLE] flat"
        analysis.append(f"  {rank}. {feature_names[feat_idx]:<35} "
                       f"(importance: {feature_risk[feat_idx]:.4f}) {direction}")
    
    # Timestep analysis: when risk spikes?
    timestep_risk = np.abs(importance).mean(axis=1)
    peak_timesteps = np.argsort(timestep_risk)[::-1][:2]
    analysis.append("\n  Most CRITICAL timesteps:")
    for ts in peak_timesteps:
        analysis.append(f"    - Tick {ts+1:02d}: {timestep_risk[ts]:.4f}")
    
    return "\n".join(analysis), top_risk_features, temporal_change


def build_decision_basis(observations: np.ndarray, result: dict, importance: np.ndarray) -> str:
    """
    Build a numeric explanation for why a risk level was predicted.
    Uses concrete feature values and threshold comparisons.
    """
    early = np.mean(observations[:5], axis=0)
    late = np.mean(observations[15:], axis=0)

    # Primary risk indicators
    avg_wait_l = late[2]
    util_l = late[3]
    hold_l = late[4]
    circ_l = late[5]
    preempt_l = late[6]
    req_l = late[7]
    rel_l = late[8]
    blocked_l = late[9]

    # Simple data-driven score to support the textual explanation
    risk_score = np.mean([avg_wait_l, util_l, hold_l, circ_l, blocked_l])
    protection_score = np.mean([preempt_l, rel_l])
    release_request_gap = rel_l - req_l

    # Direction-aware sensitivity proxy: positive means pushes deadlock up
    feature_contrib = np.mean(importance * observations, axis=0)
    top_signed = np.argsort(np.abs(feature_contrib))[::-1][:3]

    lines = []
    lines.append("  2. NUMERIC BASIS (actual values):")
    lines.append(f"     * avg_wait_time late mean       : {avg_wait_l:.3f} (early {early[2]:.3f}, delta {late[2]-early[2]:+.3f})")
    lines.append(f"     * resource_utilization late mean: {util_l:.3f} (early {early[3]:.3f}, delta {late[3]-early[3]:+.3f})")
    lines.append(f"     * hold_and_wait late mean       : {hold_l:.3f} (early {early[4]:.3f}, delta {late[4]-early[4]:+.3f})")
    lines.append(f"     * circular_dependency late mean : {circ_l:.3f} (early {early[5]:.3f}, delta {late[5]-early[5]:+.3f})")
    lines.append(f"     * blocked_fraction late mean    : {blocked_l:.3f} (early {early[9]:.3f}, delta {late[9]-early[9]:+.3f})")
    lines.append(f"     * preemption_rate late mean     : {preempt_l:.3f} (protective if high)")
    lines.append(f"     * release-request gap           : {release_request_gap:+.3f} (release {rel_l:.3f} - request {req_l:.3f})")
    lines.append(f"     * composite risk score          : {risk_score:.3f}")
    lines.append(f"     * composite protection score    : {protection_score:.3f}")

    lines.append("\n  3. MODEL SENSITIVITY (signed influence proxy):")
    for idx in top_signed:
        sign = "pushes DEADLOCK up" if feature_contrib[idx] > 0 else "pushes DEADLOCK down"
        lines.append(
            f"     * {FEATURE_NAMES[idx]:<35} contribution {feature_contrib[idx]:+.4f} ({sign})"
        )

    prob = result["probability"]
    lines.append("\n  4. THRESHOLD BASIS:")
    lines.append(f"     * predicted logit               : {result['logit']:+.4f}")
    lines.append(f"     * predicted probability         : {prob:.4f}")
    if prob < 0.30:
        lines.append(f"     * LOW because probability < 0.30 (margin {0.30 - prob:.4f})")
    elif prob < 0.50:
        lines.append(f"     * MODERATE because 0.30 <= probability < 0.50 (margin to HIGH {0.50 - prob:.4f})")
    elif prob < 0.75:
        lines.append(f"     * HIGH because 0.50 <= probability < 0.75 (margin to CRITICAL {0.75 - prob:.4f})")
    else:
        lines.append(f"     * CRITICAL because probability >= 0.75 (excess {prob - 0.75:.4f})")

    return "\n".join(lines)


def quick_predict(model_name: str, device):
    """
    Auto-generate scenario, predict, show feature importance, allow optional tweaks.
    """
    from data.generate_data import _safe_sequence, _deadlock_sequence
    
    model = load_model(model_name, device)
    SEQ_LEN = 20
    N_FEATURES = 10
    
    print(f"\n{'='*70}")
    print(f"  QUICK INTERACTIVE MODE - model: {model_name.upper()}")
    print(f"{'='*70}\n")
    
    # Generate synthetic scenario
    print("  [*] Generating synthetic scenario...")
    scenario_type = np.random.choice(["SAFE", "DEADLOCK"])
    gen_fn = _deadlock_sequence if scenario_type == "DEADLOCK" else _safe_sequence
    observations = gen_fn(seq_len=SEQ_LEN).astype(np.float32)
    
    print(f"  [OK] Scenario type: {scenario_type}\n")
    
    # Display observations
    print(f"  -- System Observations (20 timesteps, 10 features) --")
    print(f"  {'Tick':<6}", end="")
    for i in range(N_FEATURES):
        print(f"{FEATURE_NAMES[i][:8]:<10}", end="")
    print()
    print(f"  {'-'*6}", end="")
    for i in range(N_FEATURES):
        print(f"{'-'*10}", end="")
    print()
    
    for t in range(SEQ_LEN):
        print(f"  T{t+1:02d}  ", end="")
        for f in range(N_FEATURES):
            val = observations[t, f]
            bar_len = int(val * 8)
            bar = "#" * bar_len + "-" * (8 - bar_len)
            print(f"{val:.3f}[{bar}]", end=" ")
        print()
    print()
    
    # Initial prediction
    result = predict(model, observations, device)
    print(f"  -- PREDICTION --")
    print(f"  Deadlock probability : {result['probability']:.4f}")
    print(f"  Risk assessment      : {result['risk']}")
    print(f"  {'-'*60}\n")
    
    # Feature importance analysis
    importance = compute_feature_importance(model, observations, device)
    analysis, top_features, temporal_change = analyze_risk_drivers(
        observations, FEATURE_NAMES, importance
    )
    print(f"  {analysis}\n")
    
    # Offer adjustment
    while True:
        choice = input("  Options: [a]djust values, [e]xplain more, [q]uit ? ").strip().lower()
        
        if choice == 'q':
            break
        
        elif choice == 'a':
            # Interactive adjustment
            print(f"\n  -- ADJUST VALUES --")
            print(f"  Enter: <tick> <feature> <new_value>")
            print(f"  Example: 5 3 0.9  (set tick 5, feature 3 to 0.9)")
            print(f"  Or just press Enter to see results.\n")
            
            while True:
                adj = input("  Adjust (or press Enter to see results): ").strip()
                if not adj:
                    break
                try:
                    parts = adj.split()
                    tick, feat, val = int(parts[0])-1, int(parts[1]), float(parts[2])
                    if not (0 <= tick < SEQ_LEN and 0 <= feat < N_FEATURES and 0 <= val <= 1):
                        raise ValueError
                    observations[tick, feat] = val
                    print(f"  [OK] Updated tick {tick+1}, feature {feat}\n")
                except:
                    print(f"  [!] Invalid. Use format: <tick 1-20> <feature 0-9> <value 0-1>\n")
            
            # Recompute with adjusted values
            result = predict(model, observations, device)
            print(f"\n  -- UPDATED PREDICTION --")
            print(f"  Deadlock probability : {result['probability']:.4f}")
            print(f"  Risk assessment      : {result['risk']}")
            print(f"  {'-'*60}\n")
            
            # Recompute importance
            importance = compute_feature_importance(model, observations, device)
            analysis, top_features, temporal_change = analyze_risk_drivers(
                observations, FEATURE_NAMES, importance
            )
            print(f"  {analysis}\n")
        
        elif choice == 'e':
            # Detailed explanation
            print(f"\n  -- DETAILED EXPLANATION --")
            print(f"  Why this output?\n")
            print(f"  1. TOP RISK FEATURES:")
            for i in top_features:
                early = np.mean(observations[:5, i])
                late = np.mean(observations[15:, i])
                if late > early:
                    direction = "[WORSENING]"
                elif late < early:
                    direction = "[IMPROVING]"
                else:
                    direction = "[STABLE]"
                print(f"     * {FEATURE_NAMES[i]:<35} {early:.3f} -> {late:.3f} {direction}")

            print(build_decision_basis(observations, result, importance))

            print(f"\n  5. MODEL DECISION SUMMARY:")
            prob = result['probability']
            if prob > 0.75:
                print(f"     * HIGH probability ({prob:.4f}): Clear deadlock signature detected")
                print(f"     * Action: IMMEDIATE intervention required\n")
            elif prob > 0.50:
                print(f"     * MODERATE-HIGH ({prob:.4f}): Risk accumulating in system")
                print(f"     * Action: Prepare mitigation, increase monitoring\n")
            elif prob > 0.30:
                print(f"     * MODERATE ({prob:.4f}): Some warning signs present")
                print(f"     * Action: Increase monitoring frequency\n")
            else:
                print(f"     * LOW probability ({prob:.4f}): System stable")
                print(f"     * Action: Continue normal operations\n")
        
        else:
            print(f"  [!] Invalid option. Choose [a], [e], or [q].\n")


def interactive_predict(model_name: str, device):
    """Collect feature observations one timestep at a time from stdin."""
    model = load_model(model_name, device)
    SEQ_LEN   = 20
    N_FEATURES = 10
    observations = []

    print(f"\n{'='*58}")
    print(f"  Interactive Prediction - model: {model_name.upper()}")
    print(f"  Enter {SEQ_LEN} timesteps of system observations.")
    print(f"  Features (in order, all 0-1 normalised):")
    for i, name in enumerate(FEATURE_NAMES):
        print(f"    [{i}] {name}")
    print(f"{'='*58}\n")

    for tick in range(1, SEQ_LEN + 1):
        while True:
            raw = input(f"  Tick {tick:02d}/{SEQ_LEN} - "
                        f"Enter {N_FEATURES} comma-separated values: ").strip()
            try:
                vals = [float(v.strip()) for v in raw.split(",")]
                if len(vals) != N_FEATURES:
                    raise ValueError
                observations.append(vals)
                break
            except ValueError:
                print(f"  [!] Please enter exactly {N_FEATURES} numeric values.")

    obs    = np.array(observations, dtype=np.float32)
    result = predict(model, obs, device)
    print(f"\n  -- Prediction --")
    print(f"  Deadlock probability : {result['probability']:.4f}")
    print(f"  Risk assessment      : {result['risk']}")
    print(f"  {'-'*45}\n")


def from_json(path: str, model_name: str, device):
    with open(path) as f:
        data = json.load(f)
    obs = np.array(data["observations"], dtype=np.float32)
    assert obs.shape == (20, 10), f"Expected shape (20,10), got {obs.shape}"
    model  = load_model(model_name, device)
    result = predict(model, obs, device)
    print(f"\n  File        : {path}")
    print(f"  Model       : {model_name.upper()}")
    print(f"  Probability : {result['probability']:.4f}")
    print(f"  Risk        : {result['risk']}\n")


def main():
    parser = argparse.ArgumentParser(description="Deadlock predictor - inference")
    parser.add_argument("--model",       type=str, default="lstm",
                        choices=["rnn","lstm"])
    parser.add_argument("--demo",        action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--quick",       action="store_true",
                        help="Quick mode: auto-generate scenario with feature importance")
    parser.add_argument("--input",       type=str, default=None,
                        help="Path to JSON observations file")
    args   = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.demo:
        demo_predict(args.model, device)
    elif args.quick:
        quick_predict(args.model, device)
    elif args.interactive:
        interactive_predict(args.model, device)
    elif args.input:
        from_json(args.input, args.model, device)
    else:
        print("Specify --demo, --quick, --interactive, or --input <file.json>")
        parser.print_help()


if __name__ == "__main__":
    main()
