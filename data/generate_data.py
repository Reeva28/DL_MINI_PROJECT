"""
generate_data.py  (v2 — HARD MODE)
====================================
Realistic synthetic deadlock dataset.

Design goals
-----------
1. CLASS OVERLAP AT EVERY SINGLE TIMESTEP
   Safe and deadlock sequences are indistinguishable from any single snapshot.
   The only signal is the *temporal trend* over the full sequence.
   Same starting ranges, same noise level, drift is small vs noise.

2. NEAR-MISS SAFE sequences (~35%)
   Start looking dangerous but self-correct after tick 10 (preemption kicks in).

3. WEAK-SIGNAL DEADLOCK sequences (~25%)
   Very slow, subtle deterioration — genuinely hard to classify.

4. LABEL NOISE (4%)
   Random label flips simulating annotation errors / borderline cases.

5. CORRELATED NOISE BURSTS
   All features spike together occasionally — mimics monitoring glitches.

6. AR(1) TEMPORAL CORRELATION
   Adjacent ticks are smooth, preventing exploitation of single-tick values.

Expected realistic test accuracy: 82–91%.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
np.random.seed(SEED)

N_FEATURES  = 10
SEQ_LEN     = 20
N_TRAIN     = 6000
N_VAL       = 1200
N_TEST      = 1200
LABEL_NOISE = 0.04


def _clamp(x, lo=0.0, hi=1.0):
    return float(np.clip(x, lo, hi))


def _ar1(start, drift, sigma, steps, phi=0.6, lo=0.0, hi=1.0):
    """AR(1) random walk: x_t = phi*x_{t-1} + (1-phi)*(x_{t-1}+drift) + noise"""
    v = np.zeros(steps)
    v[0] = start
    for t in range(1, steps):
        v[t] = _clamp(phi * v[t-1] + (1-phi)*(v[t-1] + drift) + np.random.normal(0, sigma), lo, hi)
    return v


def _burst_noise(seq, burst_prob=0.08, mag=0.12):
    """Correlated noise bursts: all features spike together."""
    seq = seq.copy()
    for t in range(seq.shape[0]):
        if np.random.random() < burst_prob:
            d = np.random.choice([-1, 1]) * np.random.uniform(0.04, mag, size=seq.shape[1])
            seq[t] = np.clip(seq[t] + d, 0.0, 1.0)
    return seq


def _safe_sequence(seq_len):
    """
    Safe system. Three sub-types mixed together so the class is heterogeneous.
    Key: starts in the SAME range as deadlock sequences.
    """
    r = np.random.random()
    # Shared starting values — same ranges as deadlock
    u0 = np.random.uniform(0.30, 0.72)
    w0 = np.random.uniform(0.10, 0.55)
    h0 = np.random.uniform(0.10, 0.45)
    c0 = np.random.uniform(0.05, 0.35)
    b0 = np.random.uniform(0.05, 0.35)
    sig = 0.055  # same sigma as deadlock

    if r < 0.40:
        # Calm: flat or very slightly declining
        ud, hd, cd, bd, pd_ = -0.003, -0.004, -0.005, -0.004, 0.002
    elif r < 0.75:
        # Near-miss: rises first half, corrects second half
        util = np.zeros(seq_len); hw = np.zeros(seq_len)
        circ = np.zeros(seq_len); blk = np.zeros(seq_len); prem = np.zeros(seq_len)
        util[0]=u0; hw[0]=h0; circ[0]=c0; blk[0]=b0; prem[0]=np.random.uniform(0.3,0.65)
        for t in range(1, seq_len):
            d = 0.012 if t < seq_len//2 else -0.020
            util[t] = _clamp(_ar1(util[t-1], d,    sig, 2, phi=0.6)[1])
            hw[t]   = _clamp(_ar1(hw[t-1],   d*0.8,sig, 2, phi=0.6)[1])
            circ[t] = _clamp(_ar1(circ[t-1], d*0.7,sig, 2, phi=0.6)[1])
            blk[t]  = _clamp(_ar1(blk[t-1],  d,    sig, 2, phi=0.6)[1])
            prem[t] = _clamp(_ar1(prem[t-1], -d*0.8,0.04,2,phi=0.6)[1])
        nproc = np.full(seq_len, np.random.uniform(0.15, 0.70))
        nres  = np.full(seq_len, np.random.uniform(0.15, 0.75))
        req   = _ar1(np.random.uniform(0.30, 0.70), 0.005, 0.06, seq_len)
        rel   = np.clip(req + np.random.normal(0.02, 0.04, seq_len), 0, 1)
        wait  = w0 + blk * 0.3
        seq   = np.stack([nproc,nres,wait,util,hw,circ,prem,req,rel,blk], axis=1)
        return _burst_noise(seq)
    else:
        # Slow upward drift but stays below critical thresholds
        ud, hd, cd, bd, pd_ = 0.006, 0.005, 0.004, 0.004, -0.002

    util    = _ar1(u0, ud, sig,  seq_len, lo=0.1, hi=0.85)
    hw      = _ar1(h0, hd, 0.05, seq_len, lo=0.0, hi=0.70)
    circ    = _ar1(c0, cd, 0.05, seq_len, lo=0.0, hi=0.65)
    blk     = _ar1(b0, bd, 0.05, seq_len, lo=0.0, hi=0.70)
    prem    = _ar1(np.random.uniform(0.25,0.65), pd_, 0.05, seq_len)
    wait    = _ar1(w0, 0.001, 0.04, seq_len, lo=0.0, hi=0.80)
    nproc   = np.full(seq_len, np.random.uniform(0.10, 0.80))
    nres    = np.full(seq_len, np.random.uniform(0.15, 0.80))
    req     = _ar1(np.random.uniform(0.25, 0.75), 0.003, 0.06, seq_len)
    rel     = np.clip(req + np.random.normal(0.01, 0.04, seq_len), 0, 1)
    seq     = np.stack([nproc,nres,wait,util,hw,circ,prem,req,rel,blk], axis=1)
    return _burst_noise(seq)


def _deadlock_sequence(seq_len):
    """
    Deadlock-bound system.
    Same starting ranges and sigma as safe — the only difference is the drift direction.
    Two sub-types: clear buildup (75%) and weak-signal (25%).
    """
    u0 = np.random.uniform(0.30, 0.72)
    w0 = np.random.uniform(0.10, 0.55)
    h0 = np.random.uniform(0.10, 0.45)
    c0 = np.random.uniform(0.05, 0.35)
    b0 = np.random.uniform(0.05, 0.35)
    sig = 0.055

    if np.random.random() < 0.75:
        # Classic buildup — noisy but clear trend
        ud=0.018; hd=0.016; cd=0.020; bd=0.018; pd_=-0.015; rqd=0.010; rld=-0.010
    else:
        # Weak signal — very subtle
        ud=0.007; hd=0.006; cd=0.008; bd=0.007; pd_=-0.005; rqd=0.004; rld=-0.004

    util  = _ar1(u0, ud,  sig,  seq_len, lo=0.1, hi=1.0)
    hw    = _ar1(h0, hd,  0.05, seq_len, lo=0.0, hi=1.0)
    circ  = _ar1(c0, cd,  0.05, seq_len, lo=0.0, hi=1.0)
    blk   = _ar1(b0, bd,  0.05, seq_len, lo=0.0, hi=1.0)
    prem  = _ar1(np.random.uniform(0.25,0.65), pd_, 0.05, seq_len)
    wait  = _ar1(w0, ud*1.2, 0.04, seq_len, lo=0.0, hi=1.0)
    nproc = np.full(seq_len, np.random.uniform(0.10, 0.80))
    nres  = np.full(seq_len, np.random.uniform(0.15, 0.80))
    req   = _ar1(np.random.uniform(0.25,0.75), rqd, 0.06, seq_len)
    rel   = np.clip(req + np.random.normal(-0.03, 0.04, seq_len)
                    + rld * np.arange(seq_len)/seq_len, 0, 1)
    seq   = np.stack([nproc,nres,wait,util,hw,circ,prem,req,rel,blk], axis=1)
    return _burst_noise(seq)


def generate_dataset(n_samples, deadlock_ratio=0.45, seq_len=SEQ_LEN, label_noise=LABEL_NOISE):
    nd = int(n_samples * deadlock_ratio)
    ns = n_samples - nd
    X = np.concatenate([
        np.stack([_safe_sequence(seq_len)     for _ in range(ns)]),
        np.stack([_deadlock_sequence(seq_len) for _ in range(nd)]),
    ], axis=0).astype(np.float32)
    y = np.array([0]*ns + [1]*nd, dtype=np.int64)
    # Label noise
    if label_noise > 0:
        flip = np.random.choice(n_samples, size=int(n_samples*label_noise), replace=False)
        y[flip] = 1 - y[flip]
    idx = np.random.permutation(n_samples)
    return X[idx], y[idx]


def save_datasets(out_dir="data"):
    os.makedirs(out_dir, exist_ok=True)
    for split, n in [("train", N_TRAIN), ("val", N_VAL), ("test", N_TEST)]:
        X, y = generate_dataset(n)
        np.save(os.path.join(out_dir, f"X_{split}.npy"), X)
        np.save(os.path.join(out_dir, f"y_{split}.npy"), y)
        print(f"[{split}] X={X.shape}, y={y.shape}, deadlock%={y.mean()*100:.1f}%")

    # Save ALL training samples (last timestep) to CSV
    X_tr = np.load(os.path.join(out_dir, "X_train.npy"))
    y_tr = np.load(os.path.join(out_dir, "y_train.npy"))
    cols = ["num_processes","num_resources","avg_wait_time","resource_utilization",
            "hold_and_wait","circular_dependency","preemption_rate",
            "request_rate","release_rate","blocked_fraction"]
    df = pd.DataFrame(X_tr[:, -1, :], columns=cols)
    df["label"] = y_tr
    df.to_csv(os.path.join(out_dir, "sample_snapshot.csv"), index=False)
    print(f"\nCSV: all {len(df)} training samples (last timestep) → {out_dir}/sample_snapshot.csv")

    print("\nSeparability check (sep < 1.5 is good — forces temporal learning):")
    print(f"  {'Feature':<22} {'Safe µ':>8} {'Dead µ':>8} {'Sep':>8}")
    for i, c in enumerate(cols):
        s = X_tr[y_tr==0, -1, i]; d = X_tr[y_tr==1, -1, i]
        sep = abs(d.mean()-s.mean()) / ((s.std()+d.std())/2+1e-9)
        flag = " ✓" if sep < 1.5 else " ✗ (too easy)"
        print(f"  {c:<22} {s.mean():>8.3f} {d.mean():>8.3f} {sep:>8.2f}{flag}")


if __name__ == "__main__":
    save_datasets(out_dir=os.path.dirname(os.path.abspath(__file__)))
    print("\nDone.")
