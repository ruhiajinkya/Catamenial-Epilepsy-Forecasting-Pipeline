"""
catamenial_seizure_pipeline.py

Seizure detection for catamenial epilepsy:
  Bonn EEG (Kaggle quands/eeg-dataset)  +  menstrual/hormone data (OpenNeuro ds005360)

Stages
  1. Load Bonn segments, build 30 s epochs
  2. EEG features: Welch PSD band powers + spectral entropy + wavelet entropy
  3. Hormone features: cycle day -> 2D unit circle (sin, cos); first-order differences
     (delta-H) of estradiol / progesterone, with "drop" flags
  4. Pair EEG epochs with hormone rows (see WARNING below)
  5. Gradient boosted decision trees, chronological 80/20 train/test split
  6. Ablation: EEG-only vs hormone-only vs EEG+hormone

WARNING - READ BEFORE INTERPRETING RESULTS
  The Bonn dataset has no patient ID, no timestamps and no menstrual information, and the
  OpenNeuro hormone data has no Bonn EEG. There is NO real link between the two. The pairing
  in step 4 is therefore synthetic:
    pairing="null"                -> labels independent of hormones. Hormone features SHOULD add
                                     nothing (hormone-only AUROC ~ 0.5). Use as a negative control.
    pairing="simulated_catamenial"-> seizure epochs are preferentially assigned to perimenstrual
                                     days. The model will "discover" this because you put it
                                     there. This validates plumbing only; it is not evidence.
  Also: Bonn set E (seizure) vs sets A-D is an easy problem (EEG-only AUROC is typically ~0.99+).

ds005360 sessions files are read with load_hhs_sessions (default --hormone-format hhs).
"""
from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import detrend, welch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)

# ----------------------------------------------------------------------------- config
BONN_FS = 173.61                      # Hz, original Bonn sampling rate
SEIZURE_SET = "S"                     # Bonn folder S == set E (ictal). Others = non-seizure
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma_lo": (30, 40)}   # Bonn is band-limited to ~0.5-40 Hz

# ds005360 gives only an ESTIMATED PHASE per session (M, O, L). Fractions of the cycle below are
# ASSUMPTIONS (roughly day 2, 14, 21 of a 28-day cycle), not values from the dataset.
PHASE_FRAC = {"M": 0.05, "O": 0.50, "L": 0.75}
DEFAULT_CYCLE_LEN = 28.0

# Generic-table loader only: map YOUR column names -> internal names.
COLMAP = {
    "participant_id": "subject",
    "day": "study_day",               # integer day index within participant
    "cycle_day": "cycle_day",         # day of cycle, 1 = first day of menses
    "cycle_length": "cycle_len",      # optional; defaults to 28 if absent
    "estradiol": "e2",
    "progesterone": "p4",
}


# ----------------------------------------------------------------------------- 1. EEG loading
def load_bonn(path: str, fmt: str = "txt", label_col: str = "y", seizure_label: int = 1):
    """Return (segments: list[np.ndarray], set_ids: np.ndarray[str], is_seizure: np.ndarray[int]).

    fmt="txt": original Bonn layout, folders/files named Z*, O*, N*, F*, S* (*.txt, one value/line)
    fmt="csv": one segment per row; `label_col` marks seizure (adjust to the Kaggle file's layout).
    """
    segments, set_ids = [], []
    if fmt == "txt":
        files = sorted(glob.glob(os.path.join(path, "**", "*.txt"), recursive=True)
                       + glob.glob(os.path.join(path, "**", "*.TXT"), recursive=True))
        for f in files:
            s = os.path.basename(f)[0].upper()
            if s in "ZONFS":
                segments.append(np.loadtxt(f, dtype=float))
                set_ids.append(s)
        is_seiz = np.array([int(s == SEIZURE_SET) for s in set_ids])
    elif fmt == "csv":
        df = pd.read_csv(path)
        df = df.drop(columns=[c for c in df.columns if c.lower().startswith("unnamed")])
        y = df[label_col].to_numpy()
        X = df.drop(columns=[label_col]).select_dtypes("number").to_numpy(float)
        segments = [row for row in X]
        set_ids = [str(v) for v in y]
        is_seiz = (y == seizure_label).astype(int)
    else:
        raise ValueError("fmt must be 'txt' or 'csv'")
    if not segments:
        raise FileNotFoundError(f"No Bonn segments found under {path} (fmt={fmt})")
    return segments, np.array(set_ids), is_seiz


def build_epochs(segments, set_ids, is_seiz, fs, epoch_sec, rng):
    """30 s epochs built from WHOLE, DISJOINT segments.

    Bonn segments are 23.6 s, so a 30 s epoch needs >1 segment. Within each set we shuffle the
    segments, concatenate ceil(epoch_len/seg_len) of them and truncate. Each source segment is
    used at most once -> no two epochs share raw samples (prevents train/test leakage).
    Cost: concatenation seams (detrended below) and some unused tail samples.
    """
    n = int(round(epoch_sec * fs))
    epochs, labels, srcs, sets = [], [], [], []
    for sid in np.unique(set_ids):
        idx = rng.permutation(np.where(set_ids == sid)[0])
        i = 0
        while i < len(idx):
            buf, used = [], []
            while sum(len(b) for b in buf) < n and i < len(idx):
                buf.append(segments[idx[i]]); used.append(int(idx[i])); i += 1
            x = np.concatenate(buf)
            if len(x) < n:
                break                                    # not enough left for a full epoch
            epochs.append(x[:n]); labels.append(int(is_seiz[used[0]]))
            srcs.append(tuple(used)); sets.append(sid)
    all_src = [s for t in srcs for s in t]
    assert len(all_src) == len(set(all_src)), "segment reused across epochs"
    return np.array(epochs), np.array(labels), srcs, np.array(sets)


# ----------------------------------------------------------------------------- 2. EEG features
def epoch_features(x: np.ndarray, fs: float) -> dict:
    x = detrend(x)                                       # removes drift / seam offsets
    f, p = welch(x, fs=fs, nperseg=int(4 * fs), noverlap=int(2 * fs))   # 4 s windows, 50% overlap
    m = (f >= 0.5) & (f <= 40)
    total = trapezoid(p[m], f[m]) + 1e-20
    feats = {"log_total_power": float(np.log10(total))}
    for name, (lo, hi) in BANDS.items():                 # relative band power
        mb = (f >= lo) & (f < hi)
        feats[f"relpow_{name}"] = float(trapezoid(p[mb], f[mb]) / total)
    pn = p[m] / p[m].sum()
    feats["spectral_entropy"] = float(-(pn * np.log(pn + 1e-12)).sum() / np.log(len(pn)))
    feats["peak_freq"] = float(f[m][np.argmax(p[m])])
    feats["spectral_edge95"] = float(f[m][np.searchsorted(np.cumsum(pn), 0.95)])

    import pywt  # lazy import so the hormone/simulation code runs without PyWavelets
    # wavelet entropy: Shannon entropy of the relative energy across decomposition levels
    wav = pywt.Wavelet("db4")
    level = min(6, pywt.dwt_max_level(len(x), wav.dec_len))
    coeffs = pywt.wavedec(x, wav, level=level)
    e = np.array([np.sum(c ** 2) for c in coeffs]) + 1e-20
    pj = e / e.sum()
    feats["wavelet_entropy"] = float(-(pj * np.log(pj)).sum() / np.log(len(pj)))
    for j, v in enumerate(pj):
        feats[f"wavelet_relE_L{j}"] = float(v)
    return feats


# ----------------------------------------------------------------------------- 3. Hormone features
def inspect_hormones(path: str):
    df = pd.read_csv(path, sep=None, engine="python")
    print(df.head(10).to_string()); print("\ncolumns:", list(df.columns)); print(df.describe(include="all").T)


def load_hormones(path: str, colmap: dict = COLMAP) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python").rename(columns=colmap)
    for req in ("subject", "study_day", "cycle_day", "e2", "p4"):
        if req not in df.columns:
            raise KeyError(f"'{req}' missing after renaming; fix COLMAP. Columns: {list(df.columns)}")
    if "cycle_len" not in df.columns:
        df["cycle_len"] = 28.0
    df["cycle_len"] = df["cycle_len"].fillna(df["cycle_len"].median()).fillna(28.0)
    return df[["subject", "study_day", "cycle_day", "cycle_len", "e2", "p4"]]


def load_hhs_sessions(root: str) -> pd.DataFrame:
    """ds005360 layout: <root>/sub-XX/sub-XX_sessions.tsv with columns
    session_id, participant_id, est_cycle_phase (M/O/L), E2, P4, LH, FSH.

    - study_day = session number (ses-01 -> 1). No dates are in this file, so delta-H is the change
      between consecutive SESSIONS, not per calendar day. Check that session order is chronological
      (use scans.tsv acq_time if present) and prints a warning if phase order differs across subjects.
    - cycle_day is derived from phase via PHASE_FRAC (approximate).
    - Units: E2 looks like pg/mL and P4 like ng/mL in sub-01 (verify; README quotes ng/mL ranges).
    """
    files = sorted(glob.glob(os.path.join(root, "**", "sub-*_sessions.tsv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no sub-*_sessions.tsv under {root}")
    df = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True)
    df["subject"] = df["participant_id"]
    df["study_day"] = df["session_id"].str.extract(r"(\d+)")[0].astype(int)
    df["phase"] = df["est_cycle_phase"].str.strip().str.upper()
    unknown = set(df["phase"]) - set(PHASE_FRAC)
    if unknown:
        raise ValueError(f"unrecognised phase codes {unknown}; extend PHASE_FRAC")
    df["cycle_len"] = DEFAULT_CYCLE_LEN
    df["cycle_day"] = df["phase"].map(PHASE_FRAC) * df["cycle_len"] + 1
    df = df.rename(columns={"E2": "e2", "P4": "p4"})
    orders = df.sort_values(["subject", "study_day"]).groupby("subject")["phase"].apply("".join)
    print("session phase order per subject:", orders.value_counts().to_dict())
    return df[["subject", "study_day", "cycle_day", "cycle_len", "e2", "p4", "phase"]]


def _delta_features(h: pd.DataFrame, col: str, rel_drop: float) -> pd.DataFrame:
    """First-order difference between consecutive OBSERVED values (hormones are sparse)."""
    obs = h.loc[h[col].notna(), ["subject", "study_day", col]].copy()
    g = obs.groupby("subject")
    prev, gap = g[col].shift(1), g["study_day"].diff()
    obs[f"d_{col}"] = (obs[col] - prev) / gap                     # absolute change per day
    rel = (obs[col] - prev) / prev.where(prev != 0)               # fractional change
    obs[f"rel_d_{col}"] = rel
    obs[f"drop_{col}"] = np.where(rel.isna(), np.nan, (rel < -rel_drop).astype(float))
    return obs.drop(columns=[col])


def build_hormone_features(h: pd.DataFrame, rel_drop: float = 0.25, hold_rows: int = 3) -> pd.DataFrame:
    """Cycle -> unit circle; dH features are CAUSAL (only current and past observations)."""
    h = h.sort_values(["subject", "study_day"]).reset_index(drop=True)
    theta = 2 * np.pi * (h["cycle_day"] - 1) / h["cycle_len"]
    h["cyc_sin"], h["cyc_cos"] = np.sin(theta), np.cos(theta)     # day 1 and day 28 end up adjacent
    for col in ("e2", "p4"):
        h = h.merge(_delta_features(h, col, rel_drop), on=["subject", "study_day"], how="left")
    h["drop_both"] = h["drop_e2"] * h["drop_p4"]
    hold = ["e2", "p4", "d_e2", "d_p4", "rel_d_e2", "rel_d_p4", "drop_e2", "drop_p4", "drop_both"]
    h[hold] = h.groupby("subject")[hold].ffill(limit=hold_rows)   # carry forward; NaN left for GBDT
    return h


HORMONE_FEATS = ["cyc_sin", "cyc_cos", "e2", "p4", "d_e2", "d_p4",
                 "rel_d_e2", "rel_d_p4", "drop_e2", "drop_p4", "drop_both"]


# ----------------------------------------------------------------------------- 4. Pairing (synthetic)
def pair_eeg_with_hormones(y: np.ndarray, hform: pd.DataFrame, pairing: str,
                           rng, peri_days: int = 3, peri_weight: float = 0.8) -> pd.DataFrame:
    """Assign each EEG epoch a (subject, hormone-row, time). See module WARNING."""
    if pairing not in ("null", "simulated_catamenial"):
        raise ValueError(pairing)
    subjects = hform["subject"].unique()
    by_subj = {s: hform[hform["subject"] == s] for s in subjects}
    picked = []
    for lab in y:
        hs = by_subj[rng.choice(subjects)]
        pool = hs
        if pairing == "simulated_catamenial" and lab == 1 and rng.random() < peri_weight:
            peri = hs[(hs["cycle_day"] <= peri_days) | (hs["cycle_day"] > hs["cycle_len"] - peri_days)]
            pool = peri if len(peri) else hs
        picked.append(pool.index[rng.integers(len(pool))])
    out = hform.loc[picked].reset_index(drop=True)
    out["time"] = out["study_day"].to_numpy(float) + rng.random(len(out))   # intra-day order
    return out


# ----------------------------------------------------------------------------- 5. Model
def chronological_split(df: pd.DataFrame, frac: float = 0.8):
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    k = int(len(df) * frac)
    return df.iloc[:k].copy(), df.iloc[k:].copy()


def make_gbdt(seed: int):
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=10,
        l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=seed)


def pick_threshold(y_val, p_val) -> float:
    if y_val.sum() == 0 or y_val.sum() == len(y_val):
        return 0.5
    pr, rc, th = precision_recall_curve(y_val, p_val)
    f1 = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)
    return float(th[np.argmax(f1)])


def evaluate(train: pd.DataFrame, test: pd.DataFrame, feats: list[str], seed: int, importance=False):
    # threshold tuned on the LAST 20% of train (chronological), then refit on all of train
    tr_fit, tr_val = chronological_split(train, 0.8)
    m0 = make_gbdt(seed).fit(tr_fit[feats], tr_fit["y"])
    thr = pick_threshold(tr_val["y"].to_numpy(), m0.predict_proba(tr_val[feats])[:, 1])
    model = make_gbdt(seed).fit(train[feats], train["y"])
    p = model.predict_proba(test[feats])[:, 1]
    yhat = (p >= thr).astype(int)
    yt = test["y"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
    res = {"n_train": len(train), "n_test": len(test), "test_seizure_frac": float(yt.mean()),
           "auroc": float(roc_auc_score(yt, p)) if 0 < yt.sum() < len(yt) else float("nan"),
           "avg_precision": float(average_precision_score(yt, p)) if yt.sum() else float("nan"),
           "threshold": thr, "f1": float(f1_score(yt, yhat, zero_division=0)),
           "sensitivity": float(tp / max(tp + fn, 1)), "specificity": float(tn / max(tn + fp, 1)),
           "confusion[tn,fp,fn,tp]": [int(tn), int(fp), int(fn), int(tp)]}
    if importance and 0 < yt.sum() < len(yt):
        pi = permutation_importance(model, test[feats], yt, scoring="roc_auc",
                                    n_repeats=10, random_state=seed)
        res["perm_importance_top"] = dict(sorted(zip(feats, pi.importances_mean.round(4)),
                                                 key=lambda kv: -kv[1])[:10])

    return res, yt, p

def plot_pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray, float]], out_png: str, title: str):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    baseline = None
    for name, (yt, p, ap) in curves.items():
        if yt.sum() == 0:
            continue
        baseline = float(yt.mean())
        prec, rec, _ = precision_recall_curve(yt, p)
        ax.step(rec, prec, where="post", linewidth=2, label=f"{name} (PR AUC = {ap:.3f})")

    if baseline is not None:
        ax.axhline(baseline, linestyle="--", color="gray", linewidth=1,
                   label=f"No-skill baseline ({baseline:.3f})")

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bonn", help="Bonn folder (txt) or CSV file")
    ap.add_argument("--bonn-format", default="txt", choices=["txt", "csv"])
    ap.add_argument("--fs", type=float, default=BONN_FS, help="sampling rate of the loaded EEG")
    ap.add_argument("--hormones", help="ds005360 root folder (hhs) or a hormone table (table)")
    ap.add_argument("--hormone-format", default="hhs", choices=["hhs", "table"])
    ap.add_argument("--inspect-hormones", action="store_true")
    ap.add_argument("--epoch-sec", type=float, default=30.0)
    ap.add_argument("--pairing", default="null", choices=["null", "simulated_catamenial"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    if a.inspect_hormones:
        if a.hormone_format == "hhs":
            return print(build_hormone_features(load_hhs_sessions(a.hormones)).to_string())
        return inspect_hormones(a.hormones)
    rng = np.random.default_rng(a.seed)

    segs, set_ids, is_seiz = load_bonn(a.bonn, a.bonn_format)
    X, y, srcs, sets = build_epochs(segs, set_ids, is_seiz, a.fs, a.epoch_sec, rng)
    print(f"{len(X)} epochs of {a.epoch_sec}s  (seizure fraction {y.mean():.2f})")
    eeg = pd.DataFrame([epoch_features(x, a.fs) for x in X])
    eeg_feats = list(eeg.columns)

    raw_h = load_hhs_sessions(a.hormones) if a.hormone_format == "hhs" else load_hormones(a.hormones)
    hform = build_hormone_features(raw_h)
    paired = pair_eeg_with_hormones(y, hform, a.pairing, rng)
    df = pd.concat([eeg, paired[HORMONE_FEATS + ["time", "subject"]]], axis=1)
    df["y"] = y


    train, test = chronological_split(df, 0.8)
    results = {"pairing": a.pairing, "epoch_sec": a.epoch_sec}
    pr_curves = {}
    for name, feats in {"eeg_only": eeg_feats, "hormone_only": HORMONE_FEATS,
                        "eeg_plus_hormone": eeg_feats + HORMONE_FEATS}.items():
        r, yt, p = evaluate(train, test, feats, a.seed, importance=(name == "eeg_plus_hormone"))
        results[name] = r
        pr_curves[name] = (yt, p, r["avg_precision"])
        print(f"{name:18s} AUROC={r['auroc']:.3f}  AP={r['avg_precision']:.3f}  "
              f"F1={r['f1']:.3f}  sens={r['sensitivity']:.3f}  spec={r['specificity']:.3f}")

    json.dump(results, open(a.out, "w"), indent=2)
    df.to_csv(os.path.splitext(a.out)[0] + "_features.csv", index=False)
    plot_pr_curves(pr_curves, os.path.splitext(a.out)[0] + "_pr_curve.png",
                   title=f"Precision-Recall Curve (pairing={a.pairing})")


if __name__ == "__main__":
    main()
