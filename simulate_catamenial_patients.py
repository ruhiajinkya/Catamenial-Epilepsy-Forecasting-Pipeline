"""
simulate_catamenial_patients.py

Simulated patients with daily hormone curves, seizure diaries and a seizure-FORECASTING evaluation,
built to validate the forecasting code before real seizure data are available.

Hormones
  Per-phase log-normal levels (menses M / ovulation O / luteal L) with a person random effect
  (between-person spread, sigma_u) and a cycle-to-cycle residual (sigma_e). Levels are fitted from
  ds005360 session files when >= MIN_SUBJECTS participants are available (--hhs-root). With fewer,
  a PLACEHOLDER is used: means anchored on sub-01 and ASSUMED sigmas (NOT real spread).
  Daily curves: monotone (PCHIP) interpolation of log-levels between per-cycle phase anchors.
  Cycle shape is an assumption: ovulation at cycle_day = len-13, mid-luteal at len-6.

Seizures  (this is the planted ground truth - results show RECOVERABILITY, not evidence)
  C1   perimenstrual: risk follows the 3-day fall in progesterone
  C2   periovulatory: risk follows the 3-day rise in estradiol
  none control: no hormone effect
  Daily Bernoulli with a per-patient base rate, pattern amplitude, and short-term clustering.
  (Herzog's C3 anovulatory pattern is not modelled.)

Leakage controls
  - cycle_len given to models is the running mean of PREVIOUS completed cycles (true length of the
    current cycle is only known at the next menses and is never a feature)
  - hormone features are causal; true (latent) hormones are never features
  - per-patient chronological split with an embargo of `horizon` days (labels look ahead)
"""
from __future__ import annotations

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import average_precision_score, roc_auc_score

import catamenial_seizure_pipeline as P

PHASES = ["M", "O", "L"]
MIN_SUBJECTS = 8
N_BINS = 8
# sub-01 anchor (units as in the file: E2 looks like pg/mL, P4 like ng/mL)
SUB01 = {"e2": {"O": 290.0, "L": 130.0, "M": 18.0}, "p4": {"O": 0.46, "L": 11.0, "M": 0.11}}


# ----------------------------------------------------------------------------- hormone distribution
def _fit_one(df: pd.DataFrame, col: str):
    L = np.log(df[col].clip(lower=1e-3))
    mu = L.groupby(df["phase"]).mean()
    c = L - df["phase"].map(mu)
    g = c.groupby(df["subject"])
    cnt = g.count()
    sigma_e2 = float(g.var(ddof=1)[cnt >= 2].mean())                       # within-person (cycle/session)
    sigma_u2 = max(float(g.mean().var(ddof=1)) - sigma_e2 / float(cnt.mean()), 0.0)  # between-person
    return {p: float(mu[p]) for p in PHASES}, float(np.sqrt(sigma_u2)), float(np.sqrt(sigma_e2))


def fit_phase_distributions(sessions: pd.DataFrame | None, assumed_sigma: float = 0.35) -> dict:
    """sessions: output of P.load_hhs_sessions (needs subject, phase, e2, p4)."""
    if sessions is not None and sessions["subject"].nunique() >= MIN_SUBJECTS:
        out = {"mu": {}, "sigma_u": {}, "sigma_e": {},
               "source": f"fitted from {sessions['subject'].nunique()} participants"}
        for h in ("e2", "p4"):
            out["mu"][h], out["sigma_u"][h], out["sigma_e"][h] = _fit_one(sessions, h)
        return out
    n = 0 if sessions is None else sessions["subject"].nunique()
    print(f"WARNING: only {n} participant(s) available -> using PLACEHOLDER spreads "
          f"(sigma_u = sigma_e = {assumed_sigma}, log-scale, ASSUMED). Re-run with --hhs-root pointing "
          f"at the full ds005360 folder to use the real between-person spread.")
    return {"mu": {h: {p: float(np.log(SUB01[h][p])) for p in PHASES} for h in ("e2", "p4")},
            "sigma_u": {"e2": assumed_sigma, "p4": assumed_sigma},
            "sigma_e": {"e2": assumed_sigma, "p4": assumed_sigma},
            "source": "PLACEHOLDER (sub-01 means, assumed sigmas)"}


# ----------------------------------------------------------------------------- one patient
def _phase_bin(cycle_day, cycle_len):
    return np.minimum((np.asarray(cycle_day) / np.asarray(cycle_len) * N_BINS).astype(int), N_BINS - 1)


def simulate_patient(rng, dist, pid, pattern, n_cycles, horizon, measure_every,
                     len_mean=28.0, len_sd=2.5, meas_sigma=0.10, base_rate=0.05, cluster_boost=1.5):
    tot = n_cycles + 2                                                  # one extra cycle at each end
    lens = np.clip(np.round(rng.normal(len_mean, len_sd, tot)), 21, 40).astype(int)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    u = {h: rng.normal(0, dist["sigma_u"][h]) for h in ("e2", "p4")}   # between-person effect

    ax, ay = [], {"e2": [], "p4": []}
    for k in range(tot):
        idx = [starts[k] + 1, starts[k] + lens[k] - 14, starts[k] + lens[k] - 7]   # M, O, L anchors
        for ph, i in zip(PHASES, idx):
            ax.append(i)
            for h in ("e2", "p4"):
                ay[h].append(dist["mu"][h][ph] + u[h] + rng.normal(0, dist["sigma_e"][h]))
    n_all = int(lens.sum())
    t = np.arange(n_all)
    logs = {h: PchipInterpolator(ax, ay[h], extrapolate=True)(t) for h in ("e2", "p4")}

    def lag(a, k=3):
        return np.concatenate([np.full(k, a[0]), a[:-k]])
    if pattern == "C1":
        w = np.maximum(0.0, lag(logs["p4"]) - logs["p4"])               # progesterone withdrawal
    elif pattern == "C2":
        w = np.maximum(0.0, logs["e2"] - lag(logs["e2"]))               # estradiol surge
    else:
        w = np.zeros(n_all)
    s = np.clip(w / (np.quantile(w, 0.95) + 1e-9), 0, 1) if w.any() else w
    A = rng.uniform(3, 8) if pattern != "none" else 0.0
    lam0 = rng.lognormal(np.log(base_rate), 0.35)

    cut0, cut1 = int(lens[0]), int(lens[:-1].sum())                      # visible days = cycles 1..n_cycles
    cycle_of = np.repeat(np.arange(tot), lens)
    cday = t - starts[cycle_of] + 1
    seiz = np.zeros(n_all, int)
    for d in range(n_all):
        boost = 1.0 + cluster_boost * (seiz[max(d - 2, 0):d].sum() > 0)
        seiz[d] = rng.random() < 1 - np.exp(-lam0 * (1 + A * s[d]) * boost)

    vis = slice(cut0, cut1)
    n = cut1 - cut0
    vis_lens = lens[1:-1]
    est_by_cycle = np.array([28.0] + [vis_lens[:j].mean() for j in range(1, len(vis_lens))])
    cyc_vis = cycle_of[vis] - 1
    df = pd.DataFrame({
        "subject": pid, "study_day": np.arange(n), "pattern": pattern,
        "cycle_day": cday[vis], "cycle_len": est_by_cycle[cyc_vis],
        "true_e2": np.exp(logs["e2"][vis]), "true_p4": np.exp(logs["p4"][vis]),   # diagnostics only
        "seizure": seiz[vis]})
    off = rng.integers(measure_every)
    meas = (np.arange(n) % measure_every) == off
    for h in ("e2", "p4"):
        obs = df[f"true_{h}"] * np.exp(rng.normal(0, meas_sigma, n))
        df[h] = np.where(meas, obs, np.nan)

    sz = df["seizure"].to_numpy()
    last, since = -10**9, np.zeros(n)
    for d in range(n):
        since[d] = min(d - last, 60) if last > -10**8 else 60
        if sz[d]:
            last = d
    df["days_since_last"] = since
    cs = np.concatenate([[0], np.cumsum(sz)])
    df["n_7d"] = [cs[d + 1] - cs[max(d - 6, 0)] for d in range(n)]
    df["n_30d"] = [cs[d + 1] - cs[max(d - 29, 0)] for d in range(n)]
    df["seizure_today"] = sz

    b_today = _phase_bin(df["cycle_day"], df["cycle_len"])
    b_next = _phase_bin(df["cycle_day"] + 1, df["cycle_len"])
    cnt, days, rate = np.zeros(N_BINS), np.zeros(N_BINS), np.zeros(n)
    for d in range(n):                                                   # causal per-patient phase rate
        rate[d] = (cnt[b_next[d]] + 0.25) / (days[b_next[d]] + 5.0)
        cnt[b_today[d]] += sz[d]; days[b_today[d]] += 1
    df["pt_phase_rate"] = rate

    fut = np.array([sz[d + 1:d + 1 + horizon].max() if d + horizon < n else np.nan for d in range(n)])
    df["y"] = fut
    return df.dropna(subset=["y"]).assign(y=lambda x: x["y"].astype(int))


def simulate_cohort(dist, n_patients, n_cycles, horizon, measure_every, len_sd, seed):
    rng = np.random.default_rng(seed)
    pats = (["C1", "C2", "none"] * n_patients)[:n_patients]
    frames = [simulate_patient(rng, dist, f"sim-{i:03d}", pat, n_cycles, horizon, measure_every, len_sd=len_sd)
              for i, pat in enumerate(pats)]
    df = pd.concat(frames, ignore_index=True)
    hf = P.build_hormone_features(df, hold_rows=measure_every)           # cycle circle + dH on OBSERVED values
    keep = ["subject", "study_day"] + [c for c in hf.columns if c not in df.columns]
    return df.merge(hf[keep], on=["subject", "study_day"], how="left")


# ----------------------------------------------------------------------------- forecasting evaluation
def split(df, frac=0.8, embargo=0):
    tr, te = [], []
    for _, g in df.sort_values(["subject", "study_day"]).groupby("subject"):
        k = int(len(g) * frac)
        tr.append(g.iloc[:max(k - embargo, 1)]); te.append(g.iloc[k:])
    return pd.concat(tr), pd.concat(te)


def event_sensitivity(test, flagged, horizon):
    caught = total = 0
    for _, g in test.assign(flag=flagged).groupby("subject"):
        g = g.sort_values("study_day")
        sz, fl = g["seizure_today"].to_numpy(), g["flag"].to_numpy()
        for j in np.where(sz == 1)[0]:
            total += 1
            caught += bool(fl[max(0, j - horizon):j].any())
    return caught / max(total, 1), total


HIST = ["seizure_today", "days_since_last", "n_7d", "n_30d"]
CYC = ["cyc_sin", "cyc_cos"]
HORM = [f for f in P.HORMONE_FEATS if f not in CYC]
VARIANTS = {
    "history_only": HIST,
    "cycle_only": CYC,
    "history+cycle": HIST + CYC,
    "history+cycle+patient_phase_rate": HIST + CYC + ["pt_phase_rate"],
    "history+cycle+hormones": HIST + CYC + HORM,
    "all": HIST + CYC + HORM + ["pt_phase_rate"],
}


def run_eval(df, horizon, warn_frac, seed):
    train, test = split(df, 0.8, embargo=horizon)
    trf, val = split(train, 0.8, embargo=horizon)
    rows = []
    pr_curves = {}
    yt = test["y"].to_numpy()
    for name, feats in VARIANTS.items():
        m = P.make_gbdt(seed).fit(trf[feats], trf["y"])
        pv, pt = m.predict_proba(val[feats])[:, 1], m.predict_proba(test[feats])[:, 1]
        thr = np.quantile(pv, 1 - warn_frac)                              # time-in-warning set on validation
        flag = pt >= thr
        sens, n_ev = event_sensitivity(test, flag, horizon)
        ap = average_precision_score(yt, pt)
        pr_curves[name] = (yt, pt, float(ap))
        r = {"variant": name, "auroc": roc_auc_score(yt, pt), "avg_precision": ap,
             f"event_sens@{int(warn_frac*100)}%warn": sens, "actual_time_in_warning": float(flag.mean())}
        for pat in ("C1", "C2", "none"):
            mk = (test["pattern"] == pat).to_numpy()
            r[f"auroc_{pat}"] = roc_auc_score(yt[mk], pt[mk]) if 0 < yt[mk].sum() < mk.sum() else np.nan
        rows.append(r)
    res = pd.DataFrame(rows)
    info = {"n_train": len(train), "n_test": len(test), "test_event_days": n_ev,
            "test_positive_rate": float(yt.mean())}
    return res, info, pr_curves

def plot_forecast_pr(pr_curves: dict, res: pd.DataFrame, baseline: float, out_png: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Precision-Recall Curves
    for name, (yt, pt, ap) in pr_curves.items():
        prec, rec, _ = precision_recall_curve(yt, pt)
        ax1.step(rec, prec, where="post", linewidth=1.8, label=f"{name} ({ap:.3f})")
    ax1.axhline(baseline, linestyle="--", color="gray", linewidth=1,
                label=f"Baseline ({baseline:.3f})")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_title("Forecasting Precision-Recall Curves")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8.5)

    # Right: PR AUC (Average Precision) Comparison Bar Chart
    res_sorted = res.sort_values("avg_precision", ascending=True)
    bars = ax2.barh(res_sorted["variant"], res_sorted["avg_precision"], color="#3b7ea1")
    ax2.axvline(baseline, linestyle="--", color="gray", linewidth=1,
                label=f"Baseline ({baseline:.3f})")
    ax2.set_xlim(0.0, min(1.0, max(res_sorted["avg_precision"].max() * 1.2, baseline * 1.5)))
    ax2.set_xlabel("PR AUC (Average Precision)")
    ax2.set_title("PR AUC by Feature Set")
    ax2.grid(True, axis="x", alpha=0.3)
    for bar, val in zip(bars, res_sorted["avg_precision"]):
        ax2.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                 va="center", fontsize=9)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hhs-root", help="full ds005360 folder (to fit the real between-person spread)")
    ap.add_argument("--n-patients", type=int, default=60)
    ap.add_argument("--n-cycles", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=2, help="forecast window, days")
    ap.add_argument("--measure-every", type=int, default=7, help="days between hormone measurements")
    ap.add_argument("--cycle-len-sd", type=float, default=2.5, help="cycle irregularity (days)")
    ap.add_argument("--warn-frac", type=float, default=0.25, help="target share of days in warning")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="sim_out")
    a = ap.parse_args()

    sessions = P.load_hhs_sessions(a.hhs_root) if a.hhs_root else None
    dist = fit_phase_distributions(sessions)
    print("hormone model:", dist["source"])
    print("  sigma_u (between-person):", {k: round(v, 3) for k, v in dist["sigma_u"].items()},
          " sigma_e (cycle-to-cycle):", {k: round(v, 3) for k, v in dist["sigma_e"].items()})

    df = simulate_cohort(dist, a.n_patients, a.n_cycles, a.horizon, a.measure_every, a.cycle_len_sd, a.seed)
    print(f"{df['subject'].nunique()} patients, {len(df)} patient-days, "
          f"seizure-day rate {df['seizure_today'].mean():.3f}, forecast-positive rate {df['y'].mean():.3f}")
    

    res, info, pr_curves = run_eval(df, a.horizon, a.warn_frac, a.seed)
    print(info)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))

    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(os.path.join(a.out_dir, "simulated_patient_days.csv"), index=False)
    res.to_csv(os.path.join(a.out_dir, "forecast_results.csv"), index=False)
    json.dump({"hormone_model": dist, "eval": info}, open(os.path.join(a.out_dir, "run_info.json"), "w"), indent=2)
    plot_forecast_pr(pr_curves, res, info["test_positive_rate"],
                     os.path.join(a.out_dir, "pr_auc_evaluation.png"))

if __name__ == "__main__":
    main()
