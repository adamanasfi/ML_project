"""Arousal: which skewness should decide the log transform? (ridge, SVR, nested CV)

All sets use mean, std, p10, p50, p90 of the 195 columns (delta means excluded) = 975 inputs.
Everything below is decided inside each outer training fold, from training songs only, without labels.
  A   no log (reference)
  P   rows logged where |skewness of the pooled training rows| > 2       (the rule of evaluate_log_robust.py)
  W   rows logged where |median over training songs of within-song skewness| > 1
  Bw  rows logged where |skewness of the training songs' means| > 1      (between-song)
  S   no row transform; each song-level summary (statistic, column) whose skewness across the training
      songs is > 1 in absolute value is itself log-transformed after summarising
Row transform: x -> sign(x) * log(1 + |x| / s), s = median |x| over the training rows.
Summary transform (S): v -> sign(v) * log(1 + |v| / s), s = median |v| over the training songs.
Output: data/skew_rules_arousal.csv
Usage: python3 evaluate_skew_rules.py [seed ...]
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.stats import skew
from sklearn.base import clone
from sklearn.model_selection import KFold

from evaluate_baseline import ROOT, is_delta_mean
from evaluate_log_robust import build, scores, stat_matrix
from evaluate_rich import models
from make_distribution_figures import load

STATS = ["mean", "std", "p10", "p50", "p90"]
SETS = ["A", "P", "W", "Bw", "S"]
OUT_CSV = os.path.join(ROOT, "data", "skew_rules_arousal.csv")


def signed_log(x, scale):
    scale = np.where(scale == 0, 1e-12, scale)
    return np.sign(x) * np.log1p(np.abs(x) / scale)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    names, frames, y = load()
    keep = [i for i, n in enumerate(names) if not is_delta_mean(n)]
    frames = [F[:, keep] for F in frames]
    n_col = len(keep)
    print(f"{len(y)} songs, {n_col} columns, outer seeds {seeds}", flush=True)
    raw = stat_matrix(frames)
    with np.errstate(all="ignore"):
        within = np.array([skew(F, axis=0) for F in frames])  # (songs, cols); nan for constant columns

    results, counts = [], {k: [] for k in ("P", "W", "Bw", "S", "P&W", "P&Bw")}
    for seed in seeds:
        preds = {(s, m): np.empty(len(y)) for s in SETS for m in ("ridge", "SVR")}
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
            t0 = time.time()
            pooled = np.concatenate([frames[i] for i in tr])
            scale_rows = np.median(np.abs(pooled), axis=0)
            masks = {
                "P": np.abs(skew(pooled, axis=0)) > 2,
                "W": np.abs(np.nanmedian(within[tr], axis=0)) > 1,
                "Bw": np.abs(skew(raw["mean"][tr], axis=0)) > 1,
            }
            X = {"A": build(raw, None, STATS, None)}
            for key, mask in masks.items():
                logged = stat_matrix([signed_log(F[:, mask], scale_rows[mask]) for F in frames])
                X[key] = build(raw, logged, STATS, mask)
            XA = X["A"]
            s_mask = np.abs(skew(XA[tr], axis=0)) > 1
            XS = XA.copy()
            XS[:, s_mask] = signed_log(XA[:, s_mask], np.median(np.abs(XA[tr][:, s_mask]), axis=0))
            X["S"] = XS
            counts["P"].append(masks["P"].sum()); counts["W"].append(masks["W"].sum())
            counts["Bw"].append(masks["Bw"].sum()); counts["S"].append(s_mask.sum())
            counts["P&W"].append((masks["P"] & masks["W"]).sum()); counts["P&Bw"].append((masks["P"] & masks["Bw"]).sum())
            for set_name in SETS:
                for model_name, model in models().items():
                    m = clone(model).fit(X[set_name][tr], y[tr])
                    preds[(set_name, model_name)][te] = m.predict(X[set_name][te])
            print(f"  seed {seed} fold {fold}: logged columns P {masks['P'].sum()}, W {masks['W'].sum()}, "
                  f"Bw {masks['Bw'].sum()} (of {n_col}); S logs {s_mask.sum()} of {XA.shape[1]} summaries"
                  f"  ({time.time() - t0:.0f} s)", flush=True)
        for (set_name, model_name), p in preds.items():
            results.append((set_name, model_name, seed, *scores(y, p)))

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "model", "seed", "rmse", "r2", "r"])
        w.writerows(results)

    print(f"\nMean number logged per fold: " + ", ".join(f"{k} {np.mean(v):.0f}" for k, v in counts.items()))
    print(f"\nArousal, mean over seeds {seeds}; dRMSE = change vs A per seed")
    print(f"  {'set':4s} {'model':6s} {'RMSE':>6s} {'R2':>6s} {'r':>6s}   dRMSE per seed")
    for set_name in SETS:
        for model_name in ("ridge", "SVR"):
            rs = np.array([r[3:6] for r in results if r[0] == set_name and r[1] == model_name])
            ref = np.array([r[3] for r in results if r[0] == "A" and r[1] == model_name])
            d = ", ".join(f"{v:+.3f}" for v in rs[:, 0] - ref)
            print(f"  {set_name:4s} {model_name:6s} {rs[:, 0].mean():6.3f} {rs[:, 1].mean():6.3f} {rs[:, 2].mean():6.3f}   {d}")
    print("wrote data/skew_rules_arousal.csv")


if __name__ == "__main__":
    main()
