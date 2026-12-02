"""Arousal: log-transforming skewed features and robust spread statistics (ridge, SVR, nested CV).

Base: the 195 per-row columns of songs 1001-2000 (delta means excluded), t = 0 row dropped.
Sets (statistics per column, computed over each song's rows):
  A   mean, std, p10, p50, p90             reference (best so far)
  B1  mean, MAD, p10, p50, p90             MAD = median absolute deviation from the median
  B2  mean, IQR, p10, p50, p90             IQR = p75 - p25
  B3  mean, p10, p50, p90                  no spread statistic beyond the percentiles
  C1  A on log-transformed skewed columns
  C2  B1 on log-transformed skewed columns
Log transform (C sets), decided inside each outer training fold, labels never used:
  a column is transformed if |skewness| of its pooled training-song rows > SKEW_THRESHOLD;
  x -> sign(x) * log(1 + |x| / s), s = median |x| over the training-song rows.
Models: ridge and SVR exactly as in evaluate_rich.py (inner 5-fold grid search on training songs only).
Outer: KFold(5, shuffle, random_state=seed), seeds 0 1 2; pooled out-of-fold predictions -> RMSE, R2, r.
Output: data/log_robust_arousal.csv
Usage: python3 evaluate_log_robust.py [seed ...]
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
from evaluate_rich import models
from make_distribution_figures import load

SKEW_THRESHOLD = 2.0
SETS = {
    "A  mean,std,p10,p50,p90": (["mean", "std", "p10", "p50", "p90"], False),
    "B1 mean,MAD,p10,p50,p90": (["mean", "mad", "p10", "p50", "p90"], False),
    "B2 mean,IQR,p10,p50,p90": (["mean", "iqr", "p10", "p50", "p90"], False),
    "B3 mean,p10,p50,p90": (["mean", "p10", "p50", "p90"], False),
    "C1 log + A": (["mean", "std", "p10", "p50", "p90"], True),
    "C2 log + B1": (["mean", "mad", "p10", "p50", "p90"], True),
}
OUT_CSV = os.path.join(ROOT, "data", "log_robust_arousal.csv")


def song_stats(F):
    """F: (rows, cols) -> dict stat -> (cols,)"""
    p10, p25, p50, p75, p90 = np.percentile(F, [10, 25, 50, 75, 90], axis=0)
    return {"mean": F.mean(0), "std": F.std(0), "p10": p10, "p50": p50, "p90": p90,
            "iqr": p75 - p25, "mad": np.median(np.abs(F - p50), axis=0)}


def stat_matrix(frames):
    per_song = [song_stats(F) for F in frames]
    return {k: np.array([s[k] for s in per_song]) for k in per_song[0]}


def build(stats_raw, stats_log, names, log_mask):
    """Concatenate the chosen statistics; logged columns come from stats_log where log_mask."""
    blocks = []
    for st in names:
        M = stats_raw[st].copy()
        if stats_log is not None:
            M[:, log_mask] = stats_log[st]
        blocks.append(M)
    return np.hstack(blocks)


def scores(y, p):
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return rmse, r2, float(np.corrcoef(y, p)[0, 1])


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    names, frames, y = load()
    keep = [i for i, n in enumerate(names) if not is_delta_mean(n)]
    frames = [F[:, keep] for F in frames]
    print(f"{len(y)} songs, {len(keep)} columns, outer seeds {seeds}", flush=True)
    raw = stat_matrix(frames)

    results = []  # (set, model, seed, rmse, r2, r, n_logged)
    for seed in seeds:
        preds = {(s, m): np.empty(len(y)) for s in SETS for m in ("ridge", "SVR")}
        n_logged = []
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
            t0 = time.time()
            pooled = np.concatenate([frames[i] for i in tr])
            mask = np.abs(skew(pooled, axis=0)) > SKEW_THRESHOLD
            scale = np.median(np.abs(pooled[:, mask]), axis=0)
            scale[scale == 0] = 1e-12
            n_logged.append(int(mask.sum()))
            logged = stat_matrix([np.sign(F[:, mask]) * np.log1p(np.abs(F[:, mask]) / scale) for F in frames])
            for set_name, (stat_names, use_log) in SETS.items():
                X = build(raw, logged if use_log else None, stat_names, mask)
                for model_name, model in models().items():
                    m = clone(model).fit(X[tr], y[tr])
                    preds[(set_name, model_name)][te] = m.predict(X[te])
            print(f"  seed {seed} fold {fold}: {mask.sum()} of {len(keep)} columns logged  ({time.time() - t0:.0f} s)", flush=True)
        for (set_name, model_name), p in preds.items():
            results.append((set_name, model_name, seed, *scores(y, p), float(np.mean(n_logged))))

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "model", "seed", "rmse", "r2", "r", "mean_columns_logged"])
        w.writerows(results)

    print(f"\nArousal, mean over seeds {seeds} (RMSE range in brackets)")
    print(f"  {'set':26s} {'inputs':>6s} {'model':6s} {'RMSE':>20s} {'R2':>6s} {'r':>6s}")
    for set_name, (stat_names, _) in SETS.items():
        for model_name in ("ridge", "SVR"):
            rs = np.array([r[3:6] for r in results if r[0] == set_name and r[1] == model_name])
            print(f"  {set_name:26s} {len(stat_names) * len(keep):6d} {model_name:6s} "
                  f"{rs[:, 0].mean():.3f} ({rs[:, 0].min():.3f}-{rs[:, 0].max():.3f}) "
                  f"{rs[:, 1].mean():6.3f} {rs[:, 2].mean():6.3f}")
    print("wrote data/log_robust_arousal.csv")


if __name__ == "__main__":
    main()
