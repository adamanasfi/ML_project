"""PCA after averaging: song-level PCA on the per-song feature means.

Pipeline per outer fold (fitted on the training songs only):
  standardise the song means -> PCA keeping 90 / 95 / 99 % of variance -> ridge or SVR
(The models standardise their inputs again, as in evaluate_pca.py, so the setups match.)

Inputs: all 260 means, and 195 (delta means excluded), from data/baseline_mean_features.csv.
Outer folds: KFold(5, shuffle, random_state=seed). Inner: hyperparameter search on training songs.
Usage: python3 evaluate_pca_after_mean.py [seed ...]   (default: 0 1 2)
"""
import collections
import csv
import sys

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_baseline import DATA, TARGETS, is_delta_mean
from evaluate_rich import describe, models

THRESHOLDS = [0.90, 0.95, 0.99]


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:-2]
    data = np.array(rows[1:], dtype=float)
    X_all, y = data[:, 1:-2], data[:, -2:]
    input_sets = {
        "260": list(range(len(names))),
        "195": [i for i, n in enumerate(names) if not is_delta_mean(n)],
    }

    print(f"{len(y)} songs, PCA on song means (fitted on training songs only), nested 5x5 CV, seeds {seeds}")
    for j, target in enumerate(TARGETS):
        print(f"\n== {target}")
        print(f"   {'input':5s} {'var':>4s} {'k (per fold)':>13s} {'model':6s} "
              f"{'R2 mean (range)':>20s} {'RMSE':>6s} {'r':>6s}   most chosen settings")
        for in_name, cols in input_sets.items():
            X = X_all[:, cols]
            for th in THRESHOLDS:
                for model_name, model in models().items():
                    r2s, rmses, rs, ks, chosen = [], [], [], [], collections.Counter()
                    for seed in seeds:
                        pred = np.empty(len(y))
                        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
                            pipe = Pipeline([
                                ("scale", StandardScaler()),
                                ("pca", PCA(n_components=th, svd_solver="full")),
                                ("model", clone(model)),
                            ]).fit(X[tr], y[tr, j])
                            pred[te] = pipe.predict(X[te])
                            ks.append(pipe.named_steps["pca"].n_components_)
                            chosen[describe(pipe.named_steps["model"])] += 1
                        err = y[:, j] - pred
                        r2s.append(1 - (err ** 2).sum() / ((y[:, j] - y[:, j].mean()) ** 2).sum())
                        rmses.append(np.sqrt((err ** 2).mean()))
                        rs.append(np.corrcoef(pred, y[:, j])[0, 1])
                    print(f"   {in_name:5s} {int(th * 100):3d}% {min(ks):5d}-{max(ks):<7d} {model_name:6s} "
                          f"{np.mean(r2s):6.3f} ({min(r2s):.3f}-{max(r2s):.3f}) {np.mean(rmses):6.3f} "
                          f"{np.mean(rs):6.3f}   {chosen.most_common(1)[0][0]}", flush=True)


if __name__ == "__main__":
    main()
