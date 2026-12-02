"""Arousal with a multilayer perceptron on the best feature set (nested CV, RMSE).

Inputs: 195 columns (delta means excluded) x (mean, std, p10, p50, p90) = 975, from data/rich_features.csv.
Model:  StandardScaler -> MLPRegressor (ReLU, Adam, early stopping on 10% of the training songs).
Inner:  5-fold GridSearchCV over hidden layers and the L2 penalty alpha, scored by RMSE.
Outer:  KFold(5, shuffle, random_state=seed) for seeds 0, 1, 2 -- the same folds as every other script;
        out-of-fold predictions for all 1,000 songs are pooled, then RMSE / R2 / r are computed.
Output: data/mlp_arousal.csv (one row per seed) and a summary printed to the terminal.
Usage:  python3 evaluate_mlp.py [seed ...]   (default: 0 1 2)
"""
import collections
import csv
import os
import sys
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_baseline import ROOT, is_delta_mean
from evaluate_rich import DATA

STATS = {"mean", "std", "p10", "p50", "p90"}
# alpha=30 was chosen in 15/15 outer folds. A wider check (hidden (128, 64), (256, 128) x alpha 30-3000,
# stopped after 4 folds) chose alpha=30 every time as well, so the optimum lies between 10 and 100.
GRID = {
    "mlpregressor__hidden_layer_sizes": [(64,), (128,), (256,), (128, 64)],
    "mlpregressor__alpha": [0.01, 0.1, 1.0, 10.0, 30.0],
}
SVR_REFERENCE = {"RMSE": 0.629, "R2": 0.767, "r": 0.876}  # SVR on the same 975 inputs, seeds 0-2
OUT_CSV = os.path.join(ROOT, "data", "mlp_arousal.csv")


def load():
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:-2]
    data = np.array(rows[1:], dtype=float)
    keep = [i for i, n in enumerate(names)
            if n.split("__")[1] in STATS and not is_delta_mean(n.split("__")[0])]
    return data[:, 1:-2][:, keep], data[:, -1]  # arousal_mean


def model():
    mlp = MLPRegressor(activation="relu", solver="adam", learning_rate_init=1e-3, batch_size=64,
                       max_iter=1000, early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=20, random_state=0)
    return GridSearchCV(make_pipeline(StandardScaler(), mlp), GRID,
                        cv=KFold(5, shuffle=True, random_state=1),
                        scoring="neg_root_mean_squared_error", n_jobs=-1)


def scores(y, p):
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return rmse, r2, float(np.corrcoef(y, p)[0, 1])


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    X, y = load()
    print(f"{len(y)} songs, {X.shape[1]} inputs, nested 5x5 CV, outer seeds {seeds}", flush=True)
    rows, chosen = [], collections.Counter()
    for seed in seeds:
        pred = np.empty(len(y))
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
            t0 = time.time()
            m = model().fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
            bp = m.best_params_
            key = (bp["mlpregressor__hidden_layer_sizes"], bp["mlpregressor__alpha"])
            chosen[key] += 1
            print(f"  seed {seed} fold {fold}: hidden={key[0]}, alpha={key[1]:g}, "
                  f"fold RMSE {np.sqrt(np.mean((y[te] - pred[te]) ** 2)):.3f}  ({time.time() - t0:.0f} s)", flush=True)
        rmse, r2, r = scores(y, pred)
        rows.append((seed, rmse, r2, r))
        print(f"seed {seed}: RMSE {rmse:.3f}  R2 {r2:.3f}  r {r:.3f}", flush=True)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "rmse", "r2", "r"])
        w.writerows(rows)
    arr = np.array([row[1:] for row in rows])
    print("\nArousal, 975 inputs (mean over seeds, range in brackets)")
    print(f"  {'model':6s} {'RMSE':>22s} {'R2':>22s} {'r':>7s}")
    print(f"  {'MLP':6s} {arr[:, 0].mean():.3f} ({arr[:, 0].min():.3f}-{arr[:, 0].max():.3f})"
          f"{'':4s} {arr[:, 1].mean():.3f} ({arr[:, 1].min():.3f}-{arr[:, 1].max():.3f})    {arr[:, 2].mean():.3f}")
    print(f"  {'SVR':6s} {SVR_REFERENCE['RMSE']:.3f}{'':18s} {SVR_REFERENCE['R2']:.3f}{'':18s} {SVR_REFERENCE['r']:.3f}")
    print("\nchosen (hidden, alpha) over the outer folds:")
    for (h, a), c in chosen.most_common():
        print(f"  hidden={h}, alpha={a:g}: {c}")
    print("wrote data/mlp_arousal.csv")


if __name__ == "__main__":
    main()
