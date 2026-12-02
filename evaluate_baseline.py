"""Cross-validated evaluation of the mean-feature baseline and feature subsets.

Model: standardise features -> ridge regression (alpha chosen by inner CV).
Reference: predicting the training-fold average label for every song.
Splits are by song (one row per song), 5 folds, fixed seed, identical for
every feature set so results are directly comparable.
"""
import csv
import os

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "baseline_mean_features.csv")
TARGETS = ["valence_mean", "arousal_mean"]


def is_delta(name):
    return "_sma_de" in name


def is_delta_mean(name):
    return is_delta(name) and name.endswith("_amean")


# name -> predicate selecting which feature columns to keep
FEATURE_SETS = {
    "all 260": lambda n: True,
    "no delta means (195)": lambda n: not is_delta_mean(n),
    "no deltas (130)": lambda n: not is_delta(n),
}


def evaluate(model, X, y, cv):
    pred = cross_val_predict(model, X, y, cv=cv)
    err = y - pred
    r2 = 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()
    rmse = np.sqrt((err ** 2).mean())
    r = np.corrcoef(pred, y)[0, 1] if pred.std() > 0 else float("nan")
    return r2, rmse, r


def main():
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    data = np.array(rows[1:], dtype=float)
    feat_names = header[1:-2]
    X_all, y = data[:, 1:-2], data[:, -2:]
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))

    print(f"{X_all.shape[0]} songs, 5-fold CV (random_state=0)\n")
    print(f"{'target':13s} {'features':22s} {'R2':>6s} {'RMSE':>6s} {'r':>6s}")
    for j, target in enumerate(TARGETS):
        r2, rmse, _ = evaluate(DummyRegressor(), X_all, y[:, j], cv)
        print(f"{target:13s} {'predict the average':22s} {r2:6.3f} {rmse:6.3f} {'—':>6s}")
        for set_name, keep in FEATURE_SETS.items():
            cols = [i for i, n in enumerate(feat_names) if keep(n)]
            r2, rmse, r = evaluate(ridge, X_all[:, cols], y[:, j], cv)
            print(f"{target:13s} {set_name:22s} {r2:6.3f} {rmse:6.3f} {r:6.3f}")
        print()


if __name__ == "__main__":
    main()
