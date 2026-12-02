"""Compare richer song-level summaries with ridge and SVR (nested CV).

Base features: the 195 per-row features (delta means excluded).
Outer: 5-fold KFold(shuffle, random_state=seed), the same folds as the other scripts.
Inner: hyperparameters chosen by 5-fold CV on the training part only.
Usage: python3 evaluate_rich.py [seed ...]   (default: 0 1 2)
"""
import collections
import csv
import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_baseline import ROOT, TARGETS, is_delta_mean
from scaled_svr import ScaledGammaSVR

DATA = os.path.join(ROOT, "data", "rich_features.csv")

FEATURE_SETS = {
    "mean": ["mean"],
    "+ std": ["mean", "std"],
    "+ percentiles": ["mean", "std", "p10", "p50", "p90"],
    "+ shape": ["mean", "std", "skew", "kurt"],
    "+ trend": ["mean", "std", "slope"],
    "+ segments": ["seg1", "seg2", "seg3", "std"],
}


def models():
    inner = KFold(n_splits=5, shuffle=True, random_state=1)
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 25))),
        "SVR": GridSearchCV(
            ScaledGammaSVR(),
            {"C": [1, 3, 10, 30, 100], "gamma_scale": [0.03, 0.1, 0.3, 1, 3],
             "epsilon": [0.1, 0.3, 0.5, 0.8]},
            cv=inner, scoring="r2", n_jobs=-1,
        ),
    }


def describe(est):
    if isinstance(est, GridSearchCV):
        return ", ".join(f"{k}={v}" for k, v in est.best_params_.items())
    return f"alpha={est[-1].alpha_:.3g}"


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:-2]
    data = np.array(rows[1:], dtype=float)
    X_all, y = data[:, 1:-2], data[:, -2:]

    def columns(stats):
        return [i for i, n in enumerate(names)
                if n.split("__")[1] in stats and not is_delta_mean(n.split("__")[0])]

    print(f"{len(y)} songs, nested 5x5 CV, outer seeds {seeds}\n")
    results = collections.defaultdict(list)
    for j, target in enumerate(TARGETS):
        print(f"== {target}")
        print(f"   {'features':15s} {'n':>5s} {'model':6s} {'R2 (mean over seeds)':>21s} {'RMSE':>6s} {'r':>6s}   most chosen settings")
        for set_name, stats in FEATURE_SETS.items():
            cols = columns(stats)
            X = X_all[:, cols]
            for model_name, model in models().items():
                r2s, rmses, rs, chosen = [], [], [], collections.Counter()
                for seed in seeds:
                    pred = np.empty(len(y))
                    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
                        m = clone(model).fit(X[tr], y[tr, j])
                        pred[te] = m.predict(X[te])
                        chosen[describe(m)] += 1
                    err = y[:, j] - pred
                    r2s.append(1 - (err ** 2).sum() / ((y[:, j] - y[:, j].mean()) ** 2).sum())
                    rmses.append(np.sqrt((err ** 2).mean()))
                    rs.append(np.corrcoef(pred, y[:, j])[0, 1])
                results[(target, set_name, model_name)] = r2s
                spread = f"{min(r2s):.3f}-{max(r2s):.3f}"
                print(f"   {set_name:15s} {len(cols):5d} {model_name:6s} {np.mean(r2s):6.3f} ({spread})"
                      f" {np.mean(rmses):6.3f} {np.mean(rs):6.3f}   {chosen.most_common(1)[0][0]}", flush=True)
        print()


if __name__ == "__main__":
    main()
