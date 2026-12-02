"""Compare linear and non-linear models on the 195-feature set (no delta means).

Nested cross-validation:
  outer: 5-fold KFold(shuffle, random_state=0) -- the same folds as evaluate_baseline.py
  inner: 5-fold GridSearchCV on the training part only, to pick hyperparameters
Every reported score is on songs the model (and its tuning) never saw.
"""
import collections
import csv
import sys
import time

import numpy as np
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401 (needed in sklearn 0.23)
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from evaluate_baseline import DATA, TARGETS, is_delta_mean


def models():
    inner = KFold(n_splits=5, shuffle=True, random_state=1)
    grid = lambda est, params: GridSearchCV(est, params, cv=inner, scoring="r2", n_jobs=-1)
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))),
        "SVR (RBF)": grid(
            Pipeline([("scale", StandardScaler()), ("svr", SVR(kernel="rbf"))]),
            {
                "svr__C": [1, 3, 10, 30, 100],
                "svr__gamma": [0.0001, 0.0003, 0.001, 0.003, 0.01],  # 1/195 ~= 0.005
                "svr__epsilon": [0.1, 0.3, 0.5],
            },
        ),
        "random forest": grid(
            RandomForestRegressor(n_estimators=300, random_state=0),
            {"max_features": [0.1, 0.33], "min_samples_leaf": [1, 5]},
        ),
        "gradient boosting": grid(
            HistGradientBoostingRegressor(max_iter=500, random_state=0),
            {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15], "l2_regularization": [0, 1]},
        ),
    }


def describe_params(est):
    if isinstance(est, GridSearchCV):
        return ", ".join(f"{k.split('__')[-1]}={v}" for k, v in est.best_params_.items())
    if isinstance(est, Pipeline) and isinstance(est[-1], RidgeCV):
        return f"alpha={est[-1].alpha_:.3g}"
    return ""


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    feat_names = rows[0][1:-2]
    data = np.array(rows[1:], dtype=float)
    cols = [i for i, n in enumerate(feat_names) if not is_delta_mean(n)]
    X, y = data[:, 1:-2][:, cols], data[:, -2:]
    outer = KFold(n_splits=5, shuffle=True, random_state=seed)
    print(f"{X.shape[0]} songs, {X.shape[1]} features, nested 5x5 CV (outer random_state={seed})\n")

    for j, target in enumerate(TARGETS):
        print(f"== {target}")
        print(f"   {'model':18s} {'R2':>6s} {'RMSE':>6s} {'r':>6s}  time   chosen settings (per outer fold)")
        for name, model in models().items():
            t0 = time.time()
            pred = np.empty(len(y))
            chosen = collections.Counter()
            for tr, te in outer.split(X):
                model.fit(X[tr], y[tr, j])
                pred[te] = model.predict(X[te])
                chosen[describe_params(model)] += 1
            err = y[:, j] - pred
            r2 = 1 - (err ** 2).sum() / ((y[:, j] - y[:, j].mean()) ** 2).sum()
            rmse = np.sqrt((err ** 2).mean())
            r = np.corrcoef(pred, y[:, j])[0, 1]
            settings = "; ".join(f"{k} (x{v})" for k, v in chosen.most_common(2))
            print(f"   {name:18s} {r2:6.3f} {rmse:6.3f} {r:6.3f} {time.time() - t0:5.0f}s  {settings}")
        print()


if __name__ == "__main__":
    main()
