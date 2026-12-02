"""Do statistics of the 65 delta-mean features help when added to the best set?

The delta means average to ~0 over a song, so their song-level MEAN was dropped.
Here we test adding their other statistics over the rows instead.

Best set so far (reference): mean, std, p10, p50, p90 of the 195 non-delta-mean
features (975). Added on top:
  + delta-mean std, p10, p50, p90   (+260)
  + delta-mean std, p10, p90        (+195)
Same nested CV, folds and models as evaluate_rich.py.
Usage: python3 evaluate_delta_stats.py [seed ...]   (default: 0 1 2)
"""
import collections
import csv
import sys

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

from evaluate_baseline import TARGETS, is_delta_mean
from evaluate_rich import DATA, describe, models

BEST_STATS = ["mean", "std", "p10", "p50", "p90"]
EXTRA_SETS = {
    "+ delta-mean std, p10, p50, p90": ["std", "p10", "p50", "p90"],
    "+ delta-mean std, p10, p90": ["std", "p10", "p90"],
}


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:-2]
    data = np.array(rows[1:], dtype=float)
    X_all, Y = data[:, 1:-2], data[:, -2:]
    split = [n.split("__") for n in names]
    best = [i for i, (feat, stat) in enumerate(split) if stat in BEST_STATS and not is_delta_mean(feat)]

    print(f"{len(Y)} songs, nested 5x5 CV, seeds {seeds}; best set = {len(best)} features")
    for j, target in enumerate(TARGETS):
        print(f"\n== {target}")
        print(f"   {'features':34s} {'n':>5s} {'model':6s} {'R2 mean (range)':>20s} {'RMSE':>6s} {'r':>6s}   most chosen settings")
        for set_name, stats in EXTRA_SETS.items():
            extra = [i for i, (feat, stat) in enumerate(split) if stat in stats and is_delta_mean(feat)]
            X = X_all[:, best + extra]
            for model_name, model in models().items():
                r2s, rmses, rs, chosen = [], [], [], collections.Counter()
                for seed in seeds:
                    pred = np.empty(len(Y))
                    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
                        m = clone(model).fit(X[tr], Y[tr, j])
                        pred[te] = m.predict(X[te])
                        chosen[describe(m)] += 1
                    y = Y[:, j]
                    err = y - pred
                    r2s.append(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())
                    rmses.append(np.sqrt((err ** 2).mean()))
                    rs.append(np.corrcoef(pred, y)[0, 1])
                print(f"   {set_name:34s} {X.shape[1]:5d} {model_name:6s} {np.mean(r2s):6.3f} ({min(r2s):.3f}-{max(r2s):.3f}) "
                      f"{np.mean(rmses):6.3f} {np.mean(rs):6.3f}   {chosen.most_common(1)[0][0]}", flush=True)


if __name__ == "__main__":
    main()
