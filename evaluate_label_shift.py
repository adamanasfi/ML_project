"""Can the 744 songs with IDs <= 1000 help once their label shift is handled?

The two groups were rated in different collection rounds by almost disjoint rater
pools; their static labels differ (valence spread 1.37 vs 0.99; arousal mean
5.01 vs 4.67). Test songs are always 1001-2000 in the usual outer 5 folds.

Training setups (all evaluated on identical test folds):
  800 only            the fold's 800 training songs (reference)
  + 744 raw           add the 744 songs with their labels unchanged
  + 744 rescaled      add them with labels standardised within their group, then
                      mapped to the mean/sd of the fold's 800 training labels
  + 744 indicator     add them unchanged plus a 0/1 feature for the collection
                      round (test songs get 0, the value of the 800)
  744 only            train on the 744 songs only (does the mapping transfer?)

Features: mean of the 195 per-row features (delta means excluded), re-extracted.
Models: ridge, SVR (hyperparameters tuned on the training songs only).
Usage: python3 evaluate_label_shift.py [seed ...]   (default: 0 1 2)
"""
import collections
import sys

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

from build_baseline_dataset import LABELS, load_labels
from compare_extracted import EXTRACTED_DIR
from evaluate_baseline import TARGETS
from evaluate_more_data import TEST_IDS, load_summaries
from evaluate_rich import describe, models

SETUPS = ["800 only", "+ 744 raw", "+ 744 rescaled", "+ 744 indicator", "744 only"]


def training_data(setup, X, y, tr, X_extra, y_extra):
    if setup == "800 only":
        return X[tr], y[tr], X
    if setup == "744 only":
        return X_extra, y_extra, X
    if setup == "+ 744 raw":
        return np.vstack([X[tr], X_extra]), np.concatenate([y[tr], y_extra]), X
    if setup == "+ 744 rescaled":
        z = (y_extra - y_extra.mean()) / y_extra.std()
        y_resc = z * y[tr].std() + y[tr].mean()
        return np.vstack([X[tr], X_extra]), np.concatenate([y[tr], y_resc]), X
    if setup == "+ 744 indicator":
        Xi = np.column_stack([X, np.zeros(len(X))])
        Xe = np.column_stack([X_extra, np.ones(len(X_extra))])
        return np.vstack([Xi[tr], Xe]), np.concatenate([y[tr], y_extra]), Xi
    raise ValueError(setup)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    labels = load_labels(LABELS)
    extra_ids = sorted(i for i in labels if i <= 1000)
    X = load_summaries(EXTRACTED_DIR, TEST_IDS)["mean"]
    X_extra = load_summaries(EXTRACTED_DIR, extra_ids)["mean"]
    Y = np.array([labels[i] for i in TEST_IDS])
    Y_extra = np.array([labels[i] for i in extra_ids])
    print(f"test songs {len(TEST_IDS)}, extra songs {len(extra_ids)}, mean features {X.shape[1]}, seeds {seeds}", flush=True)

    for j, target in enumerate(TARGETS):
        y, y_extra = Y[:, j], Y_extra[:, j]
        print(f"\n== {target}")
        print(f"   {'setup':16s} {'model':6s} {'R2 mean (range)':>20s} {'RMSE':>6s} {'r':>6s} {'mean pred - mean true':>22s}   most chosen settings")
        for setup in SETUPS:
            for model_name, model in models().items():
                r2s, rmses, rs, bias, chosen = [], [], [], [], collections.Counter()
                for seed in seeds:
                    pred = np.empty(len(y))
                    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
                        Xtr, ytr, Xall = training_data(setup, X, y, tr, X_extra, y_extra)
                        m = clone(model).fit(Xtr, ytr)
                        pred[te] = m.predict(Xall[te])
                        chosen[describe(m)] += 1
                    err = y - pred
                    r2s.append(1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum())
                    rmses.append(np.sqrt((err ** 2).mean()))
                    rs.append(np.corrcoef(pred, y)[0, 1])
                    bias.append(pred.mean() - y.mean())
                print(f"   {setup:16s} {model_name:6s} {np.mean(r2s):6.3f} ({min(r2s):.3f}-{max(r2s):.3f}) "
                      f"{np.mean(rmses):6.3f} {np.mean(rs):6.3f} {np.mean(bias):+22.3f}   {chosen.most_common(1)[0][0]}", flush=True)


if __name__ == "__main__":
    main()
