"""Does adding the 744 songs with IDs <= 1000 to TRAINING help?

Test songs are always the 1,000 songs 1001-2000, split into the same outer
5 folds as the other scripts (KFold(5, shuffle, random_state=seed)).
Three training setups, evaluated on identical test folds:
  A  provided features,  train on the 800 training songs of the fold
  B  extracted features, train on the same 800        (extraction sanity check)
  C  extracted features, train on 800 + 744 songs (IDs <= 1000)
Feature summaries over rows (t=0 dropped; 195 features, delta means excluded):
  mean          -> 195
  percentiles   -> mean, std, p10, p50, p90 -> 975
Models: ridge and SVR (hyperparameters tuned by inner 5-fold CV on the training songs).
Usage: python3 evaluate_more_data.py [seed ...]   (default: 0 1 2)
"""
import collections
import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

from build_baseline_dataset import FEAT_DIR, LABELS, load_labels
from compare_extracted import EXTRACTED_DIR
from evaluate_baseline import TARGETS, is_delta_mean
from evaluate_rich import describe, models

TEST_IDS = list(range(1001, 2001))


def load_summaries(directory, ids):
    """Return {how: array (n_songs, n_features)} for the given song ids."""
    out = {"mean": [], "percentiles": []}
    keep = None
    for sid in ids:
        path = os.path.join(directory, f"{sid}.csv")
        with open(path) as f:
            names = f.readline().strip().split(";")[1:]
        if keep is None:
            keep = [i for i, n in enumerate(names) if not is_delta_mean(n)]
        frames = np.loadtxt(path, delimiter=";", skiprows=1)[1:, 1:][:, keep]
        p10, p50, p90 = np.percentile(frames, [10, 50, 90], axis=0)
        out["mean"].append(frames.mean(0))
        out["percentiles"].append(np.concatenate([frames.mean(0), frames.std(0), p10, p50, p90]))
    return {k: np.array(v) for k, v in out.items()}


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    labels = load_labels(LABELS)
    extra_ids = sorted(i for i in labels if i <= 1000)
    y_test = np.array([labels[i] for i in TEST_IDS])
    y_extra = np.array([labels[i] for i in extra_ids])
    provided = load_summaries(FEAT_DIR, TEST_IDS)
    extracted = load_summaries(EXTRACTED_DIR, TEST_IDS)
    extra = load_summaries(EXTRACTED_DIR, extra_ids)
    print(f"test songs {len(TEST_IDS)}, extra training songs {len(extra_ids)}, seeds {seeds}", flush=True)

    setups = {
        "A provided, 800": (provided, False),
        "B extracted, 800": (extracted, False),
        "C extracted, 800+744": (extracted, True),
    }
    for j, target in enumerate(TARGETS):
        print(f"\n== {target}")
        print(f"   {'setup':22s} {'summary':12s} {'model':6s} {'R2 mean (range)':>20s} {'RMSE':>6s} {'r':>6s}   most chosen settings")
        for how in ["mean", "percentiles"]:
            for setup, (feats, add_extra) in setups.items():
                X = feats[how]
                for model_name, model in models().items():
                    r2s, rmses, rs, chosen = [], [], [], collections.Counter()
                    for seed in seeds:
                        pred = np.empty(len(TEST_IDS))
                        for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
                            Xtr, ytr = X[tr], y_test[tr, j]
                            if add_extra:
                                Xtr = np.vstack([Xtr, extra[how]])
                                ytr = np.concatenate([ytr, y_extra[:, j]])
                            m = clone(model).fit(Xtr, ytr)
                            pred[te] = m.predict(X[te])
                            chosen[describe(m)] += 1
                        t = y_test[:, j]
                        err = t - pred
                        r2s.append(1 - (err ** 2).sum() / ((t - t.mean()) ** 2).sum())
                        rmses.append(np.sqrt((err ** 2).mean()))
                        rs.append(np.corrcoef(pred, t)[0, 1])
                    print(f"   {setup:22s} {how:12s} {model_name:6s} {np.mean(r2s):6.3f} ({min(r2s):.3f}-{max(r2s):.3f}) "
                          f"{np.mean(rmses):6.3f} {np.mean(rs):6.3f}   {chosen.most_common(1)[0][0]}", flush=True)


if __name__ == "__main__":
    main()
