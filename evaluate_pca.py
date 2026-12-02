"""Frame-level PCA before summarising rows.

For each outer fold:
  1. Stack the frames (0.5 s rows, t=0 dropped) of the TRAINING songs only.
  2. Standardise and fit PCA on those frames; keep k components explaining
     90 / 95 / 99 % of the variance.
  3. Project every song's frames onto the k components.
  4. Summarise each component over the song's rows:
       "mean"        -> k features
       "percentiles" -> mean, std, p10, p50, p90 -> 5k features
  5. Fit ridge / SVR (hyperparameters tuned by inner 5-fold CV on the training
     songs) and predict the test songs.

Input feature sets: all 260, and 195 (delta means excluded).
Outer folds: KFold(5, shuffle, random_state=seed), same as the other scripts.
Usage: python3 evaluate_pca.py [seed ...]   (default: 0 1 2)
"""
import collections
import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from build_baseline_dataset import FEAT_DIR, LABELS, SONG_IDS, load_labels
from evaluate_baseline import TARGETS, is_delta_mean
from evaluate_rich import describe, models

THRESHOLDS = [0.90, 0.95, 0.99]
SUMMARIES = ["mean", "percentiles"]


def load_frames():
    labels = load_labels(LABELS)
    frames, y, names = [], [], None
    for sid in SONG_IDS:
        path = os.path.join(FEAT_DIR, f"{sid}.csv")
        with open(path) as f:
            names = f.readline().strip().split(";")[1:]
        frames.append(np.loadtxt(path, delimiter=";", skiprows=1)[1:, 1:])
        y.append(labels[sid])
    return frames, np.array(y), names


def summarise(frames_list, how):
    out = []
    for z in frames_list:
        if how == "mean":
            out.append(z.mean(0))
        else:
            p10, p50, p90 = np.percentile(z, [10, 50, 90], axis=0)
            out.append(np.concatenate([z.mean(0), z.std(0), p10, p50, p90]))
    return np.array(out)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    frames_all, y, names = load_frames()
    input_sets = {
        "260": list(range(len(names))),
        "195": [i for i, n in enumerate(names) if not is_delta_mean(n)],
    }
    n = len(y)
    # results[(input, threshold, summary, model, target)] -> list of R2 per seed
    r2 = collections.defaultdict(list)
    rmse = collections.defaultdict(list)
    corr = collections.defaultdict(list)
    ks = collections.defaultdict(list)
    chosen = collections.defaultdict(collections.Counter)

    for seed in seeds:
        preds = collections.defaultdict(lambda: np.empty(n))
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(np.arange(n))):
            for in_name, cols in input_sets.items():
                frames = [f[:, cols] for f in frames_all]
                train_frames = np.vstack([frames[i] for i in tr])
                scaler = StandardScaler().fit(train_frames)
                pca = PCA().fit(scaler.transform(train_frames))
                cum = np.cumsum(pca.explained_variance_ratio_)
                projected = [pca.transform(scaler.transform(f)) for f in frames]
                for th in THRESHOLDS:
                    k = int(np.searchsorted(cum, th)) + 1
                    ks[(in_name, th)].append(k)
                    for how in SUMMARIES:
                        X = summarise([p[:, :k] for p in projected], how)
                        for model_name, model in models().items():
                            for j, target in enumerate(TARGETS):
                                m = clone(model).fit(X[tr], y[tr, j])
                                key = (in_name, th, how, model_name, target)
                                preds[key][te] = m.predict(X[te])
                                chosen[key][describe(m)] += 1
            print(f"seed {seed} fold {fold} done", flush=True)
        for key, p in preds.items():
            t = y[:, TARGETS.index(key[-1])]
            err = t - p
            r2[key].append(1 - (err ** 2).sum() / ((t - t.mean()) ** 2).sum())
            rmse[key].append(np.sqrt((err ** 2).mean()))
            corr[key].append(np.corrcoef(p, t)[0, 1])

    print(f"\n{n} songs, frame-level PCA fitted on training songs only, nested 5x5 CV, seeds {seeds}")
    for target in TARGETS:
        print(f"\n== {target}")
        print(f"   {'input':5s} {'var':>4s} {'k (per fold)':>13s} {'summary':12s} {'model':6s} "
              f"{'R2 mean (range)':>20s} {'RMSE':>6s} {'r':>6s}   most chosen settings")
        for in_name in input_sets:
            for th in THRESHOLDS:
                kk = ks[(in_name, th)]
                for how in SUMMARIES:
                    for model_name in ["ridge", "SVR"]:
                        key = (in_name, th, how, model_name, target)
                        v = r2[key]
                        print(f"   {in_name:5s} {int(th * 100):3d}% {min(kk):5d}-{max(kk):<7d} {how:12s} {model_name:6s} "
                              f"{np.mean(v):6.3f} ({min(v):.3f}-{max(v):.3f}) {np.mean(rmse[key]):6.3f} "
                              f"{np.mean(corr[key]):6.3f}   {chosen[key].most_common(1)[0][0]}")


if __name__ == "__main__":
    main()
