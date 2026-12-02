"""Learning curve for arousal: test R2 as a function of the number of training songs.

Songs 1001-2000, outer KFold(5, shuffle, random_state=seed) as everywhere else, so each
test fold has 200 songs. Within each fold the 800 training songs are shuffled once and
the first n are used (nested subsets), for n in SIZES. Hyperparameters are tuned by the
usual inner 5-fold CV on those n songs only. At n = 800 this reproduces the earlier results.

Models:
  ridge, 195 means
  SVR,   195 means
  SVR,   195 x (mean, std, p10, p50, p90) = 975   (best set so far)

Reported per n (averaged over seeds): test R2 pooled over the 1,000 out-of-fold
predictions (same definition as before) and the R2 on the training songs themselves.
Output: data/learning_curve_arousal.csv, figures/fig13_learning_curve_arousal.png
Usage: python3 evaluate_learning_curve.py [seed ...]   (default: 0 1 2)
"""
import csv
import os
import sys

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold

from build_baseline_dataset import ROOT
from evaluate_baseline import is_delta_mean
from evaluate_rich import DATA, models

SIZES = [100, 200, 300, 400, 600, 800]
CEILING = 0.85
OUT_CSV = os.path.join(ROOT, "data", "learning_curve_arousal.csv")


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def load():
    with open(DATA, newline="") as f:
        rows = list(csv.reader(f))
    names = rows[0][1:-2]
    data = np.array(rows[1:], dtype=float)
    split = [n.split("__") for n in names]
    keep = lambda stats: [i for i, (feat, st) in enumerate(split) if st in stats and not is_delta_mean(feat)]
    X = data[:, 1:-2]
    y = data[:, -1]  # arousal_mean
    return {
        "ridge, 195 means": ("ridge", X[:, keep({"mean"})]),
        "SVR, 195 means": ("SVR", X[:, keep({"mean"})]),
        "SVR, 975 (mean, std, percentiles)": ("SVR", X[:, keep({"mean", "std", "p10", "p50", "p90"})]),
    }, y


def run(seeds):
    sets, y = load()
    results = []  # (model, n, seed, test_r2, train_r2)
    for name, (model_name, X) in sets.items():
        for seed in seeds:
            preds = {n: np.empty(len(y)) for n in SIZES}
            train_scores = {n: [] for n in SIZES}
            for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X)):
                order = np.random.default_rng(1000 * seed + fold).permutation(tr)
                for n in SIZES:
                    sub = tr if n == len(tr) else order[:n]
                    m = clone(models()[model_name]).fit(X[sub], y[sub])
                    preds[n][te] = m.predict(X[te])
                    train_scores[n].append(r2(y[sub], m.predict(X[sub])))
            for n in SIZES:
                results.append((name, n, seed, r2(y, preds[n]), float(np.mean(train_scores[n]))))
                print(f"  {name:36s} n={n:3d} seed {seed}: test R2 {results[-1][3]:.3f}  train R2 {results[-1][4]:.3f}", flush=True)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_train", "seed", "test_r2", "train_r2"])
        w.writerows(results)
    return results


def summarise(results):
    table = {}
    for name in dict.fromkeys(r[0] for r in results):
        for n in SIZES:
            rs = [r for r in results if r[0] == name and r[1] == n]
            t = np.array([r[3] for r in rs])
            table[(name, n)] = (t.mean(), t.min(), t.max(), np.mean([r[4] for r in rs]))
    print(f"\n{'model':36s} " + " ".join(f"{'n=' + str(n):>8s}" for n in SIZES))
    for name in dict.fromkeys(r[0] for r in results):
        print(f"{name:36s} " + " ".join(f"{table[(name, n)][0]:8.3f}" for n in SIZES) + "   (test R2)")
        print(f"{'':36s} " + " ".join(f"{table[(name, n)][3]:8.3f}" for n in SIZES) + "   (train R2)")
    return table


def plot(table):
    import viz_style as vs
    from viz_style import plt
    names = list(dict.fromkeys(k[0] for k in table))
    colors = [vs.BLUE, vs.ORANGE, vs.AQUA]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for name, c in zip(names, colors):
        mean = [table[(name, n)][0] for n in SIZES]
        lo = [table[(name, n)][1] for n in SIZES]
        hi = [table[(name, n)][2] for n in SIZES]
        ax.fill_between(SIZES, lo, hi, color=c, alpha=0.12, linewidth=0)
        ax.plot(SIZES, mean, color=c, marker="o", markersize=5, markeredgecolor=vs.SURFACE, markeredgewidth=1.5, label=name)
        ax.text(812, mean[-1], f"{mean[-1]:.3f}", va="center", fontsize=8, color=vs.INK2)
    ax.axhline(CEILING, color=vs.INK2, linewidth=1)
    ax.text(110, CEILING + 0.006, f"noise ceiling ≈ {CEILING}", fontsize=8, color=vs.INK2)
    ax.set(xlabel="number of training songs", ylabel="test R² (arousal)", xlim=(80, 860), ylim=(0.55, 0.9),
           xticks=SIZES, title="Test R² vs training-set size")
    ax.legend(loc="lower right")
    ax = axes[1]
    best = names[-1]
    test = [table[(best, n)][0] for n in SIZES]
    train = [table[(best, n)][3] for n in SIZES]
    ax.plot(SIZES, train, color=vs.ORANGE, marker="o", markersize=5, markeredgecolor=vs.SURFACE, markeredgewidth=1.5, label="on its training songs")
    ax.plot(SIZES, test, color=vs.BLUE, marker="o", markersize=5, markeredgecolor=vs.SURFACE, markeredgewidth=1.5, label="on unseen test songs")
    ax.axhline(CEILING, color=vs.INK2, linewidth=1)
    ax.set(xlabel="number of training songs", ylabel="R² (arousal)", xlim=(80, 860), ylim=(0.55, 1.0), xticks=SIZES,
           title=f"Train vs test, {best.split(',')[0]} on 975")
    ax.legend(loc="lower right")
    vs.finish(fig, "Learning curve for arousal",
              "Songs 1001–2000; 200-song test folds, nested training subsets, hyperparameters tuned on the training songs only. "
              "Bands = range over 3 splits.", "fig13_learning_curve_arousal.png")


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    results = run(seeds)
    table = summarise(results)
    plot(table)


if __name__ == "__main__":
    main()
