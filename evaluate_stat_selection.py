"""Arousal: per-feature statistic selection on top of the best representation (ridge, SVR, nested CV).

Representation (as set S in evaluate_skew_rules.py): mean, std, p10, p50, p90 of the 195 columns (delta means
excluded); each song-level summary whose skewness across the training songs exceeds 1 in absolute value is
log-transformed, x -> sign(x) * log(1 + |x| / s), s = median |x| over the training songs.
Sets:
  ALL    all 975 summaries                                    (reference, = S)
  MEAN   the 195 means only                                   (reference)
  ICC    distribution rule: features with ICC >= t get the mean only, the others all five statistics;
         ICC from the training songs' rows (no labels); t tuned by inner CV jointly with the model
  PCORR  predictive rule: means always; another statistic of a feature is kept if its |partial correlation|
         with arousal given that feature's mean exceeds tau, computed on the inner training songs;
         tau tuned by inner CV jointly with the model
Inner CV: KFold(5, shuffle, random_state=1), scoring R2, as in evaluate_rich.py. Outer: seeds 0 1 2.
Output: data/stat_selection_arousal.csv (scores) and data/stat_selection_choices.csv (per fold choices)
Usage: python3 evaluate_stat_selection.py [seed ...]
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.stats import skew
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_baseline import ROOT, is_delta_mean
from evaluate_log_robust import build, scores, stat_matrix
from evaluate_skew_rules import signed_log
from make_distribution_figures import load
from scaled_svr import ScaledGammaSVR
from stat_selector import StatSelector

STATS = ["mean", "std", "p10", "p50", "p90"]
SVR_GRID = {"C": [1, 3, 10, 30, 100], "gamma_scale": [0.03, 0.1, 0.3, 1, 3], "epsilon": [0.1, 0.3, 0.5, 0.8]}
ICC_GRID = [0.0, 0.5, 0.6, 0.7, 0.8, 1.01]           # 0 = means only, 1.01 = all five everywhere
PCORR_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 1.01]  # 0 = keep all, 1.01 = means only
OUT = os.path.join(ROOT, "data", "stat_selection_arousal.csv")
OUT_CHOICES = os.path.join(ROOT, "data", "stat_selection_choices.csv")


def inner():
    return KFold(5, shuffle=True, random_state=1)


def make(set_name, model_name, icc, n):
    ridge = RidgeCV(alphas=np.logspace(-1, 5, 25))
    if set_name in ("ALL", "MEAN"):
        if model_name == "ridge":
            return make_pipeline(StandardScaler(), ridge)
        return GridSearchCV(ScaledGammaSVR(), SVR_GRID, cv=inner(), scoring="r2", n_jobs=-1)
    rule, grid = ("icc", ICC_GRID) if set_name == "ICC" else ("pcorr", PCORR_GRID)
    sel = StatSelector(rule=rule, n_cols=n, icc=icc)
    if model_name == "ridge":
        return GridSearchCV(make_pipeline(sel, StandardScaler(), ridge), {"statselector__threshold": grid},
                            cv=inner(), scoring="r2", n_jobs=-1)
    params = {"statselector__threshold": grid, **{f"scaledgammasvr__{k}": v for k, v in SVR_GRID.items()}}
    return GridSearchCV(make_pipeline(sel, ScaledGammaSVR()), params, cv=inner(), scoring="r2", n_jobs=-1)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    names, frames, y = load()
    keep = [i for i, nm in enumerate(names) if not is_delta_mean(nm)]
    frames = [F[:, keep] for F in frames]
    n = len(keep)
    raw = stat_matrix(frames)
    XA = build(raw, None, STATS, None)
    print(f"{len(y)} songs, {n} columns, {XA.shape[1]} summaries, outer seeds {seeds}", flush=True)

    sets = ["ALL", "MEAN", "ICC", "PCORR"]
    results, choices = [], []
    for seed in seeds:
        preds = {(s, m): np.empty(len(y)) for s in sets for m in ("ridge", "SVR")}
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
            t0 = time.time()
            s_mask = np.abs(skew(XA[tr], axis=0)) > 1
            X = XA.copy()
            X[:, s_mask] = signed_log(XA[:, s_mask], np.median(np.abs(XA[tr][:, s_mask]), axis=0))
            between = raw["mean"][tr].var(0)
            icc = between / (between + (raw["std"][tr] ** 2).mean(0))
            line = []
            for set_name in sets:
                Xs = X[:, :n] if set_name == "MEAN" else X
                for model_name in ("ridge", "SVR"):
                    m = make(set_name, model_name, icc, n).fit(Xs[tr], y[tr])
                    preds[(set_name, model_name)][te] = m.predict(Xs[te])
                    if set_name in ("ICC", "PCORR"):
                        best = m.best_estimator_
                        sel = best.named_steps["statselector"]
                        kept = sel.keep_
                        per_stat = [int(kept[k * n:(k + 1) * n].sum()) for k in range(1, len(STATS))]
                        thr = m.best_params_["statselector__threshold"]
                        choices.append((set_name, model_name, seed, fold, thr, int(kept.sum()), *per_stat))
                        line.append(f"{set_name}/{model_name} t={thr:g} kept {kept.sum()}")
            print(f"  seed {seed} fold {fold}: " + "; ".join(line) + f"  ({time.time() - t0:.0f} s)", flush=True)
        for (set_name, model_name), p in preds.items():
            results.append((set_name, model_name, seed, *scores(y, p)))

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "model", "seed", "rmse", "r2", "r"])
        w.writerows(results)
    with open(OUT_CHOICES, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "model", "seed", "fold", "threshold", "inputs_kept", "std_kept", "p10_kept", "p50_kept", "p90_kept"])
        w.writerows(choices)

    print(f"\nArousal, mean over seeds {seeds}; dRMSE = change vs ALL per seed")
    for set_name in sets:
        for model_name in ("ridge", "SVR"):
            rs = np.array([r[3:6] for r in results if r[0] == set_name and r[1] == model_name])
            ref = np.array([r[3] for r in results if r[0] == "ALL" and r[1] == model_name])
            ch = [c for c in choices if c[0] == set_name and c[1] == model_name]
            extra = ""
            if ch:
                extra = (f"   inputs kept {np.mean([c[5] for c in ch]):.0f} "
                         f"(std {np.mean([c[6] for c in ch]):.0f}, p10 {np.mean([c[7] for c in ch]):.0f}, "
                         f"p50 {np.mean([c[8] for c in ch]):.0f}, p90 {np.mean([c[9] for c in ch]):.0f}); "
                         f"thresholds {sorted(set(c[4] for c in ch))}")
            print(f"  {set_name:6s} {model_name:6s} RMSE {rs[:, 0].mean():.3f}  R2 {rs[:, 1].mean():.3f}  r {rs[:, 2].mean():.3f}"
                  f"   dRMSE {', '.join(f'{v:+.3f}' for v in rs[:, 0] - ref)}{extra}")
    print("wrote data/stat_selection_arousal.csv, data/stat_selection_choices.csv")


if __name__ == "__main__":
    main()
