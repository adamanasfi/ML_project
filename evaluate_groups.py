"""Arousal: group ablation of the 65 low-level descriptors (ridge, SVR, nested CV).

Representation: the best one so far (set S in evaluate_skew_rules.py): mean, std, p10, p50, p90 of the 195
columns (delta means excluded), each song-level summary whose skewness across the training songs exceeds 1 in
absolute value log-transformed (decided inside each outer training fold, no labels).
Groups (each LLD contributes 3 columns: its mean and std over the 1 s window, and its delta's std):
  Loudness & energy  4 LLDs   audspec_lengthL1norm, audspecRasta_lengthL1norm, pcm_RMSenergy, pcm_zcr
  Auditory bands    26 LLDs   audSpec_Rfilt[0-25]
  MFCCs             14 LLDs   mfcc[1-14]
  Other spectral    15 LLDs   band energies, roll-offs, flux, centroid, entropy, variance, skewness, kurtosis,
                              slope, sharpness, harmonicity
  Voice & pitch      6 LLDs   F0final, voicingFinalUnclipped, jitterLocal, jitterDDP, shimmerLocal, logHNR
Sets: ALL; each group alone; all minus each group. Models and inner CV as in evaluate_rich.py.
Output: data/group_ablation_arousal.csv
Usage: python3 evaluate_groups.py [seed ...]
"""
import csv
import os
import sys
import time

import numpy as np
from scipy.stats import skew
from sklearn.base import clone
from sklearn.model_selection import KFold

from evaluate_baseline import ROOT, is_delta_mean
from evaluate_log_robust import build, scores, stat_matrix
from evaluate_rich import models
from evaluate_skew_rules import signed_log
from make_distribution_figures import load

STATS = ["mean", "std", "p10", "p50", "p90"]
GROUPS = ["Loudness & energy", "Auditory bands", "MFCCs", "Other spectral", "Voice & pitch"]
OUT = os.path.join(ROOT, "data", "group_ablation_arousal.csv")


def group_of(name):
    if "mfcc" in name:
        return "MFCCs"
    if "audSpec_Rfilt" in name:
        return "Auditory bands"
    if any(k in name for k in ("audspec_lengthL1norm", "audspecRasta_lengthL1norm", "pcm_RMSenergy", "pcm_zcr")):
        return "Loudness & energy"
    if any(k in name for k in ("F0final", "voicingFinalUnclipped", "jitter", "shimmer", "logHNR")):
        return "Voice & pitch"
    if name.startswith("pcm_fftMag_"):
        return "Other spectral"
    raise ValueError(name)


def main():
    seeds = [int(s) for s in sys.argv[1:]] or [0, 1, 2]
    names, frames, y = load()
    keep = [i for i, nm in enumerate(names) if not is_delta_mean(nm)]
    col_names = [names[i] for i in keep]
    frames = [F[:, keep] for F in frames]
    n = len(keep)
    groups = np.array([group_of(nm) for nm in col_names])
    XA = build(stat_matrix(frames), None, STATS, None)

    def idx(cols):
        return np.array([k * n + j for k in range(len(STATS)) for j in cols])

    sets = {"ALL": idx(range(n))}
    for g in GROUPS:
        sets[f"only {g}"] = idx(np.where(groups == g)[0])
    for g in GROUPS:
        sets[f"without {g}"] = idx(np.where(groups != g)[0])
    print(f"{len(y)} songs; columns per group: " +
          ", ".join(f"{g} {np.sum(groups == g)}" for g in GROUPS) + f"; outer seeds {seeds}", flush=True)

    results = []
    for seed in seeds:
        preds = {(s, m): np.empty(len(y)) for s in sets for m in ("ridge", "SVR")}
        for fold, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(y)):
            t0 = time.time()
            s_mask = np.abs(skew(XA[tr], axis=0)) > 1
            X = XA.copy()
            X[:, s_mask] = signed_log(XA[:, s_mask], np.median(np.abs(XA[tr][:, s_mask]), axis=0))
            for set_name, cols in sets.items():
                Xs = X[:, cols]
                for model_name, model in models().items():
                    m = clone(model).fit(Xs[tr], y[tr])
                    preds[(set_name, model_name)][te] = m.predict(Xs[te])
            print(f"  seed {seed} fold {fold} done  ({time.time() - t0:.0f} s)", flush=True)
        for (set_name, model_name), p in preds.items():
            results.append((set_name, model_name, seed, len(sets[set_name]), *scores(y, p)))

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "model", "seed", "inputs", "rmse", "r2", "r"])
        w.writerows(results)

    print(f"\nArousal, mean over seeds {seeds}; dRMSE = change vs ALL (positive = worse)")
    print(f"  {'set':28s} {'inputs':>6s}   {'ridge RMSE':>10s} {'R2':>6s} {'dRMSE':>7s}   {'SVR RMSE':>8s} {'R2':>6s} {'dRMSE':>7s}")
    for set_name, cols in sets.items():
        row = f"  {set_name:28s} {len(cols):6d}"
        for model_name in ("ridge", "SVR"):
            rs = np.array([r[4:7] for r in results if r[0] == set_name and r[1] == model_name])
            ref = np.array([r[4] for r in results if r[0] == "ALL" and r[1] == model_name])
            row += f"   {rs[:, 0].mean():10.3f} {rs[:, 1].mean():6.3f} {np.mean(rs[:, 0] - ref):+7.3f}"
        print(row)
    print("wrote data/group_ablation_arousal.csv")


if __name__ == "__main__":
    main()
