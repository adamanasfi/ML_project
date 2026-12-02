"""Compare our re-extracted features with the provided ones for songs 1001-2000.

Per song: row counts, and the absolute difference per cell divided by that
column's spread in the provided file (so near-zero columns don't inflate it).
The t=0 row is skipped, as in all modelling.
Usage: python3 compare_extracted.py
"""
import os

import numpy as np

from build_baseline_dataset import FEAT_DIR, ROOT
from evaluate_baseline import is_delta_mean

EXTRACTED_DIR = os.path.join(ROOT, "data", "extracted_features")
MATCH_THRESHOLD = 0.01  # median error below 1% of a column's spread counts as a match


def load(path):
    with open(path) as f:
        names = f.readline().strip().split(";")[1:]
    return names, np.loadtxt(path, delimiter=";", skiprows=1)


def main():
    rows_diff, time_diff, med_err, med_err_195, bad = [], [], [], [], []
    for sid in range(1001, 2001):
        names, P = load(os.path.join(FEAT_DIR, f"{sid}.csv"))
        names_e, E = load(os.path.join(EXTRACTED_DIR, f"{sid}.csv"))
        assert names == names_e, f"column mismatch for {sid}"
        rows_diff.append(len(E) - len(P))
        n = min(len(E), len(P))
        time_diff.append(np.abs(E[:n, 0] - P[:n, 0]).max())
        P, E = P[1:n, 1:], E[1:n, 1:]
        sd = P.std(0)
        sd[sd == 0] = 1
        err = np.abs(E - P) / sd
        keep = [j for j, c in enumerate(names) if not is_delta_mean(c)]
        med_err.append(np.median(err))
        med_err_195.append(np.median(err[:, keep]))
        if med_err[-1] > MATCH_THRESHOLD:
            bad.append((sid, round(med_err[-1], 3)))
    rows_diff, med_err = np.array(rows_diff), np.array(med_err)
    print("row count (extracted - provided):", {int(k): int(v) for k, v in zip(*np.unique(rows_diff, return_counts=True))})
    print(f"max |frameTime difference| over all songs: {max(time_diff):.4f} s")
    print(f"per-song median error / column spread: median {np.median(med_err):.5f}, "
          f"90th pct {np.percentile(med_err, 90):.5f}, max {med_err.max():.3f}")
    print(f"songs matching (median error < {MATCH_THRESHOLD}): {(med_err < MATCH_THRESHOLD).sum()} / {len(med_err)}")
    print(f"non-matching songs ({len(bad)}):", bad)


if __name__ == "__main__":
    main()
