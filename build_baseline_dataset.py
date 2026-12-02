"""Build the baseline song-level dataset for DEAM songs 1001-2000.

For each song: average each of the 260 openSMILE features over its 0.5 s rows
(dropping the t=0 row, which holds placeholder values), and attach the static
labels valence_mean and arousal_mean (1-9 scale).

Output: data/baseline_mean_features.csv
  columns: song_id, <260 feature means>, valence_mean, arousal_mean
"""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FEAT_DIR = os.path.join(ROOT, "archive", "features", "features")
LABELS = os.path.join(
    ROOT, "archive", "DEAM_Annotations", "annotations",
    "annotations averaged per song", "song_level",
    "static_annotations_averaged_songs_1_2000.csv",
)
OUT = os.path.join(ROOT, "data", "baseline_mean_features.csv")
SONG_IDS = range(1001, 2001)


def load_labels(path):
    with open(path, newline="") as f:
        rows = [[c.strip() for c in r] for r in csv.reader(f)]
    header = rows[0]  # headers contain leading spaces; stripped above
    iv, ia = header.index("valence_mean"), header.index("arousal_mean")
    return {int(r[0]): (float(r[iv]), float(r[ia])) for r in rows[1:] if r and r[0]}


def main():
    labels = load_labels(LABELS)
    feat_names = None
    out_rows = []
    for sid in SONG_IDS:
        path = os.path.join(FEAT_DIR, f"{sid}.csv")
        with open(path) as f:
            names = f.readline().strip().split(";")[1:]  # drop frameTime
        if feat_names is None:
            feat_names = names
        elif names != feat_names:
            raise ValueError(f"Feature header differs in {path}")
        frames = np.loadtxt(path, delimiter=";", skiprows=1)[1:, 1:]  # drop t=0 row and frameTime
        if not np.isfinite(frames).all():
            raise ValueError(f"Non-finite values in {path}")
        val, aro = labels[sid]
        out_rows.append([sid, *frames.mean(axis=0), val, aro])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["song_id", *feat_names, "valence_mean", "arousal_mean"])
        for r in out_rows:
            w.writerow([r[0], *(f"{x:.8g}" for x in r[1:-2]), r[-2], r[-1]])
    print(f"Wrote {len(out_rows)} songs x {len(feat_names)} features -> {OUT}")


if __name__ == "__main__":
    main()
