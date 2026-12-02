"""Build richer song-level summaries of the openSMILE features for songs 1001-2000.

For every one of the 260 per-row features, compute over the song's rows
(t=0 row dropped):
  mean, std, p10, p50, p90, skew, kurt (excess), slope (per second),
  seg1, seg2, seg3 (means of the first/second/third third of the rows)

Output: data/rich_features.csv
  columns: song_id, <feature>__<stat> ..., valence_mean, arousal_mean
"""
import csv
import os

import numpy as np

from build_baseline_dataset import FEAT_DIR, LABELS, ROOT, SONG_IDS, load_labels

OUT = os.path.join(ROOT, "data", "rich_features.csv")
STATS = ["mean", "std", "p10", "p50", "p90", "skew", "kurt", "slope", "seg1", "seg2", "seg3"]


def summarise(frames, times):
    mean = frames.mean(0)
    std = frames.std(0)
    p10, p50, p90 = np.percentile(frames, [10, 50, 90], axis=0)
    z = np.divide(frames - mean, std, out=np.zeros_like(frames), where=std > 0)
    skew = (z ** 3).mean(0)
    kurt = np.where(std > 0, (z ** 4).mean(0) - 3, 0.0)  # constant column -> 0
    t = times - times.mean()
    slope = (t[:, None] * (frames - mean)).sum(0) / (t ** 2).sum()
    seg1, seg2, seg3 = (s.mean(0) for s in np.array_split(frames, 3))
    return dict(mean=mean, std=std, p10=p10, p50=p50, p90=p90, skew=skew, kurt=kurt,
                slope=slope, seg1=seg1, seg2=seg2, seg3=seg3)


def main():
    labels = load_labels(LABELS)
    feat_names, out_rows = None, []
    for sid in SONG_IDS:
        path = os.path.join(FEAT_DIR, f"{sid}.csv")
        with open(path) as f:
            names = f.readline().strip().split(";")[1:]
        if feat_names is None:
            feat_names = names
        elif names != feat_names:
            raise ValueError(f"Feature header differs in {path}")
        data = np.loadtxt(path, delimiter=";", skiprows=1)[1:]  # drop t=0 row
        times, frames = data[:, 0], data[:, 1:]
        s = summarise(frames, times)
        row = np.concatenate([s[k] for k in STATS])
        if not np.isfinite(row).all():
            raise ValueError(f"Non-finite summary in {path}")
        out_rows.append([sid, *row, *labels[sid]])

    cols = [f"{n}__{k}" for k in STATS for n in feat_names]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["song_id", *cols, "valence_mean", "arousal_mean"])
        for r in out_rows:
            w.writerow([r[0], *(f"{x:.8g}" for x in r[1:-2]), r[-2], r[-1]])
    print(f"Wrote {len(out_rows)} songs x {len(cols)} columns -> {OUT}")


if __name__ == "__main__":
    main()
