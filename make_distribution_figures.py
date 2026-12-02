"""Is the song mean a fair summary of each feature's 87 rows, for arousal?  Songs 1001-2000.

Step 1  For all 260 features:
          concentration  = between-song share of variance (ICC) across all rows
          relevance_mean = |corr(song mean of the feature, arousal_mean)|
          relevance_std  = |corr(song std of the feature over its rows, arousal_mean)|
        -> data/feature_concentration_arousal.csv, figures/fig11_feature_overview.png
Step 2  Distribution heatmaps for ~12 selected features: one row per song (sorted by
        arousal), one column per shared value bin, colour = share of the song's rows
        in that bin.  -> figures/fig12_distribution_heatmaps.png

Selection (near-duplicates skipped: |corr of song means| > 0.9 with an earlier pick):
  A  high concentration (ICC >= 0.5), highest relevance_mean          x3
  B  low concentration  (ICC <= 0.3), highest relevance_mean          x3
  S  low concentration, highest relevance_std (spread tracks arousal)  x2
  C  low relevance_mean (< 0.1): one high-, one low-concentration      x2
  D  the delta mean of loudness (audspec_lengthL1norm_sma_de_amean)    x1
Run: python3 make_distribution_figures.py
"""
import csv
import os

import numpy as np

import viz_style as vs
from build_baseline_dataset import FEAT_DIR, LABELS, ROOT, load_labels
from viz_style import plt

IDS = list(range(1001, 2001))
N_BINS = 30
LOUDNESS_DELTA_MEAN = "audspec_lengthL1norm_sma_de_amean"


def stat_kind(name):
    return ("delta " if "_sma_de" in name else "LLD ") + ("mean" if name.endswith("_amean") else "std")


def short(name):
    s = name.replace("pcm_fftMag_", "").replace("_sma", "").replace("_amean", " (mean)").replace("_stddev", " (std)")
    return s.replace("_de", " Δ")


def load():
    labels = load_labels(LABELS)
    frames, names = [], None
    for sid in IDS:
        path = os.path.join(FEAT_DIR, f"{sid}.csv")
        with open(path) as f:
            names = f.readline().strip().split(";")[1:]
        frames.append(np.loadtxt(path, delimiter=";", skiprows=1)[1:, 1:])  # drop t=0 row, frameTime
    arousal = np.array([labels[i][1] for i in IDS])
    return names, frames, arousal


def corr(a, b):
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0.0


def main():
    names, frames, arousal = load()
    n_feat = len(names)
    song_mean = np.array([f.mean(0) for f in frames])           # (1000, 260)
    song_std = np.array([f.std(0) for f in frames])
    within = np.array([f.var(0) for f in frames]).mean(0)
    between = song_mean.var(0)
    icc = between / (between + within)
    rel_mean = np.array([abs(corr(song_mean[:, k], arousal)) for k in range(n_feat)])
    rel_std = np.array([abs(corr(song_std[:, k], arousal)) for k in range(n_feat)])
    kinds = [stat_kind(n) for n in names]

    out_csv = os.path.join(ROOT, "data", "feature_concentration_arousal.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature", "statistic", "concentration_icc", "relevance_mean_abs_r", "relevance_std_abs_r"])
        for k in np.argsort(-rel_mean):
            w.writerow([names[k], kinds[k], f"{icc[k]:.4f}", f"{rel_mean[k]:.4f}", f"{rel_std[k]:.4f}"])
    print("wrote data/feature_concentration_arousal.csv")

    # ---------------- selection
    chosen, why = [], {}

    def take(cands, n, tag):
        got = 0
        for k in cands:
            if got == n:
                break
            if k in chosen or any(abs(corr(song_mean[:, k], song_mean[:, c])) > 0.9 for c in chosen):
                continue
            chosen.append(int(k)); why[int(k)] = tag; got += 1

    order = np.argsort(-rel_mean)
    take([k for k in order if icc[k] >= 0.5], 3, "A: concentrated, relevant")
    take([k for k in order if icc[k] <= 0.3], 3, "B: spread out, relevant")
    take([k for k in np.argsort(-rel_std) if icc[k] <= 0.3], 2, "S: spread tracks arousal")
    low = [k for k in np.argsort(rel_mean) if rel_mean[k] < 0.1]
    take([k for k in sorted(low, key=lambda k: -icc[k])], 1, "C: concentrated, not relevant")
    take([k for k in sorted(low, key=lambda k: icc[k]) if "_sma_de" not in names[k] or not names[k].endswith("_amean")], 1,
         "C: spread out, not relevant")
    take([names.index(LOUDNESS_DELTA_MEAN)], 1, "D: delta mean")
    print("selected:")
    for k in chosen:
        print(f"  {why[k]:32s} {names[k]:45s} ICC {icc[k]:.2f}  |r| mean {rel_mean[k]:.2f}  |r| std {rel_std[k]:.2f}")

    # ---------------- fig 11: overview
    markers = {"LLD mean": "o", "LLD std": "s", "delta mean": "v", "delta std": "D"}
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    ax.axvline(0.5, color=vs.GRID, linewidth=1)
    ax.axvline(0.3, color=vs.GRID, linewidth=1)
    sc = None
    for kind, m in markers.items():
        k = np.array([kd == kind for kd in kinds])
        sc = ax.scatter(icc[k], rel_mean[k], c=rel_std[k], cmap=vs.SEQUENTIAL, vmin=0, vmax=0.7, marker=m, s=34,
                        edgecolor=vs.INK2, linewidth=0.4, label=f"{kind} (65)", zorder=3)
    for k in chosen:
        ax.annotate(str(chosen.index(k) + 1), (icc[k], rel_mean[k]), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=vs.INK, fontweight="bold", zorder=4)
    leg = ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.14), title="statistic within the 1 s window", title_fontsize=8)
    for h in leg.legendHandles:
        h.set_facecolor(vs.BLUE_RAMP[3])
    cb = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("|corr(song std over rows, arousal)|", color=vs.INK2)
    ax.text(0.295, 0.985, "← spread out (≤ 0.3)", color=vs.MUTED, fontsize=7.5, ha="right", va="top", transform=ax.get_xaxis_transform())
    ax.text(0.505, 0.985, "concentrated (≥ 0.5) →", color=vs.MUTED, fontsize=7.5, ha="left", va="top", transform=ax.get_xaxis_transform())
    ax.set(xlim=(0, 1), ylim=(0, 0.8), xlabel="concentration: between-song share of variance (ICC)",
           ylabel="|corr(song mean, arousal_mean)|")
    vs.finish(fig, "Concentration vs arousal relevance, all 260 features",
              "Songs 1001–2000. Right = each song's rows sit in a narrow band; up = the song mean tracks arousal; "
              "dark = the song's spread tracks arousal.\nNumbers mark the features shown as heatmaps in figure 12.",
              "fig11_feature_overview.png", header_in=0.85)

    # ---------------- fig 12: heatmaps
    sort = np.argsort(arousal)
    a_sorted = arousal[sort]
    ncols = 4
    nrows = int(np.ceil(len(chosen) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.3 * nrows), sharey=True)
    axes = np.atleast_2d(axes)
    im = None
    for idx, (ax, k) in enumerate(zip(axes.flat, chosen)):
        pooled = np.concatenate([f[:, k] for f in frames])
        lo, hi = np.percentile(pooled, [1, 99])
        skewed = lo > 0 and np.mean(pooled > 0) > 0.999 and (np.median(pooled) - lo) < 0.25 * (hi - lo)
        edges = np.geomspace(lo, hi, N_BINS + 1) if skewed else np.linspace(lo, hi, N_BINS + 1)
        H = np.empty((len(IDS), N_BINS))
        for r, s in enumerate(sort):
            x = np.clip(frames[s][:, k], edges[0], edges[-1])
            H[r] = np.histogram(x, bins=edges)[0] / len(x)
        im = ax.imshow(H, aspect="auto", origin="lower", cmap=vs.SEQUENTIAL, vmin=0, vmax=0.3,
                       extent=(0, N_BINS, 0, len(IDS)), interpolation="nearest")
        # running median (51 songs) of where each song's mean falls, in bin units
        pos = np.interp(np.clip(song_mean[sort, k], lo, hi), edges, np.arange(N_BINS + 1))
        run = np.array([np.median(pos[max(0, i - 25):i + 26]) for i in range(len(pos))])
        ax.plot(run, np.arange(len(IDS)) + 0.5, color=vs.ORANGE, linewidth=1.6)
        ax.grid(False)
        ticks = [0, N_BINS / 2, N_BINS]
        vals = [edges[0], edges[N_BINS // 2], edges[-1]]
        ax.set_xticks(ticks, [f"{v:.3g}" for v in vals])
        ax.set_xlabel(("log scale; " if skewed else "") + "value (1st–99th pct of all rows)\n"
                      f"ICC {icc[k]:.2f}  ·  |r| mean {rel_mean[k]:.2f}  ·  |r| std {rel_std[k]:.2f}", fontsize=7.5)
        ax.set_title(f"{idx + 1}. [{why[k].split(':')[0]}] {short(names[k])}", fontsize=8.5)
    for ax in axes.flat[len(chosen):]:
        ax.set_visible(False)
    tick_vals = [2, 3, 4, 5, 6, 7]
    for ax in axes[:, 0]:
        ax.set_yticks([np.searchsorted(a_sorted, v) for v in tick_vals], [str(v) for v in tick_vals])
        ax.set_ylabel("songs sorted by arousal_mean")
    cax = fig.add_axes([0.92, 0.12, 0.012, 0.25])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("share of the song's rows\n(capped at 0.3)", color=vs.INK2, fontsize=8)
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 0.9, 1 - 1.0 / h))
    fig.text(0.01, 1 - 0.10 / h, "Distribution of each song's 87 rows, songs sorted by arousal",
             fontsize=12, fontweight="bold", color=vs.INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.40 / h,
             "Each heatmap row is one song's histogram over shared bins (rows sum to 1). Orange = where the song means sit "
             "(running median of 51 songs).\nA = concentrated & relevant, B = spread out & relevant, S = spread tracks arousal, "
             "C = not relevant, D = delta mean.",
             fontsize=9, color=vs.INK2, ha="left", va="top")
    vs.save(fig, "fig12_distribution_heatmaps.png")


if __name__ == "__main__":
    main()
