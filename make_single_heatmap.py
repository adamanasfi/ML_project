"""Distribution heatmap of one feature on its own (same bins and colours as figure 12, no overlay).

Songs 1001-2000 sorted by arousal_mean; each row = one song's histogram of its 87 rows over
30 shared bins spanning the 1st-99th percentile of all rows; colour = share of the song's rows.
Run: python3 make_single_heatmap.py [feature_name]   (default: pcm_fftMag_mfcc_sma[1]_amean)
"""
import sys

import numpy as np

import viz_style as vs
from make_distribution_figures import N_BINS, load, short
from viz_style import plt


def main():
    feature = sys.argv[1] if len(sys.argv) > 1 else "pcm_fftMag_mfcc_sma[1]_amean"
    names, frames, arousal = load()
    k = names.index(feature)
    sort = np.argsort(arousal)
    pooled = np.concatenate([f[:, k] for f in frames])
    lo, hi = np.percentile(pooled, [1, 99])
    skewed = lo > 0 and np.mean(pooled > 0) > 0.999 and (np.median(pooled) - lo) < 0.25 * (hi - lo)
    edges = np.geomspace(lo, hi, N_BINS + 1) if skewed else np.linspace(lo, hi, N_BINS + 1)
    H = np.empty((len(frames), N_BINS))
    for r, s in enumerate(sort):
        x = np.clip(frames[s][:, k], edges[0], edges[-1])
        H[r] = np.histogram(x, bins=edges)[0] / len(x)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    im = ax.imshow(H, aspect="auto", origin="lower", cmap=vs.SEQUENTIAL, vmin=0, vmax=0.3,
                   extent=(0, N_BINS, 0, len(frames)), interpolation="nearest")
    ax.grid(False)
    ticks = np.arange(0, N_BINS + 1, 5)
    ax.set_xticks(ticks, [f"{edges[t]:.3g}" for t in ticks])
    ax.set_xlabel(("log scale; " if skewed else "") + "value (30 bins over the 1st–99th percentile of all rows)")
    a_sorted = arousal[sort]
    tick_vals = [2, 3, 4, 5, 6, 7]
    ax.set_yticks([np.searchsorted(a_sorted, v) for v in tick_vals], [str(v) for v in tick_vals])
    ax.set_ylabel("songs sorted by arousal_mean (1,000 rows)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("share of the song's rows (capped at 0.3)", color=vs.INK2)
    safe = feature.replace("pcm_fftMag_", "").replace("[", "").replace("]", "")
    vs.finish(fig, f"Distribution of {short(feature)} per song",
              "Songs 1001–2000, sorted by arousal. Each row is one song's histogram of its 87 rows (rows sum to 1).",
              f"fig12a_heatmap_{safe}.png")


if __name__ == "__main__":
    main()
