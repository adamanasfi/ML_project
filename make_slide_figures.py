"""Slide-sized distribution heatmaps (no title band; the slide carries the title).

figures/slides/heatmap_<feature>.png, one per feature, 4.1 x 3.6 in at 200 dpi (820 x 720 px),
fonts sized to read at >= 24 px on a 1920 x 1080 slide. Same bins/colours as figure 12.
Run: python3 make_slide_figures.py
"""
import os

import numpy as np

import viz_style as vs
from make_distribution_figures import N_BINS, load
from viz_style import plt

FEATURES = {
    "pcm_fftMag_mfcc_sma[1]_amean": "mfcc1_mean",
    "logHNR_sma_de_stddev": "loghnr_delta_std",
}
OUT = os.path.join(vs.OUT, "slides")


def main():
    names, frames, arousal = load()
    sort = np.argsort(arousal)
    a_sorted = arousal[sort]
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
    for feature, tag in FEATURES.items():
        k = names.index(feature)
        pooled = np.concatenate([f[:, k] for f in frames])
        lo, hi = np.percentile(pooled, [1, 99])
        skewed = lo > 0 and np.mean(pooled > 0) > 0.999 and (np.median(pooled) - lo) < 0.25 * (hi - lo)
        edges = np.geomspace(lo, hi, N_BINS + 1) if skewed else np.linspace(lo, hi, N_BINS + 1)
        H = np.empty((len(frames), N_BINS))
        for r, s in enumerate(sort):
            x = np.clip(frames[s][:, k], edges[0], edges[-1])
            H[r] = np.histogram(x, bins=edges)[0] / len(x)
        fig, ax = plt.subplots(figsize=(4.1, 3.6))
        ax.grid(False)
        im = ax.imshow(H, aspect="auto", origin="lower", cmap=vs.SEQUENTIAL, vmin=0, vmax=0.3,
                       extent=(0, N_BINS, 0, len(frames)), interpolation="nearest")
        ticks = [0, 15, 30]
        ax.set_xticks(ticks, [f"{edges[t]:.3g}" for t in ticks])
        ax.set_xlabel("feature value (30 bins" + (", log scale)" if skewed else ")"))
        tick_vals = [2, 4, 6]
        ax.set_yticks([np.searchsorted(a_sorted, v) for v in tick_vals], [str(v) for v in tick_vals])
        ax.set_ylabel("songs, sorted by arousal")
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 0.1, 0.2, 0.3])
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=9)
        fig.tight_layout()
        path = os.path.join(OUT, f"heatmap_{tag}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print("wrote", os.path.relpath(path, vs.ROOT if hasattr(vs, "ROOT") else "."))


if __name__ == "__main__":
    main()
