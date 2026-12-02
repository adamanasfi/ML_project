"""Figures for the IEEE-format report, sized for one 3.5 in column (300 dpi).

figures/report/fig1_feature_sets.png   arousal R2 per set of summary statistics, ridge vs SVR
figures/report/fig2_heatmaps.png       distribution heatmaps: MFCC 1 (mean), logHNR delta (std)
figures/report/fig3_learning_curve.png test R2 vs training-set size, plus train R2 of the best model
Numbers for fig1/fig3 are the 3-seed averages from evaluate_rich.py / data/learning_curve_arousal.csv.
Run: python3 make_report_figures.py
"""
import csv
import os

import numpy as np

import viz_style as vs
from make_distribution_figures import N_BINS, load
from viz_style import plt

OUT = os.path.join(vs.OUT, "report")
W = 3.5
GREY = "#a9a79f"

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "lines.linewidth": 1.4, "savefig.dpi": 300,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})

FEATURE_SETS = [  # (label, inputs, ridge, SVR)
    ("mean", 195, 0.743, 0.756),
    ("mean + std", 390, 0.728, 0.753),
    ("mean + std + p10, p50, p90", 975, 0.760, 0.767),
    ("mean + std + skew + kurt", 780, 0.734, 0.733),
    ("mean + std + slope", 585, 0.710, 0.742),
    ("std + 3 segment means", 780, 0.721, 0.754),
]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote figures/report/" + name)


def fig1():
    fig, ax = plt.subplots(figsize=(W, 1.95))
    ys = np.arange(len(FEATURE_SETS))[::-1]
    ref = FEATURE_SETS[0][3]
    ax.axvline(ref, color=vs.MUTED, linestyle="--", linewidth=0.8, zorder=1)
    ax.text(ref + 0.0008, ys[0] + 0.55, f"mean-only SVR {ref:.3f}", fontsize=6, color=vs.INK2, va="bottom")
    for y, (label, n, r, s) in zip(ys, FEATURE_SETS):
        ax.plot([min(r, s), max(r, s)], [y, y], color=vs.GRID, linewidth=1.6, zorder=2)
        ax.scatter([r], [y], s=22, color=GREY, zorder=3, label="ridge" if y == ys[0] else None)
        ax.scatter([s], [y], s=22, color=vs.BLUE, zorder=4, label="SVR" if y == ys[0] else None)
    best = max(FEATURE_SETS, key=lambda t: t[3])
    by = ys[FEATURE_SETS.index(best)]
    ax.text(best[3] + 0.0015, by, f"{best[3]:.3f}", va="center", fontsize=6.5, fontweight="bold", color=vs.INK)
    ax.set_yticks(ys, [f"{lab}  ({n})" for lab, n, _, _ in FEATURE_SETS])
    ax.set_xlim(0.70, 0.78)
    ax.set_ylim(-0.6, len(FEATURE_SETS) - 0.1)
    ax.set_xlabel("arousal R² on unseen songs")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.2)
    save(fig, "fig1_feature_sets.png")


def fig2():
    names, frames, arousal = load()
    sort = np.argsort(arousal)
    a_sorted = arousal[sort]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.05), sharey=True)
    im = None
    for ax, (feature, title) in zip(axes, [("pcm_fftMag_mfcc_sma[1]_amean", "(a) MFCC 1 (mean)"),
                                           ("logHNR_sma_de_stddev", "(b) logHNR Δ (std)")]):
        k = names.index(feature)
        pooled = np.concatenate([f[:, k] for f in frames])
        lo, hi = np.percentile(pooled, [1, 99])
        skewed = lo > 0 and np.mean(pooled > 0) > 0.999 and (np.median(pooled) - lo) < 0.25 * (hi - lo)
        edges = np.geomspace(lo, hi, N_BINS + 1) if skewed else np.linspace(lo, hi, N_BINS + 1)
        H = np.empty((len(frames), N_BINS))
        for r, s in enumerate(sort):
            x = np.clip(frames[s][:, k], edges[0], edges[-1])
            H[r] = np.histogram(x, bins=edges)[0] / len(x)
        ax.grid(False)
        im = ax.imshow(H, aspect="auto", origin="lower", cmap=vs.SEQUENTIAL, vmin=0, vmax=0.3,
                       extent=(0, N_BINS, 0, len(frames)), interpolation="nearest")
        ax.set_xticks([0, N_BINS], [f"{edges[0]:.2g}", f"{edges[-1]:.2g}"])
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        ax.set_xlabel("value" + (" (log bins)" if skewed else ""), labelpad=1)
        ax.set_title(title, loc="left", fontweight="bold")
    axes[0].set_yticks([np.searchsorted(a_sorted, v) for v in (2, 4, 6)], ["2", "4", "6"])
    axes[0].set_ylabel("songs sorted by arousal")
    fig.tight_layout(rect=(0, 0, 0.9, 1), w_pad=0.6)
    cax = fig.add_axes([0.915, 0.22, 0.018, 0.62])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.1, 0.2, 0.3])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6)
    cb.set_label("share of rows", fontsize=6.5, color=vs.INK2)
    save(fig, "fig2_heatmaps.png")


def fig3():
    path = os.path.join(vs.ROOT, "data", "learning_curve_arousal.csv")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    models = list(dict.fromkeys(r["model"] for r in rows))
    sizes = sorted({int(r["n_train"]) for r in rows})

    def avg(model, n, col):
        return float(np.mean([float(r[col]) for r in rows if r["model"] == model and int(r["n_train"]) == n]))

    short = {models[0]: "ridge, 195", models[1]: "SVR, 195", models[2]: "SVR, 975"}
    style = {models[0]: dict(color=GREY, alpha=0.6), models[1]: dict(color=GREY), models[2]: dict(color=vs.BLUE, linewidth=1.8)}
    fig, ax = plt.subplots(figsize=(W, 2.15))
    ax.axhline(0.85, color=vs.MUTED, linestyle=":", linewidth=1)
    ax.text(105, 0.842, "noise ceiling ≈ 0.85", fontsize=6, color=vs.INK2, va="top")
    best = models[2]
    ax.plot(sizes, [avg(best, n, "train_r2") for n in sizes], color=vs.BLUE, alpha=0.55, linestyle="--", marker="o", markersize=2.5)
    ax.text(860, avg(best, 800, "train_r2"), "SVR, 975 (train)", fontsize=6, va="center", color=vs.INK2)
    ends = []
    for m in models:
        test = [avg(m, n, "test_r2") for n in sizes]
        ax.plot(sizes, test, marker="o", markersize=2.5, **style[m])
        ends.append((test[-1], m))
    prev = 10
    for val, m in sorted(ends, reverse=True):
        yl = min(val, prev - 0.017)
        prev = yl
        ax.text(860, yl, f"{short[m]}  {val:.3f}", fontsize=6, va="center",
                color=vs.INK, fontweight="bold" if m == best else "normal")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlim(90, 1700)
    ax.set_ylim(0.60, 0.90)
    ax.set_xlabel("training songs (log scale)")
    ax.set_ylabel("arousal R²")
    save(fig, "fig3_learning_curve.png")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
