"""Exploratory and results figures for the DEAM project -> figures/*.png

Run with the system Python (has matplotlib):  python3 make_figures.py
Colours: validated reference palette (categorical slots 1-3 only, blue sequential,
blue<->red diverging with a gray midpoint).
"""
import collections
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.model_selection import KFold

from build_baseline_dataset import FEAT_DIR, LABELS, ROOT, load_labels
from compare_extracted import EXTRACTED_DIR
from evaluate_baseline import is_delta_mean
from evaluate_more_data import load_summaries
from evaluate_rich import models

OUT = os.path.join(ROOT, "figures")
ANN = os.path.join(ROOT, "archive", "DEAM_Annotations", "annotations")
TEST_IDS = list(range(1001, 2001))

# ---- palette (reference instance, light mode) ----
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NEUTRAL = "#f0efec"
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#b3302f", "#e34948", NEUTRAL, "#3987e5", "#104281"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK2,
    "savefig.dpi": 200,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name, flush=True)


def finish(fig, title, subtitle, name):
    """Reserve a header band above the axes, write title + subtitle into it, save."""
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.72 / h))
    fig.text(0.01, 1 - 0.10 / h, title, fontsize=12, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.01, 1 - 0.40 / h, subtitle, fontsize=9, color=INK2, ha="left", va="top")
    save(fig, name)


def read_csv(path):
    with open(path, newline="") as f:
        return [[c.strip() for c in r] for r in csv.reader(f) if r]


def lld_group(col):
    base = col.split("__")[0]
    if base.startswith(("F0final", "voicingFinal", "jitter", "shimmer", "logHNR")):
        return "Voice and pitch"
    if base.startswith(("audspec_length", "audspecRasta_length", "pcm_RMSenergy", "pcm_zcr")):
        return "Loudness and energy"
    return "Spectral shape"


def stat_kind(col):
    delta = "_sma_de" in col
    mean = col.endswith("_amean")
    return ("delta " if delta else "LLD ") + ("mean" if mean else "std")


def short(col):
    s = col.replace("pcm_fftMag_", "").replace("_sma", "").replace("_amean", " mean").replace("_stddev", " std")
    return s.replace("_de", " Δ")


def load_frames(directory, ids):
    names, frames = None, []
    for sid in ids:
        path = os.path.join(directory, f"{sid}.csv")
        with open(path) as f:
            names = f.readline().strip().split(";")[1:]
        frames.append(np.loadtxt(path, delimiter=";", skiprows=1)[1:, 1:])
    return names, frames


# ---------------------------------------------------------------- data
labels = load_labels(LABELS)
old_ids = sorted(i for i in labels if i <= 1000)
Y_new = np.array([labels[i] for i in TEST_IDS])
Y_old = np.array([labels[i] for i in old_ids])

names, frames = load_frames(FEAT_DIR, TEST_IDS)
keep = [i for i, n in enumerate(names) if not is_delta_mean(n)]
names195 = [names[i] for i in keep]
means195 = np.array([f[:, keep].mean(0) for f in frames])

# ---------------------------------------------------------------- fig 1: labels
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
ax = axes[0]
ax.scatter(Y_old[:, 0], Y_old[:, 1], s=14, color=ORANGE, alpha=0.55, edgecolor=SURFACE, linewidth=0.5, label="IDs ≤ 1000 (744)")
ax.scatter(Y_new[:, 0], Y_new[:, 1], s=14, color=BLUE, alpha=0.55, edgecolor=SURFACE, linewidth=0.5, label="IDs 1001–2000 (1,000)")
ax.set(xlabel="valence_mean", ylabel="arousal_mean", xlim=(1, 9), ylim=(1, 9), title="Valence vs arousal per song")
ax.legend(loc="upper left", markerscale=1.6)
bins = np.arange(1, 9.01, 0.4)
for ax, j, name in ((axes[1], 0, "Valence"), (axes[2], 1, "Arousal")):
    for Y, c, lab in ((Y_old, ORANGE, "IDs ≤ 1000"), (Y_new, BLUE, "IDs 1001–2000")):
        h, _ = np.histogram(Y[:, j], bins=bins, density=True)
        ax.step(bins, np.r_[h, h[-1]], where="post", color=c, label=f"{lab}: mean {Y[:, j].mean():.2f}, sd {Y[:, j].std():.2f}")
    ax.set(xlabel=f"{name.lower()}_mean (1–9)", ylabel="density", title=f"{name} distribution", xlim=(1, 9))
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
finish(fig, "Static labels", "Valence and arousal are correlated (r ≈ 0.6); the older songs (IDs ≤ 1000) have a wider valence spread and higher arousal", "fig01_labels.png")

# ---------------------------------------------------------------- fig 2: rater noise
per = collections.defaultdict(list)
for r in read_csv(os.path.join(ANN, "annotations per each rater/song_level/static_annotations_songs_1_2000.csv"))[1:]:
    if 1001 <= int(r[1]) <= 2000:
        per[int(r[1])].append((float(r[2]), float(r[3])))
fig, ax = plt.subplots(figsize=(8, 2.3))
rows = []
for j, name in ((1, "Arousal"), (0, "Valence")):
    m = np.array([np.mean([x[j] for x in v]) for v in per.values()])
    noise = np.mean([np.var([x[j] for x in v], ddof=1) / len(v) for v in per.values()])
    rows.append((name, m.var() - noise, noise))
for k, (name, sig, noise) in enumerate(rows):
    tot = sig + noise
    ax.barh(k, sig, height=0.42, color=BLUE)
    ax.barh(k, noise, left=sig + 0.012, height=0.42, color=ORANGE)
    ax.text(sig / 2, k, f"song differences {sig:.2f} ({sig / tot:.0%})", color="white", ha="center", va="center", fontsize=8.5)
    ax.text(tot + 0.03, k, f"rater noise {noise:.2f}  →  max R² ≈ {sig / tot:.2f}", color=INK2, va="center", fontsize=8.5)
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
ax.set(xlabel="variance of the label across songs", xlim=(0, 2.35), ylim=(-0.6, 1.6))
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="predictable from the song"), Patch(color=ORANGE, label="noise from which ~10 raters rated it")],
          loc="upper right", ncol=2, fontsize=8)
finish(fig, "How much of each label is predictable", "Songs 1001–2000. Rater noise = within-song rating variance / number of raters, averaged over songs", "fig02_label_noise.png")

# ---------------------------------------------------------------- fig 3: dynamic labels
dyn = {}
for dim in ("arousal", "valence"):
    rows_ = read_csv(os.path.join(ANN, "annotations averaged per song/dynamic (per second annotations)", f"{dim}.csv"))
    dyn[dim] = {int(r[0]): np.array([float(x) for x in r[1:] if x]) for r in rows_[1:]}
t = 15 + 0.5 * np.arange(60)
rng = np.random.default_rng(3)
pick = sorted(rng.choice(TEST_IDS, 6, replace=False))
within = np.median([dyn["arousal"][i].std() for i in TEST_IDS])
between = np.std([dyn["arousal"][i].mean() for i in TEST_IDS])
fig, axes = plt.subplots(2, 3, figsize=(10, 4.6), sharex=True, sharey=True)
for ax, sid in zip(axes.flat, pick):
    ax.plot(t, dyn["arousal"][sid][:60], color=BLUE, label="arousal")
    ax.plot(t, dyn["valence"][sid][:60], color=ORANGE, label="valence")
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_title(f"song {sid}", fontsize=9)
    ax.set_ylim(-1, 1)
for ax in axes[1]:
    ax.set_xlabel("time in clip (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("rating (−1 to +1)")
axes[0, 0].legend(loc="lower left", ncol=2)
finish(fig, "Dynamic ratings barely move within a clip",
         f"Six random songs. Arousal: typical within-song SD {within:.2f} vs {between:.2f} between songs — emotion is mostly a property of the whole clip", "fig03_dynamic_labels.png")

# ---------------------------------------------------------------- fig 4: feature-label correlations
r_val = np.array([np.corrcoef(means195[:, k], Y_new[:, 0])[0, 1] for k in range(195)])
r_aro = np.array([np.corrcoef(means195[:, k], Y_new[:, 1])[0, 1] for k in range(195)])
groups = ["Loudness and energy", "Spectral shape", "Voice and pitch"]
gcol = {"Loudness and energy": BLUE, "Spectral shape": ORANGE, "Voice and pitch": AQUA}
g = np.array([lld_group(n) for n in names195])
fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.axhline(0, color=AXIS, linewidth=0.8)
ax.axvline(0, color=AXIS, linewidth=0.8)
ax.plot([-0.8, 0.8], [-0.8, 0.8], color=GRID, linewidth=1)
for grp in groups:
    k = g == grp
    ax.scatter(r_aro[k], r_val[k], s=34, color=gcol[grp], edgecolor=SURFACE, linewidth=0.8, alpha=0.9, label=f"{grp} ({k.sum()} features)")
for k in [int(np.argmax(r_aro)), int(np.argmin(r_aro)), int(np.argmax(r_val)), int(np.argmin(r_val))]:
    ax.annotate(short(names195[k]), (r_aro[k], r_val[k]), xytext=(8, -12 if r_val[k] > 0 else 10), textcoords="offset points",
                fontsize=7.5, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6))
ax.set(xlim=(-0.8, 0.8), ylim=(-0.8, 0.8), xlabel="correlation with arousal_mean", ylabel="correlation with valence_mean",
       title="")
ax.text(-0.62, -0.57, "equal correlation", color=MUTED, fontsize=7.5, rotation=41, rotation_mode="anchor")
ax.legend(loc="upper left")
slope = np.polyfit(r_aro, r_val, 1)[0]
finish(fig, "Each song-mean feature's correlation with the two labels",
       f"195 features, songs 1001–2000. Strongest |r|: arousal {np.abs(r_aro).max():.2f}, valence {np.abs(r_val).max():.2f}. "
       f"Points follow one line (slope {slope:.2f}):\nfeatures related to arousal relate more weakly to valence, and few features relate to valence alone",
       "fig04_feature_label_correlation.png")

# ---------------------------------------------------------------- fig 5: ICC by statistic
F_all = np.vstack(frames)
m_all = np.array([f.mean(0) for f in frames])
w_all = np.array([f.var(0) for f in frames]).mean(0)
icc = m_all.var(0) / (m_all.var(0) + w_all)
kinds = ["LLD mean", "LLD std", "delta mean", "delta std"]
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
for ax, kind in zip(axes, kinds):
    k = np.array([stat_kind(n) == kind for n in names])
    ax.hist(icc[k], bins=np.linspace(0, 1, 21), color=BLUE, rwidth=0.88)
    ax.axvline(np.median(icc[k]), color=INK2, linewidth=1)
    ax.text(np.median(icc[k]) + 0.03, 62, f"median {np.median(icc[k]):.2f}", color=INK2, fontsize=8)
    ax.set(title=f"{kind} (65)", xlabel="share of variance between songs", xlim=(0, 1))
axes[0].set_ylabel("number of features")
for ax in axes:
    ax.set_ylim(0, 68)
finish(fig, "What averaging the rows keeps",
         "Per feature: between-song variance / total variance across all 0.5 s rows (ICC). Averaging keeps the between-song part; delta means keep almost nothing", "fig05_between_song_share.png")

# ---------------------------------------------------------------- fig 6: correlation heatmap
order = sorted(range(195), key=lambda k: (groups.index(lld_group(names195[k])), stat_kind(names195[k]), k))
C = np.corrcoef(means195[:, order], rowvar=False)
fig, ax = plt.subplots(figsize=(6.8, 6.2))
im = ax.imshow(C, cmap=DIVERGING, vmin=-1, vmax=1, interpolation="nearest")
ax.grid(False)
bounds = np.cumsum([sum(lld_group(names195[k]) == grp for k in order) for grp in groups])
start = 0
for grp, b in zip(groups, bounds):
    ax.axhline(b - 0.5, color=SURFACE, linewidth=1.5)
    ax.axvline(b - 0.5, color=SURFACE, linewidth=1.5)
    ax.text((start + b) / 2, -4, grp, ha="center", va="bottom", fontsize=8, color=INK2)
    start = b
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, ticks=[-1, -0.5, 0, 0.5, 1])
cb.outline.set_visible(False)
cb.set_label("correlation between song means", color=INK2)
finish(fig, "Redundancy between the 195 song-mean features",
         f"Ordered by descriptor group, then statistic. {(np.abs(C[np.triu_indices(195, 1)]) > 0.9).sum()} of {195 * 194 // 2} pairs have |r| > 0.9", "fig06_feature_correlation.png")

# ---------------------------------------------------------------- fig 7: PCA cumulative variance
def cum_var(M):
    Z = (M - M.mean(0)) / M.std(0)
    ev = np.linalg.eigvalsh(np.cov(Z, rowvar=False))[::-1]
    return np.cumsum(ev) / ev.sum()

c_frames, c_songs = cum_var(F_all[:, keep]), cum_var(means195)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(1, 196)
ax.plot(x, c_frames, color=BLUE, label="0.5 s rows (87,000 frames)")
ax.plot(x, c_songs, color=ORANGE, label="song means (1,000 songs)")
for th in (0.90, 0.95, 0.99):
    ax.axhline(th, color=GRID, linewidth=1)
    kf, ks = int(np.searchsorted(c_frames, th)) + 1, int(np.searchsorted(c_songs, th)) + 1
    ax.text(196, th, f"{th:.0%}: {ks} vs {kf}", va="center", fontsize=7.5, color=INK2)
    for k, c in ((kf, c_frames), (ks, c_songs)):
        ax.plot(k, c[k - 1], "o", color=BLUE if c is c_frames else ORANGE, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
ax.set(xlabel="number of principal components", ylabel="cumulative share of variance", xlim=(0, 195), ylim=(0.4, 1.005))
ax.legend(loc="lower right")
finish(fig, "How many components the 195 features need",
         "Labels at right: components needed for songs vs frames. Song means are more redundant, so need fewer", "fig07_pca_variance.png")

# ---------------------------------------------------------------- fig 8: predicted vs true
with open(os.path.join(ROOT, "data", "rich_features.csv"), newline="") as f:
    rr = list(csv.reader(f))
rnames = rr[0][1:-2]
rdata = np.array(rr[1:], dtype=float)
pct_cols = [i for i, n in enumerate(rnames) if n.split("__")[1] in ("mean", "std", "p10", "p50", "p90") and not is_delta_mean(n.split("__")[0])]
mean_cols = [i for i, n in enumerate(rnames) if n.split("__")[1] == "mean" and not is_delta_mean(n.split("__")[0])]
Xr, Yr = rdata[:, 1:-2], rdata[:, -2:]
specs = [("Arousal", 1, "SVR, mean + std + percentiles (975 features)", models()["SVR"], pct_cols, 0.85),
         ("Valence", 0, "ridge, 195 means", models()["ridge"], mean_cols, 0.73)]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (name, j, desc, model, cols, ceil) in zip(axes, specs):
    X, y = Xr[:, cols], Yr[:, j]
    pred = np.empty(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    ax.plot([1, 9], [1, 9], color=AXIS, linewidth=1)
    ax.scatter(y, pred, s=16, color=BLUE, alpha=0.6, edgecolor=SURFACE, linewidth=0.5)
    b = np.polyfit(y, pred, 1)
    ax.plot([1.5, 8.5], np.polyval(b, [1.5, 8.5]), color=ORANGE, linewidth=2)
    ax.text(8.8, 1.3, f"orange line: best fit, slope {b[0]:.2f}\n(1.00 would mean no shrinkage)", color=INK2, fontsize=8, ha="right", va="bottom")
    ax.text(8.6, 8.75, "perfect prediction", color=MUTED, fontsize=7.5, ha="right", rotation=45, rotation_mode="anchor", va="bottom")
    ax.set(xlim=(1, 9), ylim=(1, 9), xlabel=f"true {name.lower()}_mean", ylabel=f"predicted {name.lower()}_mean",
           title=f"{name}: {desc}\nR² {r2:.3f} on this split (ceiling ≈ {ceil})")
    ax.set_aspect("equal")
finish(fig, "Out-of-fold predictions of the best models",
         "Songs 1001–2000, 5-fold CV (seed 0). Predictions are pulled toward the middle: extreme songs are under-predicted", "fig08_predicted_vs_true.png")

# ---------------------------------------------------------------- fig 9: results summary
# R² values from BASELINE.md (3-seed averages unless noted)
results = [
    ("Ridge, 260 means (original baseline)*", 0.431, 0.726),
    ("Ridge, 195 means (delta means dropped)", 0.470, 0.743),
    ("Random forest, 195 means (seed 0)", 0.449, 0.727),
    ("Gradient boosting, 195 means (seed 0)", 0.450, 0.735),
    ("SVR, 195 means", 0.452, 0.756),
    ("SVR, frame PCA 95% (~63 components)", 0.464, 0.752),
    ("SVR, 195 × mean, std, percentiles", 0.474, 0.767),
    ("SVR, 195 means, +744 older songs in training", 0.389, 0.687),
]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
ypos = np.arange(len(results))[::-1]
for ax, j, name, ceil in ((axes[0], 2, "Arousal", 0.85), (axes[1], 1, "Valence", 0.73)):  # tuple: (label, valence, arousal)
    vals = np.array([r[j] for r in results])
    best = int(np.argmax(vals))
    ax.hlines(ypos, 0.3, vals, color=GRID, linewidth=1)
    ax.scatter(vals, ypos, s=46, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.scatter([vals[best]], [ypos[best]], s=70, color=ORANGE, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    for v, yv in zip(vals, ypos):
        ax.text(v + 0.014, yv, f"{v:.3f}", va="center", fontsize=7.5, color=INK2)
    ax.axvline(ceil, color=INK2, linewidth=1)
    ax.text(ceil + 0.008, ypos[0], f"noise ceiling\n≈ {ceil}", ha="left", va="center", fontsize=8, color=INK2)
    ax.set(xlim=(0.3, 0.9), title=name, xlabel="R² (5-fold CV, songs 1001–2000)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(ypos, [r[0] for r in results])
axes[0].tick_params(axis="y", length=0)
finish(fig, "All models so far, against the noise ceiling",
         "Orange = best per target. *10-seed average. Arousal reaches ~90% of its ceiling; valence ~65%", "fig09_results_summary.png")

# ---------------------------------------------------------------- fig 10: two song groups
new = load_summaries(EXTRACTED_DIR, TEST_IDS)["mean"]
old = load_summaries(EXTRACTED_DIR, old_ids)["mean"]
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
M = np.vstack([new, old])
grp = np.r_[np.zeros(len(new)), np.ones(len(old))]
score = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)), M, grp,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
auc = roc_auc_score(grp, score)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
b = np.linspace(0, 1, 26)
for k, c, lab in ((1, ORANGE, "IDs ≤ 1000 (744 songs)"), (0, BLUE, "IDs 1001–2000 (1,000 songs)")):
    h, _ = np.histogram(score[grp == k], bins=b, density=True)
    ax.step(b, np.r_[h, h[-1]], where="post", color=c, label=lab)
ax.set(xlabel="classifier's out-of-fold probability that a song is from the older round (IDs ≤ 1000)", ylabel="density", xlim=(0, 1))
ax.legend(loc="upper center")
finish(fig, "The two collection rounds sound different",
       f"Logistic regression on the 195 song-mean features, 5-fold CV. If the groups sounded alike, both curves would overlap; AUC {auc:.2f}",
       "fig10_song_groups.png")
