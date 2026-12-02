"""Build the final report as an IEEE-style two-column Word document (no third-party packages).

Output: report/arousal_report_ieee.docx
Figures: figures/report/*.png (python3 make_report_figures.py)
Inline markup in the text below: **bold**, *italic*, _{subscript}, ^{superscript}, `code`.
Run: python3 build_report_docx.py
"""
import os
import re
import struct
import zipfile
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ROOT, "figures", "report")
OUT = os.path.join(ROOT, "report", "arousal_report_ieee.docx")

COL_W = 5040          # one column, dxa (3.5 in)
EMU_PER_IN = 914400

# ----------------------------------------------------------------------------- content
TITLE = "Predicting Song Arousal from Frame-Level Audio Features: How to Summarise a Song"
AUTHORS = ["Lynn Olleik, Adam Manasfi", "American University of Beirut",
           "lfo00@mail.aub.edu, amm135@mail.aub.edu"]

ABSTRACT = (
    "We predict the static arousal rating of a song, how calm or energetic it is perceived to be on a 1–9 scale, "
    "from openSMILE audio features for 1,000 songs of the DEAM dataset. Each song is described by 87 time steps × "
    "260 feature columns, so the central design question is how to summarise each column over time. Using nested "
    "cross-validation, we compare summary statistics and linear and non-linear regressors, and we estimate a noise "
    "ceiling from rater disagreement. The mean of each column already gives R² = 0.756 once the 65 delta-mean columns, "
    "which average to about zero, are removed. Adding the standard deviation and the 10th, 50th and 90th percentiles "
    "raises an RBF support vector regressor to R² = 0.767 (RMSE 0.629, r = 0.876), about 90% of the estimated "
    "ceiling of 0.85. Higher-order statistics, temporal trends, PCA and 744 additional songs from an earlier "
    "collection round do not help, and a learning curve suggests that further gains require new kinds of features "
    "rather than more songs.")
INDEX_TERMS = "music emotion recognition, arousal, openSMILE, support vector regression, DEAM, feature summarisation."

# Blocks: ("h1", text) ("h2", text) ("p", text) ("eq", text, number) ("table", number, caption, header, rows, widths)
#         ("fig", file, number, caption, width_in) ("ref", text)
BODY = [
    ("h1", "Introduction"),
    ("p", "Music emotion recognition (MER) aims to predict the emotion that a piece of music conveys from its audio. "
          "A widely used representation is Russell’s circumplex model [2], in which emotion is described by two continuous "
          "dimensions: valence (pleasant to unpleasant) and arousal (calm to energetic). This work studies arousal only."),
    ("p", "We predict one static arousal value per song from frame-level openSMILE features [3] supplied with the DEAM "
          "dataset [1]. Because the features form a time series of 87 frames per song, the central design question is how "
          "to turn each song into a fixed-length input without discarding the information that matters. We address three "
          "questions: (1) which summary of each feature’s time series works best; (2) whether non-linear regressors "
          "outperform a linear one on these summaries; and (3) how close the best model comes to the noise ceiling set by "
          "rater disagreement, and what limits further gains."),
    ("p", "Our contributions are a systematic comparison of temporal summary statistics under nested cross-validation, an "
          "estimate of the noise ceiling, a distribution analysis that explains why the mean is a strong summary, and a "
          "learning-curve analysis of what limits the best model."),

    ("h1", "Dataset"),
    ("h2", "Songs and Labels"),
    ("p", "DEAM [1] contains 1,802 songs with continuous and static emotion annotations. We use the 1,000 songs with IDs "
          "1001–2000. Songs with IDs up to 1000 are left out because their supplied features were computed from the full "
          "songs rather than the 45-s excerpts that were rated (Section VI-B); songs 2001–2058 are held back for later use."),
    ("p", "Each 45-s excerpt was rated by about 10 crowd workers on a 1–9 arousal scale. The target, `arousal_mean`, is "
          "the mean of those ratings. Across the 1,000 songs it has mean 4.67 and standard deviation 1.30 (variance 1.70). "
          "The dynamic (per-frame) annotations are not used."),
    ("h2", "Features"),
    ("p", "Each song comes with an openSMILE feature file based on the ComParE feature set [4]. openSMILE computes 65 "
          "low-level descriptors (LLDs) from short audio frames, together with their deltas (frame-to-frame changes). "
          "Every 0.5 s, it summarises a 1-s window of each LLD and each delta by its mean and standard deviation, giving "
          "65 × 4 = 260 columns per time step (Table I). We drop the first row, a placeholder at *t* = 0, which leaves 87 "
          "rows per song. One song is therefore an 87 × 260 matrix, and the dataset holds about 22.6 million values."),
    ("table", "I", "openSMILE Low-Level Descriptor Groups",
     ["LLD group", "LLDs", "Cols", "Examples"],
     [["Loudness, energy", "4", "16", "loudness, RMS energy, zero-crossing rate"],
      ["Spectral shape", "55", "220", "26 auditory bands, 14 MFCCs, flux, centroid, roll-off"],
      ["Voice, pitch", "6", "24", "F0, voicing probability, jitter, shimmer, HNR"]],
     [1250, 560, 560, 2670]),

    ("h1", "Method"),
    ("h2", "Temporal Summarisation"),
    ("p", "Standard regressors need one fixed-length vector per song, and 1,000 songs cannot support 22,620 raw inputs "
          "each. We therefore replace the 87 values of each column with a few summary statistics (Table II) and compare "
          "several combinations of them."),
    ("table", "II", "Summary Statistics Computed per Column",
     ["Statistic", "What it captures"],
     [["mean", "the typical level"],
      ["std", "variation within the song"],
      ["p10, p50, p90", "the low end, the median and the peaks"],
      ["skewness, kurtosis", "asymmetry and heavy tails"],
      ["slope", "a linear trend over the 45 s"],
      ["seg1, seg2, seg3", "the mean of each third of the clip"]],
     [1700, 3340]),
    ("p", "**Dropping the delta means.** A delta is a frame-to-frame change, so its average over a song telescopes to the "
          "difference between the last and first values divided by the number of steps:"),
    ("eq", "(1/*T*) Σ_{t=1}^{T} (*x*_{t+1} − *x*_{t}) = (*x*_{T+1} − *x*_{1}) / *T* ≈ 0", "1"),
    ("p", "The 65 delta-mean columns therefore carry almost no song-level information; their between-song share of "
          "variance is about zero. We remove them, which leaves 195 columns: 65 LLD means, 65 LLD standard deviations and "
          "65 delta standard deviations. Every feature set below summarises these 195 columns."),
    ("h2", "Models"),
    ("p", "We compare four regressors implemented in scikit-learn [5]. Ridge regression uses standardised inputs, with the "
          "penalty α chosen from 25 log-spaced values between 10^{−1} and 10^{5}. Support vector regression (SVR) uses an "
          "RBF kernel on standardised inputs; the grid covers *C* ∈ {1, 3, 10, 30, 100}, ε ∈ {0.1, 0.3, 0.5, 0.8} and "
          "γ = γ_{scale} / *p*, with γ_{scale} ∈ {0.03, 0.1, 0.3, 1, 3} and *p* the number of inputs, so one grid suits "
          "every feature-set size. No selected value lay at the edge of its grid. A random forest (300 trees) and "
          "histogram gradient boosting serve as tree-based comparisons."),
    ("h2", "Evaluation Protocol"),
    ("p", "We use nested cross-validation. The outer loop is a shuffled 5-fold split of the 1,000 songs, so each test fold "
          "contains 200 songs never seen in training. Inside each training fold, a 5-fold grid search selects the "
          "hyperparameters, and standardisation is fitted on training songs only. Out-of-fold predictions for all 1,000 "
          "songs are pooled to compute R², RMSE and Pearson *r*. The procedure is repeated for three outer splits "
          "(seeds 0, 1, 2) and the scores are averaged."),
    ("p", "R² is the main metric because it is scale-free, compares the model with always predicting the mean label, and "
          "allows the noise ceiling to be expressed on the same scale. RMSE and *r* rank the models identically."),
    ("h2", "Noise Ceiling"),
    ("p", "Each label is the mean of about 10 noisy ratings, so part of its variance is rater noise that no model can "
          "predict. For song *s* with *n*_{s} raters and rater standard deviation σ_{s}, the noise variance of the mean is "
          "σ^{2}_{s} / *n*_{s}. Averaging over the *S* songs gives the best achievable R²:"),
    ("eq", "*R*^{2}_{max} = 1 − [(1/*S*) Σ_{s} σ^{2}_{s} / *n*_{s}] / Var(*ȳ*)", "2"),
    ("pn", "For DEAM songs 1001–2000 the average noise variance is 0.248 and the label variance is 1.70, so "
           "*R*^{2}_{max} ≈ 1 − 0.248 / 1.70 ≈ 0.85. A model scoring above this on unseen songs would be fitting rater noise."),

    ("h1", "Results"),
    ("h2", "Mean Baseline and Delta Means"),
    ("p", "Table III reports ridge regression on the mean of each column for one outer split. Removing the 65 delta means "
          "improves every metric, and it did so in 10 of 10 random splits (+0.016 R² on average). Removing the delta "
          "standard deviations as well hurts, so frame-to-frame variability is informative even though its average is not."),
    ("table", "III", "Ridge on Column Means (Seed 0)",
     ["Columns", "R²", "RMSE", "r"],
     [["all 260", "0.731", "0.676", "0.855"],
      ["without delta means (195)", "**0.745**", "**0.658**", "**0.863**"],
      ["without any deltas (130)", "0.721", "0.688", "0.849"]],
     [2340, 900, 900, 900]),
    ("h2", "Linear Versus Non-Linear Models"),
    ("p", "On the 195 means, the RBF SVR performs best (Table IV). The tree ensembles fall below the linear model, "
          "plausibly because 1,000 songs are few for learning many axis-aligned splits on 195 correlated, continuous "
          "inputs, whereas an RBF kernel suits smooth relationships. We keep ridge and SVR for the remaining experiments."),
    ("table", "IV", "Model Comparison on 195 Column Means (Seed 0)",
     ["Model", "R²"],
     [["SVR (RBF kernel)", "**0.757**"],
      ["Ridge regression", "0.745"],
      ["Histogram gradient boosting", "0.735"],
      ["Random forest (300 trees)", "0.727"]],
     [3240, 1800]),
    ("h2", "Richer Summary Statistics"),
    ("p", "Fig. 1 compares six sets of statistics, averaged over three outer splits. Only the percentiles help: adding "
          "p10, p50 and p90 to the mean and standard deviation raises SVR from 0.756 to 0.767 and ridge from 0.743 to "
          "0.760, consistently across splits. Skewness, kurtosis and slope make results worse; estimated from only 87 "
          "rows, they are noisy and add more variance than signal. Segment means do not help either, which suggests "
          "that when a change occurs within the 45-s clip matters little for the song-level rating. Adding the standard "
          "deviation alone hurts ridge (0.728) but leaves SVR almost unchanged (0.753)."),
    ("fig", "fig1_feature_sets.png", "1",
     "Arousal R² on unseen songs for each set of statistics per column (number of inputs in brackets), ridge (grey) "
     "and SVR (blue). Nested 5-fold CV, mean of three outer splits. The dashed line marks the mean-only SVR.", 3.4),
    ("h2", "Best Model"),
    ("p", "The best model is the RBF SVR on 975 inputs (mean, standard deviation, p10, p50 and p90 of each of the 195 "
          "columns). It reaches R² = 0.767 (range 0.762–0.771 over the three splits), RMSE = 0.629 on the 1–9 scale "
          "and *r* = 0.876, about 90% of the 0.85 noise ceiling."),

    ("h1", "Analysis"),
    ("h2", "Why the Mean Works, and Where It Falls Short"),
    ("p", "To see what the mean discards, we measured for each of the 260 columns how concentrated a song’s rows are "
          "relative to the differences between songs, using the between-song share of variance (an intraclass "
          "correlation):"),
    ("eq", "ICC = σ^{2}_{b} / (σ^{2}_{b} + σ^{2}_{w})", "3"),
    ("pn", "where σ^{2}_{b} is the variance of the song means across songs and σ^{2}_{w} is the average within-song "
          "variance. An ICC near 1 means each song sits at one value, so the mean loses little. Only 56 of the 260 columns "
          "have ICC above 0.5, and the highest is 0.82 (the mean of MFCC 1). The columns most correlated with arousal "
          "mostly have ICC between 0.5 and 0.8."),
    ("fig", "fig2_heatmaps.png", "2",
     "Distribution heatmaps for songs 1001–2000 sorted by arousal (calm at the bottom). Each row is one song’s histogram "
     "of its 87 values over 30 shared bins. (a) MFCC 1 (mean): a narrow band that shifts with arousal. (b) logHNR Δ "
     "(std), log-scale bins: calm songs spread over many values, energetic songs sit in a tighter band.", 3.4),
    ("p", "Fig. 2 shows two columns. For MFCC 1 (mean), with ICC 0.82 and |*r*| = 0.70 with arousal, each song’s values "
          "sit in a narrow band that shifts steadily with arousal while its width stays the same; here the mean captures "
          "nearly everything. For the standard deviation of the logHNR delta, with ICC 0.10 and |*r*| = 0.63, calm songs "
          "spread across many values while energetic songs sit in a tighter band. The spread itself tracks arousal "
          "(|*r*| = 0.54 between each song’s standard deviation and arousal), which the mean cannot see. This explains "
          "the results of Section IV-C: the mean carries most of the signal, so it alone reaches 0.756, while the spread "
          "and percentiles add a smaller but consistent +0.011."),
    ("h2", "Learning Curve"),
    ("p", "Fig. 3 shows test R² as a function of the number of training songs, using nested random subsets of each "
          "fold’s 800 training songs with hyperparameters tuned on those songs only. Test R² still rises, but slowly: "
          "about +0.02 per doubling for every model. If the trend continued, 1,600 songs would give roughly 0.78–0.79, "
          "well short of the ceiling. Ridge fits its own training songs to only about 0.80, so a linear model is limited "
          "by what it can extract from these features. The best SVR fits its training songs to about 0.86 but scores "
          "0.767 on unseen songs, a gap of about 0.10."),
    ("fig", "fig3_learning_curve.png", "3",
     "Learning curve for arousal: test R² on 200-song folds versus training-set size (log scale), mean of three outer "
     "splits. Dashed: the best model evaluated on its own training songs.", 3.4),

    ("h1", "Negative Results"),
    ("p", "Two further ideas scored at or below the simpler models they were meant to improve (Table V)."),
    ("table", "V", "Approaches That Did Not Improve Arousal R²",
     ["Approach", "Best R²", "Reference"],
     [["PCA on frames, then summarise", "0.752", "0.756"],
      ["PCA on song means", "0.753", "0.756"],
      ["Adding 744 older DEAM songs", "0.725", "0.752"]],
     [2840, 1100, 1100]),
    ("h2", "Principal Component Analysis"),
    ("p", "We applied PCA at the frame level before summarising and at the song level after averaging, keeping 90%, 95% "
          "or 99% of the variance, with PCA fitted on training songs only. Keeping more components always scored better, "
          "and using all features without PCA was best (reference: SVR on 195 means, 0.756). PCA keeps the directions of "
          "largest variance, which are not necessarily those related to arousal, and ridge already shrinks low-variance "
          "directions softly, so cutting them off only loses information."),
    ("h2", "Songs from an Earlier Collection Round"),
    ("p", "Because the supplied features for IDs up to 1000 were computed from full songs, we re-extracted features for "
          "all songs from the excerpt MP3 files with openSMILE 2.6. On songs 1001–2000 our extraction matches the "
          "supplied files (median error 0.015% of a column’s standard deviation) and gives the same scores. We then "
          "added the 744 older songs to the training side only, always testing on songs 1001–2000 (reference: SVR on "
          "800 training songs, 0.752)."),
    ("p", "The extra songs hurt in every variant: unchanged (0.687), with labels rescaled to the main set’s mean and "
          "standard deviation (0.700), and with a group-indicator feature (0.725). The two collection rounds differ in "
          "their raters (100 versus 93 workers, 6 in common), their label distributions (arousal mean 5.01 versus 4.67) "
          "and their music: a logistic regression separates the two groups from their audio features with AUC = 0.87. "
          "The relationship between features and ratings shifts between rounds, so the older songs behave as a related "
          "but different dataset."),

    ("h1", "Discussion and Limitations"),
    ("p", "The features suit arousal well. Loudness, energy, spectral brightness and timbre are acoustic correlates of "
          "how energetic music sounds, and a mean over 45 s already captures most of what they convey. Richer summaries "
          "help only a little because, for most relevant columns, a song’s values form a band that moves with arousal "
          "while keeping its width."),
    ("p", "The remaining gap to the ceiling (0.767 versus 0.85) is mostly variance rather than bias, since the best model "
          "fits its training songs to about 0.86. Selecting statistics per feature could reduce the 975 inputs to the "
          "useful ones; we expect at most +0.01 to +0.03 from this. New information, such as tempo, rhythm or pretrained "
          "audio embeddings, could do more, since the 65 descriptors say little about rhythm."),
    ("p", "This study has four limitations. First, all results come from one dataset and one collection round, and "
          "Section VI-B shows that models do not transfer cleanly even to another DEAM round. Second, with about 10 "
          "raters per song, around 15% of the label variance is rater noise, so differences of 0.005 R² or less are "
          "within split-to-split variation. Third, the noise ceiling assumes independent rater errors; shared biases "
          "would make the true ceiling lower. Fourth, about a dozen feature sets were compared on the same 1,000 songs; "
          "hyperparameters were tuned inside each training fold, but choosing the best feature set from cross-validated "
          "scores is itself a mild selection effect that a final test on songs set aside from the start would remove."),

    ("h1", "Conclusion and Future Work"),
    ("p", "Summarising each openSMILE column by its mean, standard deviation and 10th, 50th and 90th percentiles, and "
          "fitting an RBF SVR, predicts static arousal on 1,000 DEAM songs with R² = 0.767, about 90% of the 0.85 noise "
          "ceiling. The mean alone achieves most of this (0.756); removing the delta means and adding percentiles were "
          "the two changes that helped, while PCA, higher-order statistics, trends and an earlier collection round did not."),
    ("p", "Future work will (1) select statistics per feature, keeping a statistic only when it predicts arousal beyond "
          "that feature’s mean, with the threshold tuned inside the training folds; (2) add tempo and rhythm descriptors "
          "and pretrained audio embeddings; and (3) evaluate the final model once on songs not used in any model or "
          "feature-set choice."),

    ("refs", None),
    ("ref", "[1]\tA. Aljanaki, Y.-H. Yang, and M. Soleymani, “Developing a benchmark for emotional analysis of music,” "
            "*PLoS ONE*, vol. 12, no. 3, Art. no. e0173392, 2017."),
    ("ref", "[2]\tJ. A. Russell, “A circumplex model of affect,” *J. Pers. Soc. Psychol.*, vol. 39, no. 6, "
            "pp. 1161–1178, 1980."),
    ("ref", "[3]\tF. Eyben, M. Wöllmer, and B. Schuller, “openSMILE: The Munich versatile and fast open-source audio "
            "feature extractor,” in *Proc. ACM Int. Conf. Multimedia*, 2010, pp. 1459–1462."),
    ("ref", "[4]\tB. Schuller *et al.*, “The INTERSPEECH 2013 computational paralinguistics challenge: Social signals, "
            "conflict, emotion, autism,” in *Proc. INTERSPEECH*, 2013, pp. 148–152."),
    ("ref", "[5]\tF. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, "
            "pp. 2825–2830, 2011."),
]

# ----------------------------------------------------------------------------- XML helpers
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')
TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\}|`.+?`|\t)")


def run(text, bold=False, italic=False, va=None, mono=False, size=None, smallcaps=False):
    props = ""
    if mono:
        props += '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
    if bold:
        props += "<w:b/>"
    if italic:
        props += "<w:i/>"
    if smallcaps:
        props += "<w:smallCaps/>"
    if size:
        props += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    if va:
        props += f'<w:vertAlign w:val="{va}"/>'
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    if text == "\t":
        return f"<w:r>{rpr}<w:tab/></w:r>"
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def runs(text, bold=False, italic=False, size=None):
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append(run(part[2:-2], bold=True, italic=italic, size=size))
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            out.append(run(part[1:-1], bold=bold, italic=not italic, size=size))
        elif part.startswith("_{"):
            out.append(run(part[2:-1], bold=bold, italic=italic, va="subscript", size=size))
        elif part.startswith("^{"):
            out.append(run(part[2:-1], bold=bold, italic=italic, va="superscript", size=size))
        elif part.startswith("`"):
            out.append(run(part[1:-1], bold=bold, italic=italic, mono=True, size=size - 1 if size else 18))
        else:
            out.append(run(part, bold=bold, italic=italic, size=size))
    return "".join(out)


def para(content, style=None, extra_ppr=""):
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + extra_ppr
    return f"<w:p><w:pPr>{ppr}</w:pPr>{content}</w:p>"


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def drawing(rid, pid, name, alt, width_in, path):
    w, h = png_size(path)
    cx = int(width_in * EMU_PER_IN)
    cy = int(cx * h / w)
    return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
            f'<wp:docPr id="{pid}" name="Picture {pid}" descr="{escape(alt, {chr(34): "&quot;"})}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
            f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            '</wp:inline></w:drawing></w:r>')


def table(header, rows, widths):
    assert sum(widths) <= COL_W, widths
    total = sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    rule = '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>' \
           '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
           f'<w:tblBorders>{rule}</w:tblBorders><w:tblLayout w:type="fixed"/>'
           '<w:tblCellMar><w:left w:w="60" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar>'
           f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    def is_num(t):
        try:
            float(t.strip("*"))
            return True
        except ValueError:
            return False
    numeric = [ci > 0 and all(is_num(r[ci]) for r in rows) for ci in range(len(header))]
    for ri, row in enumerate([header] + rows):
        cells = []
        for ci, (txt, w) in enumerate(zip(row, widths)):
            border = ('<w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders>'
                      if ri == 0 else "")
            jc = "center" if numeric[ci] else "left"
            content = runs(txt, bold=False) if ri else runs(txt, bold=True)
            cell_para = para(content, "TableText", '<w:jc w:val="' + jc + '"/>')
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{border}</w:tcPr>{cell_para}</w:tc>')
        hdr = "<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if ri == 0 else "<w:trPr><w:cantSplit/></w:trPr>"
        out.append(f"<w:tr>{hdr}{''.join(cells)}</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


# ----------------------------------------------------------------------------- document
def build_document():
    images = []  # (rid, filename)
    parts = []
    parts.append(para(runs(TITLE), "Title"))
    for i, line in enumerate(AUTHORS):
        parts.append(para(runs(line, italic=(i == 1)), "Author"))
    # end of the one-column title section
    parts.append('<w:p><w:pPr><w:pStyle w:val="Author"/><w:sectPr>'
                 '<w:pgSz w:w="12240" w:h="15840"/>'
                 '<w:pgMar w:top="1080" w:right="900" w:bottom="1440" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
                 '<w:cols w:space="720"/></w:sectPr></w:pPr></w:p>')
    parts.append(para(run("Abstract", bold=True, italic=True) + run("—", bold=True) + runs(ABSTRACT, bold=True), "Abstract"))
    parts.append(para(run("Index Terms", bold=True, italic=True) + run("—", bold=True) + runs(INDEX_TERMS, bold=True), "Abstract"))

    h1 = h2 = 0
    pid = 1
    for block in BODY:
        kind = block[0]
        if kind == "h1":
            h2 = 0
            parts.append(para(run(f"{ROMAN[h1]}. ") + run(block[1]), "Heading1"))
            h1 += 1
        elif kind == "h2":
            parts.append(para(runs(f"{chr(ord('A') + h2)}. {block[1]}"), "Heading2"))
            h2 += 1
        elif kind == "p":
            parts.append(para(runs(block[1]), "BodyText"))
        elif kind == "pn":
            parts.append(para(runs(block[1]), "BodyText", '<w:ind w:firstLine="0"/>'))
        elif kind == "eq":
            parts.append(para(run("\t") + runs(block[1]) + run("\t") + run(f"({block[2]})"), "Equation"))
        elif kind == "table":
            _, num, caption, header, rows, widths = block
            parts.append(para(run(f"TABLE {num}"), "TableCaption"))
            parts.append(para(run(caption, smallcaps=True), "TableCaption", '<w:spacing w:after="60"/>'))
            parts.append(table(header, rows, widths))
            parts.append(para("", "AfterFloat"))
        elif kind == "fig":
            _, fname, num, caption, width = block
            rid = f"rIdImg{len(images) + 1}"
            images.append((rid, fname))
            parts.append(para(drawing(rid, pid, fname, caption, width, os.path.join(FIG, fname)), "Figure"))
            pid += 1
            parts.append(para(run(f"Fig. {num}. ") + runs(caption), "Caption"))
        elif kind == "refs":
            parts.append(para(run("References"), "Heading1"))
        elif kind == "ref":
            parts.append(para(runs(block[1]), "Reference"))

    sect = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1080" w:right="900" w:bottom="1440" w:left="900" w:header="720" w:footer="720" w:gutter="0"/>'
            '<w:cols w:num="2" w:space="360"/></w:sectPr>')
    body = "".join(parts) + sect
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{body}</w:body></w:document>', images


def style(sid, name, ppr="", rpr="", based="Normal", next_="BodyText"):
    return (f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{sid}"><w:name w:val="{name}"/>'
            f'<w:basedOn w:val="{based}"/><w:next w:val="{next_}"/><w:qFormat/>'
            f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>")


def sz(pt):
    return f'<w:sz w:val="{int(pt * 2)}"/><w:szCs w:val="{int(pt * 2)}"/>'


STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          '<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
          'w:eastAsia="Times New Roman" w:cs="Times New Roman"/>' + sz(10) + '<w:lang w:val="en-US"/></w:rPr></w:rPrDefault>'
          '<w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
          '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
          + style("Title", "Title", '<w:jc w:val="center"/><w:spacing w:before="0" w:after="240"/>', sz(24), next_="Author")
          + style("Author", "Author", '<w:jc w:val="center"/><w:spacing w:after="20"/>', sz(11), next_="Author")
          + style("Abstract", "Abstract", '<w:jc w:val="both"/><w:spacing w:before="200" w:after="0"/><w:ind w:firstLine="200"/>', sz(9))
          + style("BodyText", "Body Text IEEE", '<w:jc w:val="both"/><w:ind w:firstLine="200"/>', "")
          + style("Heading1", "IEEE Heading 1", '<w:keepNext/><w:jc w:val="center"/><w:spacing w:before="240" w:after="100"/><w:outlineLvl w:val="0"/>',
                  '<w:smallCaps/>' + sz(10))
          + style("Heading2", "IEEE Heading 2", '<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:outlineLvl w:val="1"/>',
                  '<w:i/>' + sz(10))
          + style("Equation", "Equation", '<w:tabs><w:tab w:val="center" w:pos="2520"/><w:tab w:val="right" w:pos="5040"/></w:tabs>'
                  '<w:spacing w:before="80" w:after="80"/>', "")
          + style("TableCaption", "Table Caption", '<w:keepNext/><w:jc w:val="center"/><w:spacing w:before="160"/>', sz(8))
          + style("TableText", "Table Text", "", sz(8))
          + style("AfterFloat", "After Float", '<w:spacing w:after="80"/>', sz(4))
          + style("Figure", "Figure", '<w:keepNext/><w:jc w:val="center"/><w:spacing w:before="160" w:after="40"/>', "")
          + style("Caption", "Fig Caption", '<w:jc w:val="both"/><w:spacing w:after="160"/>', sz(8))
          + style("Reference", "Reference", '<w:jc w:val="both"/><w:tabs><w:tab w:val="left" w:pos="340"/></w:tabs>'
                  '<w:ind w:left="340" w:hanging="340"/><w:spacing w:after="20"/>', sz(8))
          + '</w:styles>')

SETTINGS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:defaultTabStop w:val="360"/><w:characterSpacingControl w:val="doNotCompress"/>'
            '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
            '</w:settings>')


def content_types():
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            '</Types>')


ROOT_RELS = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
             '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
             '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
             '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
             '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
             '</Relationships>')


def doc_rels(images):
    rels = ['<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
            '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>']
    rels += [f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{f}"/>'
             for rid, f in images]
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(rels) + '</Relationships>')


CORE = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{escape(TITLE)}</dc:title><dc:creator>Lynn Olleik, Adam Manasfi</dc:creator>'
        '<dcterms:created xsi:type="dcterms:W3CDTF">2026-11-18T00:00:00Z</dcterms:created></cp:coreProperties>')
APP = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
       '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office Word</Application></Properties>')


def main():
    document, images = build_document()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types())
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/settings.xml", SETTINGS)
        z.writestr("word/_rels/document.xml.rels", doc_rels(images))
        z.writestr("docProps/core.xml", CORE)
        z.writestr("docProps/app.xml", APP)
        for _, f in images:
            z.write(os.path.join(FIG, f), f"word/media/{f}")
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
