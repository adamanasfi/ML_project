# Baseline: mean openSMILE features → static valence & arousal

## Goal

Predict each song's **static** emotion labels, `valence_mean` and `arousal_mean`, from the openSMILE features provided with DEAM. This baseline is the reference point for later experiments.

## Data

- **Songs:** the 1,000 songs with IDs 1001–2000 (MediaEval 2014 evaluation set). Each is a 45 s MP3 clip.
- **Excluded:**
  - IDs up to 1000: their feature files were computed from the full-length songs, not from the 45 s clips, so they don't match the labelled audio.
  - IDs 2001–2058 (58 full-length songs, 2015 set): kept aside for later.
- **Features:** `archive/features/features/{id}.csv`.
  - One row per 0.5 s window, 88–89 rows per song, covering 0–44 s.
  - 260 columns: 65 low-level descriptors (LLDs), each summarised over the window as LLD mean, LLD std, delta mean and delta std (65 × 4).
- **Labels:** `static_annotations_averaged_songs_1_2000.csv`.
  - `valence_mean` and `arousal_mean`: the average of about 10 raters' scores on a 1–9 scale.

## Preprocessing

1. For each song, drop the first row (t = 0 s). Many of its values are 0, and `logHNR` is −100, a placeholder.
2. Average each of the 260 features over the remaining rows. Result: **1,000 songs × 260 features**.
3. Attach the two static labels. Song 1968's `arousal_mean` is kept as given (6.18), although its raters' individual scores average 6.8.

Output: `data/baseline_mean_features.csv` (columns: `song_id`, 260 feature means, `valence_mean`, `arousal_mean`).

## Model and evaluation

- **Model:** standardise the features, then ridge regression. The regularisation strength α is chosen from 25 values between 10⁻² and 10⁴, using only the training fold. One model per target.
- **Reference:** predict the training fold's average label for every song.
- **Evaluation:** 5-fold cross-validation, shuffled with `random_state=0`. Each song is predicted exactly once, by a model that did not see it during training.
- **Metrics:**
  - **R²**: share of between-song variation explained. 0 = no better than predicting the average, 1 = perfect.
  - **RMSE**: typical error, in label units on the 1–9 scale.
  - **r**: Pearson correlation between predictions and true labels.

## Results

| Target | Model | R² | RMSE | r |
|---|---|---|---|---|
| Valence | predict the average | 0.00 | 0.99 | — |
| Valence | ridge on 260 means | **0.43** | 0.75 | 0.66 |
| Arousal | predict the average | 0.00 | 1.30 | — |
| Arousal | ridge on 260 means | **0.73** | 0.68 | 0.86 |

## Interpretation

- **Arousal is predicted well; valence only moderately.** The feature set describes loudness, energy, brightness and timbre, which relate closely to arousal. It has no descriptors of tempo, rhythm, key, mode or harmony, the musical properties most associated with valence.
- **Averaging over rows discards a lot of variation.** For a typical feature, about 70% of its variance is within songs (median intraclass correlation 0.28 across the 260 features). Whether that variation helps predict the labels has not been tested yet.
- **The 65 delta-mean features are close to useless here.** Deltas are frame-to-frame differences, so averaged over a song they approximately telescope to (end value − start value) / number of frames. Their between-song share of variance is about 0. They are kept in this baseline only to keep it simple.

## Feature-subset comparison: removing delta features

Same model, same folds (5-fold CV, `random_state=0`):

| Target | Features | R² | RMSE | r |
|---|---|---|---|---|
| Valence | all 260 | 0.432 | 0.747 | 0.659 |
| Valence | no delta means (195) | **0.472** | **0.720** | **0.687** |
| Valence | no deltas at all (130) | 0.426 | 0.750 | 0.654 |
| Arousal | all 260 | 0.731 | 0.676 | 0.855 |
| Arousal | no delta means (195) | **0.745** | **0.658** | **0.863** |
| Arousal | no deltas at all (130) | 0.721 | 0.688 | 0.849 |

Robustness check over 10 different random 5-fold splits, R² change compared with all 260:

| Features | Valence | Arousal | Better than all 260 |
|---|---|---|---|
| no delta means (195) | +0.038 | +0.016 | 10/10 splits, both targets |
| no deltas at all (130) | −0.002 | −0.006 | 3/10 (valence), 1/10 (arousal) |

Conclusions:

- **Drop the 65 delta means.** Averaged over a song they are noise, and removing them improves both targets consistently.
- **Keep the 65 delta stds.** They describe how jumpy each LLD is within a 0.5 s window. Removing them loses about 0.04 R² on valence compared with the 195-feature set.
- **The 195-feature set is the new reference** for later experiments.

## Non-linear models (195 features)

Nested CV: the same outer 5 folds (`random_state=0`), with hyperparameters tuned by an inner 5-fold grid search on the training part only.

| Target | Model | R² | RMSE | r |
|---|---|---|---|---|
| Valence | ridge | **0.472** | **0.720** | **0.687** |
| Valence | SVR (RBF kernel) | 0.448 | 0.736 | 0.671 |
| Valence | random forest | 0.449 | 0.735 | 0.672 |
| Valence | gradient boosting | 0.450 | 0.735 | 0.672 |
| Arousal | ridge | 0.745 | 0.658 | 0.863 |
| Arousal | SVR (RBF kernel) | **0.757** | **0.642** | **0.870** |
| Arousal | random forest | 0.727 | 0.681 | 0.854 |
| Arousal | gradient boosting | 0.735 | 0.670 | 0.858 |

SVR grid: C 1–100, γ 10⁻⁴–10⁻², ε 0.1–0.5. Random forest: 300 trees. Gradient boosting: up to 500 iterations.

Over 3 different outer splits, ridge vs SVR:

| Target | Ridge R² | SVR R² |
|---|---|---|
| Valence | 0.468–0.472 | 0.448–0.456 |
| Arousal | 0.741–0.745 | 0.755–0.758 |

Conclusions:

- **Valence:** none of the non-linear models beats ridge. All three land at about 0.45, against ridge's 0.47.
- **Arousal:** SVR gives a small but consistent gain over ridge, about +0.013 R² in every split. The tree models are worse than ridge.
- **The bottleneck is the features, not the model's linearity.** With 1,000 songs, the extra flexibility of non-linear models mostly adds variance. Removing the delta means (+0.04 valence R²) helped more than any change of model.

## Richer summaries of the rows

Instead of only the mean over each song's rows, each of the 195 per-row features (delta means excluded) is summarised with more statistics:

| Set | Statistics per feature | n features |
|---|---|---|
| mean | mean | 195 |
| + std | mean, std | 390 |
| + percentiles | mean, std, 10th/50th/90th percentile | 975 |
| + shape | mean, std, skewness, kurtosis | 780 |
| + trend | mean, std, linear slope over time | 585 |
| + segments | means of the 1st/2nd/3rd third of the rows, std | 780 |

Models: ridge (α from 10⁻¹ to 10⁵) and RBF SVR, with γ = γ_scale / n_features so one grid fits every set size. SVR grid: C 1–100, γ_scale 0.03–3, ε 0.1–0.8. Nested 5×5 CV, R² averaged over 3 outer splits (seeds 0, 1, 2). No chosen setting was at the edge of its grid.

| Features | Valence ridge | Valence SVR | Arousal ridge | Arousal SVR |
|---|---|---|---|---|
| mean | 0.470 | 0.452 | 0.743 | 0.756 |
| + std | 0.448 | 0.468 | 0.728 | 0.753 |
| + percentiles | 0.463 | **0.474** | 0.760 | **0.767** |
| + shape | 0.430 | 0.438 | 0.734 | 0.733 |
| + trend | 0.430 | 0.440 | 0.710 | 0.742 |
| + segments | 0.448 | 0.455 | 0.721 | 0.754 |

Best per target:

| Target | Model | R² | RMSE | r |
|---|---|---|---|---|
| Valence | SVR, + percentiles | 0.474 (0.467–0.481) | 0.719 | 0.688 |
| Arousal | SVR, + percentiles | 0.767 (0.762–0.771) | 0.629 | 0.876 |

Conclusions:

- **Percentiles are the only addition that helps.** With SVR they give the best result for both targets.
  - Arousal improves by about +0.011 R² over mean-only SVR, consistently across splits.
  - Valence improves by +0.004 over mean-only ridge, which is within split-to-split noise.
- **Skewness, kurtosis and slope make things worse.** On about 87 rows per song these are noisy estimates and mostly add noise.
- **Segments don't help.** This is consistent with the finding that the timing of events within a 45 s clip matters little.
- **Adding the std hurts ridge but helps SVR.**
- **Valence stays at about 0.47 however the rows are summarised.** The limit is what the 65 descriptors measure (nothing on harmony, key or mode), not the summary method.

## Frame-level PCA before summarising

Method:

- In each outer fold, standardisation and PCA are fitted on the **training songs' frames only**. That is about 70,000 frames of 0.5 s, with 260 or 195 features each.
- k is the number of components needed for 90 / 95 / 99 % of the frame variance.
- Every song's frames are projected onto the k components, then each component is summarised over the rows with either the mean (k features) or mean + std + p10 / p50 / p90 (5k features).
- Ridge and SVR, nested 5×5 CV, R² averaged over seeds 0, 1, 2.

| Input | Variance | k | Summary | Valence ridge | Valence SVR | Arousal ridge | Arousal SVR |
|---|---|---|---|---|---|---|---|
| 260 | 90% | 58–66 | mean | 0.403 | 0.418 | 0.714 | 0.742 |
| 260 | 90% | 58–66 | percentiles | 0.394 | 0.435 | 0.693 | 0.742 |
| 260 | 95% | 85–94 | mean | 0.448 | 0.462 | 0.729 | 0.751 |
| 260 | 95% | 85–94 | percentiles | 0.431 | 0.456 | 0.710 | 0.744 |
| 260 | 99% | 142–155 | mean | 0.469 | 0.467 | 0.725 | 0.742 |
| 260 | 99% | 142–155 | percentiles | 0.405 | 0.466 | 0.648 | 0.743 |
| 195 | 90% | 39–43 | mean | 0.401 | 0.422 | 0.714 | 0.734 |
| 195 | 90% | 39–43 | percentiles | 0.399 | 0.420 | 0.720 | 0.743 |
| 195 | 95% | 61–65 | mean | 0.449 | 0.464 | 0.726 | **0.752** |
| 195 | 95% | 61–65 | percentiles | 0.440 | 0.455 | 0.727 | 0.749 |
| 195 | 99% | 105–110 | mean | 0.465 | **0.469** | 0.725 | 0.750 |
| 195 | 99% | 105–110 | percentiles | 0.463 | **0.469** | 0.722 | 0.746 |

The same comparison without PCA (from above):

| Target | Without PCA | Best with PCA |
|---|---|---|
| Valence | ridge, 195 means: 0.470; SVR, 195 + percentiles: 0.474 | 0.469 |
| Arousal | SVR, 195 means: 0.756; SVR, 195 + percentiles: 0.767 | 0.752 |

Conclusions:

- **PCA does not improve accuracy.** At best it matches the no-PCA results (valence) or falls slightly short (arousal, −0.015 against the best).
- **Fewer components cost accuracy.** At 90% variance, valence drops to about 0.40–0.43. The low-variance directions that PCA discards still carry information about emotion. PCA keeps the directions that vary most across frames, and those are not necessarily the ones related to valence or arousal.
- **Ridge already deals with correlated features.** Its penalty shrinks low-variance directions softly, which works like a gentle, learned version of PCA. Cutting them off completely only loses information.
- **Percentiles stop helping after PCA.** For arousal they gave +0.011 on the original features but nothing on components. Percentiles of individual features, such as "how loud the loudest 10% of the song is", are more meaningful than percentiles of mixed components.
- **Removing the delta means is still better than keeping them.** At the same variance level, 195 needs about 30–45 fewer components and scores the same or better.
- **The practical use of PCA here is compression.** 195 → about 63 components (95%) keeps arousal at 0.752 and valence at 0.464 with a third of the features.

## PCA after averaging (song-level PCA)

Method: standardise the 1,000 × 195 (or 260) song means, fit PCA on the training songs only, keep 90 / 95 / 99 % of the variance, then ridge or SVR. Nested 5×5 CV, R² averaged over seeds 0, 1, 2.

In `evaluate_pca_after_mean.py`, as in `evaluate_pca.py`, the models standardise the components again. This equalises their scale (whitening), so noisy low-variance components are stretched to the same size as the important ones. A second run without that re-standardisation checks whether this matters.

| Input | Variance | k | Valence ridge | Valence SVR | Arousal ridge | Arousal SVR |
|---|---|---|---|---|---|---|
| 260 | 90% | 37–42 | 0.341 | 0.400 | 0.655 | 0.719 |
| 260 | 95% | 59–65 | 0.368 | 0.411 | 0.680 | 0.722 |
| 260 | 99% | 111–118 | 0.396 | 0.417 | 0.704 | 0.705 |
| 195 | 90% | 19–20 | 0.373 | 0.418 | 0.674 | 0.731 |
| 195 | 95% | 34–35 | 0.392 | 0.425 | 0.699 | 0.735 |
| 195 | 99% | 71–74 | 0.450 | 0.443 | 0.727 | 0.746 |

195 inputs, components **not** re-standardised:

| Variance | Valence ridge | Valence SVR | Arousal ridge | Arousal SVR |
|---|---|---|---|---|
| 90% | 0.381 | 0.416 | 0.690 | 0.736 |
| 95% | 0.400 | 0.426 | 0.710 | 0.742 |
| 99% | 0.456 | 0.448 | 0.738 | 0.753 |
| no PCA | **0.470** | 0.452 | 0.743 | **0.756** |

Conclusions:

- **Song-level PCA never beats using all the features.** The more components are kept, the better the score, and keeping all of them (no PCA) is best.
- **This is what theory predicts for ridge.** Ridge on standardised features already works along these same song-level principal components, shrinking each by d²/(d² + α), where d² is the component's variance. Principal component regression replaces that soft shrinkage with a hard cut-off. Discarding components removes information that ridge would only have down-weighted.
- **Whitening makes PCA slightly worse still**, by about 0.01–0.04. The previous frame-level PCA results are affected in the same way.
- **Song-level PCA is worse than frame-level PCA at the same variance level.** At 90% it keeps only 19–20 components, against about 40 at frame level, because song means are more correlated than frames.

## Re-extracting the features (all 1,744 clips)

The provided feature files for IDs ≤ 1000 were computed from the full songs, not the 45 s clips. To use those 744 songs, the features were re-extracted from the clip MP3s with `extract_features.py`, reproducing the provided format exactly:

- **Features:** openSMILE ComParE_2016 low-level descriptors (65) and their deltas (65), computed on the channel-averaged (mono) audio with a 10 ms frame step.
- **Windows:** one row every 50 LLD frames, each summarising the next 100 frames (1 s windows every 0.5 s) by their mean (`_amean`) and population std (`_stddev`). This gives the same 260 columns. Windows are counted in frames, not seconds: at 22,050 Hz a frame step is 221 samples, which explains the 0.501 s row step in three of the provided files.
- **MP3 decoding:** for 145 files the decoder does not recognise the MP3 header frame. It decodes that frame as 1,152 samples of silence and skips the gapless trimming, so the signal starts about 51 ms late. These cases are detected (the decoded length is a whole number of MP3 frames) and trimmed using each file's own encoder delay and padding values.
- **openSMILE output:** the last few frames repeat start times during the final buffer flush. Duplicates are dropped before the LLD and delta tables are joined.

Verification against the provided files for songs 1001–2000 (`compare_extracted.py`):

| Check | Result |
|---|---|
| Row counts | identical for all 1,000 songs |
| frameTime | identical (max difference 0.0000 s) |
| Values | median difference 0.015% of each column's spread; worst song 0.7% |
| Songs matching (< 1%) | 1,000 / 1,000 |

The 744 new songs have 88–89 rows each and no missing or invalid values. Output: `data/extracted_features/{id}.csv`.

Environment: `.venv` (Python 3.10, opensmile 2.6.0, numpy 2.2.6, scikit-learn 1.7.2; see `requirements.txt`). Run with `env -u PYTHONPATH`, because the ROS `PYTHONPATH` on this machine otherwise leaks into the venv. In this environment the earlier ridge, SVR and gradient boosting results reproduce exactly; random forest differs by about 0.003 R² because its randomness changed between scikit-learn versions.

## Adding the 744 songs (IDs ≤ 1000) to training

Test songs are always 1001–2000, in the usual outer folds. The extra songs are only ever added to the training side. Features: mean of the 195 re-extracted features. R² averaged over seeds 0, 1, 2.

First, our re-extracted features give the same results as the provided ones (800 training songs, means, ridge): valence 0.468 vs 0.470, arousal 0.742 vs 0.743.

| Training data | Valence ridge | Valence SVR | Arousal ridge | Arousal SVR |
|---|---|---|---|---|
| 800 only (reference) | **0.468** | 0.450 | 0.742 | **0.752** |
| 800 + 744, labels unchanged | 0.381 | 0.389 | 0.651 | 0.687 |
| 800 + 744, labels rescaled to the 800's mean/sd | 0.440 | 0.444 | 0.670 | 0.700 |
| 800 + 744, plus a group indicator feature | 0.425 | 0.433 | 0.671 | 0.725 |
| 744 only | 0.041 | 0.006 | 0.334 | 0.305 |

Correlation r between predictions and true labels, trained on the 744 only: valence 0.57–0.59, arousal 0.55–0.59. Trained on the 800: 0.67–0.69 and 0.86–0.87.

Why the extra songs hurt:

- **Different labels:**

  | | IDs ≤ 1000 | IDs 1001–2000 |
  |---|---|---|
  | Valence mean / sd | 4.79 / 1.37 | 4.99 / 0.99 |
  | Arousal mean / sd | 5.01 / 1.24 | 4.67 / 1.30 |

- **Different raters:** 100 vs 93 workers, with only 6 in common.
- **Different music:** a logistic regression separates the two groups from their mean audio features with a cross-validated AUC of 0.87.
- **Not a clip mix-up:** loudness and the dynamic arousal ratings correlate within songs to the same degree in both groups (median r ≈ +0.27 at a 2 s rater lag). So the clips for IDs ≤ 1000 are the excerpts that were rated.
- **More than a label offset:** rescaling the labels or adding a group indicator recovers part of the loss, but never beats the 800-only reference. Models trained on one group transfer poorly to the other, even in correlation, which ignores offsets and scale. The relationship between the features and the ratings differs between the two collection rounds.

Conclusion: for predicting the 1001–2000 songs, the extra 744 songs do not help as training data, with or without these corrections. They behave like a related but different dataset.

## Learning curve (arousal)

Same 200-song test folds as everywhere else. Training uses nested random subsets of each fold's 800 training songs, and hyperparameters are tuned on those songs only. R² is averaged over seeds 0, 1, 2. See `figures/fig13_learning_curve_arousal.png`.

| Training songs | 100 | 200 | 300 | 400 | 600 | 800 |
|---|---|---|---|---|---|---|
| Ridge, 195 means: test | 0.618 | 0.675 | 0.713 | 0.723 | 0.738 | 0.743 |
| Ridge, 195 means: on its training songs | 0.834 | 0.807 | 0.802 | 0.794 | 0.795 | 0.795 |
| SVR, 195 means: test | 0.677 | 0.708 | 0.720 | 0.734 | 0.746 | 0.756 |
| SVR, 195 means: on its training songs | 0.860 | 0.833 | 0.831 | 0.823 | 0.836 | 0.842 |
| SVR, 975 statistics: test | 0.693 | 0.727 | 0.732 | 0.748 | 0.758 | **0.767** |
| SVR, 975 statistics: on its training songs | 0.860 | 0.861 | 0.870 | 0.862 | 0.861 | 0.863 |

Conclusions:

- **The curves are still rising, but slowly.** Doubling from 400 to 800 songs adds about +0.02 for every model. If that continues, another doubling to 1,600 songs would give roughly 0.78–0.79 for the best model, not 0.82.
- **Ridge is limited by what a linear model can extract from these features.** It reaches only about 0.80 even on its own training songs.
- **The best model has a train–test gap of about 0.10.** It fits its training songs to about 0.86, close to the 0.85 ceiling, but scores 0.767 on unseen songs. Better feature selection reduces this kind of gap, so it may recover part of it, perhaps +0.01–0.03, but not all.
- **A substantially higher arousal score needs features with new information** (tempo, rhythm, pretrained audio embeddings), not more songs or more pruning alone.

## Multilayer perceptron (arousal)

Inputs: the best feature set, 195 columns × (mean, std, p10, p50, p90) = 975. Model: standardise, then scikit-learn `MLPRegressor` (ReLU, Adam, batch 64, early stopping on 10% of the training songs, up to 1,000 epochs). The hidden layers and the L2 penalty α are tuned by inner 5-fold CV on RMSE. Same outer folds as everywhere else (seeds 0, 1, 2), predictions pooled over the 1,000 songs.

| Model, 975 inputs | RMSE | R² | r |
|---|---|---|---|
| MLP | 0.694 (0.688–0.698) | 0.716 | 0.849 |
| SVR (reference) | **0.629** | **0.767** | **0.876** |

- **Tuning:** grid of hidden (64), (128), (256), (128, 64) × α 0.01, 0.1, 1, 10, 30. Chosen in 15 of 15 folds: α = 30, with (128, 64) in 14 folds.
- **α = 30 is the optimum, not a grid-edge artefact.** A second grid of (128, 64), (256, 128) × α 30, 100, 300, 1,000, 3,000 was stopped after 4 folds. It chose α = 30 every time, and its fold scores were identical or worse (the one fold that chose (256, 128) scored 0.760 against 0.719).
- **Conclusion: the MLP is about 10% worse in RMSE than the SVR.** With about 640 training songs per inner fold, a network of about 130,000 weights overfits even at its best penalty. The SVR remains the best model.

## Log-transforming skewed features and robust spread statistics (arousal)

Same 195 columns and outer folds (seeds 0, 1, 2); ridge and SVR exactly as in `evaluate_rich.py`.

- **Log transform (C sets):** decided inside each outer training fold, without labels. A column is transformed if the skewness of its pooled training-song rows exceeds 2 in absolute value (about 132 of 195 columns in every fold). The transform is x → sign(x)·log(1 + |x|/s), with s the median |x| over the training rows; the statistics are then computed on the transformed rows.
- **Robust spread (B sets):** MAD = median absolute deviation from the median; IQR = p75 − p25.

| Set | Inputs | Ridge RMSE | Ridge R² | SVR RMSE | SVR R² | SVR r |
|---|---|---|---|---|---|---|
| A: mean, std, p10, p50, p90 (reference) | 975 | 0.639 | 0.760 | 0.629 | 0.767 | 0.876 |
| B1: mean, MAD, p10, p50, p90 | 975 | 0.643 | 0.757 | 0.629 | 0.767 | 0.876 |
| B2: mean, IQR, p10, p50, p90 | 975 | 0.645 | 0.755 | 0.630 | 0.766 | 0.875 |
| B3: mean, p10, p50, p90 | 780 | 0.640 | 0.759 | 0.628 | 0.768 | 0.876 |
| C1: log, then A | 975 | **0.628** | **0.768** | **0.610** | **0.780** | **0.884** |
| C2: log, then B1 | 975 | 0.629 | 0.767 | **0.610** | **0.781** | **0.884** |

RMSE change against A, per seed (0, 1, 2), negative = better:

| Set | Ridge | SVR |
|---|---|---|
| C1 | −0.010, −0.010, −0.013 | −0.019, −0.021, −0.016 |
| C2 | −0.010, −0.009, −0.010 | −0.021, −0.019, −0.017 |
| B1 | +0.005, +0.003, +0.004 | −0.004, +0.002, −0.000 |
| B3 | +0.000, −0.000, +0.002 | −0.002, −0.002, +0.000 |

Conclusions:

- **The log transform is the largest gain since the percentiles.** SVR RMSE falls from 0.629 to 0.610 (about 3% smaller errors) and R² rises from 0.767 to 0.780. Ridge improves from 0.760 to 0.768. The gain holds on every seed for both models. New best: SVR on log-transformed mean, std, p10, p50, p90 (C1), RMSE 0.610, R² 0.780, r 0.884.
- **Robust spread statistics do not help.** MAD and IQR in place of the std are within ±0.004 RMSE of the reference for SVR and slightly worse for ridge.
- **The std is redundant given the percentiles.** Dropping it (B3, 780 inputs) gives the same scores as A.
- **Open question:** the skewness was measured on rows pooled over all training songs, which mixes skewness within songs with differences between songs. The next section separates the two.

## Which skewness should decide the log? Within-song vs between-song (arousal)

All sets: mean, std, p10, p50, p90 of the 195 columns (975 inputs), same folds, ridge and SVR. The rules are decided inside each outer training fold, without labels:

| Set | Columns logged (mean per fold) | Rule | What is logged |
|---|---|---|---|
| A | 0 | none (reference) | — |
| P | 132 of 195 | \|skewness of pooled training rows\| > 2 (previous section) | rows, before summarising |
| W | 58 of 195 (all also in P) | \|median within-song skewness over training songs\| > 1 | rows, before summarising |
| Bw | 144 of 195 (128 also in P) | \|skewness of the training songs' means\| > 1 | rows, before summarising |
| S | 756 of 975 summaries | \|skewness of a summary across training songs\| > 1 | the song-level summaries, after summarising |

| Set | Ridge RMSE | Ridge R² | SVR RMSE | SVR R² | SVR r | SVR RMSE change vs A, per seed |
|---|---|---|---|---|---|---|
| A | 0.639 | 0.760 | 0.629 | 0.767 | 0.876 | — |
| P | 0.628 | 0.768 | 0.610 | 0.780 | 0.884 | −0.019, −0.021, −0.016 |
| W | 0.636 | 0.762 | 0.617 | 0.776 | 0.881 | −0.009, −0.014, −0.014 |
| Bw | 0.627 | 0.768 | 0.609 | 0.781 | 0.884 | −0.020, −0.025, −0.016 |
| S | **0.623** | **0.771** | **0.606** | **0.784** | **0.885** | −0.027, −0.023, −0.020 |

A and P reproduce the previous section exactly.

Conclusions:

- **The gain comes mainly from skewness between songs.** Choosing columns by between-song skewness (Bw) matches the pooled rule, while within-song skewness (W) picks only 58 columns and recovers about two-thirds of the gain. Most columns are not lopsided inside a song; their song-level values are lopsided across songs, with a few extreme songs stretching the scale.
- **Logging the summaries directly (S) is best.** It leaves each song's summaries as in A and only reshapes their distribution across songs. SVR: RMSE 0.606, R² 0.784, r 0.885; ridge: RMSE 0.623, R² 0.771. It beats P on every seed for both models, by a small margin (SVR −0.004 RMSE on average).
- **New best:** SVR on mean, std, p10, p50, p90 of the 195 columns, with each skewed summary log-transformed (rule decided on training songs). RMSE 0.606, R² 0.784, about 92% of the 0.85 noise ceiling.
- This is also the simplest version to explain: a standard preprocessing step applied to the song-level features, like standardisation.

## Per-feature statistic selection (arousal)

Idea: different features may need different statistics (a concentrated feature needs only its mean, a feature whose spread tracks arousal also needs its spread). Built on the best representation (set S above: mean, std, p10, p50, p90 of the 195 columns, skewed summaries logged). Two rules, each with its threshold tuned jointly with the model's hyperparameters in the inner 5-fold CV:

- **ICC rule (distribution, no labels):** a feature whose ICC on the training songs is ≥ t gets only its mean; the others get all five statistics. t ∈ {0 (means only), 0.5, 0.6, 0.7, 0.8, 1.01 (all five everywhere)}.
- **Partial-correlation rule (predictive):** the mean is always kept; another statistic of a feature is kept if its |partial correlation| with arousal given that feature's mean exceeds τ on the inner training songs. τ ∈ {0 (keep all), 0.05, 0.1, 0.15, 0.2, 0.3, 1.01 (means only)}.

| Set | Inputs kept (mean) | Ridge RMSE | Ridge R² | SVR RMSE | SVR R² | SVR r |
|---|---|---|---|---|---|---|
| ALL: all five statistics (reference, = S) | 975 | 0.623 | 0.771 | 0.606 | 0.784 | 0.885 |
| MEAN: means only | 195 | 0.641 | 0.758 | 0.631 | 0.765 | 0.875 |
| ICC rule | 975 | 0.623 | 0.771 | 0.606 | 0.784 | 0.885 |
| Partial-correlation rule | 970 (ridge), 961 (SVR) | 0.623 | 0.772 | 0.605 | 0.785 | 0.886 |

Thresholds chosen over the 15 outer folds: the ICC rule chose "all five everywhere" in 29 of 30 model fits (once t = 0.8, dropping the extra statistics of 1 feature). The partial-correlation rule chose τ = 0 (keep everything) in most folds and τ = 0.05 in the rest; per-seed RMSE changes against ALL are within ±0.002.

Conclusions:

- **Per-feature selection does not help: the inner CV keeps (almost) every statistic.** With the threshold free to choose anything from "means only" to "keep all", it picks "keep all" nearly every time, and the scores equal the reference.
- **The extra statistics are not noise.** Means only (195 inputs) is clearly worse: SVR RMSE 0.631 against 0.606. Statistics that look redundant for one feature still add a little in combination, and the SVR tolerates redundant inputs well.
- **The variance gap is not caused by too many inputs.** Pruning the inputs is not the way to close the remaining gap to the ceiling; that needs new information.

## Group ablation of the 65 descriptors (arousal)

Representation as in the best model (five statistics, skewed summaries logged). The 65 LLDs are split into five groups; each LLD contributes 3 of the 195 columns (its mean and std over the 1 s window, and its delta's std), each with 5 statistics. Every group is tested alone and left out, with ridge and SVR on the usual folds.

| Group | LLDs | Inputs | Alone: ridge R² | Alone: SVR RMSE | Alone: SVR R² | Left out: ridge ΔRMSE | Left out: SVR ΔRMSE |
|---|---|---|---|---|---|---|---|
| Loudness & energy (loudness, RASTA loudness, RMS energy, zero-crossing rate) | 4 | 60 | 0.703 | 0.679 | 0.728 | +0.008 | +0.006 |
| Auditory bands (26 RASTA-filtered bands) | 26 | 390 | 0.507 | 0.828 | 0.596 | +0.009 | +0.015 |
| MFCCs 1–14 | 14 | 210 | 0.648 | 0.707 | 0.706 | +0.006 | +0.008 |
| Other spectral (band energies, roll-offs, flux, centroid, entropy, variance, skewness, kurtosis, slope, sharpness, harmonicity) | 15 | 225 | **0.745** | **0.661** | **0.743** | **+0.031** | **+0.026** |
| Voice & pitch (F0, voicing, jitter ×2, shimmer, logHNR) | 6 | 90 | 0.615 | 0.793 | 0.629 | +0.004 | +0.005 |
| All groups (reference) | 65 | 975 | 0.771 | 0.606 | 0.784 | — | — |

ΔRMSE = RMSE without the group minus RMSE with all groups (positive = worse), mean over seeds 0, 1, 2. Leaving out a group made SVR worse on every seed for every group except voice & pitch (one seed −0.001).

Conclusions:

- **The "other spectral" group carries most of the arousal information.** On its own it reaches R² 0.745 (ridge) / 0.743 (SVR), close to all 65 descriptors together (0.771 / 0.784), and it is also the group whose removal costs the most (+0.026 SVR RMSE). Spectral flux, centroid, roll-off, band energies and sharpness describe how bright, dense and changeable the sound is.
- **Loudness & energy is very efficient but redundant.** Only 4 descriptors (60 inputs) give R² 0.728, yet removing them costs only +0.006: the spectral groups already encode loudness.
- **The auditory bands are weak alone but complementary.** They are the worst group alone (R² 0.596 with 390 inputs) but the second most unique in combination (+0.015 when removed).
- **Every group adds something; none hurts.** Removing any group raises the RMSE, consistent with the statistic-selection result, so dropping a group will not improve performance.

## Reproduce

```bash
python3 -m venv .venv && env -u PYTHONPATH .venv/bin/pip install -r requirements.txt
alias py='env -u PYTHONPATH .venv/bin/python'   # the scripts below also run with plain python3
python3 build_baseline_dataset.py   # writes data/baseline_mean_features.csv
python3 evaluate_baseline.py        # prints results for all 260, no delta means, no deltas
python3 evaluate_models.py [seed]   # ridge vs SVR vs random forest vs gradient boosting (about 4 min)
python3 build_rich_features.py      # writes data/rich_features.csv (11 statistics x 260 features)
python3 evaluate_rich.py [seeds]    # richer summaries, ridge and SVR (about 25 min for seeds 0 1 2)
python3 evaluate_pca.py [seeds]     # frame-level PCA at 90/95/99 % (about 20 min for seeds 0 1 2)
python3 evaluate_pca_after_mean.py [seeds]   # song-level PCA on the means (about 3 min)
py extract_features.py --ids 1-2000 --jobs 24   # re-extract features from the clips (about 7 min)
py compare_extracted.py             # verify against the provided features for 1001-2000
py evaluate_more_data.py [seeds]    # provided vs extracted features, +744 songs (slow: about 40 min)
py evaluate_label_shift.py [seeds]  # +744 songs with label-shift fixes (about 9 min)
python3 make_figures.py             # figures/fig01-fig10 (system Python, which has matplotlib; about 2 min)
python3 make_distribution_figures.py   # figures/fig11-fig12 + data/feature_concentration_arousal.csv
python3 evaluate_learning_curve.py [seeds]   # figures/fig13 + data/learning_curve_arousal.csv (about 10 min)
python3 evaluate_mlp.py [seeds]     # MLP on the 975 inputs, data/mlp_arousal.csv (about 18 min on 32 cores)
python3 evaluate_log_robust.py [seeds]   # log transform + robust spread, data/log_robust_arousal.csv (about 22 min)
python3 evaluate_skew_rules.py [seeds]   # within- vs between-song skewness rules, data/skew_rules_arousal.csv (about 19 min)
python3 evaluate_stat_selection.py [seeds]   # per-feature statistic selection, data/stat_selection_*.csv (about 40 min)
python3 evaluate_groups.py [seeds]  # LLD group ablation, data/group_ablation_arousal.csv (about 21 min)
```

Tested with numpy 1.21.5 and scikit-learn 0.23.2.

## Next steps (to compare against this baseline, same folds and seed)

- Supervised feature selection (fitted on training folds only). Unsupervised PCA did not help; see above.
- Later: test on the 58 held-out 2015 songs.
