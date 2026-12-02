# DEAM dataset: structure, labels and the 260 openSMILE features

DEAM (MediaEval Database for Emotional Analysis in Music) contains 1,802 royalty-free songs annotated with how much **valence** (negative ↔ positive emotion) and **arousal** (calm ↔ energetic) the music expresses. It combines the MediaEval "Emotion in Music" tasks of 2013–2015. Sources of the music: freemusicarchive.org, jamendo.com and MedleyDB. Licence: CC BY-NC.

This document describes the copy of the dataset in this project, as verified by inspecting the files.

---

## 1. Folder layout

```
archive/
├── DEAM_audio/MEMD_audio/{id}.mp3          1,802 MP3 files, one per song
├── features/features/{id}.csv              1,802 openSMILE feature files, one per song
└── DEAM_Annotations/annotations/
    ├── annotations averaged per song/
    │   ├── song_level/
    │   │   ├── static_annotations_averaged_songs_1_2000.csv      songs 2–2000 (1,744 songs)
    │   │   └── static_annotations_averaged_songs_2000_2058.csv   songs 2001–2058 (58 songs)
    │   └── dynamic (per second annotations)/
    │       ├── arousal.csv                 one row per song, values every 0.5 s
    │       └── valence.csv
    └── annotations per each rater/
        ├── song_level/                     every individual rater's static ratings
        └── dynamic (per second annotations)/arousal/{id}.csv, valence/{id}.csv
```

The song ID links all files: `{id}.mp3` ↔ `features/{id}.csv` ↔ the `song_id` rows of the annotation files.

## 2. Song groups

| Song IDs | Songs | Audio | Raters per song | Notes |
|---|---|---|---|---|
| ≤ 1000 | 744 | 45 s excerpts | 10 | 2014 development set. **The provided feature files were computed from the full songs, not from the 45 s clips**, so they don't line up with the audio or the labels. |
| 1001–2000 | 1,000 | 45 s excerpts | 9–10 | 2014 evaluation set. Features, audio and labels all match. |
| 2001–2058 | 58 | full songs (49 s – 10 min) | 5–6 | 2015 evaluation set. Labels are for the full songs. |

The 45 s excerpts were cut from a random point in each song.

## 3. Labels

### Static (song-level) labels

Each rater listened to the whole clip and gave one valence score and one arousal score on a **1–9 scale**. The averaged file gives, per song:

| Column | Meaning |
|---|---|
| `song_id` | the song's ID (a key, not a label) |
| `valence_mean`, `arousal_mean` | average of the raters' scores, the usual prediction targets |
| `valence_std`, `arousal_std` | spread of the raters' scores: how much they disagreed |

The 2001–2058 file has extra `*_max_*` and `*_min_*` columns. Header names contain leading spaces (for example `" valence_mean"`), so strip them when loading.

### Dynamic (time-continuous) labels

While listening, raters moved a slider continuously. The dataset authors resampled each rater's trace to **2 Hz** (every 0.5 s), dropped the **first 15 s** (ratings are unstable while raters settle in), and averaged across raters. Values lie in **[−1, +1]**. For the 45 s clips this gives 60 values per song, at 15.0, 15.5, …, 44.5 s. Raters react with a delay of roughly 2 s, so the curves lag behind the music.

### Rater noise

Each label is an average of only about 10 people, so it contains noise that no model can predict. For songs 1001–2000, this noise caps the achievable R² at roughly **0.85 for arousal** and **0.73 for valence**.

## 4. Feature files: format and how they were computed

Each `features/{id}.csv` is **semicolon-separated**:

- the first column is `frameTime` (seconds);
- the other **260 columns** are the features;
- each row describes a short stretch of audio. For a 45 s clip there are 88–89 rows, covering 0 s to about 44 s.

The features were extracted with **openSMILE**, using the 65 low-level descriptors (LLDs) of the INTERSPEECH 2013 ComParE feature set (openSMILE's `ComParE_2016` configuration contains the same 65). Step by step:

1. **Short frames:** the audio (channels averaged to mono) is cut into short frames, one every **10 ms**, each a few tens of milliseconds long. Each of the 65 LLDs is computed for every frame, giving 65 values every 10 ms.
2. **Deltas:** for each LLD, its **delta** is computed frame by frame: how much the LLD changed from one frame to the next, i.e. its rate of change. This gives another 65 values every 10 ms.
3. **Windows:** the frames are grouped into **1 s windows, one starting every 0.5 s**, so neighbouring windows overlap by half. `frameTime` is the start of the window. Within each window, openSMILE takes the **mean** and the **standard deviation** of each of the 130 signals (65 LLDs + 65 deltas).

So every row has:

| Statistic over the 1 s window | Count | Suffix in column name | What it describes |
|---|---|---|---|
| mean of the LLD | 65 | `_amean` | the descriptor's typical value in that second |
| standard deviation of the LLD | 65 | `_stddev` | how much the descriptor varied within that second |
| mean of the LLD's delta | 65 | `_de…_amean` | the descriptor's average rate of change in that second (rising vs falling) |
| standard deviation of the LLD's delta | 65 | `_de…_stddev` | how jumpy or irregular its changes were within that second |
| **Total** | **260** | | |

The delta is computed **before** the window statistics. The last two groups are therefore the mean and std *of the frame-by-frame changes*. They are not changes of the window means or stds from one row to the next.

## 5. Column names

A column name is built from these parts:

```
pcm_fftMag_mfcc_sma_de[3]_amean
│          │    │   │  │   └── statistic over the 1 s window: _amean (mean) or _stddev (standard deviation)
│          │    │   │  └────── index, for descriptors with several bands/coefficients
│          │    │   └───────── _de: delta (frame-to-frame change); absent for the descriptor itself
│          │    └───────────── _sma: smoothed with a short moving average over neighbouring frames
│          └────────────────── the descriptor (here: MFCC)
└───────────────────────────── pcm_ = computed from the waveform; pcm_fftMag_ = from the magnitude spectrum (FFT)
```

Column order:

- columns 1–130 are the 65 LLDs;
- columns 131–260 are the 65 deltas, in the same order;
- within each LLD, `_stddev` comes before `_amean`.

The four columns for one LLD, using F0 as an example:

| Column | Statistic |
|---|---|
| `F0final_sma_amean` | mean of F0 |
| `F0final_sma_stddev` | std of F0 |
| `F0final_sma_de_amean` | mean of F0's delta |
| `F0final_sma_de_stddev` | std of F0's delta |

For indexed descriptors, the index comes after `_de`: `audSpec_Rfilt_sma[0]_amean` and `audSpec_Rfilt_sma_de[0]_amean`.

## 6. The 65 low-level descriptors, in three groups

| Group | LLDs | Columns (× 4 statistics) |
|---|---|---|
| Loudness and energy | 4 | 16 |
| Spectral shape | 55 | 220 |
| Voice and pitch | 6 | 24 |
| **Total** | **65** | **260** |

### 6.1 Loudness and energy (4 LLDs)

How loud or energetic the sound is.

| LLD (column base name) | Meaning |
|---|---|
| `pcm_RMSenergy_sma` | root-mean-square energy of the waveform: overall signal level |
| `audspec_lengthL1norm_sma` | sum of the auditory spectrum (spectrum on a hearing-based frequency scale): a perceptual loudness estimate |
| `audspecRasta_lengthL1norm_sma` | the same sum after RASTA filtering, which removes very slow changes over time |
| `pcm_zcr_sma` | zero-crossing rate: how often the waveform crosses zero. High for noisy, percussive or bright sounds |

### 6.2 Spectral shape (55 LLDs)

How the sound's energy is spread across frequencies: its timbre (tone colour) and brightness.

| LLD (column base name) | Count | Meaning |
|---|---|---|
| `audSpec_Rfilt_sma[0]` … `[25]` | 26 | energy in 26 frequency bands spaced like human hearing (low → high), RASTA-filtered. Neighbouring bands are highly correlated |
| `pcm_fftMag_mfcc_sma[1]` … `[14]` | 14 | MFCCs 1–14 (mel-frequency cepstral coefficients): a compact description of the spectral envelope, i.e. timbre |
| `pcm_fftMag_fband250-650_sma` | 1 | energy in the 250–650 Hz band (low-mid) |
| `pcm_fftMag_fband1000-4000_sma` | 1 | energy in the 1–4 kHz band, where hearing is most sensitive |
| `pcm_fftMag_spectralRollOff25.0_sma`, `…50.0…`, `…75.0…`, `…90.0…` | 4 | frequency below which 25 / 50 / 75 / 90 % of the energy lies. Higher = brighter |
| `pcm_fftMag_spectralCentroid_sma` | 1 | the spectrum's "centre of mass": brightness |
| `pcm_fftMag_psySharpness_sma` | 1 | psychoacoustic sharpness: perceived brightness or harshness |
| `pcm_fftMag_spectralFlux_sma` | 1 | how fast the spectrum changes between frames; related to onsets and activity |
| `pcm_fftMag_spectralEntropy_sma` | 1 | how flat (noise-like) versus peaky (tonal) the spectrum is |
| `pcm_fftMag_spectralVariance_sma` | 1 | spread of the spectrum around its centroid |
| `pcm_fftMag_spectralSkewness_sma` | 1 | asymmetry of the spectrum |
| `pcm_fftMag_spectralKurtosis_sma` | 1 | peakedness of the spectrum |
| `pcm_fftMag_spectralSlope_sma` | 1 | overall tilt of the spectrum (how quickly energy falls off with frequency) |
| `pcm_fftMag_spectralHarmonicity_sma` | 1 | how harmonic or tonal the sound is |

### 6.3 Voice and pitch (6 LLDs)

These were designed for speech. On music they track the most prominent pitched source, often the vocals, and they're unreliable when many instruments overlap. F0 is 0 when no pitched sound is detected.

| LLD (column base name) | Meaning |
|---|---|
| `F0final_sma` | fundamental frequency (pitch) of the dominant pitched sound, in Hz |
| `voicingFinalUnclipped_sma` | voicing probability: confidence that a pitched sound is present |
| `jitterLocal_sma` | cycle-to-cycle irregularity of the pitch period |
| `jitterDDP_sma` | jitter measured as the difference of differences of consecutive periods |
| `shimmerLocal_sma` | cycle-to-cycle irregularity of the amplitude |
| `logHNR_sma` | harmonics-to-noise ratio (log): how clean versus breathy or noisy the sound is |

## 7. Practical notes

- **The first row (t = 0) holds placeholder values.** Many features are exactly 0 and `logHNR` is −100. Drop it before computing statistics.
- **Song-level summaries:** to predict a static label, the ~88 rows must be summarised into one vector per song, for example the mean of each column over the rows.
- **Delta means average to almost nothing over a song.** A delta is a frame-to-frame difference, so the sum over time telescopes to (last value − first value). The 65 `_de…_amean` columns therefore have song averages close to 0 that are mostly noise. Their per-row values are fine; only their song-level mean is uninformative.
- **The two kinds of "std" are different.** `_stddev` is variation *within* one 1 s window. Taking the std of a column over a song's rows measures variation *across* the song.
- **The features are highly redundant.** About 60 principal components explain 90% of the frame-level variance of the 260 columns.
- **What's missing:** no feature describes tempo, rhythm, key, mode (major/minor) or chords. These musical properties are closely tied to valence, which is one reason valence is harder to predict than arousal from these features.
- **Row step:** three files (all 22,050 Hz audio) have a row step of 0.501 s instead of 0.5 s, because windows are counted in frames and a frame step at 22,050 Hz is 221 samples (10.02 ms).
- **Audio formats differ:** most MP3s are 44.1 kHz stereo, but some are 48, 22.05 or 16 kHz, and some are mono.
- **One label inconsistency:** song 1968's `arousal_mean` is 6.18 in the averaged file, but its 10 individual ratings average 6.8.
