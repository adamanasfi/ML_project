"""Re-extract DEAM-style openSMILE features from the 45 s clips (song IDs 1-2000).

Reproduces the format of archive/features/features/{id}.csv:
  * openSMILE ComParE_2016 low-level descriptors (65) and their deltas (65),
    computed on the channel-averaged (mono) audio, 10 ms frame step;
  * MP3 gapless trimming applied consistently (see decode());
  * one row every 50 LLD frames (0.5 s), each summarising the next 100 LLD frames
    (1 s) by their mean (_amean) and population std (_stddev); frameTime is the
    start of the window's first frame; rows are emitted while the window ends
    before the last frame;
  * same 260 column names and order, ';'-separated.

Verified against the provided files for songs 1001-2000 (see compare_extracted.py).

Run with the project venv, without ROS paths:
  env -u PYTHONPATH .venv/bin/python extract_features.py [--ids 1-1000] [--jobs 16]
Output: data/extracted_features/{id}.csv
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(ROOT, "archive", "DEAM_audio", "MEMD_audio")
REF_FEATURES = os.path.join(ROOT, "archive", "features", "features", "1001.csv")
OUT_DIR = os.path.join(ROOT, "data", "extracted_features")
WIN_FRAMES, HOP_FRAMES = 100, 50  # LLD frames (10 ms step): 1 s windows every 0.5 s

_smiles = None


def provided_columns():
    with open(REF_FEATURES) as f:
        return f.readline().strip().split(";")[1:]


def lld_name(col):
    """Provided column name -> openSMILE ComParE_2016 LLD name."""
    return col.rsplit("_", 1)[0].replace("pcm_fftMag_mfcc", "mfcc")


def _init():
    global _smiles
    import opensmile
    _smiles = [
        opensmile.Smile(feature_set=opensmile.FeatureSet.ComParE_2016, feature_level=level)
        for level in (opensmile.FeatureLevel.LowLevelDescriptors,
                      opensmile.FeatureLevel.LowLevelDescriptors_Deltas)
    ]


MP3_DECODER_DELAY = 529  # samples added by every MP3 decoder


def lame_delay_padding(path):
    """Encoder delay and padding (samples) from the LAME tag in the Xing/Info frame, or None."""
    with open(path, "rb") as f:
        head = f.read(16384)
    for tag in (b"Info", b"Xing"):
        i = head.find(tag)
        if i >= 0:
            j = head.find(b"LAME", i, i + 200)
            if j >= 0:
                b = head[j + 21:j + 24]
                return (b[0] << 4) | (b[1] >> 4), ((b[1] & 0x0F) << 8) | b[2]
    return None


def decode(path):
    """Decode an MP3 to mono float samples with gapless trimming applied consistently.

    For some DEAM files the decoder does not recognise the Xing/Info frame: it decodes
    that frame as one frame of silence and skips the gapless trimming, so the signal
    starts ~51 ms late and is a whole number of MP3 frames long. In that case trim
    (one frame + encoder delay + decoder delay) from the start and
    (padding - decoder delay) from the end, using the file's own LAME tag.
    Returns (mono, sr, fixed).
    """
    import audiofile
    sig, sr = audiofile.read(path, always_2d=True)
    mono = sig.mean(axis=0)
    frame = 1152 if sr >= 32000 else 576  # samples per frame: MPEG-1 vs MPEG-2 layer III
    dp = lame_delay_padding(path)
    if dp is not None and len(mono) % frame == 0:
        delay, padding = dp
        start = frame + delay + MP3_DECODER_DELAY
        end = len(mono) - (padding - MP3_DECODER_DELAY)
        return mono[start:end], sr, True
    return mono, sr, False


def extract_song(args):
    sid, cols = args
    mono, sr, fixed = decode(os.path.join(AUDIO_DIR, f"{sid}.mp3"))
    frames = []
    for smile in _smiles:
        df = smile.process_signal(mono, sr)
        df.index = df.index.get_level_values("start")  # exact timedelta, no rounding
        # openSMILE repeats a few start times in the final flush frames; keep the first
        frames.append(df[~df.index.duplicated(keep="first")])
    lld = frames[0].join(frames[1], how="inner")
    t = lld.index.total_seconds().values
    values = lld[[lld_name(c) for c in cols]].values
    is_mean = np.array([c.endswith("_amean") for c in cols])

    # Windows are defined in LLD frames (WIN_FRAMES long, every HOP_FRAMES frames).
    # At 44.1/48/16 kHz a frame step is exactly 10 ms (1 s windows every 0.5 s);
    # at 22.05 kHz it is 221 samples, giving the 0.501 s row step of the provided files.
    rows = []
    start = 0
    while start + WIN_FRAMES <= len(t) - 1:
        w = values[start:start + WIN_FRAMES]
        rows.append([t[start], *np.where(is_mean, w.mean(axis=0), w.std(axis=0))])
        start += HOP_FRAMES

    out = os.path.join(OUT_DIR, f"{sid}.csv")
    with open(out, "w") as f:
        f.write(";".join(["frameTime", *cols]) + "\n")
        for r in rows:
            f.write(";".join([f"{r[0]:.6f}", *(f"{x:.6e}" for x in r[1:])]) + "\n")
    return sid, len(rows), sr, fixed


def parse_ids(spec):
    ids = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        ids.extend(range(int(a), int(b or a) + 1))
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="1-2000", help="e.g. 1-1000 or 1001,1500-1510")
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()
    cols = provided_columns()
    ids = [i for i in parse_ids(args.ids) if os.path.exists(os.path.join(AUDIO_DIR, f"{i}.mp3"))]
    os.makedirs(OUT_DIR, exist_ok=True)
    fixed_ids = []
    with Pool(args.jobs, initializer=_init) as pool:
        for k, (sid, n, sr, fixed) in enumerate(pool.imap_unordered(extract_song, [(i, cols) for i in ids]), 1):
            if fixed:
                fixed_ids.append(sid)
            if k % 100 == 0 or k == len(ids):
                print(f"{k}/{len(ids)} songs done", flush=True)
    print(f"Wrote {len(ids)} files -> {OUT_DIR}")
    print(f"Untrimmed MP3 decodes corrected: {len(fixed_ids)} songs", sorted(fixed_ids)[:20], "...")


if __name__ == "__main__":
    main()
