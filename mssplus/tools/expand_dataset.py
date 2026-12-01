"""Offline dataset expansion used before training (paper §III-B): pitch-shifted copies and,
optionally, removal of long silences.

    mssplus-expand-dataset \
        --clean data/musdb18hq_vocals/train/clean --separated data/musdb18hq_vocals/train/spleeter \
        --out data/musdb18hq_vocals/train_expanded

writes ``<out>/clean`` and ``<out>/spleeter`` with, for every track, the original plus
copies shifted by -2, -1, +1 and +2 semitones (100 tracks -> 500 files)::

    <track>_vocals.wav
    <track>__pitch-2_vocals.wav  ...  <track>__pitch+2_vocals.wav

**This is a reconstruction.** The thesis used a separate, unpublished script. It follows
the paper's description: "naive stretching", i.e. resampling, which changes pitch, tempo
and timbre together. The same operation is applied to the clean stem and to its
separated estimate, so the pairs stay sample-aligned.

``--trim-silence`` removes stretches where the *clean* vocal stays below ``--silence-db``
for at least ``--min-silence`` seconds (keeping ``--margin`` seconds on each side), and
cuts both files identically. The paper gives no parameters for this step; the defaults
here are assumptions, so record the values you use.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from tqdm import tqdm

from ..data.dataset import SUFFIX, track_name

VARIANT_TAG = "__pitch"


def variant_name(track: str, semitones: int) -> str:
    return f"{track}{VARIANT_TAG}{semitones:+d}{SUFFIX}"


def pitch_shift_naive(x: np.ndarray, semitones: float, max_denominator: int = 1000) -> np.ndarray:
    """Resample by 2**(semitones/12) and keep the sample rate: pitch and tempo change together.

    x: ``[time, channels]``. Positive semitones -> higher and shorter.
    """
    ratio = Fraction(2 ** (semitones / 12)).limit_denominator(max_denominator)
    return resample_poly(x, up=ratio.denominator, down=ratio.numerator, axis=0).astype(np.float32)


def silence_keep_mask(ref: np.ndarray, sr: int, silence_db: float, min_silence: float, margin: float,
                      frame: int = 2048, hop: int = 512) -> np.ndarray:
    """Boolean ``[time]`` mask of samples to keep, from the frame RMS of ``ref`` (``[time, channels]``)."""
    mono = ref.mean(axis=1)
    n = len(mono)
    if n < frame:
        return np.ones(n, dtype=bool)
    n_frames = 1 + (n - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    rms = np.sqrt((mono[idx] ** 2).mean(axis=1) + 1e-12)
    silent = 20 * np.log10(rms + 1e-12) < silence_db
    keep = np.ones(n, dtype=bool)
    min_frames = int(np.ceil(min_silence * sr / hop))
    m = int(margin * sr)
    i = 0
    while i < n_frames:
        if not silent[i]:
            i += 1
            continue
        j = i
        while j < n_frames and silent[j]:
            j += 1
        if j - i >= min_frames:
            start = i * hop + m
            end = (j - 1) * hop + frame - m
            if end > start:
                keep[start:end] = False
        i = j
    return keep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", required=True, type=Path)
    ap.add_argument("--separated", required=True, type=Path, help="separated stems with the same filenames")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--separated-name", default=None, help="output subfolder for the separated stems "
                    "(default: name of --separated, e.g. 'spleeter')")
    ap.add_argument("--semitones", type=int, nargs="*", default=[-2, -1, 1, 2])
    ap.add_argument("--trim-silence", action="store_true")
    ap.add_argument("--silence-db", type=float, default=-50.0)
    ap.add_argument("--min-silence", type=float, default=1.0, help="seconds")
    ap.add_argument("--margin", type=float, default=0.1, help="seconds kept at each edge of a removed silence")
    ap.add_argument("--subtype", default="PCM_16")
    args = ap.parse_args(argv)

    out_clean = args.out / "clean"
    out_sep = args.out / (args.separated_name or args.separated.name)
    out_clean.mkdir(parents=True, exist_ok=True)
    out_sep.mkdir(parents=True, exist_ok=True)

    files = sorted(args.clean.glob(f"*{SUFFIX}"), key=lambda p: p.name.lower())
    if not files:
        raise SystemExit(f"No *{SUFFIX} files in {args.clean}")
    removed = 0.0
    for f in tqdm(files, desc="Expanding"):
        g = args.separated / f.name
        if not g.exists():
            raise SystemExit(f"Missing separated stem for {f.name} in {args.separated}")
        c, sr = sf.read(f, dtype="float32", always_2d=True)
        s, sr2 = sf.read(g, dtype="float32", always_2d=True)
        if sr != sr2:
            raise SystemExit(f"Sample-rate mismatch for {f.name}: {sr} vs {sr2}")
        n = min(len(c), len(s))
        c, s = c[:n], s[:n]
        if args.trim_silence:
            keep = silence_keep_mask(c, sr, args.silence_db, args.min_silence, args.margin)
            removed += (~keep).sum() / sr
            c, s = c[keep], s[keep]
        track = track_name(f)
        sf.write(out_clean / f.name, c, sr, subtype=args.subtype)
        sf.write(out_sep / f.name, s, sr, subtype=args.subtype)
        for st in args.semitones:
            name = variant_name(track, st)
            sf.write(out_clean / name, pitch_shift_naive(c, st), sr, subtype=args.subtype)
            sf.write(out_sep / name, pitch_shift_naive(s, st), sr, subtype=args.subtype)
    n_out = len(files) * (1 + len(args.semitones))
    print(f"Wrote {n_out} pairs to {out_clean} and {out_sep}")
    if args.trim_silence:
        print(f"Removed {removed / 60:.1f} min of silence in total")


if __name__ == "__main__":
    main()
