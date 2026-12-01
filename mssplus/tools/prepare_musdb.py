"""Extract ground-truth vocals from MUSDB18-HQ into the layout MSS+ expects.

    mssplus-prepare --musdb-root /data/musdb18hq --out data/musdb18hq_vocals

Input (MUSDB18-HQ, https://zenodo.org/records/3338373)::

    <root>/train/<track>/{mixture,vocals,drums,bass,other}.wav   (100 tracks)
    <root>/test/<track>/...                                       (50 tracks)

Output::

    <out>/train/clean/<track>_vocals.wav
    <out>/test/clean/<track>_vocals.wav
    splits/musdb18hq_{train,valid,test,train_all}.txt

``musdb18hq_valid.txt`` is the official 14-track validation subset defined by
the ``musdb`` package; ``musdb18hq_train.txt`` is the remaining 86 train tracks.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# Official MUSDB18 validation tracks (musdb/configs/mus.yaml, musdb 0.4.x).
MUSDB_VALID = [
    "Actions - One Minute Smile", "Clara Berry And Wooldog - Waltz For My Victims",
    "Johnny Lokke - Promises & Lies", "Patrick Talbot - A Reason To Leave", "Triviul - Angelsaint",
    "Alexander Ross - Goodbye Bolero", "Fergessen - Nos Palpitants", "Leaf - Summerghost",
    "Skelpolu - Human Mistakes", "Young Griffo - Pennies", "ANiMAL - Rockshow", "James May - On The Line",
    "Meaxic - Take A Step", "Traffic Experiment - Sirens",
]
EXPECTED = {"train": 100, "test": 50}


def tracks(root: Path, subset: str) -> list[str]:
    d = root / subset
    if not d.is_dir():
        raise FileNotFoundError(f"{d} not found; is --musdb-root the MUSDB18-HQ folder?")
    return sorted((p.name for p in d.iterdir() if (p / "vocals.wav").is_file()), key=str.lower)


def place(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        dst.symlink_to(src.resolve())


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musdb-root", required=True, type=Path)
    ap.add_argument("--out", default="data/musdb18hq_vocals", type=Path)
    ap.add_argument("--splits-dir", default="splits", type=Path)
    ap.add_argument("--mode", choices=("copy", "hardlink", "symlink"), default="copy")
    args = ap.parse_args(argv)

    lists = {}
    for subset in ("train", "test"):
        names = tracks(args.musdb_root, subset)
        if len(names) != EXPECTED[subset]:
            print(f"Warning: found {len(names)} {subset} tracks, expected {EXPECTED[subset]}")
        for n in names:
            place(args.musdb_root / subset / n / "vocals.wav", args.out / subset / "clean" / f"{n}_vocals.wav", args.mode)
        lists[subset] = names
        print(f"{subset}: {len(names)} tracks -> {args.out / subset / 'clean'}")

    missing = [v for v in MUSDB_VALID if v not in lists["train"]]
    if missing:
        raise SystemExit(f"Validation tracks missing from train/: {missing}")
    args.splits_dir.mkdir(parents=True, exist_ok=True)
    write = lambda name, items: (args.splits_dir / name).write_text("\n".join(items) + "\n", encoding="utf-8")
    write("musdb18hq_train_all.txt", lists["train"])
    write("musdb18hq_train.txt", [t for t in lists["train"] if t not in MUSDB_VALID])
    write("musdb18hq_valid.txt", sorted(MUSDB_VALID, key=str.lower))
    write("musdb18hq_test.txt", lists["test"])
    print(f"Split lists written to {args.splits_dir}/")


if __name__ == "__main__":
    main()
