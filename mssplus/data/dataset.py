"""Paired (separated, clean) vocal-stem dataset.

Directory layout (produced by ``mssplus-prepare`` and ``mssplus-separate``)::

    clean_dir/<track>_vocals.wav        ground-truth MUSDB18-HQ vocals
    separated_dir/<track>_vocals.wav    the same track's Spleeter estimate

Splits
------
``method: random`` (thesis) - shuffle the file list with ``random.seed(seed)`` and
take ``fractions`` = (train, val, test). Files are sorted case-insensitively,
which is how ``sorted(Path.glob())`` orders files on Windows, where the thesis was
run; this reproduces the thesis partition on any OS. The thesis evaluated on the
separate MUSDB18-HQ test set, so the 20 % "test" part of this split went unused.

``method: files`` - read track names from text files (e.g. the official MUSDB18
train/valid lists in ``splits/``).

Training samples are random ``crop_seconds`` crops (``train_crops_per_file`` per
file per epoch); val/test use a fixed sliding window with ``eval_stride_seconds``.
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from ..audio import audio_num_frames, load_audio, peak_normalize, to_mono

SUFFIX = "_vocals.wav"
_VARIANT_RE = re.compile(r"__pitch[+-]\d+$")


def track_name(path: Path, pattern_suffix: str = SUFFIX) -> str:
    name = path.name
    return name[: -len(pattern_suffix)] if name.endswith(pattern_suffix) else path.stem


def base_track(name: str) -> str:
    """Strip a pitch-variant tag (``<track>__pitch+1`` -> ``<track>``), see ``mssplus-expand-dataset``."""
    return _VARIANT_RE.sub("", name)


def list_pairs(clean_dir: str | Path, separated_dir: str | Path, pattern: str = "*_vocals.wav"):
    """Return (clean, separated) path pairs matched by filename, sorted case-insensitively."""
    clean = {p.name: p for p in Path(clean_dir).glob(pattern)}
    sep = {p.name: p for p in Path(separated_dir).glob(pattern)}
    if not clean:
        raise FileNotFoundError(f"No files matching {pattern!r} in {clean_dir}")
    missing = sorted(set(clean) ^ set(sep))
    if missing:
        raise ValueError(
            f"clean_dir and separated_dir do not contain the same files ({len(missing)} differ), "
            f"e.g. {missing[:5]}"
        )
    names = sorted(clean, key=str.lower)  # Windows ordering (thesis)
    return [(clean[n], sep[n]) for n in names]


def read_split_file(path: str | Path) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def select_split(pairs, split: str, method: str = "random", seed: int = 42,
                 fractions=(0.7, 0.1, 0.2), files: dict | None = None, group_variants: bool = False):
    assert split in ("train", "val", "test"), f"Invalid split {split!r}"
    if method == "random" and group_variants:
        # shuffle songs, then take every pitch variant of each selected song
        songs = sorted({base_track(track_name(c)) for c, _ in pairs}, key=str.lower)
        chosen = set(select_split([(s, s) for s in songs], split, "random", seed, fractions))
        chosen = {c for c, _ in chosen}
        return [(c, s) for c, s in pairs if base_track(track_name(c)) in chosen]
    if method == "random":
        total = len(pairs)
        indices = list(range(total))
        # As in the thesis this re-seeds Python's *global* RNG (which then drives crops/augmentation).
        random.seed(seed)
        random.shuffle(indices)
        train_end = int(fractions[0] * total)
        val_end = train_end + int(fractions[1] * total)
        sel = {"train": indices[:train_end], "val": indices[train_end:val_end], "test": indices[val_end:]}[split]
        return [pairs[i] for i in sel]
    if method == "files":
        if not files or split not in files:
            raise ValueError(f"split.method=files needs split.files.{split}")
        wanted = read_split_file(files[split])
        by_song: dict[str, list] = {}
        for c, s in pairs:  # every pitch variant follows its song
            by_song.setdefault(base_track(track_name(c)), []).append((c, s))
        absent = [w for w in wanted if w not in by_song]
        if absent:
            raise FileNotFoundError(f"{len(absent)} tracks from {files[split]} not found, e.g. {absent[:3]}")
        return [pair for w in wanted for pair in by_song[w]]
    raise ValueError(f"Unknown split method {method!r}")


class StemEnhancementDataset(Dataset):
    def __init__(self, clean_dir, separated_dir, split: str = "train", crop_seconds: float = 5.0,
                 eval_stride_seconds: float = 2.5, sample_rate: int = 44100, train_crops_per_file: int = 4,
                 split_cfg: dict | None = None, pattern: str = "*_vocals.wav", augmentor=None):
        split_cfg = dict(split_cfg or {})
        self.split = split
        self.sample_rate = sample_rate
        self.crop_samples = int(crop_seconds * sample_rate)
        self.stride_samples = int(eval_stride_seconds * sample_rate)
        self.train_crops_per_file = train_crops_per_file
        self.augmentor = augmentor if (split == "train" and augmentor) else None

        pairs = list_pairs(clean_dir, separated_dir, pattern)
        pairs = select_split(
            pairs, split,
            method=split_cfg.get("method", "random"),
            seed=split_cfg.get("seed", 42),
            fractions=tuple(split_cfg.get("fractions", (0.7, 0.1, 0.2))),
            files=split_cfg.get("files"),
            group_variants=split_cfg.get("group_variants", False),
        )
        self.clean_files = [c for c, _ in pairs]
        self.separated_files = [s for _, s in pairs]
        if not self.clean_files:
            raise ValueError(f"Split {split!r} is empty")

        self.crops = None
        if split in ("val", "test"):
            self.crops = []
            for i, sep_path in enumerate(self.separated_files):
                total = audio_num_frames(sep_path)
                for start in range(0, total - self.crop_samples + 1, self.stride_samples):
                    self.crops.append((i, start))

    @property
    def track_names(self) -> list[str]:
        return [track_name(p) for p in self.clean_files]

    def __len__(self) -> int:
        if self.split == "train":
            return len(self.separated_files) * self.train_crops_per_file
        return len(self.crops)

    def __getitem__(self, idx: int):
        if self.split == "train":
            file_idx = idx % len(self.separated_files)
            max_start = max(0, audio_num_frames(self.separated_files[file_idx]) - self.crop_samples)
            start = random.randint(0, max_start) if max_start > 0 else 0
        else:
            file_idx, start = self.crops[idx]
        sep, _ = load_audio(self.separated_files[file_idx], start, self.crop_samples)
        clean, _ = load_audio(self.clean_files[file_idx], start, self.crop_samples)

        sep = to_mono(self._pad(sep))
        clean = to_mono(self._pad(clean))
        clean = peak_normalize(clean)

        if self.augmentor is not None:
            sep = self.augmentor(sep).squeeze(1).cpu()
        sep = peak_normalize(sep)
        return sep, clean  # each [1, T]

    def _pad(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.shape[1] < self.crop_samples:
            audio = F.pad(audio, (0, self.crop_samples - audio.shape[1]))
        return audio[:, : self.crop_samples]


def collate_fn(batch):
    """Stack ``[1, T]`` pairs into ``[B, 1, T]``, zero-padding to the longest item."""
    inputs, targets = zip(*batch)
    t_in = max(x.shape[-1] for x in inputs)
    t_tg = max(x.shape[-1] for x in targets)
    inputs = [F.pad(x, (0, t_in - x.shape[-1])) for x in inputs]
    targets = [F.pad(x, (0, t_tg - x.shape[-1])) for x in targets]
    return torch.stack(inputs, 0), torch.stack(targets, 0)
