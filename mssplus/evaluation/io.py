from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from ..audio import load_audio, resample

EVAL_EXTENSIONS = {".wav", ".mp3", ".flac", ".aiff", ".aif"}


def load_audio_mono(path, target_sr: int | None = None) -> tuple[torch.Tensor, int]:
    """Thesis ``load_audio_file``: resample (if needed), average channels, return 1-D."""
    wav, sr = load_audio(path)
    if target_sr and sr != target_sr:
        wav = resample(wav, sr, target_sr)
        sr = target_sr
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    return wav.squeeze(0), sr


def load_audio_dir(directory, target_sr: int = 44100) -> list[tuple[str, torch.Tensor]]:
    directory = Path(directory)
    files = sorted(f for f in directory.glob("*") if f.suffix.lower() in EVAL_EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No audio files in {directory}")
    out = []
    for f in tqdm(files, desc=f"Loading {directory.name}", leave=False):
        wav, _ = load_audio_mono(f, target_sr)
        out.append((f.name, wav))
    return out
