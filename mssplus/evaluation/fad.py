"""Fréchet Audio Distance with VGGish embeddings (Kilgour et al., 2019).

Matches the thesis: audio is resampled to 16 kHz (so FAD is blind to content
above 8 kHz), split into 5 s chunks with 25 % overlap, embedded with
``torchvggish.vggish(postprocess=False)``.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from scipy.linalg import sqrtm

from ..audio import resample

_VGGISH = None


def get_vggish():
    global _VGGISH
    if _VGGISH is None:
        from torchvggish import vggish

        _VGGISH = vggish(postprocess=False)
        _VGGISH.eval()
    return _VGGISH


def chunk_waveform_full_coverage(waveform: torch.Tensor, sr: int = 16000, chunk_sec: float = 5.0, overlap: float = 0.25):
    chunk_len = int(chunk_sec * sr)
    hop = int(chunk_len * (1 - overlap))
    if len(waveform) <= chunk_len:
        return [waveform]
    return [waveform[s : s + chunk_len] for s in range(0, len(waveform), hop)]


def extract_vggish_embeddings(waveforms_16k) -> np.ndarray:
    from torchvggish import vggish_input

    model = get_vggish()
    feats = []
    for wav in waveforms_16k:
        wav_np = wav.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(wav) else wav.astype(np.float32)
        examples = vggish_input.waveform_to_examples(wav_np, sample_rate=16000)
        if examples is None:
            continue
        ex = torch.from_numpy(examples).float() if isinstance(examples, np.ndarray) else examples.detach().cpu().float()
        if ex.numel() == 0 or ex.size(0) == 0:
            continue
        with torch.no_grad():
            emb = model(ex)
        if emb.numel() == 0:
            continue
        emb = emb.detach().cpu().numpy()
        feats.append(emb.reshape(1, -1) if emb.ndim == 1 else emb)
    return np.vstack(feats) if feats else np.zeros((0, 128), dtype=np.float32)


def track_embeddings(wave_44k: torch.Tensor, sr: int = 44100, chunk_sec: float = 5.0, overlap: float = 0.25) -> np.ndarray:
    w16 = resample(wave_44k, sr, 16000).cpu().squeeze(0)
    return extract_vggish_embeddings(chunk_waveform_full_coverage(w16, 16000, chunk_sec, overlap))


def calculate_fad(real: np.ndarray, gen: np.ndarray, eps: float = 1e-8) -> float:
    mu1, mu2 = real.mean(0), gen.mean(0)
    s1 = np.cov(real, rowvar=False) + eps * np.eye(real.shape[1])
    s2 = np.cov(gen, rowvar=False) + eps * np.eye(gen.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        covmean = sqrtm(s1.dot(s2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff.dot(diff) + np.trace(s1 + s2 - 2 * covmean))
