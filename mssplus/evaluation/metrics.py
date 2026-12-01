"""Objective metrics (identical definitions to the thesis evaluation cell)."""
from __future__ import annotations

import torch

from ..audio import power_spectrogram


def si_sdr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> float:
    """Scale-invariant SDR in dB (Le Roux et al., 2019), mean-removed, whole signal."""
    ref, est = ref - ref.mean(), est - est.mean()
    proj = torch.sum(ref * est) * ref / (torch.sum(ref**2) + eps)
    noise = est - proj
    return (10 * torch.log10(torch.sum(proj**2) / (torch.sum(noise**2) + eps))).item()


def snr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> float:
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    return (10 * torch.log10(torch.sum(ref**2) / (torch.sum((ref - est) ** 2) + eps))).item()


def log_spectral_distance(y_true: torch.Tensor, y_pred: torch.Tensor, n_fft: int = 2048, hop_length: int = 512,
                          sample_rate: int = 44100, min_hz: float | None = None) -> float:
    """LSD = mean over frames of sqrt(mean over bins of (log10 P_true - log10 P_pred)^2).

    ``min_hz`` (not in the thesis) restricts the bins to frequencies >= min_hz, e.g. to
    measure high-band reconstruction above a separator's cut-off.
    """
    S_true = power_spectrogram(y_true.unsqueeze(0), n_fft, hop_length).clamp(min=1e-8).log10()
    S_pred = power_spectrogram(y_pred.unsqueeze(0), n_fft, hop_length).clamp(min=1e-8).log10()
    t = min(S_true.shape[-1], S_pred.shape[-1])
    S_true, S_pred = S_true[..., :t], S_pred[..., :t]
    if min_hz is not None:
        k0 = int(round(min_hz * n_fft / sample_rate))
        S_true, S_pred = S_true[..., k0:, :], S_pred[..., k0:, :]
    return torch.mean((S_true - S_pred) ** 2, dim=-2).sqrt().mean().item()


def bsseval_sdr(ref: torch.Tensor, est: torch.Tensor, sample_rate: int = 44100) -> float:
    """BSS-Eval v4 SDR (museval), median over 1 s frames, single-source mode. Requires ``museval``."""
    import museval
    import numpy as np

    r = ref.numpy()[None, :, None].astype(np.float64)
    e = est.numpy()[None, :, None].astype(np.float64)
    sdr, _, _, _ = museval.evaluate(r, e, win=sample_rate, hop=sample_rate)
    return float(np.nanmedian(sdr))
