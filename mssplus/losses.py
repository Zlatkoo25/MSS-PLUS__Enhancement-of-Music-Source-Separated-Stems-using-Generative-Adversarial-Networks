"""Training objectives.

* Multi-resolution STFT loss: adapted from ParallelWaveGAN
  (https://github.com/kan-bayashi/ParallelWaveGAN, MIT licence, Yamamoto et al. ICASSP 2020).
  MSS+ uses FFT sizes 1024-8192 with Hamming windows.
* LSD-style loss: MSE between log1p power spectrograms (single resolution).
* Least-squares GAN losses and L1 feature matching (as in MelGAN / HiFi-GAN).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import power_spectrogram


def stft_magnitude(x: torch.Tensor, fft_size: int, hop_size: int, win_length: int, window: torch.Tensor) -> torch.Tensor:
    """Magnitude spectrogram ``[B, frames, bins]`` (constant padding, center=True)."""
    if x.dim() == 1:
        x = x.unsqueeze(0)
    elif x.dim() != 2:
        raise ValueError(f"Unexpected input shape for STFT: {tuple(x.shape)}")
    spec = torch.stft(
        x,
        n_fft=fft_size,
        hop_length=hop_size,
        win_length=win_length,
        window=window.to(x.device),
        return_complex=True,
        center=True,
        pad_mode="constant",
    )
    mag = torch.sqrt(torch.clamp(spec.real**2 + spec.imag**2, min=1e-7))
    return mag.transpose(1, 2)


class SpectralConvergenceLoss(nn.Module):
    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        return torch.norm(y_mag - x_mag, p="fro") / torch.norm(y_mag, p="fro")


class LogSTFTMagnitudeLoss(nn.Module):
    def forward(self, x_mag: torch.Tensor, y_mag: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(torch.log(y_mag), torch.log(x_mag))


class STFTLoss(nn.Module):
    def __init__(self, fft_size: int = 1024, shift_size: int = 120, win_length: int = 600, window: str = "hann_window"):
        super().__init__()
        self.fft_size, self.shift_size, self.win_length = fft_size, shift_size, win_length
        self.register_buffer("window", getattr(torch, window)(win_length), persistent=False)
        self.spectral_convergence_loss = SpectralConvergenceLoss()
        self.log_stft_magnitude_loss = LogSTFTMagnitudeLoss()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        x_mag = stft_magnitude(x, self.fft_size, self.shift_size, self.win_length, self.window)
        y_mag = stft_magnitude(y, self.fft_size, self.shift_size, self.win_length, self.window)
        return self.log_stft_magnitude_loss(x_mag, y_mag), self.spectral_convergence_loss(x_mag, y_mag)


class MultiResolutionSTFTLoss(nn.Module):
    """Mean over resolutions of (log-magnitude L1 + spectral convergence)."""

    def __init__(
        self,
        fft_sizes=(1024, 2048, 4096, 8192),
        hop_sizes=(256, 512, 1024, 2048),
        win_lengths=(1024, 2048, 4096, 8192),
        window: str = "hamming_window",
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        self.stft_losses = nn.ModuleList(
            [STFTLoss(fs, ss, wl, window) for fs, ss, wl in zip(fft_sizes, hop_sizes, win_lengths)]
        )

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        sc_loss = l1_loss = 0.0
        for f in self.stft_losses:
            l1, sc = f(x, y)
            l1_loss = l1_loss + l1
            sc_loss = sc_loss + sc
        n = len(self.stft_losses)
        return l1_loss / n + sc_loss / n


class LSDLoss(nn.Module):
    """MSE between ``log1p`` power spectrograms (thesis: n_fft=win=8192, hop=2048)."""

    def __init__(self, n_fft: int = 8192, hop_length: int = 2048, win_length: int = 8192):
        super().__init__()
        self.n_fft, self.hop_length, self.win_length = n_fft, hop_length, win_length

    def forward(self, enhanced: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        e = power_spectrogram(enhanced, self.n_fft, self.hop_length, self.win_length)
        c = power_spectrogram(clean, self.n_fft, self.hop_length, self.win_length)
        return torch.mean((torch.log1p(e) - torch.log1p(c)) ** 2)


def generator_adversarial_loss(disc_outputs):
    """LSGAN generator loss: sum over scales of mean((1 - D(G(x)))^2)."""
    loss, losses = 0, []
    for dg in disc_outputs:
        l = torch.mean((1 - dg) ** 2)
        losses.append(l)
        loss = loss + l
    return loss, losses


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """LSGAN discriminator loss: sum over scales of mean((1-D(y))^2) + mean(D(G(x))^2)."""
    loss, r_losses, g_losses = 0, [], []
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1 - dr) ** 2)
        g_loss = torch.mean(dg**2)
        loss = loss + r_loss + g_loss
        r_losses.append(r_loss.item())
        g_losses.append(g_loss.item())
    return loss, r_losses, g_losses


def feature_matching_loss(fmap_r, fmap_g) -> torch.Tensor:
    """Mean over all (scale, layer) pairs of the L1 distance between feature maps."""
    loss, n = 0, 0
    for dr, dg in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr, dg):
            loss = loss + torch.mean(torch.abs(rl - gl))
            n += 1
    if n == 0:
        return torch.tensor(0.0)
    return loss / n


def build_reconstruction_loss(cfg: dict | None = None) -> MultiResolutionSTFTLoss:
    cfg = dict(cfg or {})
    return MultiResolutionSTFTLoss(
        fft_sizes=cfg.get("fft_sizes", (1024, 2048, 4096, 8192)),
        hop_sizes=cfg.get("hop_sizes", (256, 512, 1024, 2048)),
        win_lengths=cfg.get("win_lengths", (1024, 2048, 4096, 8192)),
        window=cfg.get("window", "hamming_window"),
    )
