"""Audio I/O and signal utilities shared by training, inference and evaluation.

All functions reproduce the behaviour of the original notebook (``legacy/MSS+_original.ipynb``).
File I/O uses ``soundfile`` instead of ``torchaudio.load`` (whose I/O backend was
removed in torchaudio >= 2.9); for PCM/float WAV the decoded samples are identical.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".aiff", ".aif", ".ogg", ".m4a", ".aac"}


# --------------------------------------------------------------------------- I/O
def audio_num_frames(path: str | Path) -> int:
    return sf.info(str(path)).frames


def load_audio(path: str | Path, frame_offset: int = 0, num_frames: int = -1) -> tuple[torch.Tensor, int]:
    """Load ``[channels, time]`` float32 audio (same semantics as ``torchaudio.load``)."""
    data, sr = sf.read(
        str(path), start=frame_offset, frames=num_frames, dtype="float32", always_2d=True
    )
    return torch.from_numpy(np.ascontiguousarray(data.T)), sr


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int, subtype: str | None = None) -> None:
    """Save ``[channels, time]`` or ``[time]`` audio. Default subtype for .wav is PCM_16 (as in the thesis)."""
    x = waveform.detach().cpu().numpy()
    if x.ndim == 2:
        x = x.T
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x, sample_rate, subtype=subtype)


def to_mono(audio: torch.Tensor) -> torch.Tensor:
    """``[C, T] -> [1, T]`` by channel averaging."""
    return audio.mean(dim=0, keepdim=True) if audio.size(0) > 1 else audio


def resample(waveform: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    """Band-limited sinc resampling, identical to ``torchaudio.transforms.Resample`` defaults."""
    if orig_sr == new_sr:
        return waveform
    import torchaudio.functional as AF

    return AF.resample(waveform, orig_sr, new_sr)


# ---------------------------------------------------------------- normalisation
def peak_normalize(audio: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    peak = audio.abs().max()
    if peak < eps:
        return audio
    return audio / peak


def match_rms(ref_waveform: torch.Tensor, target_waveform: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale ``target_waveform`` so its RMS matches ``ref_waveform``."""
    ref_rms = torch.sqrt(torch.mean(ref_waveform**2) + eps)
    target_rms = torch.sqrt(torch.mean(target_waveform**2) + eps)
    return target_waveform * (ref_rms / target_rms)


def compute_soft_silence_mask(
    waveform: torch.Tensor,
    frame_size: int = 1024,
    hop_size: int = 256,
    silence_db_threshold: float = -55.0,
    full_db_threshold: float = -35.0,
    smoothing_kernel_size: int = 50,
) -> torch.Tensor:
    """Soft [0, 1] gate from frame RMS energy (linear ramp between the two dB thresholds).

    waveform: ``[B, 1, L]`` or ``[B, L]``; returns ``[B, L]``.
    Used at inference time only (a non-learned post-processing step of MSS+).
    """
    eps = 1e-10
    if waveform.dim() == 3:
        waveform = waveform.squeeze(1)
    frames = waveform.unfold(-1, frame_size, hop_size)
    rms = torch.sqrt((frames**2).mean(dim=-1) + eps)
    db = 20 * torch.log10(rms + eps)
    mask = ((db - silence_db_threshold) / (full_db_threshold - silence_db_threshold)).clamp(0, 1)

    kernel = torch.ones(1, 1, smoothing_kernel_size, device=waveform.device) / smoothing_kernel_size
    smooth = F.conv1d(mask.unsqueeze(1), kernel, padding=smoothing_kernel_size // 2)
    smooth = smooth.squeeze(1).clamp(0, 1)
    up = F.interpolate(smooth.unsqueeze(1), size=waveform.shape[-1], mode="linear", align_corners=True)
    return up.squeeze(1)


# ------------------------------------------------------------------------ STFT
class STFTTransform:
    """Complex STFT, Hann window, ``center=True`` (reflect padding). Accepts [T], [B, T] or [B, 1, T]."""

    def __init__(self, n_fft: int = 2048, hop_length: int = 512, device: str | torch.device = "cpu"):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(n_fft).to(device)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 3 and waveform.size(1) == 1:
            waveform = waveform.squeeze(1)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        return torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(waveform.device),
            return_complex=True,
        )


class ISTFTTransform:
    def __init__(self, n_fft: int = 2048, hop_length: int = 512, device: str | torch.device = "cpu"):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(n_fft).to(device)

    def __call__(self, complex_spec: torch.Tensor, length: int | None = None) -> torch.Tensor:
        if complex_spec.dim() == 2:
            complex_spec = complex_spec.unsqueeze(0)
        return torch.istft(
            complex_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window.to(complex_spec.device),
            length=length,
        )


def spec_to_input(spec: torch.Tensor) -> torch.Tensor:
    """Complex ``[B, F, T]`` -> real/imag channels ``[B, 2, F, T]`` (generator input)."""
    return torch.stack([spec.real, spec.imag], dim=1)


def output_to_spec(out: torch.Tensor) -> torch.Tensor:
    """Generator output ``[B, 2, F, T]`` -> complex ``[B, F, T]``."""
    return torch.complex(out[:, 0], out[:, 1])


def power_spectrogram(
    x: torch.Tensor, n_fft: int, hop_length: int | None = None, win_length: int | None = None
) -> torch.Tensor:
    """Identical to ``torchaudio.transforms.Spectrogram(n_fft, hop, win, power=2.0)`` defaults."""
    win_length = win_length or n_fft
    hop_length = hop_length or win_length // 2
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    spec = torch.stft(
        x2,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=torch.hann_window(win_length, device=x.device, dtype=x.dtype),
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = spec.abs().pow(2.0)
    return spec.reshape(shape[:-1] + spec.shape[-2:])
