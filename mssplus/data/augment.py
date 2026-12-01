"""On-the-fly degradation of separated stems (training only).

``StemAugmentor`` reproduces the thesis notebook's augmentation chain exactly when
built from ``configs/thesis.yaml``. The order of Python ``random`` calls is
preserved, so a given seed yields the same augmentation decisions as the notebook.

Opt-in corrections (see ``docs/KNOWN_ISSUES.md``):

* ``filter_design: biquad`` - high/low-pass filters honour the sampled Q
  (thesis: 10th-order Butterworth, the sampled Q is ignored).
* ``reverb.mode: causal`` - causal convolution with a real-time-length IR and
  dry/wet mix (thesis: a 46 ms noise IR applied as a centred cross-correlation,
  100 % wet, which yields a reversed, pre-echo "swell" rather than a room reverb).
* ``reverb.resample_ir: true`` - draw a new IR for every example
  (thesis: one IR drawn at construction time and reused for the whole run).
"""
from __future__ import annotations

import random

import numpy as np
import scipy.signal
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfilt

THESIS_EQ_CENTERS = [150, 500, 1500, 5000, 8000, 12000]


def _cfg(d: dict | None, key: str, default):
    if d is None:
        return default
    return d.get(key, default)


def _peak_sos(fs: float, center_freq: float, gain_db: float, Q: float) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * center_freq / fs
    alpha = np.sin(w0) / (2 * Q)
    cos_w0 = np.cos(w0)
    b = np.array([1 + alpha * A, -2 * cos_w0, 1 - alpha * A])
    a0 = 1 + alpha / A
    a = np.array([1, (-2 * cos_w0) / a0, (1 - alpha / A) / a0])
    return scipy.signal.tf2sos(b / a0, a)


def _biquad_pass_sos(fs: float, cutoff: float, Q: float, kind: str) -> np.ndarray:
    w0 = 2 * np.pi * cutoff / fs
    alpha = np.sin(w0) / (2 * Q)
    c = np.cos(w0)
    if kind == "low":
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
    elif kind == "high":
        b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2])
    else:
        raise ValueError(kind)
    a = np.array([1 + alpha, -2 * c, 1 - alpha])
    return scipy.signal.tf2sos(b / a[0], a / a[0])


class StemAugmentor(torch.nn.Module):
    def __init__(self, cfg: dict | None = None, sample_rate: int = 44100, target_length: int = 220500,
                 n_fft: int = 2048, device: str = "cpu"):
        super().__init__()
        c = cfg or {}
        self.c = c
        self.sample_rate = sample_rate
        self.target_length = target_length
        self.n_fft = n_fft
        self.device = device
        self.apply_prob = _cfg(c, "apply_prob", 0.8)
        self.target_db = _cfg(c, "target_db", -12.0)
        self.filter_design = _cfg(c, "filter_design", "butter10")
        rv = _cfg(c, "reverb", {}) or {}
        self.reverb_mode = rv.get("mode", "legacy")
        self.reverb_decay = rv.get("decay_time", 0.4)
        self.reverb_ir_length = rv.get("ir_length", 2049)
        self.reverb_wet = rv.get("wet", 0.3)
        self.reverb_resample = rv.get("resample_ir", False)
        self.reverb_ir = self.generate_reverb_ir().to(device)

    # ------------------------------------------------------------------ reverb
    def generate_reverb_ir(self) -> torch.Tensor:
        if self.reverb_mode == "legacy":
            # Thesis: `decay_time` seconds mapped onto `ir_length` samples (~46 ms at 44.1 kHz).
            t = torch.linspace(0, self.reverb_decay, steps=self.reverb_ir_length)
        else:
            n = int(round(self.reverb_decay * self.sample_rate))
            t = torch.arange(n) / self.sample_rate
        ir = torch.exp(-3 * t / self.reverb_decay)
        ir = ir * torch.randn_like(ir)
        ir = ir / ir.abs().max()
        return ir.view(1, 1, -1)

    def apply_reverb(self, audio: torch.Tensor) -> torch.Tensor:
        if self.reverb_resample:
            self.reverb_ir = self.generate_reverb_ir().to(audio.device)
        ir = self.reverb_ir.to(audio.device, audio.dtype)
        B, C, T = audio.shape
        if self.reverb_mode == "legacy":
            pad = (ir.size(-1) - 1) // 2
            return F.conv1d(audio.reshape(B * C, 1, T), ir, padding=pad).view(B, C, -1)
        # causal FFT convolution, normalised to the dry RMS, then dry/wet mixed
        x = audio.reshape(B * C, T)
        h = ir.view(-1)
        n = T + h.numel() - 1
        nfft = 1 << (n - 1).bit_length()
        wet = torch.fft.irfft(torch.fft.rfft(x, nfft) * torch.fft.rfft(h, nfft), nfft)[..., :T]
        wet = wet * (x.pow(2).mean(-1, keepdim=True).sqrt() / (wet.pow(2).mean(-1, keepdim=True).sqrt() + 1e-8))
        out = (1 - self.reverb_wet) * x + self.reverb_wet * wet
        return out.view(B, C, T)

    # ----------------------------------------------------------------- filters
    def _sosfilt(self, audio: torch.Tensor, sos: np.ndarray) -> torch.Tensor:
        x = audio.detach().cpu().numpy()
        y = np.zeros_like(x)
        for b in range(x.shape[0]):
            for ch in range(x.shape[1]):
                y[b, ch, :] = sosfilt(sos, x[b, ch, :])
        return torch.from_numpy(y).to(audio.device).type(audio.dtype)

    def peak_filter(self, audio, center_freq, gain_db, Q):
        return self._sosfilt(audio, _peak_sos(self.sample_rate, center_freq, gain_db, Q))

    def pass_filter(self, audio, kind: str, cutoff: float, Q: float):
        if self.filter_design == "butter10":
            sos = butter(10, cutoff, btype=kind, fs=self.sample_rate, output="sos")  # Q ignored (thesis)
        elif self.filter_design == "biquad":
            sos = _biquad_pass_sos(self.sample_rate, cutoff, Q, kind)
        else:
            raise ValueError(f"Unknown filter_design {self.filter_design!r}")
        return self._sosfilt(audio, sos)

    # ------------------------------------------------------------- other ops
    def normalize_to_db(self, audio):
        rms = torch.sqrt(torch.mean(audio**2, dim=-1, keepdim=True)) + 1e-8
        gain_db = self.target_db - 20 * torch.log10(rms)
        return audio * 10 ** (gain_db / 20)

    def add_gaussian_noise(self, audio, snr_db=20.0):
        signal_power = torch.mean(audio**2, dim=-1, keepdim=True)
        noise_power = signal_power / (10 ** (snr_db / 10))
        return audio + torch.randn_like(audio) * torch.sqrt(noise_power)

    def apply_delay(self, audio, max_delay_ms=100.0, wet_level=0.3):
        B, C, T = audio.shape
        delay = int(random.uniform(10, max_delay_ms) * self.sample_rate / 1000)
        if delay == 0:
            return audio
        pad = torch.zeros((B, C, delay), device=audio.device, dtype=audio.dtype)
        delayed = torch.cat([pad, audio[:, :, :-delay]], dim=2)
        out = audio * (1 - wet_level) + delayed * wet_level
        peak = out.abs().max()
        return out / peak if peak > 1.0 else out

    def pad_or_trim(self, audio):
        T = audio.shape[-1]
        if T < self.target_length:
            return F.pad(audio, (0, self.target_length - T))
        return audio[..., : self.target_length]

    # --------------------------------------------------------------- forward
    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """``[B, T]`` or ``[B, C, T]`` -> ``[B, C, target_length]``."""
        c = self.c
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        audio = audio.to(self.device)

        if random.random() > self.apply_prob:
            return self.pad_or_trim(self.normalize_to_db(audio))

        g = _cfg(c, "gain", {}) or {}
        if random.random() < g.get("prob", 0.6):
            lo, hi = g.get("db", [-6, 6])
            audio = audio * 10 ** (random.uniform(lo, hi) / 20)

        eq = _cfg(c, "peak_eq", {}) or {}
        if random.random() < eq.get("prob", 0.5):
            n_lo, n_hi = eq.get("count", [1, 2])
            for _ in range(random.randint(n_lo, n_hi)):
                jit = eq.get("jitter_hz", 100)
                center = random.choice(eq.get("centers", THESIS_EQ_CENTERS)) + random.uniform(-jit, jit)
                gain_db = random.uniform(*eq.get("gain_db", [-3, 3]))
                Q = random.uniform(*eq.get("q", [2, 10]))
                audio = self.peak_filter(audio, center, gain_db, Q)

        hp = _cfg(c, "highpass", {}) or {}
        if random.random() < hp.get("prob", 0.3):
            cutoff = random.uniform(*hp.get("cutoff_hz", [100, 300]))
            Q = random.uniform(*hp.get("q", [1, 3]))
            audio = self.pass_filter(audio, "high", cutoff, Q)

        lp = _cfg(c, "lowpass", {}) or {}
        if random.random() < lp.get("prob", 0.4):
            cutoff = random.uniform(*lp.get("cutoff_hz", [2500, 7000]))
            Q = random.uniform(*lp.get("q", [1, 3]))
            audio = self.pass_filter(audio, "low", cutoff, Q)

        rv = _cfg(c, "reverb", {}) or {}
        if random.random() < rv.get("prob", 0.3):
            audio = self.apply_reverb(audio)

        dl = _cfg(c, "delay", {}) or {}
        if random.random() < dl.get("prob", 0.3):
            # thesis quirk: the max delay is itself sampled, then the delay is sampled below it
            audio = self.apply_delay(audio, max_delay_ms=random.uniform(*dl.get("max_delay_ms", [10, 100])),
                                     wet_level=dl.get("wet", 0.2))

        nz = _cfg(c, "noise", {}) or {}
        if random.random() < nz.get("prob", 0.6):
            audio = self.add_gaussian_noise(audio, snr_db=nz.get("snr_db", 25))

        peak = audio.abs().max()
        if peak > 1.0:
            audio = audio / peak
        return self.pad_or_trim(audio)
