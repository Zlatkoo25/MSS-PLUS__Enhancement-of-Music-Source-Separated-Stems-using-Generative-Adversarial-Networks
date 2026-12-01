"""Plotting helpers used in the demo notebook (spectrograms, difference maps, activations)."""
from __future__ import annotations

from collections import OrderedDict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def plot_spectrogram(waveform: torch.Tensor, sr: int, title: str = "Spectrogram", n_fft: int = 2048,
                     hop_length: int = 512, ax=None):
    import librosa
    import librosa.display

    D = librosa.amplitude_to_db(np.abs(librosa.stft(waveform.numpy().squeeze(), n_fft=n_fft, hop_length=hop_length)),
                                ref=np.max)
    ax = ax or plt.figure(figsize=(12, 4)).gca()
    img = librosa.display.specshow(D, sr=sr, hop_length=hop_length, y_axis="log", x_axis="time", ax=ax)
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title)
    return ax


def plot_spectrogram_difference(original, enhanced, sr, n_fft=1024, hop_length=256, cmap="bwr", vmin=None, vmax=None, ax=None):
    """Enhanced minus input, in dB (each normalised to its own max). Red = boosted, blue = attenuated."""
    import librosa
    import librosa.display

    o = original.cpu().numpy().squeeze()
    e = enhanced.cpu().numpy().squeeze()
    So = librosa.amplitude_to_db(np.abs(librosa.stft(o, n_fft=n_fft, hop_length=hop_length)), ref=np.max)
    Se = librosa.amplitude_to_db(np.abs(librosa.stft(e, n_fft=n_fft, hop_length=hop_length)), ref=np.max)
    ax = ax or plt.figure(figsize=(12, 4)).gca()
    img = librosa.display.specshow(Se - So, sr=sr, hop_length=hop_length, x_axis="time", y_axis="log",
                                   cmap=cmap, vmin=vmin, vmax=vmax, ax=ax)
    plt.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Spectrogram difference (enhanced − input) [dB]")
    return ax


@torch.no_grad()
def activation_maps(model, waveform, stft_transform, device="cpu", max_maps=8, module_types=("I_Block", "DenseBlock")):
    """Channel-averaged |activation| of the first ``max_maps`` matching modules, upsampled to the STFT grid."""
    model.to(device).eval()
    wav = waveform.reshape(1, -1).to(device)
    spec = stft_transform(wav)
    inp = torch.cat([spec.real, spec.imag], dim=0).unsqueeze(0)
    size = tuple(inp.shape[-2:])
    mods = [(n, m) for n, m in model.named_modules() if type(m).__name__ in module_types][:max_maps]
    acts, hooks = OrderedDict(), []
    for name, mod in mods:
        def hook(_m, _i, out, name=name):
            out = out[0] if isinstance(out, tuple) else out
            acts[name] = out.detach().cpu()
        hooks.append(mod.register_forward_hook(hook))
    model(inp)
    for h in hooks:
        h.remove()
    maps = OrderedDict()
    for name, a in acts.items():
        m = a.abs().mean(dim=1, keepdim=True)
        m = F.interpolate(m, size=size, mode="bilinear", align_corners=False).squeeze().numpy()
        maps[name] = m / m.max() if m.max() > 0 else m
    return maps


def plot_activation_maps(maps, sr=44100, hop_length=512):
    import librosa.display

    for name, m in maps.items():
        plt.figure(figsize=(12, 3))
        # (the notebook passed sr=22050, hop=256 here, which mislabelled both axes)
        librosa.display.specshow(m, sr=sr, hop_length=hop_length, x_axis="time", y_axis="log")
        plt.title(f"Activation map (mean |a| over channels): {name}")
        plt.colorbar()
        plt.tight_layout()
