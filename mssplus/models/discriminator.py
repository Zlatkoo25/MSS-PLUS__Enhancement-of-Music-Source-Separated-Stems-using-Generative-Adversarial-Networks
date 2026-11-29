"""Multi-scale waveform discriminator (MelGAN-style; Kumar et al., NeurIPS 2019).

Kernel sizes are roughly doubled relative to MelGAN for 44.1 kHz audio. Each
scale returns its logits and the list of intermediate feature maps used for the
feature-matching loss.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import AvgPool1d, Conv1d
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class MelganDiscriminator(nn.Module):
    def __init__(self, use_spectral_norm: bool = False):
        super().__init__()
        norm_f = spectral_norm if use_spectral_norm else weight_norm
        self.convs = nn.ModuleList(
            [
                norm_f(Conv1d(1, 16, 30, 1, padding="same")),
                norm_f(Conv1d(16, 64, 82, 8, groups=4, padding=41)),
                norm_f(Conv1d(64, 256, 82, 8, groups=16, padding=41)),
                norm_f(Conv1d(256, 1024, 82, 8, groups=64, padding=41)),
                norm_f(Conv1d(1024, 1024, 82, 8, groups=256, padding=41)),
                norm_f(Conv1d(1024, 1024, 10, 1, padding=5)),
            ]
        )
        self.conv_post = norm_f(Conv1d(1024, 1, 6, 1, padding="same"))

    def forward(self, x: torch.Tensor):
        fmap = []
        for layer in self.convs:
            x = F.leaky_relu(layer(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return torch.flatten(x, 1, -1), fmap


class MultiScaleDiscriminator(nn.Module):
    """``num_scales`` discriminators; scale i>0 sees the signal average-pooled (k=8, s=4) i times."""

    def __init__(self, num_scales: int = 4, use_spectral_norm: bool = False):
        super().__init__()
        self.discriminators = nn.ModuleList([MelganDiscriminator(use_spectral_norm) for _ in range(num_scales)])
        self.meanpools = nn.ModuleList([AvgPool1d(kernel_size=8, stride=4) for _ in range(num_scales - 1)])

    def forward(self, y: torch.Tensor, y_hat: torch.Tensor):
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for i, d in enumerate(self.discriminators):
            if i != 0:
                y = self.meanpools[i - 1](y)
                y_hat = self.meanpools[i - 1](y_hat)
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            fmap_rs.append(fmap_r)
            y_d_gs.append(y_d_g)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def build_discriminator(cfg: dict | None = None) -> MultiScaleDiscriminator:
    cfg = dict(cfg or {})
    return MultiScaleDiscriminator(
        num_scales=cfg.get("num_scales", 4), use_spectral_norm=cfg.get("use_spectral_norm", False)
    )
