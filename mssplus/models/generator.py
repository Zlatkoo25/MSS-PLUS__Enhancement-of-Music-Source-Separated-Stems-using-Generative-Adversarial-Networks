"""MSS+ generator: complex-spectrogram U-Net with densely connected blocks.

PyTorch port of the U-Net from Moliner & Välimäki, "A Two-Stage U-Net for
High-Fidelity Denoising of Historical Recordings" (ICASSP 2022),
https://github.com/eloimoliner/denoising-historical-recordings (MIT licence).
MSS+ uses a single stage of that network.

Tensors are channel-first ``[B, C, F, T]``: input/output channels are the real and
imaginary parts of the STFT (``F = n_fft // 2 + 1``).

Module attribute names are kept identical to the thesis notebook so that its
checkpoints load directly (see :mod:`mssplus.models.checkpoint`).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm as _weight_norm


def _wn(module: nn.Module, enabled: bool) -> nn.Module:
    return _weight_norm(module) if enabled else module


class DenseBlock(nn.Module):
    """``num_layers`` densely connected conv layers (each sees all previous outputs)."""

    def __init__(self, num_layers: int, N0: int, N: int, ksize, use_wn: bool = True):
        super().__init__()
        self.num_layers = num_layers
        self.H = nn.ModuleList()
        for i in range(num_layers):
            nin = N0 if i == 0 else N0 + i * N
            self.H.append(
                nn.Sequential(
                    _wn(nn.Conv2d(nin, N, kernel_size=ksize, stride=1, padding="same", padding_mode="reflect"), use_wn),
                    nn.ELU(),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ = self.H[0](x)
        for h in self.H[1:]:
            x = torch.cat((x_, x), 1)
            x_ = h(x)
        return x_


class FinalBlock(nn.Module):
    """3x3 conv mapping features to the 2-channel (real/imag) output spectrogram."""

    def __init__(self, N0: int, use_wn: bool = True):
        super().__init__()
        self.conv2 = _wn(
            nn.Conv2d(N0, out_channels=2, kernel_size=(3, 3), stride=1, padding="same", padding_mode="reflect"),
            use_wn,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(x)


class AddFreqEncoding(nn.Module):
    """Concatenate 10 cosine frequency-position channels (disabled in the thesis config).

    Note: as in the original notebook the embeddings are an ``nn.Parameter`` (learnable).
    """

    def __init__(self, f_dim: int):
        super().__init__()
        self.f_dim = f_dim
        n = torch.arange(start=0, end=f_dim) / (f_dim - 1)
        emb = torch.stack([torch.cos((2**k) * torch.pi * n) for k in range(10)], dim=-1)
        self.fembeddings = nn.Parameter(emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[0], x.shape[2]
        e = torch.broadcast_to(self.fembeddings, [B, T, self.f_dim, 10]).permute(0, 3, 1, 2)
        return torch.cat((x, e), 1)


class CropAddBlock(nn.Module):
    def forward(self, down_layer: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        hd = (down_layer.shape[2] - x.shape[2]) // 2
        wd = (down_layer.shape[3] - x.shape[3]) // 2
        return down_layer[:, :, hd : x.shape[2] + hd, wd : x.shape[3] + wd] + x


class CropConcatBlock(nn.Module):
    def forward(self, down_layer: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        hd = (down_layer.shape[2] - x.shape[2]) // 2
        wd = (down_layer.shape[3] - x.shape[3]) // 2
        return torch.cat((down_layer[:, :, hd : x.shape[2] + hd, wd : x.shape[3] + wd], x), 1)


class I_Block(nn.Module):
    """Dense block with a 1x1 residual projection."""

    def __init__(self, N0: int, N: int, num_tfc: int, ksize, use_wn: bool = True):
        super().__init__()
        self.tfc = DenseBlock(num_tfc, N0, N, ksize, use_wn)
        self.conv2d_res = _wn(
            nn.Conv2d(N0, N, kernel_size=(1, 1), stride=1, padding="same", padding_mode="reflect"), use_wn
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tfc(x) + self.conv2d_res(x)


class E_Block(nn.Module):
    def __init__(self, layer_idx: int, N0: int, N01: int, N: int, S, num_tfc: int, ksize, use_wn: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.i_block = I_Block(N0, N01, num_tfc, ksize, use_wn)
        self.conv2d_2 = nn.Sequential(
            _wn(
                nn.Conv2d(N01, N, kernel_size=(S[0] + 2, S[1] + 2), padding=(2, 2), stride=S, padding_mode="reflect"),
                use_wn,
            ),
            nn.ELU(),
        )

    def forward(self, x: torch.Tensor):
        x = self.i_block(x)
        return self.conv2d_2(x), x


class D_Block(nn.Module):
    def __init__(self, layer_idx: int, N0: int, N: int, S, num_tfc: int, ksize, use_wn: bool = True):
        super().__init__()
        self.layer_idx = layer_idx
        self.tconv_1 = nn.Sequential(
            _wn(nn.ConvTranspose2d(N0, N, kernel_size=(S[0] + 2, S[1] + 2), stride=S, padding_mode="zeros"), use_wn),
            nn.ELU(),
        )
        self.upsampling = nn.Upsample(scale_factor=tuple(S), mode="nearest")
        self.projection = _wn(
            nn.Conv2d(N0, N, kernel_size=(1, 1), stride=1, padding="same", padding_mode="reflect"), use_wn
        )
        self.cropadd = CropAddBlock()
        self.cropconcat = CropConcatBlock()
        self.i_block = I_Block(2 * N, N, num_tfc, ksize, use_wn)

    def forward(self, x: torch.Tensor, bridge: torch.Tensor) -> torch.Tensor:
        up = self.tconv_1(x)
        x2 = self.upsampling(x)
        if x2.shape[-1] != up.shape[-1]:
            x2 = self.projection(x2)
        up = self.cropadd(up, x2)
        up = self.cropconcat(up, bridge)
        return self.i_block(up)


class Encoder(nn.Module):
    def __init__(self, N0: int, Ns, Ss, depth: int, num_tfc: int, ksize_encoder, ksize_bn, use_wn: bool = True):
        super().__init__()
        self.depth = depth
        self.eblocks = nn.ModuleList()
        for i in range(depth):
            nin = N0 if i == 0 else Ns[i]
            self.eblocks.append(E_Block(i, nin, Ns[i], Ns[i + 1], Ss[i], num_tfc, ksize_encoder, use_wn))
        self.i_block = I_Block(Ns[depth], Ns[depth], num_tfc, ksize_bn, use_wn)

    def forward(self, x: torch.Tensor):
        skips = []
        for blk in self.eblocks:
            x, skip = blk(x)
            skips.append(skip)
        return self.i_block(x), skips


class Decoder(nn.Module):
    def __init__(self, Ns, Ss, depth: int, num_tfc: int, ksize_decoder, use_wn: bool = True):
        super().__init__()
        self.depth = depth
        self.dblocks = nn.ModuleList(
            [D_Block(i, Ns[i + 1], Ns[i], Ss[i], num_tfc, ksize_decoder, use_wn) for i in range(depth)]
        )

    def forward(self, x: torch.Tensor, skips) -> torch.Tensor:
        for i in range(self.depth, 0, -1):
            x = self.dblocks[i - 1](x, skips[i - 1])
        return x


class Unet2d(nn.Module):
    """Thesis defaults: depth 4, channels 16-256, 4 dense layers per block, weight norm on, no freq encoding."""

    def __init__(
        self,
        Nin: int = 2,
        depth: int = 4,
        channels: Sequence[int] = (16, 32, 64, 128, 256),
        strides: Sequence[Sequence[int]] = ((2, 2),) * 6,
        ksize: int = 3,
        num_tfc: int = 4,
        use_weight_norm: bool = True,
        use_freq_encoding: bool = False,
        f_dim: int = 1025,
    ):
        super().__init__()
        self.depth = depth
        self.Ns = list(channels)
        self.Ss = [tuple(s) for s in strides]
        k = (ksize, ksize)
        self.use_fencoding = use_freq_encoding
        if use_freq_encoding:
            self.freq_encoding = AddFreqEncoding(f_dim)
            Nin = Nin + 10
        wn = use_weight_norm
        self.conv2d_1 = nn.Sequential(
            _wn(nn.Conv2d(Nin, self.Ns[0], kernel_size=k, padding="same", padding_mode="reflect"), wn), nn.ELU()
        )
        self.encoder_s1 = Encoder(self.Ns[0], self.Ns, self.Ss, depth, num_tfc, k, k, wn)
        self.decoder_s1 = Decoder(self.Ns, self.Ss, depth, num_tfc, k, wn)
        self.cropconcat = CropConcatBlock()
        self.finalblock = FinalBlock(self.Ns[0], wn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_fencoding:
            x = self.freq_encoding(x)
        x = self.conv2d_1(x)
        x, skips = self.encoder_s1(x)
        x = self.decoder_s1(x, skips)
        return self.finalblock(x)


def build_generator(cfg: dict | None = None) -> Unet2d:
    cfg = dict(cfg or {})
    return Unet2d(
        depth=cfg.get("depth", 4),
        channels=cfg.get("channels", (16, 32, 64, 128, 256)),
        ksize=cfg.get("ksize", 3),
        num_tfc=cfg.get("num_tfc", 4),
        use_weight_norm=cfg.get("use_weight_norm", True),
        use_freq_encoding=cfg.get("use_freq_encoding", False),
        f_dim=cfg.get("f_dim", 1025),
    )
