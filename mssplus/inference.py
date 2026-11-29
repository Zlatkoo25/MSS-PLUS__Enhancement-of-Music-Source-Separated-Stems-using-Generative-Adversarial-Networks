"""Enhance separated vocal stems with a trained MSS+ generator.

    mssplus-enhance --checkpoint checkpoints/mssplus_stage2.pth \
        --input data/musdb18hq_vocals/test/spleeter --output outputs/test/mssplus

Pipeline (thesis defaults, ``configs/thesis.yaml``):
1. load, downmix to mono;
2. 5 s chunks with 2.5 s hop -> STFT -> generator -> ISTFT;
3. overlap-add by flat averaging (``overlap_add: legacy``);
4. multiply by a soft silence gate computed from the *input* (non-learned);
5. rescale to the input's RMS.

Steps 4-5 are post-processing that the reported metrics include; disable them
with ``--set inference.silence_gate.enabled=false --set inference.match_rms=false``
for an ablation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .audio import (
    AUDIO_EXTENSIONS,
    ISTFTTransform,
    STFTTransform,
    compute_soft_silence_mask,
    load_audio,
    match_rms,
    save_audio,
    to_mono,
)
from .config import Config, load_config
from .models.checkpoint import load_checkpoint, load_module_state
from .models.generator import build_generator
from .utils import resolve_device

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "thesis.yaml"


class Enhancer:
    def __init__(self, checkpoint: str | Path, cfg: Config | None = None, device: str = "auto"):
        if cfg is None:
            if not DEFAULT_CONFIG.exists():
                raise FileNotFoundError(
                    f"{DEFAULT_CONFIG} not found; install with `pip install -e .` from the repository "
                    "or pass cfg=load_config('configs/thesis.yaml')")
            cfg = load_config(DEFAULT_CONFIG)
        self.cfg = cfg
        self.device = resolve_device(device)
        ckpt = load_checkpoint(checkpoint, self.device)
        self.model = build_generator(self.cfg.model.generator).to(self.device)
        load_module_state(self.model, ckpt["generator"])
        self.model.eval()
        a = self.cfg.audio
        self.stft = STFTTransform(a.n_fft, a.hop_length, self.device)
        self.istft = ISTFTTransform(a.n_fft, a.hop_length, self.device)

    @torch.no_grad()
    def _enhance_chunk(self, chunk: torch.Tensor, length: int | None) -> torch.Tensor:
        spec = self.stft(chunk)  # [1, F, T]
        inp = torch.cat([spec.real, spec.imag], dim=0).unsqueeze(0)  # [1, 2, F, T]
        out = self.model(inp)
        if out.shape[2:] != spec.shape[1:]:
            out = F.interpolate(out, size=spec.shape[1:], mode="bilinear", align_corners=False)
        return self.istft(torch.complex(out[:, 0], out[:, 1]), length=length)  # [1, L]

    @torch.no_grad()
    def enhance(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """``[C, T]`` -> enhanced mono ``[1, T]`` (on CPU)."""
        inf = self.cfg.inference
        if sr != self.cfg.audio.sample_rate:
            raise ValueError(f"Expected {self.cfg.audio.sample_rate} Hz audio, got {sr} Hz")
        wav = to_mono(waveform).to(self.device)
        total = wav.shape[-1]
        chunk = int(sr * inf.chunk_seconds)
        stride = int(sr * inf.stride_seconds)
        mode = inf.overlap_add
        norm_peak = inf.get("normalize_input", "none") == "peak"

        out = torch.zeros_like(wav)
        weight = torch.zeros_like(wav)
        for start in range(0, total, stride):
            end = min(start + chunk, total)
            x = wav[:, start:end]
            if x.shape[-1] < chunk:
                x = F.pad(x, (0, chunk - x.shape[-1]))
            scale = x.abs().max().clamp(min=1e-8) if norm_peak else None
            if scale is not None:
                x = x / scale

            if mode == "legacy":
                # thesis: ISTFT without `length` returns (frames-1)*hop samples, i.e. 340 fewer
                # than the chunk; overlapping chunks cover the gap. Flat averaging weights.
                y = self._enhance_chunk(x, None)
                if end - start < chunk:
                    y = y[:, : end - start]
                w = torch.ones_like(y)
            elif mode == "hann":
                y = self._enhance_chunk(x, chunk)[:, : end - start]
                w = torch.hann_window(chunk, periodic=False, device=self.device)
                if start == 0:
                    w[: chunk // 2] = 1.0
                if start + chunk >= total:
                    w[chunk // 2 :] = 1.0
                w = w[: end - start].unsqueeze(0)
            else:
                raise ValueError(f"Unknown inference.overlap_add {mode!r}")
            if scale is not None:
                y = y * scale
            n = y.shape[-1]
            out[:, start : start + n] += y * w
            weight[:, start : start + n] += w
            if end >= total and mode == "hann":
                break

        result = out / (torch.clamp(weight, min=1.0) if mode == "legacy" else weight.clamp(min=1e-8))
        g = inf.silence_gate
        if g.enabled:
            result = result * compute_soft_silence_mask(wav, g.frame_size, g.hop_size, g.silence_db, g.full_db, g.smoothing)
        if inf.match_rms:
            result = match_rms(wav, result)
        return result.cpu()

    def enhance_file(self, src: str | Path, dst: str | Path) -> None:
        wav, sr = load_audio(src)
        save_audio(dst, self.enhance(wav, sr), sr, subtype=self.cfg.inference.get("output_subtype"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True, help="audio file or directory")
    ap.add_argument("--output", required=True, help="output file or directory")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    enh = Enhancer(args.checkpoint, cfg, device=args.device or cfg.device)

    src = Path(args.input)
    if src.is_dir():
        files = sorted(f for f in src.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS)
        dst_dir = Path(args.output)
        for f in tqdm(files, desc="Enhancing"):
            enh.enhance_file(f, dst_dir / (f.stem + ".wav"))
    else:
        enh.enhance_file(src, args.output)


if __name__ == "__main__":
    main()
