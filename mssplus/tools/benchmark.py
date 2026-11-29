"""Model size and speed of the MSS+ generator (supports the "lightweight" claim with numbers).

    mssplus-benchmark --seconds 30 --device cuda --repeats 5

Reports parameter count, weight size and real-time factor (processing time /
audio duration, lower is faster) for the full inference pipeline. For a fair
end-to-end comparison, time Spleeter (+ MSS+) and HTDemucs on the same machine
and report all three.
"""
from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import torch

from ..config import load_config
from ..inference import DEFAULT_CONFIG, Enhancer
from ..models.checkpoint import save_checkpoint
from ..models.generator import build_generator


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="optional; random weights are fine for timing")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = a.checkpoint
        if ckpt is None:
            ckpt = Path(tmp) / "random.pth"
            save_checkpoint(ckpt, generator=build_generator(cfg.model.generator))
        enh = Enhancer(ckpt, cfg, device=a.device)
    n_params = sum(p.numel() for p in enh.model.parameters())
    sr = cfg.audio.sample_rate
    x = torch.randn(1, int(a.seconds * sr)) * 0.1
    enh.enhance(x, sr)  # warm-up
    times = []
    for _ in range(a.repeats):
        if enh.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enh.enhance(x, sr)
        if enh.device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    best = min(times)
    print(f"device: {enh.device}  ({torch.cuda.get_device_name(0) if enh.device.type == 'cuda' else 'CPU'})")
    print(f"generator parameters: {n_params:,}  (~{n_params * 4 / 2**20:.1f} MiB fp32)")
    print(f"{a.seconds:.0f} s of audio in {best:.3f} s  ->  real-time factor {best / a.seconds:.4f}")


if __name__ == "__main__":
    main()
