"""Seeding, device selection and run metadata."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    The original notebook only seeded Python's ``random`` (inside the Dataset), so
    thesis runs are not bit-reproducible. Seeding here does not change the method,
    only makes reruns repeatable.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def configure_backend(cudnn_benchmark: bool = True, deterministic: bool = False) -> None:
    """Thesis setting: ``cudnn.benchmark=True`` (fast, non-deterministic)."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.backends.cudnn.benchmark = cudnn_benchmark


def resolve_device(name: str = "auto") -> torch.device:
    if name in (None, "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def limit_gpu_memory(fraction: float | None, device: torch.device) -> None:
    """Equivalent of the notebook's ``configure_gpu(memory_fraction=...)``."""
    if fraction is None or device.type != "cuda":
        return
    idx = device.index if device.index is not None else 0
    torch.cuda.set_device(idx)
    torch.cuda.set_per_process_memory_fraction(float(fraction), idx)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parent,
            timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def environment_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "git_commit": _git_commit(),
    }
    for mod in ("torchaudio", "scipy", "librosa", "soundfile"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = None
    return info


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
