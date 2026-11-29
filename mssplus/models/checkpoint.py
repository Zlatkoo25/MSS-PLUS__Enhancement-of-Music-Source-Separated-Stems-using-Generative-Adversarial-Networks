"""Checkpoint saving/loading, including checkpoints produced by the thesis notebook.

The notebook used the deprecated ``torch.nn.utils.weight_norm``, which stores
``<name>.weight_g`` / ``<name>.weight_v``. This package uses
``torch.nn.utils.parametrizations.weight_norm`` (keys
``<name>.parametrizations.weight.original0`` / ``original1``). The two are
mathematically identical; :func:`convert_legacy_state_dict` maps the keys.

Notebook checkpoint formats handled:
* Stage 1: ``{"generator", "optimizer_G", "epoch"}``
* Stage 2: ``{"generator", "discriminator", "optimizer_G", "optimizer_D", "epoch", "history"}``
* A bare generator ``state_dict``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

LEGACY_G, LEGACY_V = ".weight_g", ".weight_v"
NEW_G, NEW_V = ".parametrizations.weight.original0", ".parametrizations.weight.original1"


def convert_legacy_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in state.items():
        if k.endswith(LEGACY_G):
            out[k[: -len(LEGACY_G)] + NEW_G] = v
        elif k.endswith(LEGACY_V):
            out[k[: -len(LEGACY_V)] + NEW_V] = v
        else:
            out[k] = v
    return out


def is_legacy_state_dict(state: dict) -> bool:
    return any(k.endswith(LEGACY_G) or k.endswith(LEGACY_V) for k in state)


def _torch_load(path: str | Path, map_location="cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location=map_location)


def load_module_state(module: nn.Module, state: dict, strict: bool = True) -> None:
    if is_legacy_state_dict(state):
        state = convert_legacy_state_dict(state)
    module.load_state_dict(state, strict=strict)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    ckpt = _torch_load(path, map_location)
    if isinstance(ckpt, dict) and "generator" not in ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
        ckpt = {"generator": ckpt}
    return ckpt


def load_generator_weights(generator: nn.Module, path: str | Path, map_location="cpu") -> dict:
    ckpt = load_checkpoint(path, map_location)
    load_module_state(generator, ckpt["generator"])
    return ckpt


def save_checkpoint(path: str | Path, **items: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for k, v in items.items():
        payload[k] = v.state_dict() if hasattr(v, "state_dict") else v
    torch.save(payload, path)


def export_generator(src: str | Path, dst: str | Path, config: dict | None = None) -> None:
    """Strip optimiser/discriminator state from a training checkpoint for release."""
    ckpt = load_checkpoint(src)
    state = ckpt["generator"]
    if is_legacy_state_dict(state):
        state = convert_legacy_state_dict(state)
    payload = {"generator": state, "epoch": ckpt.get("epoch")}
    if config is not None:
        payload["config"] = config
    elif "config" in ckpt:
        payload["config"] = ckpt["config"]
    torch.save(payload, dst)
