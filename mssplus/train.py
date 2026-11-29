"""Two-stage training of MSS+.

Stage 1: the generator alone, multi-resolution STFT loss (+ optional LSD term).
Stage 2: adversarial fine-tuning with a multi-scale waveform discriminator
         (LSGAN + feature matching + 0.3 x reconstruction).

Usage::

    mssplus-train --config configs/thesis.yaml --stage 1
    mssplus-train --config configs/thesis.yaml --stage 2
    mssplus-train --config configs/thesis.yaml --stage 1 --set stage1.epochs=2 --set data.batch_size=2

Each run directory contains the resolved ``config.yaml``, ``environment.json``,
the exact track lists of every split, ``history.csv`` and checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .audio import ISTFTTransform, STFTTransform, output_to_spec, spec_to_input
from .config import Config, load_config, save_config
from .data import StemAugmentor, StemEnhancementDataset, collate_fn
from .evaluation.metrics import si_sdr
from .losses import (
    LSDLoss,
    build_reconstruction_loss,
    discriminator_loss,
    feature_matching_loss,
    generator_adversarial_loss,
)
from .models.checkpoint import load_checkpoint, load_module_state, save_checkpoint
from .models.discriminator import build_discriminator
from .models.generator import build_generator
from .utils import configure_backend, environment_info, limit_gpu_memory, resolve_device, seed_everything, write_json


# ----------------------------------------------------------------- building
def build_datasets(cfg: Config, run_dir: Path | None = None):
    d, a = cfg.data, cfg.audio
    crop_len = int(d.crop_seconds * a.sample_rate)
    augmentor = None
    if cfg.augment.get("enabled", True):
        augmentor = StemAugmentor(cfg.augment, sample_rate=a.sample_rate, target_length=crop_len,
                                  n_fft=a.n_fft, device=cfg.augment.get("device", "cpu"))
    common = dict(clean_dir=d.clean_dir, separated_dir=d.separated_dir, crop_seconds=d.crop_seconds,
                  eval_stride_seconds=d.eval_stride_seconds, sample_rate=a.sample_rate,
                  train_crops_per_file=d.train_crops_per_file, split_cfg=d.split, pattern=d.pattern)
    # Same construction order as the thesis (train, val, test): each re-seeds Python's RNG.
    train = StemEnhancementDataset(split="train", augmentor=augmentor, **common)
    val = StemEnhancementDataset(split="val", **common)
    if run_dir is not None:
        for name, ds in (("train", train), ("val", val)):
            (run_dir / f"split_{name}.txt").write_text("\n".join(ds.track_names) + "\n", encoding="utf-8")
    return train, val


def build_loaders(cfg: Config, train_ds, val_ds):
    d = cfg.data
    train_loader = DataLoader(train_ds, batch_size=d.batch_size, shuffle=True, num_workers=d.num_workers,
                              pin_memory=d.pin_memory, collate_fn=collate_fn)
    # A private generator keeps validation from consuming the global RNG used for training.
    val_loader = DataLoader(val_ds, batch_size=d.batch_size, shuffle=False, num_workers=d.num_workers,
                            pin_memory=d.pin_memory, generator=torch.Generator().manual_seed(0))
    return train_loader, val_loader


class SpectralEnhancer(nn.Module):
    """Waveform -> STFT -> generator -> ISTFT, as used throughout the thesis."""

    def __init__(self, generator: nn.Module, n_fft: int, hop_length: int, device):
        super().__init__()
        self.generator = generator
        self.stft = STFTTransform(n_fft, hop_length, device)
        self.istft = ISTFTTransform(n_fft, hop_length, device)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """``[B, 1, T]`` or ``[B, T]`` -> ``[B, T]``."""
        length = waveform.shape[-1]
        out = self.generator(spec_to_input(self.stft(waveform)))
        return self.istft(output_to_spec(out), length=length)


# ---------------------------------------------------------------- utilities
def build_scheduler(optimizer, spec):
    """``{type: step, step_size: N, gamma: g}`` -> StepLR stepped once per epoch; ``None`` -> no scheduling.

    The notebook had no scheduler; the paper reports step decay "every 100 epochs" (gamma not stated).
    """
    if not spec:
        return None
    kind = spec.get("type", "step")
    if kind != "step":
        raise ValueError(f"Unsupported lr_scheduler type {kind!r}")
    if spec.get("gamma") is None:
        raise ValueError("lr_scheduler.gamma must be set")
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(spec["step_size"]), gamma=float(spec["gamma"]))


class HistoryWriter:
    def __init__(self, path: Path):
        self.path = path
        self.rows: list[dict] = []

    def append(self, row: dict) -> None:
        self.rows.append(row)
        keys = list(dict.fromkeys(k for r in self.rows for k in r))
        with open(self.path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)


@torch.no_grad()
def validate(enhancer: SpectralEnhancer, loader, recon_loss, device, max_batches=None) -> dict:
    was_training = enhancer.training
    enhancer.eval()
    tot_loss, sdrs, n = 0.0, [], 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        y_hat = enhancer(x)
        y2 = y.squeeze(1)
        tot_loss += recon_loss(y_hat, y2).item()
        n += 1
        sdrs.extend(si_sdr(y2[b].cpu(), y_hat[b].cpu()) for b in range(y2.shape[0]))
    enhancer.train(was_training)
    if n == 0:
        return {}
    return {"val_recon": tot_loss / n, "val_si_sdr": sum(sdrs) / len(sdrs)}


def _prepare_run(cfg: Config, stage: str) -> tuple[Path, torch.device]:
    run_dir = Path(cfg.output_dir) / stage
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    write_json(environment_info(), run_dir / "environment.json")
    seed_everything(cfg.seed)
    configure_backend(cfg.cudnn_benchmark, cfg.deterministic)
    device = resolve_device(cfg.device)
    return run_dir, device


# ------------------------------------------------------------------ stage 1
def train_stage1(cfg: Config) -> Path:
    s = cfg.stage1
    run_dir, device = _prepare_run(cfg, "stage1")
    limit_gpu_memory(s.get("gpu_memory_fraction"), device)

    train_ds, val_ds = build_datasets(cfg, run_dir)
    train_loader, val_loader = build_loaders(cfg, train_ds, val_ds)

    generator = build_generator(cfg.model.generator).to(device)
    enhancer = SpectralEnhancer(generator, cfg.audio.n_fft, cfg.audio.hop_length, device)
    recon_loss = build_reconstruction_loss(cfg.reconstruction_loss).to(device)
    lsd_loss = LSDLoss(**s.lsd).to(device)
    opt = torch.optim.Adam(generator.parameters(), lr=s.lr, betas=tuple(s.betas))
    sched = build_scheduler(opt, s.get("lr_scheduler"))

    start_epoch = 0
    if s.get("resume"):
        ckpt = load_checkpoint(s.resume, device)
        load_module_state(generator, ckpt["generator"])
        opt.load_state_dict(ckpt["optimizer_G"])
        if sched is not None and ckpt.get("scheduler_G"):
            sched.load_state_dict(ckpt["scheduler_G"])
        start_epoch = ckpt.get("epoch", -1) + 1
        print(f"Resumed stage 1 from {s.resume} at epoch {start_epoch + 1}")

    history = HistoryWriter(run_dir / "history.csv")
    generator.train()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, s.epochs):
        t0 = time.time()
        tot = wf_sum = lsd_sum = 0.0
        grad_norm = torch.tensor(0.0)
        pbar = tqdm(train_loader, desc=f"[stage1] epoch {epoch + 1}/{s.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            length = x.shape[-1]
            y_hat = enhancer(x)
            target = enhancer.istft(enhancer.stft(y), length=length) if s.target_stft_roundtrip else y.squeeze(1)
            wf = recon_loss(y_hat, target)
            if s.lsd_alpha:
                lsd = lsd_loss(y_hat, y.squeeze(1))
            else:  # thesis: alpha = 0, so the term never affected training
                lsd = torch.zeros((), device=device)
            loss = wf + s.lsd_alpha * lsd

            opt.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(generator.parameters(), max_norm=s.grad_clip)
            opt.step()

            tot += loss.item(); wf_sum += wf.item(); lsd_sum += lsd.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", gn=f"{float(grad_norm):.3f}")

        nb = len(train_loader)
        row = {"epoch": epoch + 1, "loss": tot / nb, "recon": wf_sum / nb, "lsd": lsd_sum / nb,
               "last_grad_norm": float(grad_norm), "lr": opt.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1)}
        if sched is not None:
            sched.step()
        if cfg.validation.every and (epoch + 1) % cfg.validation.every == 0:
            row.update(validate(enhancer, val_loader, recon_loss, device, cfg.validation.max_batches))
        history.append(row)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        state = dict(generator=generator, optimizer_G=opt, epoch=epoch, config=cfg.to_dict(),
                     scheduler_G=sched.state_dict() if sched is not None else None)
        if s.save_every and (epoch + 1) % s.save_every == 0:
            save_checkpoint(run_dir / "checkpoints" / f"epoch_{epoch + 1:03d}.pth", **state)
        save_checkpoint(run_dir / "checkpoints" / "last.pth", **state)

    print(f"Stage 1 done. Checkpoints in {run_dir / 'checkpoints'}")
    return run_dir / "checkpoints" / "last.pth"


# ------------------------------------------------------------------ stage 2
def train_stage2(cfg: Config) -> Path:
    s = cfg.stage2
    run_dir, device = _prepare_run(cfg, "stage2")
    limit_gpu_memory(s.get("gpu_memory_fraction"), device)

    train_ds, val_ds = build_datasets(cfg, run_dir)
    train_loader, val_loader = build_loaders(cfg, train_ds, val_ds)

    generator = build_generator(cfg.model.generator).to(device)
    discriminator = build_discriminator(cfg.model.discriminator).to(device)
    enhancer = SpectralEnhancer(generator, cfg.audio.n_fft, cfg.audio.hop_length, device)
    recon_loss = build_reconstruction_loss(cfg.reconstruction_loss).to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=s.lr_g, betas=tuple(s.betas))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=s.lr_d, betas=tuple(s.betas))
    sched_g = build_scheduler(opt_g, s.get("lr_scheduler"))
    sched_d = build_scheduler(opt_d, s.get("lr_scheduler")) if (s.get("lr_scheduler") or {}).get("apply_to_discriminator", True) else None

    start_epoch = 0
    if s.get("resume"):
        ckpt = load_checkpoint(s.resume, device)
        load_module_state(generator, ckpt["generator"])
        load_module_state(discriminator, ckpt["discriminator"])
        opt_g.load_state_dict(ckpt["optimizer_G"])
        opt_d.load_state_dict(ckpt["optimizer_D"])
        for sch, key in ((sched_g, "scheduler_G"), (sched_d, "scheduler_D")):
            if sch is not None and ckpt.get(key):
                sch.load_state_dict(ckpt[key])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed stage 2 from {s.resume} at epoch {start_epoch + 1}")
    else:
        init = s.get("init_from") or (Path(cfg.output_dir) / "stage1" / "checkpoints" / "last.pth")
        if not Path(init).is_file():
            # The notebook silently trained from scratch if this file was missing.
            raise FileNotFoundError(f"Stage-1 checkpoint not found: {init} (set stage2.init_from)")
        load_module_state(generator, load_checkpoint(init, device)["generator"])
        print(f"Initialised generator from {init}")

    use_amp = bool(s.use_amp) and device.type == "cuda"
    # Separate scalers for D and G (the notebook shared one; irrelevant there because AMP was off).
    scaler_d = torch.amp.GradScaler(device.type, enabled=use_amp)
    scaler_g = torch.amp.GradScaler(device.type, enabled=use_amp)
    autocast = lambda: torch.amp.autocast(device_type=device.type, enabled=use_amp)
    w = s.weights

    history = HistoryWriter(run_dir / "history.csv")
    if s.get("resume") and isinstance(ckpt.get("history"), list):
        history.rows = list(ckpt["history"])  # keep earlier epochs in history.csv
    for epoch in range(start_epoch, s.epochs):
        generator.train(); discriminator.train()
        t0 = time.time()
        sums = dict(g_total=0.0, g_adv=0.0, g_recon=0.0, g_feature=0.0, d_loss=0.0)
        grad_norm = 0.0
        pbar = tqdm(train_loader, desc=f"[stage2] epoch {epoch + 1}/{s.epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            with autocast():
                y_hat = enhancer(x).unsqueeze(1)

            # --- discriminator (n_critic updates on the same generated batch)
            for _ in range(s.n_critic):
                for p in discriminator.parameters():
                    p.requires_grad = True
                opt_d.zero_grad()
                with autocast():
                    d_real, d_fake, _, _ = discriminator(y, y_hat.detach())
                    d_loss, _, _ = discriminator_loss(d_real, d_fake)
                scaler_d.scale(d_loss).backward()
                scaler_d.unscale_(opt_d)
                nn.utils.clip_grad_norm_(discriminator.parameters(), s.grad_clip)
                scaler_d.step(opt_d)
                scaler_d.update()

            # --- generator
            for p in discriminator.parameters():
                p.requires_grad = False
            opt_g.zero_grad()
            with autocast():
                _, d_fake_g, fmap_real, fmap_fake = discriminator(y, y_hat)
                g_adv, _ = generator_adversarial_loss(d_fake_g)
                g_recon = recon_loss(y_hat.squeeze(1), y.squeeze(1))
                g_feat = feature_matching_loss(fmap_real, fmap_fake)
                g_total = w.reconstruction * g_recon + w.adversarial * g_adv + w.feature * g_feat
            scaler_g.scale(g_total).backward()
            scaler_g.unscale_(opt_g)
            grad_norm = float(nn.utils.clip_grad_norm_(generator.parameters(), s.grad_clip))
            scaler_g.step(opt_g)
            scaler_g.update()

            for k, v in zip(sums, (g_total, g_adv, g_recon, g_feat, d_loss)):
                sums[k] += v.item()
            pbar.set_postfix(G=f"{g_total.item():.3f}", D=f"{d_loss.item():.3f}")

        nb = len(train_loader)
        row = {"epoch": epoch + 1, **{k: v / nb for k, v in sums.items()},
               "last_grad_norm": grad_norm, "lr_g": opt_g.param_groups[0]["lr"], "lr_d": opt_d.param_groups[0]["lr"],
               "seconds": round(time.time() - t0, 1)}
        for sch in (sched_g, sched_d):
            if sch is not None:
                sch.step()
        if cfg.validation.every and (epoch + 1) % cfg.validation.every == 0:
            row.update(validate(enhancer, val_loader, recon_loss, device, cfg.validation.max_batches))
        history.append(row)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))

        state = dict(generator=generator, discriminator=discriminator, optimizer_G=opt_g, optimizer_D=opt_d,
                     epoch=epoch, history=history.rows, config=cfg.to_dict(),
                     scheduler_G=sched_g.state_dict() if sched_g is not None else None,
                     scheduler_D=sched_d.state_dict() if sched_d is not None else None)
        if (s.save_every and (epoch + 1) % s.save_every == 0) or (epoch + 1) == s.epochs:
            save_checkpoint(run_dir / "checkpoints" / f"epoch_{epoch + 1:03d}.pth", **state)
        save_checkpoint(run_dir / "checkpoints" / "last.pth", **state)

    print(f"Stage 2 done. Checkpoints in {run_dir / 'checkpoints'}")
    return run_dir / "checkpoints" / "last.pth"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    (train_stage1 if args.stage == 1 else train_stage2)(cfg)


if __name__ == "__main__":
    main()
