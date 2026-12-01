"""End-to-end smoke test on synthetic audio: stage 1 -> stage 2 -> enhance -> evaluate (CPU)."""
import csv
import random

import pytest
import torch

from mssplus.config import load_config
from mssplus.evaluation.evaluate import evaluate_systems, write_reports
from mssplus.inference import Enhancer
from mssplus.models.checkpoint import convert_legacy_state_dict, load_checkpoint
from mssplus.models.generator import Unet2d
from mssplus.train import train_stage1, train_stage2

from .conftest import ROOT, SR


def _tiny_cfg(clean, sep, out, extra=()):
    return load_config(ROOT / "configs" / "thesis.yaml", [
        f"data.clean_dir={clean}", f"data.separated_dir={sep}", f"output_dir={out}",
        "device=cpu", "data.crop_seconds=1.0", "data.eval_stride_seconds=1.0", "data.batch_size=2",
        "data.train_crops_per_file=1", "data.split.fractions=[0.5,0.34,0.16]",
        "stage1.epochs=1", "stage2.epochs=1", "stage1.save_every=1", "stage2.save_every=1",
        "stage1.gpu_memory_fraction=null", "stage2.gpu_memory_fraction=null",
        "model.discriminator.num_scales=2", *extra,
    ])


def test_train_enhance_evaluate(synthetic_musdb, tmp_path):
    clean, sep, _ = synthetic_musdb
    cfg = _tiny_cfg(clean, sep, tmp_path / "runs")
    ck1 = train_stage1(cfg)
    run1 = tmp_path / "runs" / "stage1"
    for f in ("config.yaml", "environment.json", "history.csv", "split_train.txt", "split_val.txt"):
        assert (run1 / f).exists(), f
    rows = list(csv.DictReader(open(run1 / "history.csv")))
    assert "val_recon" in rows[0] and float(rows[0]["recon"]) > 0

    ck2 = train_stage2(cfg)  # initialises from runs/stage1/checkpoints/last.pth
    assert set(load_checkpoint(ck2)) >= {"generator", "discriminator", "optimizer_G", "optimizer_D", "epoch"}

    out_dir = tmp_path / "enhanced"
    enh = Enhancer(ck2, cfg, device="cpu")
    for f in sorted(sep.glob("*.wav")):
        enh.enhance_file(f, out_dir / f.name)
    res = evaluate_systems(clean, {"input": str(sep), "mssplus": str(out_dir)}, cfg, baseline="input", fad=False)
    assert res["n_tracks"] == 6
    write_reports(res, tmp_path / "results")
    assert (tmp_path / "results" / "summary.md").exists()


def test_stage2_requires_stage1(synthetic_musdb, tmp_path):
    clean, sep, _ = synthetic_musdb
    with pytest.raises(FileNotFoundError):
        train_stage2(_tiny_cfg(clean, sep, tmp_path / "nowhere"))


@pytest.mark.parametrize("extra", [
    ["augment.filter_design=biquad", "augment.reverb.mode=causal", "augment.reverb.resample_ir=true",
     "augment.reverb.prob=1.0", "augment.highpass.prob=1.0", "augment.lowpass.prob=1.0"],
])
def test_fixed_augmentation_runs(extra):
    from mssplus.data.augment import StemAugmentor
    cfg = load_config(ROOT / "configs" / "thesis.yaml", extra)
    random.seed(0); torch.manual_seed(0)
    aug = StemAugmentor({**cfg.augment, "apply_prob": 1.0}, target_length=SR)
    y = aug(0.3 * torch.randn(1, SR))
    assert y.shape == (1, 1, SR) and torch.isfinite(y).all() and y.abs().max() <= 1.0


def test_hann_inference_covers_every_sample(tmp_path):
    from mssplus.models.checkpoint import save_checkpoint
    cfg = load_config(ROOT / "configs" / "fixed.yaml", ["inference.silence_gate.enabled=false", "inference.match_rms=false"])
    save_checkpoint(tmp_path / "g.pth", generator=Unet2d())
    enh = Enhancer(tmp_path / "g.pth", cfg, device="cpu")
    for seconds in (1.3, 5.0, 7.77):
        x = 0.2 * torch.randn(1, int(seconds * SR))
        y = enh.enhance(x, SR)
        assert y.shape == x.shape and torch.isfinite(y).all()


def test_config_inheritance():
    cfg = load_config(ROOT / "configs" / "fixed.yaml", ["stage1.epochs=3"])
    assert cfg.augment.filter_design == "biquad"
    assert cfg.augment.reverb.prob == 0.3          # inherited
    assert cfg.stage1.epochs == 3                  # override
    assert cfg.data.split.method == "files"


def test_lr_scheduler_and_depth3(synthetic_musdb, tmp_path):
    clean, sep, _ = synthetic_musdb
    cfg = _tiny_cfg(clean, sep, tmp_path / "runs", [
        "stage1.epochs=2", "stage1.lr_scheduler={type: step, step_size: 1, gamma: 0.5}", "model.generator.depth=3",
        "validation.every=0"])
    train_stage1(cfg)
    rows = list(csv.DictReader(open(tmp_path / "runs" / "stage1" / "history.csv")))
    assert float(rows[1]["lr"]) == pytest.approx(0.5 * float(rows[0]["lr"]))
    assert load_checkpoint(tmp_path / "runs" / "stage1" / "checkpoints" / "last.pth")["scheduler_G"] is not None


def test_expand_dataset(synthetic_musdb, tmp_path):
    import numpy as np
    import soundfile as sf
    from mssplus.data.dataset import list_pairs, select_split
    from mssplus.tools.expand_dataset import main as expand, pitch_shift_naive

    # pitch shift: +12 semitones halves the length and doubles the frequency
    t = np.arange(SR) / SR
    y = pitch_shift_naive(np.sin(2 * np.pi * 440 * t)[:, None], 12)
    assert abs(len(y) - SR // 2) <= 1
    spec = np.abs(np.fft.rfft(y[:, 0]))
    assert abs(np.argmax(spec) * SR / len(y) - 880) < 5

    clean, sep, names = synthetic_musdb
    # add a 2 s silent gap to one clean/separated pair to exercise trimming
    c, _ = sf.read(clean / f"{names[0]}_vocals.wav"); s, _ = sf.read(sep / f"{names[0]}_vocals.wav")
    gap = np.zeros((2 * SR, 2))
    sf.write(clean / f"{names[0]}_vocals.wav", np.concatenate([c, gap, c]), SR, subtype="FLOAT")
    sf.write(sep / f"{names[0]}_vocals.wav", np.concatenate([s, gap + 1e-3, s]), SR, subtype="FLOAT")

    out = tmp_path / "expanded"
    expand(["--clean", str(clean), "--separated", str(sep), "--out", str(out), "--trim-silence"])
    pairs = list_pairs(out / "clean", out / "sep")
    assert len(pairs) == 6 * 5
    a, _ = sf.read(out / "clean" / f"{names[0]}_vocals.wav")
    b, _ = sf.read(out / "sep" / f"{names[0]}_vocals.wav")
    assert len(a) == len(b) and len(a) < 6 * SR - SR  # most of the gap removed, pair still aligned
    tr = select_split(pairs, "train", group_variants=True, fractions=(0.5, 0.34, 0.16))
    va = select_split(pairs, "val", group_variants=True, fractions=(0.5, 0.34, 0.16))
    base = lambda L: {p.name.split("__pitch")[0].replace("_vocals.wav", "") for p, _ in L}
    assert not (base(tr) & base(va)) and len(tr) % 5 == 0
