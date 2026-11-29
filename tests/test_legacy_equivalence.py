"""The refactored package must reproduce the thesis notebook's numerics exactly."""
import random
from pathlib import PureWindowsPath

import numpy as np
import pytest
import torch

from mssplus.audio import ISTFTTransform, STFTTransform, compute_soft_silence_mask, match_rms
from mssplus.config import load_config
from mssplus.data.augment import StemAugmentor
from mssplus.data.dataset import list_pairs, select_split
from mssplus.evaluation.metrics import log_spectral_distance, si_sdr, snr
from mssplus.losses import LSDLoss, MultiResolutionSTFTLoss, discriminator_loss, feature_matching_loss
from mssplus.models.checkpoint import convert_legacy_state_dict, is_legacy_state_dict
from mssplus.models.discriminator import MultiScaleDiscriminator
from mssplus.models.generator import Unet2d

from .conftest import ROOT, SR

CFG = load_config(ROOT / "configs" / "thesis.yaml")


def _perturb(model, seed=0):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn(p.shape, generator=g))
    return model


def test_generator_matches_and_loads_legacy_weights(legacy):
    torch.manual_seed(0)
    old = _perturb(legacy["Unet2d"]()).eval()
    state = old.state_dict()
    assert is_legacy_state_dict(state)
    new = Unet2d().eval()
    new.load_state_dict(convert_legacy_state_dict(state))
    x = torch.randn(1, 2, 1025, 87)
    with torch.no_grad():
        torch.testing.assert_close(new(x), old(x), rtol=1e-5, atol=1e-6)
    assert sum(p.numel() for p in new.parameters()) == sum(p.numel() for p in old.parameters()) == 12_175_508


def test_discriminator_matches_and_loads_legacy_weights(legacy):
    old = _perturb(legacy["MultiScaleDiscriminator"]()).eval()
    new = MultiScaleDiscriminator().eval()
    new.load_state_dict(convert_legacy_state_dict(old.state_dict()))
    y, yh = torch.randn(2, 1, SR), torch.randn(2, 1, SR)
    with torch.no_grad():
        a, b = old(y, yh), new(y, yh)
    for la, lb in zip(a[0] + a[1], b[0] + b[1]):
        torch.testing.assert_close(la, lb, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(legacy["feature_loss"](a[2], a[3]), feature_matching_loss(b[2], b[3]))
    assert legacy["discriminator_loss"](a[0], a[1])[0].item() == pytest.approx(discriminator_loss(b[0], b[1])[0].item())


def test_losses_match(legacy):
    torch.manual_seed(1)
    x, y = torch.randn(2, SR), torch.randn(2, SR)
    old_mr = legacy["MultiResolutionSTFTLoss"]()
    # the notebook's STFTLoss does window.to(x.get_device()), which only works on CUDA
    for f in old_mr.stft_losses:
        f.window = f.window.to("cpu")
    x.get_device = y.get_device = lambda: "cpu"  # type: ignore[attr-defined]
    try:
        ref = old_mr(x, y)
    except Exception:
        pytest.skip("legacy MR-STFT loss uses return_complex=False, unsupported by this torch")
    assert MultiResolutionSTFTLoss()(x, y).item() == pytest.approx(ref.item(), rel=1e-5)
    assert LSDLoss()(x, y).item() == pytest.approx(legacy["LSDLoss"]()(x, y).item(), rel=1e-5)


def test_augmentor_reproduces_notebook(legacy):
    x = 0.3 * torch.randn(1, int(5 * SR))
    for seed in range(12):
        random.seed(seed); torch.manual_seed(seed)
        old = legacy["StemAugmentor"](device="cpu")
        a = old(x.clone())
        random.seed(seed); torch.manual_seed(seed)
        new = StemAugmentor(CFG.augment, sample_rate=SR, target_length=int(5 * SR))
        b = new(x.clone())
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    # stream check: after one call both leave Python's RNG in the same state
    random.seed(99); torch.manual_seed(99); legacy["StemAugmentor"](device="cpu")(x.clone()); s1 = random.random()
    random.seed(99); torch.manual_seed(99); StemAugmentor(CFG.augment, target_length=int(5 * SR))(x.clone()); s2 = random.random()
    assert s1 == s2


def test_split_reproduces_windows_ordering(synthetic_musdb):
    clean, sep, names = synthetic_musdb
    pairs = list_pairs(clean, sep)
    # what sorted(Path.glob()) returned on the thesis machine (Windows)
    win_sorted = [p.name for p in sorted(PureWindowsPath(f"{n}_vocals.wav") for n in names)]
    assert [c.name for c, _ in pairs] == win_sorted
    total = len(win_sorted)
    idx = list(range(total)); random.seed(42); random.shuffle(idx)
    te = int(0.7 * total); ve = te + int(0.1 * total)
    expect = {"train": idx[:te], "val": idx[te:ve], "test": idx[ve:]}
    for split, sel in expect.items():
        got = [c.name for c, _ in select_split(pairs, split, "random", 42, (0.7, 0.1, 0.2))]
        assert got == [win_sorted[i] for i in sel]


def test_metrics_match(legacy):
    import json
    nb = json.loads((ROOT / "legacy" / "MSS+_original.ipynb").read_text(encoding="utf-8"))
    src = "".join(nb["cells"][45]["source"])
    src = src[src.index("def si_sdr"): src.index("# -----------------------------\n# Audio loading")]
    g = {"torch": torch, "T": __import__("torchaudio").transforms}
    exec(src, g)
    torch.manual_seed(3)
    ref = torch.randn(3 * SR)
    est = ref + 0.3 * torch.randn(3 * SR)
    assert si_sdr(ref, est) == pytest.approx(g["si_sdr"](ref, est), rel=1e-6)
    assert snr(ref, est) == pytest.approx(g["snr"](ref, est), rel=1e-6)
    assert log_spectral_distance(ref, est, 1024, 512) == pytest.approx(g["log_spectral_distance"](ref, est, 1024, 512), rel=1e-5)


def test_postprocessing_matches(legacy):
    torch.manual_seed(4)
    w = torch.randn(1, 3 * SR) * torch.linspace(0, 1, 3 * SR)
    torch.testing.assert_close(compute_soft_silence_mask(w), legacy["compute_soft_silence_mask"](w))
    torch.testing.assert_close(match_rms(w, 2 * w), legacy["match_rms"](w, 2 * w))


def test_inference_legacy_mode_matches_notebook(legacy, tmp_path):
    from mssplus.audio import save_audio
    from mssplus.inference import Enhancer
    from mssplus.models.checkpoint import save_checkpoint

    torch.manual_seed(5)
    old = _perturb(legacy["Unet2d"](), seed=5).eval()
    ckpt = tmp_path / "g.pth"
    torch.save({"generator": old.state_dict()}, ckpt)  # notebook-format checkpoint
    wav = 0.2 * torch.randn(1, int(7.3 * SR))
    path = tmp_path / "in.wav"
    save_audio(path, wav, SR, subtype="FLOAT")

    _, ref, _ = legacy["enhance_audio_stft_chunked"](str(path), old, device="cpu")
    enh = Enhancer(ckpt, CFG, device="cpu")
    from mssplus.audio import load_audio
    got = enh.enhance(load_audio(path)[0], SR)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-5)
