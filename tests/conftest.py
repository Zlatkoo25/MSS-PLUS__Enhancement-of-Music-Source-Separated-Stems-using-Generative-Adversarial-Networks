import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
LEGACY_NB = ROOT / "legacy" / "MSS+_original.ipynb"
SR = 44100


def _legacy_cells():
    nb = json.loads(LEGACY_NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"]]


@pytest.fixture(scope="session")
def legacy():
    """Namespace with the original notebook's definitions (augmentation, models, losses, inference)."""
    if not LEGACY_NB.exists():
        pytest.skip("legacy notebook not present")
    pytest.importorskip("torchaudio")
    import torchaudio

    cells = _legacy_cells()
    from mssplus.audio import load_audio

    g = {"__name__": "legacy_nb", "N_FFT": 2048, "HOP_LENGTH": 512, "device": torch.device("cpu"),
         "DEVICE": "cpu"}
    # cells 4 (augmentor), 5 (STFT), 16 (generator), 19 (discriminator), 21-23 (losses),
    # 26-27 (silence mask, match_rms)
    for i in (4, 5, 16, 19, 21, 22, 23, 26, 27):
        exec(cells[i], g)
    # inference cell 49 imports librosa/IPython only for plotting; stub what is missing
    src = cells[49].replace("import librosa.display\n", "").replace("import IPython.display as ipd\n", "") \
                   .replace("import matplotlib.pyplot as plt\n", "")
    exec(src, g)
    # torchaudio >= 2.9 dropped its I/O backend; feed the notebook the same decoder we use
    g["torchaudio"] = type("TA", (), {"load": staticmethod(lambda p: load_audio(p))})
    return g


@pytest.fixture
def synthetic_musdb(tmp_path):
    """Tiny fake dataset: clean/ and separated/ with 6 tracks of 2 s stereo 'vocals'."""
    rng = np.random.default_rng(0)
    names = ["ANiMAL - Rockshow", "Actions - One", "alpha - x", "Bravo - y", "charlie - z", "Delta - w"]
    clean, sep = tmp_path / "clean", tmp_path / "sep"
    clean.mkdir(); sep.mkdir()
    t = np.arange(int(2.0 * SR)) / SR
    for i, n in enumerate(names):
        x = 0.3 * np.sin(2 * np.pi * (220 + 40 * i) * t) * (1 + 0.5 * np.sin(2 * np.pi * 2 * t))
        x = np.stack([x, 0.9 * x], 1)
        noisy = x + 0.05 * rng.standard_normal(x.shape)
        sf.write(clean / f"{n}_vocals.wav", x.astype(np.float32), SR, subtype="FLOAT")
        sf.write(sep / f"{n}_vocals.wav", noisy.astype(np.float32), SR, subtype="FLOAT")
    return clean, sep, names
