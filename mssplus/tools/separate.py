"""Regenerate the separated vocal stems used as MSS+ inputs and as baselines.

Run in the separation environment (``envs/separation.yml``; Spleeter needs TensorFlow)::

    D=data/musdb18hq_vocals; R=/data/musdb18hq
    # training + test inputs: Spleeter 2stems
    mssplus-separate --musdb-root $R --subset train --model spleeter --out $D/train/spleeter
    mssplus-separate --musdb-root $R --subset test  --model spleeter --out $D/test/spleeter
    # baselines / other inputs evaluated in the paper (Table 2)
    mssplus-separate --musdb-root $R --subset test --model demucs --name htdemucs    --out $D/test/htdemucs
    mssplus-separate --musdb-root $R --subset test --model demucs --name mdx_extra_q --out $D/test/mdx_extra_q
    mssplus-separate --musdb-root $R --subset test --model openunmix                 --out $D/test/openunmix

Each mixture ``<root>/<subset>/<track>/mixture.wav`` produces ``<out>/<track>_vocals.wav``
(16-bit WAV, 44.1 kHz). Tools are run with their CLI defaults:

* Spleeter 2.4: ``spleeter:2stems`` (model bandwidth ~11 kHz).
* Demucs 4.0.1: shifts=1, overlap=0.25; the random time shift is seeded per track with ``--seed``.
  ``mdx_extra_q`` additionally needs ``pip install diffq``.
* Open-Unmix (``openunmix`` 1.3.0): its default model ``umxl`` (as used in the paper), niter=1;
  ``--name`` selects another model.
"""
from __future__ import annotations

import argparse
import random
import shutil
import tempfile
from pathlib import Path

from .prepare_musdb import tracks


def run_spleeter(mixtures: dict[str, Path], out: Path, name: str = "spleeter:2stems") -> None:
    from spleeter.separator import Separator

    sep = Separator(name)
    with tempfile.TemporaryDirectory() as tmp:
        for track, mix in mixtures.items():
            sep.separate_to_file(str(mix), tmp, codec="wav", filename_format="{foldername}/{instrument}.{codec}")
            shutil.move(str(Path(tmp) / track / "vocals.wav"), out / f"{track}_vocals.wav")
            print(f"{name}: {track}")


def run_demucs(mixtures: dict[str, Path], out: Path, name: str = "htdemucs", seed: int = 42) -> None:
    import demucs.separate
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        for track, mix in mixtures.items():
            random.seed(seed)
            torch.manual_seed(seed)
            demucs.separate.main(["-n", name, "-o", str(Path(tmp) / track), "--filename", "{stem}.{ext}", str(mix)])
            shutil.move(str(Path(tmp) / track / name / "vocals.wav"), out / f"{track}_vocals.wav")
            print(f"{name}: {track}")


def run_openunmix(mixtures: dict[str, Path], out: Path, name: str = "umxl") -> None:
    import soundfile as sf
    import torch
    from openunmix import predict

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for track, mix in mixtures.items():
        audio, sr = sf.read(str(mix), dtype="float32", always_2d=True)
        x = torch.from_numpy(audio.T.copy()).unsqueeze(0)  # (1, channels, samples)
        est = predict.separate(audio=x, rate=sr, model_str_or_path=name, targets=["vocals"], device=device)
        sf.write(out / f"{track}_vocals.wav", est["vocals"][0].cpu().numpy().T, sr, subtype="PCM_16")
        print(f"{name}: {track}")


DEFAULT_NAMES = {"spleeter": "spleeter:2stems", "demucs": "htdemucs", "openunmix": "umxl"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--musdb-root", required=True, type=Path)
    ap.add_argument("--subset", choices=("train", "test"), required=True)
    ap.add_argument("--model", choices=("spleeter", "demucs", "openunmix", "htdemucs"), required=True,
                    help="'htdemucs' is shorthand for --model demucs --name htdemucs")
    ap.add_argument("--name", default=None, help="model variant (default: %s)" % DEFAULT_NAMES)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)

    model, name = args.model, args.name
    if model == "htdemucs":
        model, name = "demucs", name or "htdemucs"
    name = name or DEFAULT_NAMES[model]

    args.out.mkdir(parents=True, exist_ok=True)
    mixtures = {n: args.musdb_root / args.subset / n / "mixture.wav" for n in tracks(args.musdb_root, args.subset)}
    if args.skip_existing:
        mixtures = {n: p for n, p in mixtures.items() if not (args.out / f"{n}_vocals.wav").exists()}
    if model == "spleeter":
        run_spleeter(mixtures, args.out, name)
    elif model == "demucs":
        run_demucs(mixtures, args.out, name, seed=args.seed)
    else:
        run_openunmix(mixtures, args.out, name)


if __name__ == "__main__":
    main()
