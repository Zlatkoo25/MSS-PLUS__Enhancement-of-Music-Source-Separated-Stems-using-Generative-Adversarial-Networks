# MSS+: Enhancing Lightweight Music Source Separation Outputs via GAN-Based Post-Processing

Code for the paper

> Z. Z. Rahman, J. Mohsin, M. F. Shahriar, A. F. Sifat, R. Khan,
> **"MSS+: Enhancing Lightweight Music Source Separation Outputs via GAN-Based Post-Processing,"**
> *IEEE Access*, vol. 14, pp. 77342–77355, 2026. [doi:10.1109/ACCESS.2026.3695372](https://doi.org/10.1109/ACCESS.2026.3695372) (open access, CC BY 4.0)

MSS+ is a post-processing network for vocal stems from fast, lightweight music source
separators such as Spleeter, whose outputs lose high-frequency content and carry artefacts
and bleed. A complex-spectrogram U-Net generator, trained adversarially against four
multi-scale waveform discriminators at the full 44.1 kHz rate, regenerates the missing
content. The separator stays cheap: Spleeter + MSS+ has about 21 M parameters,
against 84 M for HTDemucs (paper, Table 1).

```
mixture ─► Spleeter 2stems ─► vocals ─► STFT ─► U-Net G ─► ISTFT ─► silence gate + RMS match ─► enhanced vocals
                                         (5 s chunks, 2.5 s hop, overlap-add)
```

**Listen:** [`samples/`](samples/) has a 35 s excerpt of *Tom McKenzie – Directions*
(MUSDB18-HQ test set) as separated by Spleeter and after MSS+.

## Results (from the paper)

Objective results (paper, Table 2). LSD as computed by `mssplus.evaluation.metrics.log_spectral_distance`;
FAD and VGGish distance use VGGish embeddings at 16 kHz. Lower is better.

| System | LSD MUSDB18-HQ | LSD MedleyDB v1 | FAD MUSDB18-HQ | FAD MedleyDB v1 | VGGish MUSDB18-HQ | VGGish MedleyDB v1 |
|---|---|---|---|---|---|---|
| Spleeter (baseline) | 2.2101 | 3.0812 | 0.8423 | 1.7878 | 0.8120 | 1.2202 |
| HTDemucs (SOTA) | 1.2966 | 1.1374 | 0.6743 | 0.5585 | 0.6772 | 1.1374 |
| **MSS+ on Spleeter** | 1.3678 | 1.6674 | **0.2668** | 0.6224 | **0.5310** | **0.7700** |
| Open-Unmix | 2.0169 | 3.2050 | 0.9512 | 1.2239 | 0.8036 | 1.0810 |
| Demucs v3 (mdx_extra_q) | 1.2478 | 2.5285 | 0.7696 | 1.2895 | 0.6943 | 1.0313 |
| MSS+ on Open-Unmix | 1.2916 | 2.0557 | 0.2659 | 1.0870 | 0.5090 | 1.0481 |
| MSS+ on Demucs v3 | 1.2320 | 2.0985 | 0.2649 | 1.1277 | 0.5320 | 1.0864 |

In a MOS test (15 listeners, 5 excerpts), MSS+ on Spleeter scored about 3.5–4 against
2.2–2.7 for Spleeter alone (paper, Fig. 8). Ablations are in Table 3 and `configs/ablations/`.

Read these together with the reproducibility notes below. In particular, the paper excludes
waveform metrics, and the thesis notebook measured an SI-SDR change of −2.54 dB on Spleeter
inputs ([KNOWN_ISSUES.md §C](docs/KNOWN_ISSUES.md#c-evaluation-gaps)).

## Installation

```bash
git clone https://github.com/Zlatkoo25/MSS-PLUS__Enhancement-of-Music-Source-Separated-Stems-using-Generative-Adversarial-Networks.git MSS-PLUS
cd MSS-PLUS
conda env create -f environment.yml && conda activate mssplus
pip install -e .
```

With plain pip: `pip install -e ".[eval,viz]"` (install a matching PyTorch build first). The
separators (Spleeter needs TensorFlow 2.9) have their own environment: `envs/separation.yml`.

## Quick start: enhance a stem

```bash
mssplus-enhance --checkpoint checkpoints/mssplus_thesis_generator.pth \
    --input my_song_vocals_spleeter.wav --output my_song_vocals_mssplus.wav
```

`--input`/`--output` may also be directories. Inputs are downmixed to mono and must be 44.1 kHz.

```python
from mssplus.inference import Enhancer
from mssplus.audio import load_audio, save_audio

enh = Enhancer("checkpoints/mssplus_thesis_generator.pth", device="cuda")
wav, sr = load_audio("vocals_spleeter.wav")
save_audio("vocals_mssplus.wav", enh.enhance(wav, sr), sr)
```

## Pretrained model

*The pretrained generator will be released here (download link and SHA-256), together with
the stage-2 epoch it corresponds to.* Once released it can be fetched with
`mssplus-checkpoint download mssplus-thesis --out checkpoints`. Checkpoints saved by the
original notebook load directly; see [`checkpoints/README.md`](checkpoints/README.md).

## Training and evaluation

Step-by-step instructions are in **[docs/REPRODUCING.md](docs/REPRODUCING.md)**. In short:

```bash
mssplus-prepare  --musdb-root /data/musdb18hq --out data/musdb18hq_vocals
mssplus-separate --musdb-root /data/musdb18hq --subset train --model spleeter --out data/musdb18hq_vocals/train/spleeter
mssplus-expand-dataset --clean data/musdb18hq_vocals/train/clean --separated data/musdb18hq_vocals/train/spleeter \
                 --out data/musdb18hq_vocals/train_expanded          # + ±1, ±2 semitone copies (100 -> 500 pairs)
mssplus-train    --config configs/thesis.yaml --stage 1
mssplus-train    --config configs/thesis.yaml --stage 2
mssplus-evaluate --config configs/thesis.yaml --reference data/musdb18hq_vocals/test/clean \
                 --system spleeter=... --system mssplus=... --system htdemucs=... --baseline spleeter
```

Any config value can be overridden from the command line, e.g. `--set stage2.epochs=50 --set data.batch_size=8`.

## Method summary (`configs/thesis.yaml`)

| | |
|---|---|
| Data | MUSDB18-HQ vocals, 44.1 kHz, mono; inputs = Spleeter 2stems estimates; training set expanded offline with ±1, ±2 semitone resampled copies (100 → 500 pairs); evaluation on the official 50-track test set |
| Input | 5 s random crops, peak-normalised; on-the-fly degradation (gain, peaking EQ, high/low-pass, short reverb, delay, Gaussian noise) |
| Generator | 4-level U-Net on the complex STFT (n_fft 2048, hop 512); 4-layer dense blocks, ELU, weight norm; 12.2 M parameters |
| Discriminators | 4 waveform discriminators at full rate, /4, /16 and /64 (avg-pool k=8, s=4); weight norm; 45.1 M parameters (training only) |
| Stage 1 | multi-resolution STFT loss (FFT 1024–8192); Adam 5e-5, β = (0.5, 0.999); batch 4 |
| Stage 2 | LSGAN + 5 × feature matching + 0.3 × MR-STFT; Adam G 1e-5 / D 5e-5; 2 D steps per G step |
| Inference | 5 s chunks, 2.5 s hop, overlap-add; soft silence gate from the input energy; RMS matched to the input |

## Reproducibility notes

* `mssplus/` is verified to be numerically equivalent to the thesis notebook
  (`pytest tests/test_legacy_equivalence.py`), which is kept in [`legacy/`](legacy/).
* **[docs/PAPER_VS_CODE.md](docs/PAPER_VS_CODE.md)**: where the paper and the notebook differ
  (training length, LR schedule, offline silence trimming and pitch-shifting), and what is still
  needed to reproduce each table.
* **[docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)**: behaviours of the original implementation that affect
  results. They are kept by default, each with an opt-in correction (`configs/fixed.yaml`).
* Each training run stores its resolved config, software environment, split track lists and
  per-epoch history.

## Repository layout

```
configs/             thesis.yaml (notebook settings), fixed.yaml (all corrections), ablations/ (paper Table 3)
mssplus/
  audio.py           I/O, STFT/ISTFT, normalisation, silence gate
  data/              dataset + split logic, augmentation (degradation) chain
  models/            generator (U-Net), discriminators, checkpoint I/O (incl. notebook checkpoints)
  losses.py          multi-resolution STFT, LSD, LSGAN, feature matching
  train.py           stage 1 (generator) and stage 2 (GAN)
  inference.py       chunked enhancement of files/folders
  evaluation/        SI-SDR, SNR, LSD, LSD>11 kHz, FAD/VGGish, BSS-Eval SDR; legacy evaluator
  tools/             MUSDB18-HQ preparation, Spleeter/Demucs/Open-Unmix separation, dataset expansion, checkpoints, benchmark
  viz.py             spectrogram / difference / activation-map plots
notebooks/demo.ipynb inference + visualisation walkthrough
legacy/              original thesis notebook (outputs stripped)
samples/             audio example (input and MSS+ output)
splits/              official MUSDB18 split lists
tests/               equivalence with the notebook + end-to-end smoke tests
docs/                REPRODUCING.md, PAPER_VS_CODE.md, KNOWN_ISSUES.md
```

## Related work

The closest prior work is MSG (Schaffer et al., *Music Separation Enhancement with Generative
Modeling*, ISMIR 2022), which also post-processes separator outputs with a GAN. As compared in
the paper (Table 4), MSS+ differs in these ways:

* It works on MUSDB18-HQ at the full 44.1 kHz rate (MSG uses MUSDB18), so it can regenerate
  content up to 22.05 kHz.
* It targets vocals and is designed to keep a lightweight separator in the loop.
* It trains on Spleeter outputs with on-the-fly degradation augmentation plus offline pitch
  shifting and silence trimming, where MSG uses multi-separator training and ground-truth swapping.
* It is evaluated with LSD, FAD, VGGish distance and MOS, where MSG uses spectral roll-off error,
  onset F1, SDR and 2AFC preference tests.

MSS+'s generator builds on BEHM-GAN (Moliner & Välimäki, 2023).

## Citation

```bibtex
@article{rahman2026mssplus,
  author  = {Rahman, Zaid Zarifur and Mohsin, Jarif and Shahriar, Mirza Farhan and Sifat, Abrar Faiyaz and Khan, Riasat},
  title   = {{MSS+}: Enhancing Lightweight Music Source Separation Outputs via {GAN}-Based Post-Processing},
  journal = {IEEE Access},
  volume  = {14},
  pages   = {77342--77355},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3695372}
}
```

## Licence and acknowledgements

Code: MIT (see [LICENSE](LICENSE)). The generator is adapted from Moliner & Välimäki's
U-Net and the multi-resolution STFT loss from ParallelWaveGAN, both MIT-licensed;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Audio in `samples/` is derived
from MUSDB18-HQ and subject to its research-use terms.
