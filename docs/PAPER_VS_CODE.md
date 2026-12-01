# Paper vs. code

Reference: Z. Z. Rahman, J. Mohsin, M. F. Shahriar, A. F. Sifat, R. Khan, "MSS+: Enhancing
Lightweight Music Source Separation Outputs via GAN-Based Post-Processing," *IEEE Access*,
vol. 14, pp. 77342–77355, 2026, doi:10.1109/ACCESS.2026.3695372.

This comparison was made against the **first-submission** manuscript. Items marked
**open** need information that is not in the notebook. Until they are resolved,
`configs/thesis.yaml` reproduces the *notebook*, which differs from the training
described in the paper in the ways below.

## Matches

| Item | Paper | Code |
|---|---|---|
| Data | MUSDB18-HQ; Spleeter vocal estimates as input; 50-track test set | same (`mssplus-prepare`, `mssplus-separate`) |
| STFT | 2048-point Hann, hop 512, real/imag stacked as channels | same |
| Generator | 2D U-Net, dense blocks, ELU, weight norm, 1×1 residual projections, 3×3 output conv; 12,175,508 parameters (Table 1) | same; parameter count verified in `tests/` |
| Discriminators | 4 waveform discriminators, average-pooled k=8/s=4 (full rate, /4, /16, /64) | same |
| Losses | MR-STFT (SC + log-magnitude, windows 1024–8192), LSGAN, L1 feature matching | same |
| Optimisers | Adam; stage 1 5e-5; stage 2 G 1e-5, D 5e-5; β = (0.5, 0.999); 2 D updates per G update | same |
| On-the-fly augmentation | gain 60 % (±6 dB), 1–2 peak EQs 50 % (±3 dB), HP 30 %, LP 40 %, reverb 30 %, delay 30 % (10–100 ms), Gaussian noise 60 % (25 dB SNR), conditional peak normalisation, pad/trim | same probabilities and ranges |

## Differences

| # | Topic | Paper | Notebook / `configs/thesis.yaml` | Status |
|---|---|---|---|---|
| P1 | Offline pre-processing | Long silences removed; 4 pitch-shifted copies (±1, ±2 semitones, "naive stretching") of every training vocal → 500 songs, ~30 h | Done by a separate script before training (not preserved) | **reconstructed**: `mssplus-expand-dataset`. Pitch shift as described (resampling, applied identically to clean and Spleeter stems). Silence-trimming parameters were not recorded, so `--trim-silence` is optional with assumed defaults |
| P2 | Split with pitch variants | – | Random 70/10/20 split over *files*: pitch-shifted copies of one song can land in both train and validation (no effect on the test set) | kept for reproduction; `data.split.group_variants=true` or `method=files` splits by song |
| P3 | Crop length | "random 4–5 s chunks"; Algorithm 1: 4 s | 5 s | **open** |
| P4 | Stage-1 length | 10,000 steps | 30 epochs on the 500-pair expanded set = 10,500 steps (350 train files × 4 crops ÷ batch 4 × 30) | consistent |
| P5 | Stage-2 length | 400,000 steps (~7 days, RTX 4090) | 30 epochs (≈ 10,500 steps); no other training code exists | **not recorded**: the notebook is the only training code and has no longer schedule. The paper's figure cannot be reproduced from it; correct or qualify it in an erratum |
| P6 | LR schedule | Step decay every 100 epochs; Table 3 has a "without LR scheduling" row | No scheduler anywhere in the notebook | **not recorded**: same as P5. `stage{1,2}.lr_scheduler` is available for retraining, but its gamma is unknown |
| P7 | Stage-1 loss | Eq. 10: MR-STFT; Algorithm 1: L1 on the waveform | MR-STFT | paper is internally inconsistent; code follows Eq. 10 |
| P8 | Augmentation target | Algorithm 1 augments (Xm, Xv) and lists pitch shift | Only the input is augmented; no on-the-fly pitch shift | Algorithm 1 likely imprecise |
| P9 | EQ centres | "5 frequency regions" | 6 centres (150, 500, 1.5k, 5k, 8k, 12k Hz) | minor |
| P10 | Stage-2 loss weights | λ not reported | reconstruction 0.3, adversarial 1, feature 5 | report in paper/README |
| P11 | LSD definition | Eq. 12: 20·log10 of the magnitude ratio (dB) | log10 of the power ratio (= 2·log10 magnitude) | the reported values (e.g. 1.3678) follow the code; Eq. 12 would give values 10× larger. State the units or correct the equation |
| P12 | Inference post-processing | Not described | Soft silence gate from the input energy + RMS matching to the input | disclose; ablate (`docs/REPRODUCING.md` §4) |
| P13 | Objective-evaluation code | Table 2: Spleeter, HTDemucs, Open-Unmix, Demucs v3 (mdx_extra_q), MSS+ on each; MUSDB18-HQ and MedleyDB v1 | Notebook only evaluates MSS+ on Spleeter (plus HTDemucs LSD) | MUSDB18-HQ rows now reproducible with `mssplus-separate` + `mssplus-evaluate`. Open-Unmix = `umxl` (default model of openunmix 1.3.0, the thesis version). **Open**: MedleyDB v1 track list |
| P14 | Waveform metrics | SNR-type metrics excluded (phase sensitivity) | The notebook measured SI-SDR 5.50 → 2.96 dB (−2.54) | reported by the evaluator with that rationale; reviewers are likely to ask |
| P15 | Table 2 | HTDemucs, MedleyDB v1: LSD 1.1374 and VGGish 1.1374 | – | identical values; possibly a transcription error |
| P16 | Reference [25] | Cited for "MedleyDB version 1" | – | [25] is Medley-solos-DB (Lostanlen et al., instrument-recognition clips), not MedleyDB (Bittner et al., ISMIR 2014) |

## Reproducing the paper's tables

* **Table 1 (model size):** `mssplus-benchmark` reports MSS+ parameters/size and speed.
* **Table 2, MUSDB18-HQ rows:** separate the test set with each model (`docs/REPRODUCING.md` §2), enhance each with MSS+, then run
  `mssplus-evaluate --reference .../test/clean --system spleeter=... --system mssplus_spleeter=... --system htdemucs=... ...`.
* **Table 3 (ablations):** `configs/ablations/`. They need retraining with the paper's schedule (P5, P6) to be comparable.
* **MOS (Fig. 8):** the listening-test stimuli and ratings are not in the repository. Publishing them (or the excerpt list and the anonymised ratings) would make the subjective result checkable.
