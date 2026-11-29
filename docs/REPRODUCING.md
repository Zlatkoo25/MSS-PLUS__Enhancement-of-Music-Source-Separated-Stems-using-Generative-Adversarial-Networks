# Reproducing the thesis results

> `configs/thesis.yaml` reproduces the thesis **notebook**. The paper describes a longer stage 2
> (400k steps), a step-decay LR schedule and offline silence trimming + pitch-shifting that are
> not in the notebook; see [PAPER_VS_CODE.md](PAPER_VS_CODE.md). Level 1 below (released
> checkpoint) is unaffected by this.

There are two levels of reproduction:

* **Level 1, results:** released checkpoint → enhance the test set → evaluate.
  This should reproduce the thesis numbers to within decoder and resampler rounding.
* **Level 2, training:** retrain both stages with `configs/thesis.yaml`. The original
  run was unseeded and used non-deterministic cuDNN kernels, so retrained weights
  will differ and the metrics should match only statistically. Report mean ± std
  over several seeds.

All commands run from the repository root.

## 0. Environments

```bash
conda env create -f environment.yml          && conda activate mssplus     && pip install -e .
conda env create -f envs/separation.yml      # Spleeter needs TensorFlow 2.9; kept separate
```

The exact versions of the thesis environment are in `requirements-thesis.txt`
(Windows 11, Python 3.10.16, PyTorch 2.7.1 + CUDA 12.8).

## 1. Data: MUSDB18-HQ

Download MUSDB18-HQ (uncompressed WAV, 44.1 kHz) from <https://zenodo.org/records/3338373>
(access must be requested; research use), then extract the ground-truth vocals and the split lists:

```bash
mssplus-prepare --musdb-root /path/to/musdb18hq --out data/musdb18hq_vocals
```

## 2. Separated stems (inputs and benchmark)

```bash
conda activate mssplus-sep
R=/path/to/musdb18hq; D=data/musdb18hq_vocals
mssplus-separate --musdb-root $R --subset train --model spleeter --out $D/train/spleeter   # training inputs
mssplus-separate --musdb-root $R --subset test  --model spleeter --out $D/test/spleeter    # test inputs
mssplus-separate --musdb-root $R --subset test  --model demucs --name htdemucs --out $D/test/htdemucs    # benchmark
# further inputs/baselines in the paper's Table 2
mssplus-separate --musdb-root $R --subset test  --model demucs --name mdx_extra_q --out $D/test/mdx_extra_q   # needs `pip install diffq`
mssplus-separate --musdb-root $R --subset test  --model openunmix                --out $D/test/openunmix      # umxl
conda activate mssplus
```

Then expand the training set offline, as in the paper (original + ±1, ±2 semitone copies;
100 → 500 pairs). The thesis used its own script; `mssplus-expand-dataset` reconstructs it from the
paper's description (resampling-based "naive" pitch shift, applied identically to each clean stem
and its Spleeter estimate):

```bash
mssplus-expand-dataset --clean $D/train/clean --separated $D/train/spleeter --out $D/train_expanded
# the paper also removed long silences; parameters were not reported, so this is optional:
#   ... --trim-silence --silence-db -50 --min-silence 1.0
```

Resulting layout:

```
data/musdb18hq_vocals/
├── train/{clean,spleeter}/<track>_vocals.wav     100 tracks
├── train_expanded/{clean,spleeter}/…            500 pairs (training input)
└── test/{clean,spleeter,htdemucs}/<track>_vocals.wav  50 tracks
```

## 3a. Level 1: evaluate the released checkpoint

```bash
mssplus-checkpoint download mssplus-thesis --out checkpoints
mssplus-enhance  --checkpoint checkpoints/mssplus_thesis_generator.pth \
                 --input $D/test/spleeter --output outputs/thesis/test

# the thesis evaluator, unchanged (regenerates the table below)
mssplus-evaluate --legacy --config configs/thesis.yaml --reference $D/test/clean \
    --system input=$D/test/spleeter --system mssplus=outputs/thesis/test --system benchmark=$D/test/htdemucs \
    --out results/thesis_legacy

# complete evaluation: every metric for every system, CIs and paired tests vs Spleeter
mssplus-evaluate --config configs/thesis.yaml --reference $D/test/clean \
    --system spleeter=$D/test/spleeter --system mssplus=outputs/thesis/test --system htdemucs=$D/test/htdemucs \
    --baseline spleeter --bsseval --out results/thesis
```

Expected output of the legacy evaluator (thesis notebook):

| si_sdr_input | si_sdr_output | si_sdr_gain | lsd_output | snr_output | fad | vggish_l2 | benchmark_lsd |
|---|---|---|---|---|---|---|---|
| 5.4979 | 2.9569 | −2.5409 | 1.3678 | 5.0395 | 0.2668 | 0.5310 | 1.2966 |

Small differences can come from the separator outputs (regenerated stems are
not byte-identical across Spleeter/Demucs builds or GPUs) and from the
MP3/WAV decoder. Publishing the exact test-set stems used in the thesis, or
their checksums, removes this source of variation.

## 3b. Level 2: retrain

```bash
mssplus-train --config configs/thesis.yaml --stage 1                 # 30 epochs, generator only
mssplus-train --config configs/thesis.yaml --stage 2                 # 30 epochs, GAN; starts from runs/thesis/stage1/checkpoints/last.pth
mssplus-enhance --checkpoint runs/thesis/stage2/checkpoints/last.pth --input $D/test/spleeter --output outputs/retrain/test
```

Several seeds: `--set seed=1 --set output_dir=runs/thesis_seed1` (and so on). Each run directory
records the resolved config, the software environment, the exact track lists of each split,
per-epoch losses and validation metrics (`history.csv`).

Note on the checkpoint used in the thesis: stage 2 saved every 2 epochs and the
notebook had no model-selection rule. State which epoch the reported checkpoint is.

## 4. Ablations

Paper Table 3 configs are in `configs/ablations/` (see its README). Inference-side ablations:

| question | override (add to `mssplus-enhance` / `mssplus-train`) |
|---|---|
| How much comes from the network vs post-processing? | `--set inference.silence_gate.enabled=false --set inference.match_rms=false` |
| Does the adversarial stage help? | evaluate `runs/.../stage1/checkpoints/last.pth` vs stage 2 |
| Training/inference scale mismatch | `--set inference.normalize_input=peak` |
| Overlap-add | `--set inference.overlap_add=hann` |
| Augmentation corrections | `--set augment.filter_design=biquad`, `--set augment.reverb.mode=causal --set augment.reverb.resample_ir=true` |
| Full training data | `--set data.split.method=files` |
| Everything corrected | `--config configs/fixed.yaml` |

## 5. Other datasets

The paper also evaluates on ~35 min of MedleyDB v1. That track list is not yet in the
repository. Once it is added (e.g. `splits/medleydb_v1_eval.txt`, with the excerpt boundaries
used), arrange the mixtures and vocal references as `<root>/test/<track>/{mixture,vocals}.wav`
and the same `mssplus-prepare` → `mssplus-separate` → `mssplus-enhance` → `mssplus-evaluate`
steps apply.

## 6. Speed and size

```bash
mssplus-benchmark --checkpoint checkpoints/mssplus_thesis_generator.pth --device cuda --seconds 30
```

To support the claim that the method is lighter, report the real-time factor and parameter
count of Spleeter + MSS+ and of HTDemucs, measured on the same hardware.
