# Known issues in the thesis implementation

The original notebook is kept unchanged (apart from stripped outputs and redacted
local paths) in [`legacy/MSS+_original.ipynb`](../legacy/MSS+_original.ipynb).
The package in `mssplus/` was checked against it by `tests/test_legacy_equivalence.py`:
the generator, discriminator, losses, augmentation (including its random-number
stream), data split, metrics, post-processing and chunked inference produce the
same numbers as the notebook code.

Issues fall into three groups:

* **A. Fixed with no effect on results** (crashes, portability, hygiene).
* **B. Kept by default because they shape the thesis results**; each has an opt-in fix.
  `configs/fixed.yaml` enables all of them; `--set` toggles one at a time for ablations.
* **C. Evaluation gaps**: what the thesis evaluation code does not show.

Differences between the paper and the notebook (training length, LR schedule, offline
pre-processing) are listed separately in [PAPER_VS_CODE.md](PAPER_VS_CODE.md).

## A. Fixed with no effect on results

| # | Notebook behaviour | Now |
|---|---|---|
| A1 | `environment.yaml`: UTF-16 Windows export of a general-purpose env (~300 packages incl. TensorFlow, Keras, transformers, pywin32); not installable on Linux/macOS | `environment.yml` (9 direct deps), `envs/separation.yml`, `requirements-thesis.txt` with the thesis versions |
| A2 | No data-preparation code; inputs and benchmark stems were created outside the repo | `mssplus-prepare`, `mssplus-separate` |
| A3 | Hyperparameters scattered across cells; placeholder and personal paths | `configs/thesis.yaml`; resolved config saved in every run directory |
| A4 | Clean/separated files paired by position in two independently sorted lists | Paired by filename; mismatches raise an error (identical result when names match) |
| A5 | `train_stage1` tried to load `resume_path` whenever it was non-empty (the placeholder string crashed); periodic stage-1 checkpoints were written to the working directory | Explicit `stage1.resume`; all checkpoints under `<output_dir>/<stage>/checkpoints/` |
| A6 | Stage 2 silently trained **from scratch** if the stage-1 checkpoint path did not exist | Raises `FileNotFoundError` |
| A7 | `STFTLoss` called `window.to(x.get_device())`, which fails on CPU; `LSDLoss` used a global `device`; `enhance_audio_stft` hard-coded CUDA | Device-agnostic |
| A8 | `torch.pi` overwritten globally; `weight_norm` monkey-patched through `global` in `Unet2d.__init__`; encoder skip connections cached on `self` between calls | Removed |
| A9 | `torch.cuda.empty_cache()` + `gc.collect()` every step; `CUDA_LAUNCH_BLOCKING=1` set after CUDA init | Removed (they only slowed training) |
| A10 | One `GradScaler` shared by G and D and updated three times per step | Separate scalers. No effect: AMP was off in the thesis |
| A11 | Stage-1 LSD term compared `[B, F, T]` with `[B, 1, F, T]`, broadcasting every enhanced item against every target | Shapes fixed. No effect: `lsd_alpha` was 0 |
| A12 | Deprecated APIs: `torch.nn.utils.weight_norm`, `stft(return_complex=False)`, `torchaudio.load/info` (removed in torchaudio 2.9) | `parametrizations.weight_norm` (old checkpoints converted on load), complex STFT, `soundfile` I/O. Verified numerically identical |
| A13 | Validation loader built but never used; no record of per-epoch validation | Read-only validation each epoch (`validation.every`); it uses a private RNG, so the training trajectory is unchanged |
| A14 | No global seed (only Python's `random`, inside the Dataset) | `seed_everything(seed)`. Thesis weights still cannot be regenerated bit-for-bit, because the original run was unseeded and used non-deterministic cuDNN kernels |
| A15 | Activation-map plots used `sr=22050, hop=256`, mislabelling both axes; unused, broken `time_stretch` | Fixed / removed |

## B. Kept by default (they affect results), with opt-in fixes

| # | Thesis behaviour | Why it matters | Opt-in |
|---|---|---|---|
| B1 | Data split: the Dataset randomly split the **100 MUSDB18-HQ train tracks** 70/10/20 (seed 42, Windows case-insensitive file order). Only 70 tracks were trained on; the 20 "test" tracks were never used (evaluation used the official 50-track test set, so there is **no test leakage**) | 30 % of the available training data was unused | `data.split.method=files` (official 86 train / 14 valid) |
| B2 | High/low-pass augmentation: the sampled Q is ignored (10th-order Butterworth) | The degradation model differs from what the code suggests | `augment.filter_design=biquad` |
| B3 | "Reverb": a 2049-sample (46 ms) decaying-noise IR applied with `F.conv1d` (cross-correlation) and centred padding, 100 % wet. Each input sample is smeared from 23 ms *before* to 23 ms *after*, with energy growing towards the end, i.e. a short reversed swell rather than room reverb. `decay_time=0.4 s` is squeezed into those 46 ms | Not a realistic reverb; it also time-shifts energy relative to the target | `augment.reverb.mode=causal` (real-length causal IR, 30 % wet) |
| B4 | The reverb IR is drawn once, from unseeded noise, and reused for the whole run | Every run trains with a different fixed IR | `augment.reverb.resample_ir=true` |
| B5 | Training inputs are peak-normalised per 5 s crop, but inference feeds raw chunks | Input scale mismatch between training and inference | `inference.normalize_input=peak` |
| B6 | Overlap-add by flat (rectangular) averaging. Chunks start every 2.5 s up to the end of the file, so the tail is also averaged with mostly zero-padded chunks. The ISTFT is called without `length` (340 samples short per chunk; neighbouring chunks cover the gap) | Hard switches in averaging weight at chunk edges can produce audible boundary artefacts | `inference.overlap_add=hann` (windowed crossfade, exact lengths) |
| B7 | **Post-processing outside the network**: a soft silence gate computed from the *input* (−55 to −35 dB ramp), then RMS-matching the output to the input | Reported metrics include it. It is a design choice, not a bug, but it must be disclosed and ablated | `inference.silence_gate.enabled=false`, `inference.match_rms=false` |

Documented, no flag needed:

* `stage1.lsd_alpha = 0`: the LSD loss was defined but switched off, so stage 1 is MR-STFT only.
* Stage 1 compares against the target after an STFT→ISTFT round trip; stage 2 uses the raw target (`stage1.target_stft_roundtrip`).
* Delay augmentation samples a maximum delay and then a delay below it (two nested uniform draws).
* When augmentation is skipped (prob 0.2) the input is normalised to −12 dB RMS, then peak-normalised by the Dataset anyway, so the −12 dB step has no effect.
* Clean targets and inputs are peak-normalised independently per crop.
* Output WAVs are 16-bit PCM; after RMS matching, peaks above full scale clip (`inference.output_subtype=FLOAT` avoids this).
* `AddFreqEncoding` (disabled) stores its fixed cosine embeddings as a trainable `nn.Parameter`.

## C. Evaluation gaps

The thesis notebook printed (50 MUSDB18-HQ test tracks; Spleeter 2stems input, HTDemucs benchmark):

| metric | value |
|---|---|
| SI-SDR input (Spleeter) | 5.4979 dB |
| SI-SDR output (MSS+) | 2.9569 dB |
| SI-SDR gain | **−2.5409 dB** |
| LSD output (MSS+) | 1.3678 |
| LSD benchmark (HTDemucs) | 1.2966 |
| SNR output | 5.0395 dB |
| FAD (MSS+ vs ground truth, VGGish) | 0.2668 |
| VGGish L2 | 0.5310 |

The paper's Table 2 adds the numbers the notebook does not compute (Spleeter: LSD 2.2101,
FAD 0.8423, VGGish 0.8120; HTDemucs: FAD 0.6743, VGGish 0.6772), but the code that
produced them is not in the notebook. Remaining gaps:

1. **No code for the input/benchmark rows** of Table 2. They are now reproducible with
   `mssplus-separate` + `mssplus-evaluate` (see also [PAPER_VS_CODE.md](PAPER_VS_CODE.md) P13).
2. **SI-SDR decreases by 2.5 dB.** The paper leaves out waveform metrics because of phase
   sensitivity, which is a legitimate argument for a generative model. The number should still be
   available, since reviewers commonly ask for it.
3. **FAD runs at 16 kHz** (VGGish), so it is blind above 8 kHz, which is the band MSS+ is meant
   to restore (Spleeter 2stems is band-limited to ~11 kHz). `lsd_high` (LSD above 11 kHz)
   measures this directly.
4. **No uncertainty estimates.** Means over 50 tracks only. The new evaluator reports bootstrap
   CIs, paired differences against the input and Wilcoxon tests.
5. **The SDR used in the MSS literature** (BSS-Eval v4 / museval, median over 1 s frames) is not
   computed; available with `--bsseval`.
6. **Listening-test material** (stimuli, ratings) for the MOS study is not published.

`mssplus-evaluate` (default mode) computes every metric for every system on identical, length-aligned signals. `mssplus-evaluate --legacy` reruns the thesis evaluator to regenerate the table above.
