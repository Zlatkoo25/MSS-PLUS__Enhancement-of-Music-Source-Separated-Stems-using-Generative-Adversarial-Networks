"""Verbatim port of the thesis ``evaluate_folders`` (notebook cell "Evaluation LSD, SI-SDR").

Kept so the numbers printed in the thesis notebook can be regenerated exactly:

    mssplus-evaluate --legacy --reference GT --system input=SPLEETER \
        --system mssplus=ENHANCED --system benchmark=DEMUCS

Note what it does *not* compute: LSD of the input, SI-SDR/FAD of the benchmark.
Use the default (non-legacy) evaluator for a complete comparison.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from .fad import calculate_fad, chunk_waveform_full_coverage, extract_vggish_embeddings
from .io import load_audio_dir
from .metrics import log_spectral_distance, si_sdr, snr
from ..audio import resample


def evaluate_folders(input_dir=None, output_dir=None, groundtruth_dir=None, benchmark_dir=None,
                     n_fft=1024, hop_length=256, chunk_sec=5.0, overlap=0.25):
    gt_dict = dict(load_audio_dir(groundtruth_dir))
    out_dict = dict(load_audio_dir(output_dir))
    in_dict = dict(load_audio_dir(input_dir)) if input_dir else None
    bench_dict = dict(load_audio_dir(benchmark_dir)) if benchmark_dir else None

    si_in, si_out, lsd_out, snr_out, lsd_bench = [], [], [], [], []
    for fname, gt in tqdm(gt_dict.items(), desc="Full-waveform evaluation"):
        out = out_dict.get(fname)
        if out is None:
            continue
        n = min(len(gt), len(out))
        gt, out = gt[:n], out[:n]
        if in_dict:
            inp = in_dict.get(fname)
            if inp is not None:
                m = min(len(gt), len(out), len(inp))
                si_in.append(si_sdr(gt[:m], inp[:m]))
                out, gt = out[:m], gt[:m]
        si_out.append(si_sdr(gt, out))
        lsd_out.append(log_spectral_distance(gt, out, n_fft, hop_length))
        snr_out.append(snr(gt, out))
        if bench_dict:
            b = bench_dict.get(fname)
            if b is not None:
                lsd_bench.append(log_spectral_distance(gt, b[:n], n_fft, hop_length))

    real, gen, l2 = [], [], []
    for fname, gt in tqdm(gt_dict.items(), desc="Embedding extraction (FAD + VGGish L2)"):
        out = out_dict.get(fname)
        if out is None:
            continue
        n = min(len(gt), len(out))
        g16 = resample(gt[:n], 44100, 16000).cpu().squeeze(0)
        o16 = resample(out[:n], 44100, 16000).cpu().squeeze(0)
        gf = extract_vggish_embeddings(chunk_waveform_full_coverage(g16, 16000, chunk_sec, overlap))
        of = extract_vggish_embeddings(chunk_waveform_full_coverage(o16, 16000, chunk_sec, overlap))
        if gf.shape[0] == 0 or of.shape[0] == 0:
            continue
        real.append(gf); gen.append(of)
        l2.append(np.linalg.norm(gf.mean(0) - of.mean(0)))

    results = {
        "si_sdr_input": np.mean(si_in) if si_in else None,
        "si_sdr_output": np.mean(si_out),
        "si_sdr_gain": (np.mean(si_out) - np.mean(si_in)) if si_in else None,
        "lsd_output": np.mean(lsd_out),
        "snr_output": np.mean(snr_out),
        "fad": calculate_fad(np.vstack(real), np.vstack(gen)) if real else None,
        "vggish_l2": np.mean(l2) if l2 else None,
        "benchmark_lsd": np.mean(lsd_bench) if lsd_bench else None,
    }
    print("\nEvaluation complete:")
    for k, v in results.items():
        print(f"• {k}: {v:.4f}" if v is not None else f"• {k}: N/A")
    return results
