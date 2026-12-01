"""Evaluate any number of systems against the same ground truth.

    mssplus-evaluate --config configs/thesis.yaml \
        --reference data/musdb18hq_vocals/test/clean \
        --system spleeter=data/musdb18hq_vocals/test/spleeter \
        --system mssplus=outputs/test/mssplus \
        --system htdemucs=data/musdb18hq_vocals/test/htdemucs \
        --baseline spleeter --out results/thesis

Every metric is computed for every system on identical, length-aligned signals.
Outputs: ``per_track.csv``, ``summary.csv``, ``summary.md``, ``results.json``.

Summary statistics per metric and system: mean, std, median, bootstrap CI of the
mean; and, against ``--baseline``, the paired mean difference with a bootstrap CI
and a Wilcoxon signed-rank p-value. FAD is a set-level statistic (one value per
system).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..config import load_config
from ..utils import environment_info
from .io import load_audio_dir
from .metrics import bsseval_sdr, log_spectral_distance, si_sdr, snr

HIGHER_IS_BETTER = {"si_sdr": True, "snr": True, "bss_sdr": True, "lsd": False, "lsd_high": False,
                    "vggish_l2": False, "fad": False}


def bootstrap_ci(x: np.ndarray, n: int = 10000, ci: float = 0.95, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    a = (1 - ci) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def evaluate_systems(reference_dir, systems: dict[str, str], cfg=None, baseline: str | None = None,
                     fad: bool = True, bsseval: bool = False) -> dict:
    ev = (cfg or {}).get("evaluation", {}) if cfg else {}
    sr = ev.get("sample_rate", 44100)
    lsd_cfg = ev.get("lsd", {"n_fft": 1024, "hop_length": 512})
    hf_cut = ev.get("lsd_high_cutoff_hz", 11000)
    fad_cfg = ev.get("fad", {"chunk_seconds": 5.0, "overlap": 0.25})
    bs = ev.get("bootstrap", {"n_resamples": 10000, "ci": 0.95, "seed": 0})

    ref = dict(load_audio_dir(reference_dir, sr))
    sys_audio = {name: dict(load_audio_dir(path, sr)) for name, path in systems.items()}
    common = sorted(set(ref).intersection(*[set(d) for d in sys_audio.values()]))
    skipped = sorted(set(ref) - set(common))
    if not common:
        raise ValueError("No filenames shared by the reference and all systems")
    if skipped:
        print(f"Warning: {len(skipped)} reference files missing from at least one system; skipped: {skipped[:5]}")

    rows = []
    emb_ref, emb_sys = [], {n: [] for n in systems}
    if fad:
        from .fad import calculate_fad, track_embeddings

    for fname in tqdm(common, desc="Evaluating"):
        # align every system on the same span
        n = min([len(ref[fname])] + [len(d[fname]) for d in sys_audio.values()])
        r = ref[fname][:n]
        er = track_embeddings(r, sr, fad_cfg["chunk_seconds"], fad_cfg["overlap"]) if fad else None
        if fad:
            emb_ref.append(er)
        for name, d in sys_audio.items():
            e = d[fname][:n]
            row = {"track": fname, "system": name,
                   "si_sdr": si_sdr(r, e), "snr": snr(r, e),
                   "lsd": log_spectral_distance(r, e, lsd_cfg["n_fft"], lsd_cfg["hop_length"], sr),
                   "lsd_high": log_spectral_distance(r, e, lsd_cfg["n_fft"], lsd_cfg["hop_length"], sr, min_hz=hf_cut)}
            if bsseval:
                row["bss_sdr"] = bsseval_sdr(r, e, sr)
            if fad:
                es = track_embeddings(e, sr, fad_cfg["chunk_seconds"], fad_cfg["overlap"])
                emb_sys[name].append(es)
                row["vggish_l2"] = (float(np.linalg.norm(er.mean(0) - es.mean(0)))
                                    if len(er) and len(es) else float("nan"))
            rows.append(row)

    metrics = [m for m in ("si_sdr", "bss_sdr", "snr", "lsd", "lsd_high", "vggish_l2") if m in rows[0]]
    summary = {}
    for name in systems:
        sys_rows = [r for r in rows if r["system"] == name]
        summary[name] = {}
        for m in metrics:
            x = np.array([r[m] for r in sys_rows], dtype=float)
            x = x[np.isfinite(x)]
            lo, hi = bootstrap_ci(x, bs["n_resamples"], bs["ci"], bs["seed"])
            summary[name][m] = {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                                "median": float(np.median(x)), "ci_low": lo, "ci_high": hi, "n": int(len(x))}
        if fad:
            a = np.vstack([e for e in emb_ref if len(e)])
            b = np.vstack([e for e in emb_sys[name] if len(e)])
            summary[name]["fad"] = {"value": calculate_fad(a, b)}

    paired = {}
    if baseline:
        if baseline not in systems:
            raise ValueError(f"--baseline {baseline!r} is not one of {list(systems)}")
        from scipy.stats import wilcoxon

        base = {r["track"]: r for r in rows if r["system"] == baseline}
        for name in systems:
            if name == baseline:
                continue
            paired[name] = {}
            for m in metrics:
                d = np.array([r[m] - base[r["track"]][m] for r in rows if r["system"] == name], dtype=float)
                d = d[np.isfinite(d)]
                lo, hi = bootstrap_ci(d, bs["n_resamples"], bs["ci"], bs["seed"])
                try:
                    p = float(wilcoxon(d).pvalue)
                except ValueError:
                    p = float("nan")
                better = (d > 0) if HIGHER_IS_BETTER[m] else (d < 0)
                paired[name][m] = {"mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
                                   "wilcoxon_p": p, "frac_tracks_improved": float(better.mean())}

    return {"n_tracks": len(common), "skipped": skipped, "systems": systems, "reference": str(reference_dir),
            "baseline": baseline, "per_track": rows, "summary": summary, "paired_vs_baseline": paired,
            "settings": {"sample_rate": sr, "lsd": lsd_cfg, "lsd_high_cutoff_hz": hf_cut, "fad": fad_cfg,
                         "bootstrap": bs}}


def write_reports(res: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = res["per_track"]
    with open(out / "per_track.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    srows = []
    for name, ms in res["summary"].items():
        for m, s in ms.items():
            srows.append({"system": name, "metric": m, **s})
    keys = list(dict.fromkeys(k for r in srows for k in r))
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(srows)

    systems = list(res["summary"])
    metrics = list(next(iter(res["summary"].values())).keys())
    arrow = lambda m: "↑" if HIGHER_IS_BETTER.get(m, True) else "↓"
    lines = [f"# Evaluation ({res['n_tracks']} tracks)", "", f"Reference: `{res['reference']}`", "",
             "| system | " + " | ".join(f"{m} {arrow(m)}" for m in metrics) + " |",
             "|---|" + "---|" * len(metrics)]
    for name in systems:
        cells = []
        for m in metrics:
            s = res["summary"][name][m]
            cells.append(f"{s['value']:.4f}" if "value" in s else f"{s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "Cells: mean [95 % bootstrap CI of the mean]; FAD is a single set-level value."]
    if res["paired_vs_baseline"]:
        lines += ["", f"## Paired difference vs `{res['baseline']}` (system − baseline)", "",
                  "| system | metric | mean Δ [95 % CI] | Wilcoxon p | tracks improved |", "|---|---|---|---|---|"]
        for name, ms in res["paired_vs_baseline"].items():
            for m, s in ms.items():
                lines.append(f"| {name} | {m} {arrow(m)} | {s['mean_diff']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] "
                             f"| {s['wilcoxon_p']:.2g} | {100 * s['frac_tracks_improved']:.0f} % |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "results.json", "w", encoding="utf-8") as f:
        json.dump({**res, "environment": environment_info()}, f, indent=2, default=str)
    print("\n".join(lines))


def _parse_systems(items) -> dict[str, str]:
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--system must be NAME=DIR, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--reference", required=True, help="directory of ground-truth stems")
    ap.add_argument("--system", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--baseline", default=None, help="system name for paired comparisons (default: first)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-fad", action="store_true")
    ap.add_argument("--bsseval", action="store_true", help="also compute museval SDR (slow; needs museval)")
    ap.add_argument("--legacy", action="store_true",
                    help="run the verbatim thesis evaluator; expects systems named input, mssplus[, benchmark]")
    args = ap.parse_args(argv)
    systems = _parse_systems(args.system)

    if args.legacy:
        from .legacy import evaluate_folders

        cfg = load_config(args.config) if args.config else None
        lsd = cfg.evaluation.lsd if cfg else {"n_fft": 1024, "hop_length": 512}
        res = evaluate_folders(input_dir=systems.get("input"), output_dir=systems["mssplus"],
                               groundtruth_dir=args.reference, benchmark_dir=systems.get("benchmark"),
                               n_fft=lsd["n_fft"], hop_length=lsd["hop_length"])
        Path(args.out).mkdir(parents=True, exist_ok=True)
        with open(Path(args.out) / "legacy_results.json", "w", encoding="utf-8") as f:
            json.dump({k: (None if v is None else float(v)) for k, v in res.items()}, f, indent=2)
        return

    cfg = load_config(args.config) if args.config else None
    use_bss = args.bsseval or bool(cfg and cfg.evaluation.get("bsseval"))
    use_fad = not args.no_fad and (cfg is None or cfg.evaluation.fad.get("enabled", True))
    res = evaluate_systems(args.reference, systems, cfg, baseline=args.baseline or next(iter(systems)),
                           fad=use_fad, bsseval=use_bss)
    write_reports(res, args.out)


if __name__ == "__main__":
    main()
