"""Checkpoint utilities.

    mssplus-checkpoint info     PATH                 # epoch, keys, parameter count, legacy format?
    mssplus-checkpoint export   SRC DST              # generator-only, new-format weights (for release)
    mssplus-checkpoint hash     PATH                 # sha256 to paste into mssplus/hub.py
    mssplus-checkpoint download [NAME] [--out DIR]   # fetch a released checkpoint and verify sha256
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from ..models.checkpoint import export_generator, is_legacy_state_dict, load_checkpoint

# Released checkpoints. Fill in after uploading (GitHub Release asset, Hugging Face or Zenodo).
CHECKPOINTS = {
    "mssplus-thesis": {
        "url": None,  # e.g. https://github.com/Zlatkoo25/MSS-PLUS__Enhancement-of-Music-Source-Separated-Stems-using-Generative-Adversarial-Networks/releases/download/v1.0.0/mssplus_thesis_generator.pth
        "sha256": None,
        "filename": "mssplus_thesis_generator.pth",
        "description": "Stage-2 generator used for the paper results",
        "epoch": None,  # stage-2 epoch of the released weights
    }
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_info(path: str) -> None:
    ckpt = load_checkpoint(path)
    g = ckpt["generator"]
    print(f"keys: {sorted(ckpt.keys())}")
    print(f"epoch (0-based): {ckpt.get('epoch')}")
    print(f"generator tensors: {len(g)}, parameters: {sum(v.numel() for v in g.values()):,}")
    print(f"legacy weight_norm format: {is_legacy_state_dict(g)}")
    print(f"embedded config: {'config' in ckpt}")


def cmd_download(name: str, out: str) -> Path:
    spec = CHECKPOINTS[name]
    if not spec["url"]:
        raise SystemExit(f"No URL registered for {name!r} yet; edit CHECKPOINTS in {__file__}")
    dst = Path(out) / spec["filename"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        print(f"Downloading {spec['url']} -> {dst}")
        urllib.request.urlretrieve(spec["url"], dst)
    if spec["sha256"] and sha256(dst) != spec["sha256"]:
        raise SystemExit(f"sha256 mismatch for {dst}; delete it and retry")
    print(f"OK: {dst}")
    return dst


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info"); p.add_argument("path")
    p = sub.add_parser("export"); p.add_argument("src"); p.add_argument("dst")
    p = sub.add_parser("hash"); p.add_argument("path")
    p = sub.add_parser("download"); p.add_argument("name", nargs="?", default="mssplus-thesis"); p.add_argument("--out", default="checkpoints")
    a = ap.parse_args(argv)
    if a.cmd == "info":
        cmd_info(a.path)
    elif a.cmd == "export":
        export_generator(a.src, a.dst)
        print(f"Wrote {a.dst}  sha256={sha256(a.dst)}")
    elif a.cmd == "hash":
        print(sha256(a.path))
    else:
        cmd_download(a.name, a.out)


if __name__ == "__main__":
    main()
