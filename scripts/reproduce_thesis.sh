#!/usr/bin/env bash
# End-to-end reproduction of the thesis pipeline. See docs/REPRODUCING.md for details.
# Usage: MUSDB=/path/to/musdb18hq bash scripts/reproduce_thesis.sh [--skip-train]
set -euo pipefail

: "${MUSDB:?set MUSDB to the MUSDB18-HQ root}"
CFG=configs/thesis.yaml
D=data/musdb18hq_vocals
OUT=runs/thesis

mssplus-prepare --musdb-root "$MUSDB" --out "$D"

# Separation needs the separation env (Spleeter/TensorFlow). Run these there if not yet done:
for s in train test; do
  [ -d "$D/$s/spleeter" ] || { echo "Missing $D/$s/spleeter: run mssplus-separate in envs/separation.yml"; exit 1; }
done
[ -d "$D/test/htdemucs" ] || { echo "Missing $D/test/htdemucs: run mssplus-separate --model htdemucs"; exit 1; }

if [[ "${1:-}" != "--skip-train" ]]; then
  [ -d "$D/train_expanded" ] || mssplus-expand-dataset --clean "$D/train/clean" --separated "$D/train/spleeter" --out "$D/train_expanded"
  mssplus-train --config "$CFG" --stage 1
  mssplus-train --config "$CFG" --stage 2
  CKPT="$OUT/stage2/checkpoints/last.pth"
else
  mssplus-checkpoint download mssplus-thesis --out checkpoints
  CKPT=checkpoints/mssplus_thesis_generator.pth
fi

mssplus-enhance --config "$CFG" --checkpoint "$CKPT" --input "$D/test/spleeter" --output outputs/thesis/test

mssplus-evaluate --legacy --config "$CFG" --reference "$D/test/clean" \
  --system input="$D/test/spleeter" --system mssplus=outputs/thesis/test --system benchmark="$D/test/htdemucs" \
  --out results/thesis_legacy

mssplus-evaluate --config "$CFG" --reference "$D/test/clean" \
  --system spleeter="$D/test/spleeter" --system mssplus=outputs/thesis/test --system htdemucs="$D/test/htdemucs" \
  --baseline spleeter --out results/thesis
