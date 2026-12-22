#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trainer="${TRAIN_PYTHON:-.venv/bin/python}"
for cat in bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper; do
  .venv/bin/python data/download.py "$cat"
  if [[ "$cat" == bottle ]]; then
    .venv/bin/python train.py bottle
  else
    "$trainer" train.py "$cat" "$@"
  fi
  .venv/bin/python quantize.py "$cat"
  .venv/bin/python rebuild.py "$cat"
  .venv/bin/python sweep.py "$cat"
  .venv/bin/python wasm.py "$cat"
done
.venv/bin/python benchmark_report.py
.venv/bin/python -m web.build artifacts/site web/node_modules
.venv/bin/python -m pytest -q
