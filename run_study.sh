#!/usr/bin/env bash
set -euo pipefail
export FLA_DISABLE_BACKEND_DISPATCH=1 OMP_NUM_THREADS=4
export STUDY_COMMIT="${STUDY_COMMIT:-$(git rev-parse HEAD 2>/dev/null || cat REVISION)}"
PY=.venv/bin/python
mkdir -p results
for stage in chain train profile; do
  "$PY" -u -m benchmarks.study "$stage"
done
if [[ -f results/recall-6c7f63c/READY ]]; then
  "$PY" -u -m training.transfer --backend cuda --n 1280 --batch 16 --out results/transfer-cuda
fi
"$PY" -u -m benchmarks.study grid
"$PY" -u -m benchmarks.study retry
"$PY" -u -m training.ablation
if [[ -f results/recall-6c7f63c/READY ]]; then
  "$PY" -u -m training.transfer --backend cuda --n 1280 --batch 16 --out results/transfer-cuda
fi
echo COMPLETE
