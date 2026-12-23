#!/usr/bin/env bash
# Run in a new directory so a checkout never reuses published numbers.
set -euo pipefail
export FLA_DISABLE_BACKEND_DISPATCH=1 OMP_NUM_THREADS=4
export STUDY_COMMIT="${STUDY_COMMIT:-$(git rev-parse HEAD 2>/dev/null || cat REVISION 2>/dev/null || echo unknown)}"
PY=.venv/bin/python
OUT="${1:-results/reproduction}"
if [[ -e "$OUT" && "${RESUME:-0}" != 1 ]]; then
    echo "Choose a fresh output directory or use RESUME=1 with the same code and device." >&2
    exit 2
fi
mkdir -p "$OUT"
if [[ -e "$OUT/REVISION" && "$(cat "$OUT/REVISION")" != "$STUDY_COMMIT" ]]; then
    echo "Cannot combine revisions" >&2
    exit 2
fi
echo "$STUDY_COMMIT" > "$OUT/REVISION"
if [[ -z "${WEIGHTS:-}" ]]; then
    "$PY" -u -m training.recall_suite --output "$OUT/recall"
    WEIGHTS="$OUT/recall/main"
fi
for stage in chain train profile grid retry; do
    "$PY" -u -m benchmarks.study "$stage" --out "$OUT/gpu-study"
done
"$PY" -u -m benchmarks.cache_experiment --out "$OUT/cache-study"
"$PY" -u -m training.ablation --out "$OUT/lr"
"$PY" -u -m training.transfer --backend cuda --n 1280 --batch 16 --weights "$WEIGHTS" --out "$OUT/transfer-cuda"
"$PY" -u -m training.intervention --cuda --n 1280 --weights "$WEIGHTS" --out "$OUT/intervention-cuda"
if [[ "${CPU_CHECK:-0}" == 1 ]]; then
    "$PY" -m training.gqa_control --weights "$WEIGHTS" --out "$OUT/gqa-control/paired.csv"
    "$PY" -m training.overwrite_distance --weights "$WEIGHTS" --out "$OUT/overwrite-distance"
    "$PY" -m training.transfer --backend cpu --n 64 --batch 4 --weights "$WEIGHTS" --out "$OUT/transfer-cpu"
    "$PY" -m training.intervention --n 128 --weights "$WEIGHTS" --out "$OUT/intervention-cpu"
    "$PY" -m training.transfer --backend cuda --n 64 --batch 16 --weights "$WEIGHTS" --out "$OUT/transfer-control"
fi
echo "Complete. Use python -m benchmarks.study_report --root $OUT --weights $WEIGHTS"
