#!/usr/bin/env bash
# Run in a fresh checkout with the locked CUDA environment, CUDA Toolkit and ninja.
set -euo pipefail
export FLA_DISABLE_BACKEND_DISPATCH=1 OMP_NUM_THREADS=4 MAX_JOBS=4
export PATH="$PWD/.venv/bin:$PATH"
out=${1:-results/reproduction/confirmation}
mkdir -p "$out"
if [ -z "${STUDY_COMMIT:-}" ]; then STUDY_COMMIT=$(git rev-parse HEAD); fi
export STUDY_COMMIT
if [ -f "$out/revision" ] && [ "$(cat "$out/revision")" != "$STUDY_COMMIT" ]; then
    echo "Use a fresh output directory for this revision" >&2
    exit 1
fi
echo "$STUDY_COMMIT" > "$out/revision"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$out/gpu.txt"
uv pip freeze > "$out/packages.txt"
python -c 'from mamba_ssm.modules.mamba_simple import Mamba; import causal_conv1d'
python -m pytest -q -x tests/test_layers.py -k 'mamba or full_gqa or full_mqa' | tee "$out/checks.txt"
python -u -m training.recall_suite --architectures full_gqa full_mqa mamba --smoke --output "$out/recall"
OMP_NUM_THREADS=1 python -u -m benchmarks.confirmation --out "$out/layers"
python -u -m training.recall_suite --architectures full_gqa full_mqa mamba --output "$out/recall"
python -u -m training.transfer --extension --backend cuda --n 1280 --batch 32 \
    --weights "$out/recall/main" --out "$out/transfer-cuda"
(cd "$out" && sha256sum gpu.txt revision packages.txt checks.txt layers/*.json recall/main/SHA256SUMS transfer-cuda/*.json > sums.tmp && mv sums.tmp SHA256SUMS)
echo EXTENSION_DONE
