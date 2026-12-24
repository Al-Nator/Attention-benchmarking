#!/usr/bin/env bash
# Launch from the repository root in an isolated Linux environment with CUDA 12.8.
set -euo pipefail
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$PWD/.venv/bin:$HOME/.local/bin:$CUDA_HOME/bin:$PATH"
export UV_HTTP_TIMEOUT=260 UV_CONCURRENT_DOWNLOADS=16 MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=8.0
export FLA_DISABLE_BACKEND_DISPATCH=1 OMP_NUM_THREADS=4
export STUDY_COMMIT="${STUDY_COMMIT:-$(git rev-parse HEAD)}"
out=${1:-results/reproduction/unified}
mkdir -p "$out"
vendor="$PWD/.rnn-vendor"
mkdir -p "$vendor"
export PYTHONPATH="$vendor/para:$vendor/flash:$PWD"
if [[ "${SETUP:-1}" == 1 ]]; then
    command -v uv || python -m pip install uv==0.9.21
    uv sync --frozen --python 3.12
    uv pip install -r requirements-extension.txt typing-inspect==0.9.0 mypy-extensions==1.1.0
    uv pip install --no-deps --require-hashes -r requirements-mamba.txt
    uv pip check
    hash -r
    fetch_rnn() {
        local dest="$vendor/$1"
        if [[ ! -d "$dest/.git" ]]; then
            git init -q "$dest"
            git -C "$dest" fetch --depth=1 "https://github.com/$2.git" "$3"
            git -C "$dest" checkout -q --detach FETCH_HEAD
        fi
        test "$(git -C "$dest" rev-parse HEAD)" = "$3"
    }
    fetch_rnn flash NX-AI/flashrnn 0486fa244b23a768ecd031d982154c830e502950
    fetch_rnn para apple/ml-pararnn 513d75dade40843bb27ac4a521969997188b5459
    # Avoid inf/inf for a large negative cell state. Triton 3.5 needs FP32 for exp.
    for direction in fw bw; do
        kernel="$vendor/flash/flashrnn/flashrnn/triton_fused/lstm_${direction}.py"
        sed -i 's/^    return (1.0 - tl.exp(-2.0 \* x)).*/    return 2.0 * tl.sigmoid(2.0 * x.to(tl.float32)) - 1.0/' "$kernel"
        grep -Fq 'tl.sigmoid(2.0 * x.to(tl.float32))' "$kernel"
    done
    # Python 3.11+ disallows an unhashable default instance in a dataclass.
    sed -i 's/newton_config: NewtonConfig = NewtonConfig()/newton_config: NewtonConfig = dataclasses.field(default_factory=NewtonConfig)/' "$vendor/para/pararnn/rnn_cell/rnn_cell_utils.py"
    (cd "$vendor/para" && python setup.py build_ext --inplace)
fi
uv pip freeze > "$out/packages.txt"
python -c 'from flashrnn import flashrnn; from pararnn.rnn_cell.gru_diag_mh import GRUDiagMH'
python -m pytest -xq --tb=short tests/test_layers.py tests/test_nonlinear_gpu.py -k 'flashrnn or pararnn' | tee "$out/checks.txt"
grep -q '^8 passed' "$out/checks.txt"
python -u -m benchmarks.unified --out "$out" --stage train
python -u -m training.transfer --rnn --backend cuda --n 1280 --batch 32 \
    --weights "$out/recall/main" --out "$out/transfer-cuda"
OMP_NUM_THREADS=1 python -u -m benchmarks.unified --out "$out" --stage layers
OMP_NUM_THREADS=1 python -u -m benchmarks.unified --out "$out" --stage batch4
python -m benchmarks.unified --out "$out" --stage seal
OMP_NUM_THREADS=1 python -u -m benchmarks.unified_repeat --base "$out"
echo UNIFIED_DONE
