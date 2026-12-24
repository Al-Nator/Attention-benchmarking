# CUDA 12.8 runtime libraries come from the locked PyTorch wheels.
FROM python:3.12.11-slim-bookworm AS runtime
RUN test "$(uname -m)" = x86_64 && apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.21 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_NO_CACHE=1 UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --python /usr/local/bin/python
COPY requirements-extension.txt ./
RUN uv pip install -r requirements-extension.txt
COPY requirements-mamba.txt ./
RUN uv pip install --no-deps --require-hashes -r requirements-mamba.txt && uv pip check

COPY . .
ARG REVISION=unknown
ENV STUDY_COMMIT=$REVISION
CMD [".venv/bin/python", "-m", "pytest", "-q"]

FROM runtime AS verify
RUN test -s results/study/gpu_4090.csv && OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q

FROM runtime AS study
