FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.6 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra mla
ENV PATH="/app/.venv/bin:${PATH}"

COPY src/ src/
COPY configs/ configs/
COPY benchmarks/ benchmarks/
COPY training/ training/
COPY analysis/ analysis/
CMD ["python", "-m", "benchmarks.layer_sweep", "--dry-run"]
