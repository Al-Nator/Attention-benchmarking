"""Measure one complete sequence layer on CUDA and emit one JSON record."""

import argparse
import json
import math

import torch

from benchmarks.grid import Point
from benchmarks.measure import environment, git_commit, measure, positive_int, timing_arguments
from src.metrics import relative_rms
from src.models import LAYERS, MLA_SIZES, NSA_SIZES, SWA_WINDOW, build
from src.models.base import tensors_in
from src.models.mla import WORKSPACE_BYTES


def describe_state(layer, state):
    """Separate logical history from retained storage and FlashInfer workspace."""
    latent = isinstance(state, dict) and "ckv" in state
    contents = state if latent else state[0]
    tensors = list(tensors_in(contents))
    logical = sum(t.nbytes for t in tensors)
    if latent:
        logical = sum(t.size(0) * state["length"] * t.size(-1) * t.element_size() for t in tensors)
    layout = "paged_latent" if latent else "+".join(k for k, v in contents.items() if v is not None)
    return dict(state_layout=layout, state_logical_bytes=logical,
                state_allocated_bytes=layer.state_bytes(state),
                state_dtype=sorted({str(t.dtype) for t in tensors}),
                workspace_bytes=WORKSPACE_BYTES if latent and "wrapper" in state else None)


def benchmark(args, row):
    """Check one layer and measure its full forward/backward, prefill or decode."""
    torch.manual_seed(args.seed)
    layer = build(args.architecture, heads=args.heads, window=args.window)
    training = args.mode == "forward_backward"
    decode = args.mode == "decode"
    layer.train(training)
    row.update(num_parameters=layer.num_parameters, backend=layer.backend)
    if decode:
        row["backend"] = getattr(layer, "decode_backend", layer.backend)

    def inputs(length):
        return torch.randn(args.batch, length, 1024, device="cuda", dtype=torch.bfloat16)

    x = inputs(args.length)
    prepare = None
    state = None
    if training:
        x.requires_grad_()
        upstream = torch.randn_like(x)
        params = (x, *layer.parameters())

        def call():
            return torch.autograd.grad(layer(x), params, upstream)
    elif decode:
        # Retain only the cache and one input token on the GPU during decode.
        x = x.cpu()
        token = inputs(1)

        def prepare():
            nonlocal state
            wrapper = state.get("wrapper") if isinstance(state, dict) else None
            state = None
            _, state = layer.prefill(x.cuda())
            if wrapper is not None:
                state["wrapper"] = wrapper

        def call():
            return layer.decode_step(token, state)
    else:
        def call():
            return layer.prefill(x)

    with torch.set_grad_enabled(training):
        if prepare:
            prepare()
            row.update(describe_state(layer, state))
        output = call()
        if training:
            finite = all(g.isfinite().all() for g in output)
        else:
            finite = output[0].isfinite().all()
            if not decode:
                row.update(describe_state(layer, output[1]))
            elif isinstance(state, dict) and "wrapper" in state:
                row["workspace_bytes"] = WORKSPACE_BYTES
        del output
        if not finite:
            row.update(status="NUMERICAL_FAIL", error="Non-finite output or gradient")
            return
        if not training:
            # Compare at a short length so the oracle doesn't set the benchmark's memory limit.
            prefix = x[:1, :128].contiguous().cuda()
            y, check_state = layer.prefill(prefix)
            if decode:
                y, check_state = layer.decode_step(token[:1], check_state)
                expected = layer(torch.cat((prefix, token[:1]), dim=1))[:, -1:]
            else:
                expected = layer(prefix)
            error = relative_rms(y, expected)
            del expected, check_state, y, prefix
            row["check_relative_rms"] = error if math.isfinite(error) else None
            if not error <= 0.02:
                row.update(status="NUMERICAL_FAIL", error="Short sequence differs from full forward")
                return
        stats = measure(call, args.warmup, args.series, args.repeats, prepare=prepare)
    tokens = args.batch if decode else args.batch * args.length
    row.update(stats, status="OK", throughput_tokens_s=tokens * 1000 / stats["latency_p50_ms"])


def result_row(point):
    """Create the same record schema for successful and failed configurations."""
    name, mode, batch, length, heads, window = point
    decode = mode == "decode"
    sizes = {"mla": {**MLA_SIZES, "kv_lora_rank": 512}, "nsa": NSA_SIZES,
             "swa": {"window_size": window or SWA_WINDOW}}.get(name, {})
    kv_heads = {"nsa": 1, "full_mqa": 1, "swa": heads // 4, "full_gqa": heads // 4}.get(name, heads)
    row = dict.fromkeys(("gpu", "environment_id", "backend", "num_parameters",
                         "latency_p50_ms", "latency_p10_ms", "latency_p90_ms", "throughput_tokens_s",
                         "peak_allocated_bytes", "peak_reserved_bytes", "incremental_peak_bytes",
                         "allocated_before_bytes", "device_used_before_bytes",
                         "device_used_after_bytes", "repeats"))
    row.update(level="layer", architecture=name, mode=mode, implementation="optimized",
               B=batch, T=1 if decode else length, L=length if decode else None,
               d_model=1024, H_q=heads, H_kv=kv_heads,
               d_k=128 if name == "mla" else 1024 // heads, d_v=1024 // heads,
               window_size=sizes.get("window_size"), architecture_params=sizes,
               dtype="bf16", commit=git_commit(), series=point.series,
               timing_method="cuda_events", cache_policy="fresh_prefill" if decode else None,
               config_id=point.id, error=None)
    row.update(state_dtype=None, state_layout=None, state_logical_bytes=None,
               state_allocated_bytes=None, workspace_bytes=None, compile_mode="eager",
               time_compile_ms=None, stable=None, spread=None)
    return row


def main():
    """Emit one JSON row even for unavailable backends or OOM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=LAYERS, required=True)
    parser.add_argument("--mode", choices=("forward_backward", "prefill", "decode"), required=True)
    parser.add_argument("--batch", type=positive_int, default=4)
    parser.add_argument("--length", type=positive_int, default=4096)
    parser.add_argument("--heads", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--window", type=int, choices=(128, 512, 1024))
    timing_arguments(parser)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.window == SWA_WINDOW and args.architecture == "swa":
        args.window = None
    point = Point(args.architecture, args.mode, args.batch, args.length, args.heads, args.window)
    try:
        point.validate()
    except ValueError as exc:
        parser.error(str(exc))
    row = result_row(point)
    row.update(seed=args.seed, warmup=args.warmup, repeat_series=args.series, repeats=args.repeats)
    row.update(environment())
    try:
        if not torch.cuda.is_available():
            raise ImportError("CUDA unavailable")
        benchmark(args, row)
    except torch.cuda.OutOfMemoryError as exc:
        row.update(status="OOM", error=str(exc))
    except (ImportError, NotImplementedError) as exc:
        row.update(status="UNSUPPORTED", error=str(exc))
    except Exception as exc:
        row.update(status="ERROR", error=f"{type(exc).__name__}: {exc}")
    print(json.dumps(row, allow_nan=False))
    return int(row["status"] in ("ERROR", "NUMERICAL_FAIL"))


if __name__ == "__main__":
    raise SystemExit(main())
