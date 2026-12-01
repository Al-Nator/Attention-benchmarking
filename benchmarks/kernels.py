"""Measure one kernel and shape per process, writing a JSON result to stdout."""

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

import torch

from benchmarks.kernel_cases import (
    ARCHITECTURES,
    BACKENDS,
    RECURRENT,
    SDPA_BACKENDS,
    UnsupportedKernel,
    head_counts,
    kernel_for,
    make_inputs,
)
from src.metrics import relative_rms


class NumericalFailure(Exception):
    """The kernel did not match the PyTorch oracle."""


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--sdpa-backend", choices=SDPA_BACKENDS, default="FLASH_ATTENTION")
    parser.add_argument("--mode", choices=("forward", "forward_backward"), default="forward")
    parser.add_argument("--batch", type=positive_int, default=1)
    parser.add_argument("--length", type=positive_int, default=512)
    parser.add_argument("--head-dim", type=positive_int, default=64)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--series", type=positive_int, default=3)
    parser.add_argument("--repeats", type=positive_int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def check_output(kernel, reference, inputs, dtype, reference_fp32):
    with torch.inference_mode():
        reference_inputs = tuple(arg.float() for arg in inputs) if reference_fp32 else inputs
        expected = reference(*reference_inputs)
        actual = kernel(*inputs)
        error = relative_rms(actual, expected)
    tolerance = 0.02 if dtype == torch.bfloat16 else 0.01
    if not error <= tolerance:
        raise NumericalFailure(f"relative RMS {error:.4g} exceeds {tolerance:g}")
    return error


def timed_call(kernel, inputs, backward):
    if not backward:
        return lambda: kernel(*inputs)

    inputs = tuple(arg.requires_grad_() for arg in inputs)
    with torch.no_grad():
        upstream = torch.randn_like(kernel(*inputs))

    def step():
        return torch.autograd.grad(kernel(*inputs), inputs, grad_outputs=upstream)

    return step


def measure(call, warmup, series, repeats):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()

    samples = []
    for _ in range(series):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        for start, end in zip(starts, ends):
            start.record()
            call()
            end.record()
        torch.cuda.synchronize()
        samples.append([start.elapsed_time(end) for start, end in zip(starts, ends)])

    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    free_before, total = torch.cuda.mem_get_info()
    output = call()
    torch.cuda.synchronize()
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    free_after, _ = torch.cuda.mem_get_info()
    del output

    all_samples = torch.tensor(samples, device="cpu").flatten()
    p10, p50, p90 = torch.quantile(all_samples, torch.tensor([0.1, 0.5, 0.9])).tolist()
    return {
        "latency_p10_ms": p10, "latency_p50_ms": p50, "latency_p90_ms": p90,
        "latency_samples_ms": samples,
        "allocated_before_bytes": allocated_before,
        "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
        "incremental_peak_bytes": allocated - allocated_before,
        "device_used_before_bytes": total - free_before,
        "device_used_after_bytes": total - free_after,
    }


def run(args, result):
    if not torch.cuda.is_available():
        raise UnsupportedKernel("CUDA is unavailable")
    gpu = torch.cuda.get_device_name()
    result["gpu"] = gpu
    result["environment_id"] = f"{gpu}:torch-{torch.__version__}:cuda-{torch.version.cuda}"
    if args.backend in ("fa4", "reference") and args.mode != "forward":
        raise UnsupportedKernel(f"{args.backend} is configured for forward only")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    kernel = kernel_for(args.architecture, args.backend, args.sdpa_backend)
    reference_backend = "reference" if args.architecture == "nsa" else "eager"
    reference = kernel_for(args.architecture, reference_backend, args.sdpa_backend)
    torch.backends.cuda.matmul.allow_tf32 = False

    if args.backend == "eager" and args.architecture not in RECURRENT:
        score_bytes = args.batch * result["H_q"] * args.length**2 * dtype.itemsize
        if score_bytes > torch.cuda.mem_get_info()[0]:
            result.update(
                status="OOM_ESTIMATE", error=f"One dense score tensor needs {score_bytes} bytes"
            )
            return

    def inputs(batch, length):
        return make_inputs(
            args.architecture, batch, length, args.head_dim, dtype, "cuda", args.seed
        )

    check_length = min(args.length, 128)
    result["check_relative_rms"] = check_output(
        kernel, reference, inputs(1, check_length), dtype, reference_fp32=args.architecture != "nsa"
    )
    result["check_length"] = check_length
    training = args.mode == "forward_backward"
    with torch.set_grad_enabled(training):
        call = timed_call(kernel, inputs(args.batch, args.length), training)
        if training and not all(grad.isfinite().all() for grad in call()):
            raise NumericalFailure("Non-finite gradients")
        result.update(measure(call, args.warmup, args.series, args.repeats))
    latency = result["latency_p50_ms"]
    result.update(status="OK", throughput_tokens_s=args.batch * args.length * 1000 / latency)


def installed_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=False, text=True
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def main():
    args = parse_args()
    h_q, h_kv = head_counts(args.architecture)
    architecture_params = {}
    if args.architecture == "nsa":
        architecture_params = {"block_size": 64, "block_counts": 16, "window_size": 512}
    elif args.architecture == "mla":
        architecture_params = {"formulation": "expanded", "v_padding": args.backend == "fa2"}
    elif args.backend == "eager" and args.architecture in RECURRENT:
        architecture_params = {
            "accumulation_dtype": "fp32",
            "reference": "recurrent" if args.architecture == "gla" else "chunkwise",
        }
    backend = args.backend
    if backend == "sdpa":
        backend = args.sdpa_backend
    elif backend == "reference":
        backend = "fla_naive_nsa"
    elif backend == "fla":
        backend = "fla_triton" if os.environ["FLA_DISABLE_BACKEND_DISPATCH"] == "1" else "fla_auto"
    config_id = f"{args.architecture}-b{args.batch}-t{args.length}-d{args.head_dim}-{args.dtype}"
    result = {
        "architecture": args.architecture, "implementation": args.backend,
        "backend": backend, "mode": args.mode, "level": "kernel", "series": "kernel",
        "config_id": config_id, "commit": git_commit(), "environment_id": None,
        "B": args.batch, "T": args.length, "L": None, "H_q": h_q, "H_kv": h_kv, "d_model": None,
        "d_k": args.head_dim * (2 if args.architecture == "mla" else 1), "d_v": args.head_dim,
        "architecture_params": architecture_params, "gpu": None, "dtype": args.dtype,
        "state_dtype": None, "state_layout": None, "num_parameters": None,
        "latency_p50_ms": None, "latency_p10_ms": None, "latency_p90_ms": None,
        "throughput_tokens_s": None, "latency_samples_ms": None,
        "peak_allocated_bytes": None, "peak_reserved_bytes": None, "incremental_peak_bytes": None,
        "state_logical_bytes": None, "state_allocated_bytes": None, "workspace_bytes": None,
        "timing_method": "cuda_events", "repeats": args.repeats, "warmup": args.warmup,
        "repeat_series": args.series, "cache_policy": None, "compile_mode": "eager",
        "time_compile_ms": None, "allocated_before_bytes": None,
        "device_used_before_bytes": None, "device_used_after_bytes": None,
        "seed": args.seed, "error": None, "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "flash_attn": installed_version("flash-attn"),
        "flash_attn_4": installed_version("flash-attn-4"),
        "flash_linear_attention": installed_version("flash-linear-attention"),
    }
    try:
        run(args, result)
    except torch.cuda.OutOfMemoryError as error:
        result.update(status="OOM", error=str(error))
    except (UnsupportedKernel, ImportError) as error:
        result.update(status="UNSUPPORTED", error=str(error))
    except NumericalFailure as error:
        result.update(status="NUMERICAL_FAIL", error=str(error))
    except RuntimeError as error:
        unsupported = args.backend == "sdpa" and "no available kernel" in str(error).lower()
        result.update(status="UNSUPPORTED" if unsupported else "ERROR", error=str(error))
    except Exception as error:
        result.update(status="ERROR", error=f"{type(error).__name__}: {error}")
    print(json.dumps(result, allow_nan=False))
    return int(result["status"] in {"ERROR", "NUMERICAL_FAIL"})


if __name__ == "__main__":
    sys.exit(main())
