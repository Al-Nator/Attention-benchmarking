"""One SWA/NSA/full-attention layer configuration per CUDA process."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
import platform
import sys
import time

import torch

from benchmarks.kernels import git_commit, installed_version, positive_int
from benchmarks.sparse_config import Case, source_digest
from benchmarks.sparse_checks import (
    NumericalFailure, cache_metrics, check_cache, compare, finite, reference_gate,
)


def build_layer(case):
    from src.models.fla_wrapper import FLAWrapper
    from src.models.full_attention.optimized import FlashAttention

    if case.architecture in ("linear", "gla"):
        from src.models import LAYERS
        layer = LAYERS[case.architecture](case.width, case.heads)
    elif case.architecture == "nsa":
        from fla.layers import NativeSparseAttention
        layer = FLAWrapper(NativeSparseAttention(
            hidden_size=case.width, num_heads=case.heads, num_kv_heads=case.kv_heads,
            head_dim=case.head_dim, block_size=case.block_size,
            block_counts=case.block_counts, window_size=case.window, layer_idx=0,
        ))
    else:
        layer = FlashAttention(case.width, case.heads, num_kv_heads=case.kv_heads,
                               window=case.window if case.architecture == "swa" else None)
    return layer.to("cuda", torch.bfloat16 if case.dtype == "bf16" else torch.float16)


def initial_record(case):
    params = {}
    if case.architecture in ("swa", "nsa"):
        params["window_size"] = case.window
    if case.architecture == "nsa":
        params.update(block_size=case.block_size, block_counts=case.block_counts,
                      compression="FLA mean pooling", selection="dynamic")
    if case.architecture in ("linear", "gla"):
        params.update(expand_k=1, expand_v=1, mode="chunk",
                      feature_map="elu+1" if case.architecture == "linear" else None,
                      normalized=case.architecture == "linear")
    return {
        "case": asdict(case), "config_id": case.config_id, "architecture": case.architecture,
        "implementation": "fla_layer", "level": "layer", "mode": case.mode,
        "backend": ("fla_triton" if case.architecture in ("linear", "gla") else
                    "fla_triton+fa2" if case.architecture == "nsa" else "fla_fa2"),
        "commit": git_commit(), "source_sha256": source_digest(),
        "B": case.batch, "T": None if case.mode == "decode" else case.length,
        "L": case.length if case.mode == "decode" else None,
        "H_q": case.heads, "H_kv": case.kv_heads, "d_k": case.head_dim,
        "d_v": case.head_dim, "d_model": case.width, "dtype": case.dtype,
        "architecture_params": params, "seed": case.seed,
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "flash_attn": installed_version("flash-attn"),
        "flash_linear_attention": installed_version("flash-linear-attention"),
        "triton": installed_version("triton"), "num_parameters": None,
        "gpu": None, "environment_id": None,
        "latency_p50_ms": None, "latency_p10_ms": None, "latency_p90_ms": None,
        "throughput_tokens_s": None, "peak_allocated_bytes": None,
        "peak_reserved_bytes": None, "incremental_peak_bytes": None,
        "state_logical_bytes": None, "state_allocated_bytes": None,
        "state_dtype": None, "state_layout": None, "workspace_bytes": None,
        "timing_method": "cuda_events", "compile_mode": "eager", "time_compile_ms": None,
        "cache_policy": "snapshot_clone_before_each_step" if case.mode == "decode" else "empty",
        "status": None, "error": None,
    }


def workload(layer, x, case, initial_state=None):
    """Return prepare/call. Preparation is never inside the CUDA event interval."""
    if case.mode == "forward_backward":
        layer.train()
        x.requires_grad_()
        upstream = torch.randn_like(x)
        def call(_):
            y = layer(x)
            return torch.autograd.grad(y, (x, *layer.parameters()), upstream)
        return lambda: None, call
    layer.eval()
    if case.mode == "prefill":
        return lambda: None, lambda _: layer.prefill(x)
    from fla.models.utils import Cache
    if initial_state is None or x.size(1) != 1:
        raise ValueError("Decode needs a prepared cache and one current input token")
    # Copy tensors/metadata only. No deepcopy of opaque backend objects.
    state = initial_state[0]
    def prepare():
        return Cache.from_legacy_cache((deepcopy(state),), seen_tokens=case.length)
    return prepare, lambda cache: layer.decode_step(x, cache)


def timed_iteration(prepare, call):
    state = prepare()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    output = call(state)
    end.record()
    end.synchronize()
    elapsed = start.elapsed_time(end)
    del output, state
    return elapsed


def measure_latency(layer, x, case, args, initial_state=None):
    prepare, call = workload(layer, x, case, initial_state)
    # First invocation absorbs compilation/autotuning; it is not a timing sample.
    state = prepare()
    output = call(state)
    torch.cuda.synchronize()
    del output, state
    warm = []
    while len(warm) < args.warmup or sum(warm) < args.warmup_ms:
        warm.append(timed_iteration(prepare, call))
        if len(warm) >= 10000:
            break
    estimate = max(float(torch.tensor(warm).median()), 1e-3)
    repeats = min(10000, max(args.repeats, math.ceil(args.series_ms / estimate)))
    samples = [[timed_iteration(prepare, call) for _ in range(repeats)]
               for _ in range(args.series)]
    # Cloned caches die each iteration. Only the original cache remains for the memory pass.
    del prepare, call
    p10, p50, p90 = torch.quantile(torch.tensor(samples).flatten(),
                                  torch.tensor([0.1, 0.5, 0.9])).tolist()
    medians = torch.tensor(samples).median(dim=1).values.tolist()
    return {
        "latency_p10_ms": p10, "latency_p50_ms": p50, "latency_p90_ms": p90,
        "latency_samples_ms": samples, "series_medians_ms": medians,
        "series_spread_fraction": (max(medians) - min(medians)) / p50,
        "timing_stable": (max(medians) - min(medians)) / p50 <= 0.1,
        "repeats": repeats, "repeat_series": args.series,
        "warmup": len(warm), "warmup_gpu_ms": sum(warm),
        "series_duration_ms": [sum(s) for s in samples],
        "minimum_series_ms": args.series_ms,
    }


def measure_memory(layer, x, case, initial_state=None):
    state, upstream = None, None
    info = {}
    if case.mode == "decode":
        state = initial_state
        info.update(cache_metrics(state))  # before the measured append: history L
        call = lambda: layer.decode_step(x, state)
    elif case.mode == "prefill":
        call = lambda: layer.prefill(x)
    else:
        upstream = torch.randn_like(x)
        call = lambda: torch.autograd.grad(layer(x), (x, *layer.parameters()), upstream)
    torch.cuda.synchronize()
    # Clear unused allocations left by the oracle/timing pass, outside measurement.
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    free_before, total = torch.cuda.mem_get_info()
    torch.cuda.reset_peak_memory_stats()
    output = call()
    torch.cuda.synchronize()
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    free_after, _ = torch.cuda.mem_get_info()
    if case.mode == "prefill":
        info.update(cache_metrics(output[1]))
    if case.mode == "decode":
        info["state_after_step"] = cache_metrics(output[1])
    info.update(
        allocated_before_bytes=before, peak_allocated_bytes=allocated,
        peak_reserved_bytes=reserved, incremental_peak_bytes=allocated - before,
        device_used_before_bytes=total - free_before, device_used_after_bytes=total - free_after,
        memory_note="Separate pass; timing reset snapshot excluded; external CUDA peak not measured",
    )
    return info


def validate_actual_shape(layer, x, case):
    """Finite gradients or cache/forward consistency at the actual B,T/L.

    This supplements (does not replace) the small oracle. Long NSA correctness
    is checked for consistency, not against an independent long FP32 oracle.
    """
    dtype = x.dtype
    if case.mode == "forward_backward":
        layer.train()
        x.requires_grad_()
        y = layer(x)
        if y.shape != x.shape:
            raise NumericalFailure("Wrong layer output shape")
        finite(y, "training output")
        grads = torch.autograd.grad(y, (x, *layer.parameters()), torch.randn_like(y))
        for i, grad in enumerate(grads):
            finite(grad, f"gradient {i}")
        return {"actual_shape": "output and all input/parameter gradients finite"}
    layer.eval()
    with torch.no_grad():
        expected = layer(x)
        prefix = x[:, :case.length]
        y, cache = layer.prefill(prefix, reserve=32)
        prefix_error = compare(y, expected[:, :case.length], "prefill", dtype)
        check_cache(cache, case, case.length)
        errors = []
        if case.mode == "decode":
            for position in range(case.length, x.size(1)):
                y, cache = layer.decode_step(x[:, position:position + 1], cache)
                errors.append(compare(y, expected[:, position:position + 1], "decode", dtype))
                check_cache(cache, case, position + 1)
        return {"prefill_rms": prefix_error, "decode_step_rms": errors,
                "actual_shape": "prefill/decode vs full forward; cache lengths and finiteness"}


def run(case, args, result):
    if not torch.cuda.is_available():
        result.update(status="UNSUPPORTED", error="CUDA unavailable; a Linux NVIDIA GPU is required")
        return
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") != "1":
        raise ValueError("Set FLA_DISABLE_BACKEND_DISPATCH=1 to pin the measured implementation")
    props = torch.cuda.get_device_properties(0)
    result.update(gpu=props.name, gpu_memory_bytes=props.total_memory,
                  gpu_uuid=str(getattr(props, "uuid", "unknown")),
                  environment_id=f"{props.name}:torch-{torch.__version__}:cuda-{torch.version.cuda}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(case.seed)
    layer = build_layer(case)
    result["num_parameters"] = layer.num_parameters
    result["phase"] = "reference_check"
    result["correctness"] = reference_gate(layer, case)
    # Regenerate target inputs independently of oracle length/work.
    torch.manual_seed(case.seed + 1000)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    input_bytes = case.batch * (case.length + (32 if case.mode == "decode" else 0)) * case.width * 2
    if input_bytes > torch.cuda.mem_get_info()[0]:
        result.update(status="OOM_ESTIMATE", error=f"Input tensor alone requires {input_bytes} bytes")
        return
    x = torch.randn(case.batch, case.length + (32 if case.mode == "decode" else 0),
                    case.width, device="cuda", dtype=next(layer.parameters()).dtype)
    result["phase"] = "actual_shape_check"
    result["correctness"].update(validate_actual_shape(layer, x, case))
    with torch.set_grad_enabled(case.mode == "forward_backward"):
        initial_state = None
        if case.mode == "decode":
            result["phase"] = "decode_setup"
            prefilled, initial_state = layer.prefill(x[:, :case.length], reserve=1)
            # A slice would retain all prefix input storage. Decode needs only this token.
            x = x[:, case.length:case.length + 1].clone()
            del prefilled
        result["phase"] = "timing"
        result.update(measure_latency(layer, x, case, args, initial_state))
        result["phase"] = "memory"
        result.update(measure_memory(layer, x, case, initial_state))
    tokens = case.batch * (1 if case.mode == "decode" else case.length)
    result.update(status="OK", phase="complete",
                  throughput_tokens_s=tokens * 1000 / result["latency_p50_ms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="JSON object matching sparse_config.Case")
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--warmup-ms", type=positive_int, default=100)
    parser.add_argument("--repeats", type=positive_int, default=30)
    parser.add_argument("--series", type=positive_int, default=3)
    parser.add_argument("--series-ms", type=positive_int, default=200)
    args = parser.parse_args()
    case = Case(**json.loads(args.case))
    result = initial_record(case)
    started = time.monotonic()
    try:
        run(case, args, result)
    except torch.cuda.OutOfMemoryError as error:
        result.update(status="OOM", error=str(error))
    except (ImportError, NotImplementedError) as error:
        result.update(status="UNSUPPORTED", error=str(error))
    except NumericalFailure as error:
        result.update(status="NUMERICAL_FAIL", error=str(error))
    except Exception as error:
        result.update(status="ERROR", error=f"{type(error).__name__}: {error}")
    if result["status"] != "OK":
        for field in ("latency_p50_ms", "latency_p10_ms", "latency_p90_ms", "throughput_tokens_s"):
            result[field] = None
    result["wall_seconds"] = time.monotonic() - started
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
