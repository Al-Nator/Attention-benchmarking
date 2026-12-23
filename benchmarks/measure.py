"""Measurement helpers shared by kernel and layer benchmarks."""

import argparse
import subprocess
from statistics import median
from time import perf_counter

import torch


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def measure(call, warmup, series, repeats, prepare=None):
    for _ in range(warmup):
        if prepare:
            prepare()
        call()
    torch.cuda.synchronize()

    wall_ms = []
    samples = []
    for _ in range(series):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
        for start, end in zip(starts, ends):
            if prepare:
                prepare()
                torch.cuda.synchronize()
                wall_start = perf_counter()
            start.record()
            call()
            end.record()
            if prepare:
                end.synchronize()
                wall_ms.append((perf_counter() - wall_start) * 1000)
        torch.cuda.synchronize()
        samples.append([start.elapsed_time(end) for start, end in zip(starts, ends)])

    if prepare:
        prepare()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # Release temporary prefill buffers before measuring decode.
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
        **({"wall_latency_p50_ms": median(wall_ms)} if wall_ms else {}),
        "latency_p10_ms": p10, "latency_p50_ms": p50, "latency_p90_ms": p90,
        "latency_samples_ms": samples,
        "allocated_before_bytes": allocated_before,
        "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
        "incremental_peak_bytes": allocated - allocated_before,
        "device_used_before_bytes": total - free_before,
        "device_used_after_bytes": total - free_after,
    }


def git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=False, text=True
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None
