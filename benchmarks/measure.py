"""Measurement helpers shared by layer benchmarks."""

import argparse
import hashlib
import json
import math
import os
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter

import torch


def positive_int(value):
    """Parse a positive CLI count."""
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def timing_arguments(parser):
    """Use adaptive series by default, with an exact count for quick or fixed runs."""
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--series", type=positive_int, default=3)
    parser.add_argument("--repeats", type=positive_int, help="fixed calls per series (auto: ~200 ms)")


def event_pairs(count):
    """Initialize lazy CUDA events before timing, then reuse them across series."""
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(count)]
    for start, end in pairs:
        start.record()
        end.record()
    torch.cuda.synchronize()
    return pairs


def time_series(call, pairs, prepare):
    """Time individual calls on the current stream, excluding cache restoration."""
    wall_ms = []
    for start, end in pairs:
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
    samples = [start.elapsed_time(end) for start, end in pairs]
    if not all(math.isfinite(t) and t > 0 for t in samples):
        raise RuntimeError("Invalid CUDA event timings")
    return samples, wall_ms


def calibrate(call, prepare):
    """Estimate a 200 ms series after a short pilot and up to 100 ms of extra warmup."""
    count = 5
    for attempt in range(2):
        pairs = event_pairs(count)
        started = perf_counter()
        times, _ = time_series(call, pairs, prepare)
        wall_ms = (perf_counter() - started) * 1000
        if attempt or wall_ms >= 100:
            break
        count = min(10_000, max(5, math.ceil((100 - wall_ms) * count / wall_ms)))

    target = max(30, math.ceil(200 / median(times)))
    # A long prefill per decode can cost much more than the measured step.
    limit = 20_000
    if prepare:
        limit = min(limit, max(30, int(2000 * count / wall_ms)))
    return min(target, limit), target > limit


def measure(call, warmup, series, repeats=None, prepare=None):
    """Calibrate once per shape, then measure latency and peak memory separately."""
    for _ in range(warmup):
        if prepare:
            prepare()
        call()
    torch.cuda.synchronize()

    requested = repeats
    repeats, capped = calibrate(call, prepare) if repeats is None else (repeats, False)

    pairs = event_pairs(repeats)
    wall_ms, samples = [], []
    for _ in range(series):
        times, wall = time_series(call, pairs, prepare)
        samples.append(times)
        wall_ms.extend(wall)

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

    all_samples = torch.tensor(samples, device="cpu", dtype=torch.float64).flatten()
    p10, p50, p90 = torch.quantile(all_samples, all_samples.new_tensor([0.1, 0.5, 0.9])).tolist()
    centers = [median(group) for group in samples]
    spread = (max(centers) - min(centers)) / p50
    return {
        **({"wall_latency_p50_ms": median(wall_ms)} if wall_ms else {}),
        "latency_p10_ms": p10, "latency_p50_ms": p50, "latency_p90_ms": p90,
        "latency_samples_ms": samples, "series_ms": [sum(group) for group in samples],
        "requested_repeats": requested, "repeats": repeats, "repeat_cap_hit": capped,
        "spread": spread, "stable": spread <= 0.1 if series >= 3 else None,
        "allocated_before_bytes": allocated_before,
        "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
        "incremental_peak_bytes": allocated - allocated_before,
        "device_used_before_bytes": total - free_before,
        "device_used_after_bytes": total - free_after,
    }


def git_commit():
    """Identify a checkout when Git metadata is available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, check=False, text=True
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def file_hash(path):
    """Hash a checkpoint without reading all its tensors into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment():
    """Identify the device, runtime and actual source, including uncommitted changes."""
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    packages = {}
    for name in ("torch", "triton", "numpy", "flash-attn", "flash-linear-attention",
                 "flashinfer-python", "transformers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    source = hashlib.sha256()
    for folder in ("src", "benchmarks", "training"):
        for path in sorted(Path(folder).rglob("*.py")):
            source.update(str(path).encode())
            source.update(path.read_bytes())
    info = dict(gpu=gpu.name if gpu else None, cuda=torch.version.cuda, packages=packages,
                source=source.hexdigest(), dispatch=os.getenv("FLA_DISABLE_BACKEND_DISPATCH"))
    identity = str(getattr(gpu, "uuid", "")) + json.dumps(info, sort_keys=True)
    return dict(info, environment_id=hashlib.sha256(identity.encode()).hexdigest()[:20])
