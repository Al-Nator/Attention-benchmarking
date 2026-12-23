"""Run the extra layer comparisons sequentially on a single GPU, with resumable results."""
import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median
import time
import traceback

import torch

ARCHS = ("gdn", "kda", "mla", "full_mha", "full_gqa", "gla")


def jobs():
    cfg = json.loads(Path("configs/extra_layers_quick.json").read_text())
    for length in cfg["lengths"]:
        for name in ARCHS:
            for mode, batches in cfg["modes"].items():
                for batch, limit in batches.items():
                    if length <= limit:
                        yield name, mode, int(batch), length


def spread(samples):
    centers = [median(series) for series in samples]
    return (max(centers) - min(centers)) / median(v for s in samples for v in s)


def measure(job, retry=False, *, warmup=None):
    from benchmarks.layers import benchmark, result_row
    name, mode, batch, length = job
    row = result_row(*job)
    gpu = torch.cuda.get_device_name()
    settings = dict(architecture=name, mode=mode, batch=batch, length=length,
                    seed=42, series=3, repeats=60 if retry else 30, warmup=20 if retry else 10)
    if warmup is not None:
        settings["warmup"] = warmup
    row.update(gpu=gpu, environment_id=f"{gpu}:torch-{torch.__version__}:cuda-{torch.version.cuda}",
               commit=row["commit"] or os.getenv("STUDY_COMMIT"), retry=retry, seed=42,
               warmup=settings["warmup"], repeat_series=3, repeats=settings["repeats"])
    gc.collect()
    torch.cuda.empty_cache()
    try:
        benchmark(argparse.Namespace(**settings), row)
        if row['status'] == 'OK':
            row['spread'] = spread(row['latency_samples_ms'])
            row['stable'] = row['spread'] <= 0.1
    except Exception as exc:
        traceback.print_exc()
        row.update(status="OOM" if isinstance(exc, torch.cuda.OutOfMemoryError) else "ERROR",
                   error=f"{type(exc).__name__}: {exc}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/extra-gpu"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        for j in jobs():
            print(*j)
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    failures = []
    for job in jobs():
        for phase in ("first", "retry"):
            path = args.out / phase / ("{}-{}-b{}-l{}.json".format(*job))
            path.parent.mkdir(exist_ok=True, parents=True)
            row = json.loads(path.read_text()) if path.exists() else {}
            if row.get("status") != "OK":
                print(time.strftime("%FT%T"), phase, *job, flush=True)
                row = measure(job, phase == "retry")
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
                tmp.replace(path)
                print(row["status"], row.get("error"), row.get("latency_p50_ms"), flush=True)
            if row["status"] != "OK":
                failures.append(job)
                if len(failures) >= 3:
                    raise SystemExit(failures)
                break
            if row["stable"]:
                break
    if failures:
        raise SystemExit(failures)


if __name__ == "__main__":
    main()
