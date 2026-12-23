"""Validate the additional RTX run from its raw samples and the training logs."""
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from benchmarks.extra_gpu import ARCHS, jobs, spread
from training.recall_report import SEEDS, TASKS, verify_file

DEVICE = "NVIDIA GeForce RTX 4090"
REVISION = "d504664a6173ef7a9d497798c4aacf19ea81e732"


def verify_inventory(base):
    """Require the manifest to cover the full layer run, not just a subset of files."""
    manifest = base / "SHA256SUMS"
    expected = {"gpu.txt", "packages.txt"}
    expected.update(str(p.relative_to(base)) for p in (base / "extra-gpu").glob("*/*.json"))
    lines = manifest.read_text().splitlines()
    if len(lines) != len(expected) or {line.split()[1] for line in lines} != expected:
        raise ValueError("Incomplete RTX manifest")
    for line in lines:
        digest, name = line.split()
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)


def validate(record, job, retry):
    arch, mode, batch, length = job
    row = record
    key = (row["architecture"], row["mode"], row["B"], row["L"] if mode == "decode" else row["T"])
    if (key != job or row["retry"] != retry or row["dtype"] != "bf16" or row["seed"] != 42
            or row["d_model"] != 1024 or row["timing_method"] != "cuda_events"):
        raise ValueError(f"Unexpected job metadata for {job}")
    if row["status"] != "OK":
        raise ValueError(f"{job}: {row['status']} {row.get('error')}")
    x = np.asarray(row["latency_samples_ms"])
    if x.shape != (3, 60 if retry else 30) or not np.isfinite(x).all() or x.min() <= 0:
        raise ValueError(f"Invalid times for {job}")
    p = [row[f"latency_p{n}_ms"] for n in (10, 50, 90)]
    if not np.allclose(p, np.quantile(x, [.1, .5, .9]), rtol=2e-6):
        raise ValueError(f"Quantile mismatch for {job}")
    actual = spread(row["latency_samples_ms"])
    if row["stable"] != (actual <= .1) or not abs(row["spread"]-actual) <= 1e-10:
        raise ValueError(f"Incorrect stability label for {job}")
    if mode != "forward_backward":
        if not (0 <= row["check_relative_rms"] <= .02 and
                row["state_allocated_bytes"] >= row["state_logical_bytes"] > 0):
            raise ValueError(f"Invalid cache or precision for {job}")
    tokens = batch if mode == "decode" else length * batch
    if not np.isclose(row["throughput_tokens_s"], tokens * 1e3 / p[1]):
        raise ValueError(f"Throughput mismatch for {job}")


def timings(folder):
    env, rows = set(), []
    for job in jobs():
        filename = "{}-{}-b{}-l{}.json".format(*job)
        for phase in ("first", "retry"):
            row = json.loads((folder/phase/filename).read_text())
            validate(row, job, phase == "retry")
            env.add((row["gpu"], row["environment_id"], row["commit"]))
            if row["stable"]:
                if phase == "first" and (folder/'retry'/filename).exists():
                    raise ValueError(f"Unnecessary retry for {job}")
                break
        fields = ("architecture", "mode", "B", "backend", "gpu", "num_parameters",
                  "latency_p10_ms", "latency_p50_ms", "latency_p90_ms", "throughput_tokens_s",
                  "peak_allocated_bytes", "state_logical_bytes", "state_allocated_bytes",
                  "workspace_bytes", "spread", "stable", "retry")
        rows.append(dict(length=job[-1], **{k: row[k] for k in fields}))
    if env != {(DEVICE, f"{DEVICE}:torch-2.9.1+cu128:cuda-12.8", REVISION)}:
        raise ValueError("Unexpected hardware or software revision in published results")
    if len(list(folder.glob("*/*.json"))) != len(rows) + sum(r["retry"] for r in rows):
        raise ValueError("Unexpected samples outside the measurement plan")
    return rows


def trained(folder, *, weights=False, partial=False, cohort=ARCHS[:3], revision=REVISION):
    runs = []
    for arch in cohort:
        for task in TASKS:
            for seed in SEEDS:
                path = folder / f"{arch}-{task}-{seed}.jsonl"
                if partial and not path.exists():
                    continue
                with path.open() as log:
                    settings = json.loads(next(log))["settings"]
                if (settings["gpu"], settings["commit"]) != (DEVICE, revision) or settings["validation_only"]:
                    raise ValueError(f"Unexpected training settings in {path}")
                run = verify_file(path, arch, task, seed, weights, original=False)
                run.pop('curve')
                runs.append(run)
    return runs


def summary(runs, cohort=ARCHS[:3]):
    rows = []
    for task in TASKS:
        for arch in cohort:
            group = [r for r in runs if r['model']==arch and r['task']==task]
            if group:
                scores = [r["accuracy"] for r in group]
                rows.append(dict(task=task, architecture=arch, n=len(scores),
                                 accuracy=mean(scores), sd=stdev(scores) if len(scores)>1 else None,
                                 exact=mean(r["exact_match"] for r in group),
                                 parameters=group[0]["parameters"]))
    return rows


def verify_hashes(folder, weights=True, cohort=ARCHS[:3]):
    names = {f"{a}-{t}-{s}.{ext}" for a in cohort for t in TASKS for s in SEEDS
             for ext in ("jsonl", "pt")}
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        names.remove(name)
        if weights or name.endswith('.jsonl'):
            if hashlib.sha256((folder/name).read_bytes()).hexdigest() != digest:
                raise ValueError(name)
    if names:
        raise ValueError(f"Missing checksums: {names}")


if __name__ == '__main__':
    base = Path("results/extra-4090")
    verify_inventory(base)
    points = timings(base/'extra-gpu')
    print(len(points), "measured,", sum(r["stable"] for r in points), "stable")
    verify_hashes(base/'recall/main')
    for item in summary(trained(base/'recall/main', weights=True)):
        print(item)
