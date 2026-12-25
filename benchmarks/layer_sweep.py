"""Run each layer configuration in a fresh process, keeping a resumable JSONL log."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys

from benchmarks.grid import points
from benchmarks.layers import result_row
from benchmarks.measure import environment, positive_int, timing_arguments
from src.models import LAYERS


def run_point(point, timing, timeout):
    """Preserve timeouts and process failures as data alongside successful runs."""
    cmd = [sys.executable, "-m", "benchmarks.layers", "--architecture", point.name,
           "--mode", point.mode, "--batch", str(point.batch), "--length", str(point.length),
           "--heads", str(point.heads)]
    if point.window is not None:
        cmd.extend(["--window", str(point.window)])
    for key, value in timing.items():
        if value is not None:
            cmd.extend(["--" + key, str(value)])
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=timeout)
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        status, message = "TIMEOUT", f"Exceeded {timeout}s"
    except (IndexError, ValueError):
        status, message = "ERROR", f"No JSON result (exit {proc.returncode})"
    row = result_row(point)
    row.update(environment(), status=status, error=message, seed=42, warmup=timing["warmup"],
               repeat_series=timing["series"], repeats=timing["repeats"])
    return row


def previous(path, settings):
    """Skip completed work and repair a torn last write in a matching log."""
    done = {}
    if not path.exists():
        return done
    with path.open("rb+") as stream:
        while line := stream.readline():
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if line.endswith(b"\n") or stream.tell() == len(line):
                    raise
                stream.truncate(stream.tell() - len(line))
                break
            if row["sweep"] != settings:
                raise ValueError(f"Incompatible run in {path}, use a new output file")
            if not line.endswith(b"\n"):
                stream.write(b"\n")
            if row["status"] == "OK":
                done[row["config_id"]] = row
    return done


def main():
    """Run a grid, optionally revisiting unstable points after the first pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/layers.json"))
    parser.add_argument("--architecture", nargs="+", choices=LAYERS, default=list(LAYERS))
    parser.add_argument("--timeout", type=positive_int, default=600)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-unstable", action="store_true")
    timing_arguments(parser)
    args = parser.parse_args()
    if args.resume and not args.output:
        parser.error("--resume requires --output")
    grid = json.loads(args.config.read_text())
    jobs = list(points(grid, args.architecture))
    for point in jobs:
        point.validate()
    if len({point.id for point in jobs}) != len(jobs):
        parser.error("duplicate benchmark configuration")
    if args.dry_run:
        for point in jobs:
            print(point.series, point.id)
        return

    timing = dict(warmup=args.warmup, series=args.series, repeats=args.repeats)
    identity = environment()["environment_id"]
    settings = dict(grid=grid, timing=timing, environment_id=identity, architectures=args.architecture)
    done = previous(args.output, settings) if args.resume else {}
    output = nullcontext(sys.stdout)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output = args.output.open("a" if args.resume else "x")
    with output as stream:
        def record(point, retry):
            row = run_point(point, timing, args.timeout)
            if row["environment_id"] != identity:
                raise RuntimeError("Device or source changed during the sweep")
            row.update(sweep=settings, retry=retry)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            return row

        retry = []
        for point in jobs:
            key = point.id
            row = done.get(key) or record(point, False)
            if args.retry_unstable and not row["retry"] and row.get("stable") is False:
                retry.append(point)
        for point in retry:
            record(point, True)


if __name__ == "__main__":
    main()
