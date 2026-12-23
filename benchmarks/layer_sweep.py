"""Run each A/F configuration in a separate process, writing JSONL to stdout."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.layers import result_row
from benchmarks.measure import positive_int
from src.models import LAYERS


def run_point(name, mode, batch, length, timeout):
    cmd = [sys.executable, "-m", "benchmarks.layers", "--architecture", name,
           "--mode", mode, "--batch", str(batch), "--length", str(length)]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=timeout)
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        status, message = "TIMEOUT", f"Exceeded {timeout}s"
    except (IndexError, ValueError):
        status, message = "ERROR", f"No JSON result (exit {proc.returncode})"
    row = result_row(name, mode, batch, length)
    row.update(status=status, error=message)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/layers.json"))
    parser.add_argument("--architecture", nargs="+", choices=LAYERS, default=list(LAYERS))
    parser.add_argument("--timeout", type=positive_int, default=600)
    args = parser.parse_args()
    grid = json.loads(args.config.read_text())
    for name in args.architecture:
        for mode, batches in grid["modes"].items():
            for batch, limit in batches.items():
                for length in grid["lengths"]:
                    if length <= limit:
                        row = run_point(name, mode, int(batch), length, args.timeout)
                        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
