"""Run independent training jobs from the repository root, resuming completed jobs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ARCHS = "full_mha swa linear gla nsa full_gqa full_mqa mla gdn kda mamba flashrnn pararnn".split()
TASKS = ["mqar", "overwrite", "selective_copying"]


def complete(path):
    if not path.exists():
        return False
    try:
        result = json.loads(path.read_text().splitlines()[-1])["test"]
        return (math.isfinite(result["loss"]) and 0 <= result["accuracy"] <= 1
                and result["targets"] > 0)
    except (ValueError, KeyError, TypeError, IndexError):
        return False


def manifest(base):
    paths = sorted(p for p in base.iterdir() if p.suffix in (".pt", ".jsonl"))
    text = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths)
    (base / "SHA256SUMS").write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architectures", nargs="+", choices=ARCHS, default=ARCHS[:5])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--output", type=Path, default=Path("results/recall"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    base = args.output / ("smoke" if args.smoke else "main")
    failures = []
    for seed in args.seeds[:1] if args.smoke else args.seeds:
        for task in args.tasks:
            for arch in args.architectures:
                name = f"{arch}-{task}-{seed}"
                cmd = [sys.executable, "-u", "-m", "training.train", "--architecture", arch,
                       "--task", task, "--width", "1024", "--seed", str(seed)]
                if args.smoke:
                    cmd += ["--epochs", "1", "--train-examples", "64", "--eval-examples", "64"]
                if args.dry_run:
                    print(*cmd)
                    continue
                base.mkdir(parents=True, exist_ok=True)
                final = base / (name + ".jsonl")
                weights = base / (name + ".pt")
                if complete(final) and weights.is_file():
                    continue
                print(time.strftime("%FT%T"), name, flush=True)
                tmp = base / (name + ".partial")
                env = dict(os.environ, FLA_DISABLE_BACKEND_DISPATCH="1",
                           RECALL_SAVE_WEIGHTS=str(weights))
                with tmp.open("w") as out, (base / (name + ".log")).open("w") as log:
                    job = subprocess.run(cmd, stdout=out, stderr=log, env=env)
                if job.returncode or not weights.is_file() or not complete(tmp):
                    failures.append(name)
                    print("FAILED", name, flush=True)
                    if len(failures) == 3:
                        break
                else:
                    tmp.replace(final)
                    print(final.read_text().splitlines()[-1], flush=True)
            if len(failures) >= 3:
                break
        if len(failures) >= 3:
            break
    if failures:
        raise SystemExit(f"Failed jobs: {failures}")


    if not args.dry_run:
        manifest(base)


if __name__ == "__main__":
    main()
