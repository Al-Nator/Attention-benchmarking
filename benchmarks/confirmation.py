"""Independent, fixed-length second run of the unstable RTX cases plus controls."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

from benchmarks.extra_gpu import jobs, measure

COHORT = ("full_gqa", "full_mqa", "mamba")


def plan(original=None):
    """Use the archived selection for a new run, or audited raw inputs for a report."""
    if original is None:
        with Path("results/study/gpu_4090.csv").open() as f:
            original = list(csv.DictReader(f))
    previous = {(r["architecture"], r["mode"], int(r["B"]), int(r["length"])): str(r["stable"])
                for r in original}
    if len(previous) != len(original) or set(previous) != set(jobs()):
        raise ValueError("Original RTX results do not match the grid")
    if not set(previous.values()) <= {"True", "False"}:
        raise ValueError("Unexpected stability label")
    unstable = {job for job, stable in previous.items() if stable == "False"}
    if len(unstable) != 15:
        raise ValueError("Expected 15 unstable results")
    cases = {(name, mode, b, length) for a, mode, b, length in jobs()
             if a == "full_mha" for name in ("full_mha", *COHORT)}
    return {j: j in unstable for j in sorted(unstable | cases, key=lambda x:(x[3],x[0],x[1]))}


def main():
    from benchmarks.measure import git_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, choices=(20, 100), default=20)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    revision = git_commit() or os.environ["STUDY_COMMIT"]
    for job, unstable in plan().items():
        target = args.out / ("{}-{}-b{}-l{}.json".format(*job))
        if target.exists():
            saved = json.loads(target.read_text())
            if saved["warmup"] != args.warmup or saved["commit"] != revision:
                raise ValueError("Choose a fresh directory for a different protocol or revision")
            if saved["status"] == "OK":
                continue
        print(time.strftime("%FT%T"), target.name, flush=True)
        row = measure(job, retry=True, warmup=args.warmup)
        row["original_unstable"] = unstable
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(target)
        if row["status"] != "OK":
            raise RuntimeError((job, row["status"], row.get("error")))
        print("stable", row["stable"], "spread", row["spread"], flush=True)


if __name__ == "__main__":
    main()
