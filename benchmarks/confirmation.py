"""Independent, fixed-length second run of the unstable RTX cases plus controls."""
import argparse
import csv
import json
from pathlib import Path
import time

from benchmarks.extra_gpu import jobs, measure

COHORT = ("full_gqa", "full_mqa", "mamba")


def plan():
    with Path("results/study/gpu_4090.csv").open() as f:
        previous = {(r["architecture"], r["mode"], int(r["B"]), int(r["length"])):r
                    for r in csv.DictReader(f)}
    if set(previous) != set(jobs()):
        raise ValueError("Original RTX results do not match the grid")
    unstable = {job for job, r in previous.items() if r["stable"] == "False"}
    if len(unstable) != 15:
        raise ValueError("Expected 15 unstable results")
    cases = {(name, mode, b, length) for a, mode, b, length in jobs()
             if a == "full_mha" for name in ("full_mha", *COHORT)}
    return {j: j in unstable for j in sorted(unstable | cases, key=lambda x:(x[3],x[0],x[1]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for job, unstable in plan().items():
        target = args.out / ("{}-{}-b{}-l{}.json".format(*job))
        if target.exists() and json.loads(target.read_text())["status"] == "OK":
            continue
        print(time.strftime("%FT%T"), target.name, flush=True)
        row = measure(job, retry=True)  # 20 warmups and 3 x 60 for every case
        row["original_unstable"] = unstable
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(target)
        if row["status"] != "OK":
            raise RuntimeError((job, row["status"], row.get("error")))
        print("stable", row["stable"], "spread", row["spread"], flush=True)


if __name__ == "__main__":
    main()
