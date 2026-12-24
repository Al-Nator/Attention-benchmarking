"""One additional pass over every unstable measurement. Never replace the first pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from benchmarks.extra_gpu import measure
from benchmarks.measure import git_commit
from benchmarks.unified import grid, write_json


def selected(base):
    for job in grid():
        path = base / "layers" / "{}-{}-b{}-l{}.json".format(*job)
        first = json.loads(path.read_text())
        if not first["stable"]:
            yield job, first, path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("results/reproduction/unified"))
    args = parser.parse_args()
    base = args.base
    meta = json.loads((base/"manifest.json").read_text())
    uuid = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip()
    if meta["uuid"] != hashlib.sha256(uuid.encode()).hexdigest()[:16]:
        raise RuntimeError("The A100 has changed")
    if (git_commit() or os.environ["STUDY_COMMIT"]) != meta["commit"]:
        raise RuntimeError("Use the original measurement revision")
    out = base / "repeat"
    out.mkdir(exist_ok=True)
    lines = []
    for job, first, filename in selected(base):
        path = out / filename
        if not path.exists():
            print(filename, flush=True)
            row = measure(job, retry=False, warmup=30)
            row.update(device_uuid=meta["uuid"], independent_repeat=True)
            if row["status"] != "OK" or row["environment_id"] != first["environment_id"]:
                raise RuntimeError((job, row.get("error")))
            write_json(path, row)
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {filename}\n")
    (out/"SHA256SUMS").write_text("".join(lines))
    print("Repeated", len(lines), flush=True)


if __name__ == "__main__":
    main()
