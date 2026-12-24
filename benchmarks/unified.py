"""One physical A100, one protocol, no timing during training or compilation."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import time

from benchmarks.extra_gpu import measure
from benchmarks.measure import git_commit
from training.recall_suite import ARCHS, TASKS, complete, manifest

RNN = ("flashrnn", "pararnn")
MODES = ("forward_backward", "prefill", "decode")


def grid():
    for batch, lengths in [(1, (512, 4096, 16384)), (4, (512, 4096))]:
        for length in lengths:
            for arch in ARCHS:
                for mode in MODES:
                    yield arch, mode, batch, length


def write_json(path, row):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(path)


def timing(root, jobs, identity):
    for job in jobs:
        path = root / "layers" / ("{}-{}-b{}-l{}.json".format(*job))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and json.loads(path.read_text())["status"] == "OK":
            continue
        print(time.strftime("%FT%T"), path.name, flush=True)
        row = measure(job, retry=False, warmup=30)
        row.update(device_uuid=identity["uuid"])
        write_json(path, row)
        print(row["status"], row.get("spread"), row.get("error"), flush=True)
        if row["status"] != "OK":
            raise RuntimeError(path)


def fit(folder):
    import torch
    from training.train import main as train
    from training.recall_report import verify_file

    folder.mkdir(parents=True, exist_ok=True)
    for seed in (42, 43, 44):
        for task in TASKS:
            for arch in RNN:
                path = folder / f"{arch}-{task}-{seed}.jsonl"
                pt = path.with_suffix(".pt")
                if not complete(path) or not pt.is_file():
                    print(time.strftime("%FT%T"), path.name, flush=True)
                    tmp = path.with_suffix(".partial")
                    os.environ["RECALL_SAVE_WEIGHTS"] = str(pt)
                    with tmp.open("w") as stream, contextlib.redirect_stdout(stream):
                        train(["--architecture", arch, "--task", task, "--width", "1024",
                               "--seed", str(seed)])
                    tmp.replace(path)
                row = verify_file(path, arch, task, seed, weights=True, original=False)
                print("test", row["accuracy"], flush=True)
                manifest(folder)
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/reproduction/unified"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stage", choices=("layers", "train", "batch4", "seal"), default="layers")
    args = parser.parse_args()
    jobs = list(grid())
    if args.dry_run:
        print(len(jobs), "layer measurements;", len(RNN)*len(TASKS)*3, "trainings")
        return
    import torch
    import subprocess
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or torch.cuda.device_count() != 1:
        raise RuntimeError("The unified protocol requires exactly one NVIDIA A100")
    uuid = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip()
    identity = dict(gpu=gpu.name, uuid=hashlib.sha256(uuid.encode()).hexdigest()[:16],
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=git_commit() or os.environ["STUDY_COMMIT"])
    meta = root / "manifest.json"
    if meta.exists() and json.loads(meta.read_text()) != identity:
        raise RuntimeError("Refusing to mix different devices or versions")
    write_json(meta, identity)
    if args.stage in ("layers", "batch4"):
        batch = 1 if args.stage == "layers" else 4
        timing(root, [j for j in jobs if j[2] == batch], identity)
    elif args.stage == "train":
        fit(root / "recall/main")
    else:
        files = [meta, root/"checks.txt", root/"packages.txt", root/"recall/main/SHA256SUMS"]
        files.extend(root/"layers"/("{}-{}-b{}-l{}.json".format(*j)) for j in jobs)
        files.extend(root/"transfer-cuda"/f"{a}-{t}-{s}.json"
                     for a in RNN for t in TASKS for s in (42,43,44))
        data = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n"
                       for p in files)
        tmp = root/"sums.tmp"
        tmp.write_text(data)
        tmp.replace(root/"SHA256SUMS")


if __name__ == "__main__":
    main()
