"""Train each architecture, task and seed in a fresh process with a private log."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.measure import environment, file_hash, positive_int
from src.models import LAYERS, TRAINING_LAYERS
from src.tasks import TASKS


def arguments(description, *, transfer=False):
    """Use the same job selection for training and held-out length evaluation."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/training.json"))
    parser.add_argument("--tasks-config", type=Path, default=Path("configs/tasks.json"))
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--architecture", nargs="+", choices=TRAINING_LAYERS)
    parser.add_argument("--task", nargs="+", choices=TASKS)
    parser.add_argument("--seed", nargs="+", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    if transfer:
        parser.add_argument("--batch", type=positive_int, default=16)
    return parser.parse_args()


def jobs(args, *, lr=None):
    """Yield the expected settings and output paths, excluding transfer-only options."""
    config = json.loads(args.config.read_text())
    tasks = json.loads(args.tasks_config.read_text())
    seeds = args.seed or config["seeds"]
    controls = config.pop("controls", {})
    params = {k: v for k, v in config.items() if k not in ("seeds", "eval_lengths", "eval_pairs")}
    for arch in args.architecture or [*LAYERS, *controls]:
        for task in args.task or tasks:
            if arch in controls and task not in controls[arch]:
                continue
            if lr is not None:
                params["lr"] = lr
            elif isinstance(config["lr"], dict):
                params["lr"] = config["lr"][f"{arch}-{task}"]
            for seed in seeds:
                name = f"{arch}-{task}-{seed}"
                log = args.root / "metrics" / "training" / f"{name}.jsonl"
                weights = args.root / "checkpoints" / f"{name}.pt"
                yield dict(params, architecture=arch, task=task, seed=seed), log, weights


def verify(log, weights, expected, *, validation_only=False):
    """Bind the final test record to the exact settings and checkpoint on disk."""
    start, *epochs, end = map(json.loads, log.read_text().splitlines())
    settings = start["settings"]
    if any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{log}: incompatible training settings, use a fresh --root")
    if [e["epoch"] for e in epochs] != list(range(1, settings["epochs"] + 1)):
        raise ValueError(f"{log}: incomplete training")
    if ("test" in end) == validation_only:
        raise ValueError(f"{log}: unexpected evaluation stage")
    if min(epochs, key=lambda e: e["validation"]["loss"])["epoch"] != end["best_epoch"]:
        raise ValueError(f"{log}: incorrect selection epoch")
    if file_hash(weights) != end["checkpoint_sha256"]:
        raise ValueError(f"{weights}: checkpoint does not match the training log")
    return settings, end


def run(args, *, candidate_lr=None):
    """Publish a run only after the process, log and saved weights agree."""
    tasks = json.loads(args.tasks_config.read_text())
    identity = None if args.dry_run else environment()["environment_id"]
    validation_only = candidate_lr is not None
    for params, log, weights in jobs(args, lr=candidate_lr):
        cmd = [sys.executable, "-m", "training.train", "--config", str(args.tasks_config),
               "--checkpoint", str(weights)]
        for key, value in params.items():
            cmd.extend(["--" + key.replace("_", "-"), str(value)])
        if validation_only:
            cmd.append("--validation-only")
        if args.dry_run:
            print(*cmd)
            continue
        expected = dict(params, config=tasks[params["task"]], environment_id=identity)
        if not args.resume and (log.exists() or weights.exists()):
            raise FileExistsError(f"{log.stem}: use --resume or a fresh --root")
        if log.exists():
            verify(log, weights, expected, validation_only=validation_only)
            continue
        print(log.stem, flush=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        tmp = log.with_suffix(".partial")
        with tmp.open("w") as stream:
            subprocess.run(cmd, stdout=stream, check=True)
        verify(tmp, weights, expected, validation_only=validation_only)
        tmp.replace(log)


if __name__ == "__main__":
    run(arguments(__doc__))
