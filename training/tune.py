"""Select one MAD learning rate per architecture and task before any test evaluation."""

from copy import copy
import csv
import json
from statistics import mean

import torch

from training.model import RecallModel
from training.sweep import arguments, jobs, run, verify
from training.train import score_test

RATES = (0.0001, 0.0005, 0.001)


def select(args, grid):
    """Average each seed's best validation loss. Break exact ties by smaller LR."""
    losses = {}
    for params, log, _ in jobs(args):
        group = f"{params['architecture']}-{params['task']}"
        if group not in losses:
            losses[group] = {lr: [] for lr in RATES}
        for lr in RATES:
            source = args.root / "lr" / str(lr) / log.relative_to(args.root)
            _, *epochs, end = map(json.loads, source.read_text().splitlines())
            best = epochs[end["best_epoch"] - 1]
            losses[group][lr].append(best["validation"]["loss"])

    chosen = {}
    with (args.root / "metrics/lr.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["architecture", "task", "lr", "mean_validation_loss", "selected"])
        for group, values in losses.items():
            scores = {lr: mean(samples) for lr, samples in values.items()}
            chosen[group] = min(scores, key=scores.get)
            for lr, score in scores.items():
                writer.writerow([*group.split("-"), lr, score, lr == chosen[group]])
    dest = args.root / "selected.json"
    grid.update(lr=chosen, seeds=args.seed or grid["seeds"])
    if dest.exists() and json.loads(dest.read_text()) != grid:
        raise ValueError(f"{dest}: selection changed, use a fresh root")
    dest.write_text(json.dumps(grid, indent=2) + "\n")
    args.config = dest


def publish(args, params, log, weights):
    """Reuse the selected weights and append test metrics only to the final log."""
    source = args.root / "lr" / str(params["lr"])
    candidate = source / log.relative_to(args.root)
    checkpoint = source / weights.relative_to(args.root)
    settings, end = verify(candidate, checkpoint, params, validation_only=True)
    if log.exists():
        if not args.resume:
            raise FileExistsError(log)
        _, tested = verify(log, weights, settings)
        if end["checkpoint_sha256"] != tested["checkpoint_sha256"]:
            raise ValueError(f"{log}: test used different weights")
        return
    print("Test", log.stem, params["lr"], flush=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["settings"] != settings or saved["epoch"] != end["best_epoch"]:
        raise ValueError(f"{checkpoint}: checkpoint metadata mismatch")
    model = RecallModel(params["architecture"], settings["config"]["vocab_size"],
                        params["width"], params["depth"])
    model.load_state_dict(saved["model"])
    weights.parent.mkdir(parents=True, exist_ok=True)
    if not weights.exists():
        weights.hardlink_to(checkpoint)
    if not weights.samefile(checkpoint):
        raise FileExistsError(weights)
    end["test"] = score_test(model.cuda(), settings)
    lines = candidate.read_text().splitlines()
    lines[-1] = json.dumps(end, allow_nan=False)
    tmp = log.with_suffix(".partial")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(log)


def main():
    """Train candidates in separate roots and publish only selected runs."""
    args = arguments(__doc__)
    grid = json.loads(args.config.read_text())
    for lr in RATES:
        candidate = copy(args)
        candidate.root = args.root / "lr" / str(lr)
        run(candidate, candidate_lr=lr)
    if args.dry_run:
        return
    (args.root / "metrics/training").mkdir(parents=True, exist_ok=True)
    select(args, grid)
    for params, log, weights in jobs(args):
        publish(args, params, log, weights)


if __name__ == "__main__":
    main()
