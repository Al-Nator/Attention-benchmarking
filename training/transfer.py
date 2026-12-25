"""Evaluate saved mixers on controlled length and placement shifts without retraining."""

import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.measure import environment
from src.tasks import TASKS
from training.model import RecallModel
from training.sweep import arguments, jobs, verify
from training.train import baseline, evaluate


def distant_queries(x, y, length, config, seed):
    """Move the same MQAR queries to the tail without resizing the vocabulary."""
    n = len(x)
    pairs = config.get("num_kv_pairs", 8)
    context = 2 * pairs * config.get("num_passes", 1)
    if length < context + 2 * pairs or length % 2:
        raise ValueError("MQAR needs an even length with room for all pairs and queries")
    inputs = torch.zeros(n, length, dtype=torch.long)
    labels = torch.full_like(inputs, -100)
    if config.get("random_non_queries", True):
        rng = np.random.default_rng(seed)
        vocab = np.arange(config["vocab_size"])
        for i in range(n):
            noise = np.setdiff1d(vocab, x[i, :context:2].numpy())
            inputs[i] = torch.from_numpy(rng.choice(noise, length))
    inputs[:, :context] = x[:, :context]
    start = length - 2 * pairs
    inputs[:, start::2] = x[y != -100].view(n, pairs)
    labels[:, start::2] = y[y != -100].view(n, pairs)
    return inputs, labels


def paired_writes(n, length, config, seed):
    """Pairs differ only at position 3, the last write of the queried key."""
    vocab = config["vocab_size"]
    keys = config.get("num_keys", vocab // 2)
    if n % 2 or length < 7 or length % 2 == 0 or keys < 2 or vocab - keys < 3:
        raise ValueError("Paired writes need even N, odd L >= 7, >=2 keys and >=3 values")
    rng = torch.Generator().manual_seed(seed)
    half = n // 2
    key = torch.randint(keys, (half, 1), generator=rng)
    values = torch.rand(half, vocab - keys, generator=rng).topk(3).indices + keys
    # Draw time first so extending a sequence preserves its distractor prefix.
    shape = (length // 2, half)
    others = torch.randint(1, keys, shape, generator=rng).T
    rng.manual_seed(seed + 1)
    noise = torch.randint(keys, vocab, shape, generator=rng).T
    x = torch.empty(half, length, dtype=torch.long)
    x[:, :-1:2] = (key + others) % keys
    x[:, 1::2] = noise
    x[:, :4:2] = key
    x[:, 1] = values[:, 0]
    x[:, -1:] = key
    x = x.repeat_interleave(2, dim=0)
    x[:, 3] = values[:, 1:].reshape(-1)
    y = torch.full_like(x, -100)
    y[:, -1] = x[:, 3]
    return x, y


def cases(task, config, n, seed, lengths, eval_pairs=()):
    """Vary MQAR load separately from distance. Use paired content for both copy layouts."""
    if task == "mqar":
        sizes = config.get("num_kv_pairs", 8)
        base = min(sizes) if isinstance(sizes, list) else sizes
        config = dict(config, num_kv_pairs=base)
        x, y = TASKS[task](num_examples=n, seed=seed, **config)
        for pairs in eval_pairs:
            params = dict(config, num_kv_pairs=pairs)
            data = (x, y) if pairs == base else TASKS[task](num_examples=n, seed=seed, **params)
            yield "capacity", data

    for length in dict.fromkeys([config["seq_len"], *lengths]):
        if task == "mqar":
            yield "tail", distant_queries(x, y, length, config, seed + 1)
        elif task == "overwrite":
            yield "paired", paired_writes(n, length, config, seed)
        else:
            for layout in ("uniform", "mad"):
                params = dict(config, seq_len=length, layout=layout)
                yield layout, TASKS[task](num_examples=n, seed=seed, **params)


def main():
    """Re-evaluate the exact selected checkpoints on independent, shared examples."""
    args = arguments(__doc__, transfer=True)
    grid = json.loads(args.config.read_text())
    lengths = grid["eval_lengths"]
    tasks = json.loads(args.tasks_config.read_text())
    identity = None if args.dry_run else environment()["environment_id"]
    for params, log, weights in jobs(args):
        task = params["task"]
        config = tasks[task]
        pairs = grid.get("eval_pairs", []) if task == "mqar" else []
        if len(pairs) != len(set(pairs)):
            raise ValueError("eval_pairs must contain distinct pair counts")
        no_window = task == "mqar" and params["architecture"] == "swa"
        if args.dry_run:
            print(weights, config["seq_len"], *lengths[task], *[f"K={k}" for k in pairs],
                  *(["tail_no_window"] if no_window else []))
            continue
        trained, end = verify(log, weights, dict(params, config=config))
        dest = args.root / "metrics" / "transfer" / log.with_suffix(".json").name
        seed = (params["data_seed"] + 3) % 2**32
        settings = dict(params, config=config, transfer_seed=seed, eval_batch=args.batch,
                        lengths=lengths[task], eval_pairs=pairs, environment_id=identity,
                        checkpoint_sha256=end["checkpoint_sha256"])
        if dest.exists():
            saved = json.loads(dest.read_text())
            expected = len({config["seq_len"], *lengths[task]})
            if task == "selective_copying" or no_window:
                expected *= 2
            expected += len(pairs)
            if not args.resume or saved["settings"] != settings or len(saved["rows"]) != expected:
                raise ValueError(f"{dest}: use --resume with identical inputs or a new run")
            continue
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        if checkpoint["settings"] != trained or checkpoint["epoch"] != end["best_epoch"]:
            raise ValueError(f"{weights}: checkpoint and training log disagree")
        model = RecallModel(params["architecture"], config["vocab_size"],
                            params["width"], params["depth"])
        model.load_state_dict(checkpoint["model"])
        model.cuda()
        # SWA and GQA share the same projections. Only the attention mask changes.
        full = None
        if no_window:
            full = RecallModel("full_gqa", config["vocab_size"], params["width"], params["depth"])
            full.load_state_dict(checkpoint["model"])
            full.cuda()
        del checkpoint
        rows = []
        data = cases(task, config, params["eval_examples"], seed, lengths[task], pairs)
        for condition, (x, y) in data:
            loader = DataLoader(TensorDataset(x, y), batch_size=args.batch)
            row = dict(condition=condition, length=x.size(1))
            if task == "mqar":
                row["num_kv_pairs"] = (y[0] != -100).sum().item()
            options = dict(config, layout=condition) if task == "selective_copying" else config
            row.update(baseline(task, x, y, options))
            row.update(evaluate(model, loader, task))
            rows.append(row)
            if no_window and condition == "tail":
                control = dict(row, condition="tail_no_window")
                control.update(evaluate(full, loader, task))
                rows.append(control)
        del model, full
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        tmp.write_text(json.dumps(dict(settings=settings, rows=rows), allow_nan=False) + "\n")
        tmp.replace(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
