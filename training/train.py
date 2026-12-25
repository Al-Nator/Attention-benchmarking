"""Train a sequence mixer on one synthetic task and evaluate held-out recall."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.measure import environment, file_hash, git_commit, positive_int
from src.models import TRAINING_LAYERS
from src.tasks import TASKS
from training.model import RecallModel


def baseline(task, x, y, config):
    """Score the last written value or the symbol nearest each expected position."""
    mask = y != -100
    if task == "selective_copying":
        count = config.get("num_tokens_to_copy", 16)
        blanks = x.size(1) - 2 * count - 1
        positions = (x < config["vocab_size"] - 2).nonzero()[:, 1].view(len(x), count)
        j = torch.arange(count)
        # Uniform sampling also permits a gap after the final source token.
        gaps = count + (config.get("layout", "uniform") == "uniform")
        expected = j * gaps + blanks * (j + 1)
        closest = (positions[:, None] * gaps - expected[:, None]).abs().argmin(-1)
        predictions = x.gather(1, positions.gather(1, closest))
        hits = predictions == y[:, -count:]
        exact = hits.all(1)
    else:
        last = x[:, -2:-1]
        if task == "mqar":
            context = 2 * config.get("num_passes", 1) * mask.sum(1, keepdim=True)
            last = x.gather(1, context - 1)
        hits = last == y
        exact = (hits | ~mask).all(1)
    return dict(baseline_accuracy=hits.sum().item() / mask.sum().item(),
                baseline_exact=exact.double().mean().item())


@torch.inference_mode()
def evaluate(model, loader, task):
    """Score only labelled tokens and count whole sequences without any misses."""
    model.eval()
    loss_sum = correct = exact = targets = examples = changed = changed_correct = 0
    for tokens, labels in loader:
        tokens, labels = tokens.cuda(), labels.cuda()
        mask = labels != -100
        answers = labels[mask]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens, mask)
        loss_sum += F.cross_entropy(logits, answers, reduction="sum").item()
        if not math.isfinite(loss_sum):
            raise FloatingPointError("Non-finite evaluation loss")
        misses = torch.zeros_like(mask)
        misses[mask] = logits.argmax(-1) != answers
        correct += answers.numel() - misses.sum().item()
        exact += (~misses.any(dim=1)).sum().item()
        targets += answers.numel()
        examples += len(tokens)
        if task == "overwrite":
            matches = tokens[:, :-1:2] == tokens[:, -1:]
            first = matches.int().argmax(dim=1, keepdim=True)
            stale = tokens[:, 1::2].gather(1, first).flatten() != labels[:, -1]
            changed += stale.sum().item()
            changed_correct += (stale & ~misses[:, -1]).sum().item()
    metrics = dict(loss=loss_sum / targets, accuracy=correct / targets, exact_match=exact / examples,
                   examples=examples, targets=targets)
    if task == "overwrite":
        metrics["changed_examples"] = changed
        metrics["changed_accuracy"] = changed_correct / changed if changed else None
    return metrics


def train_epoch(model, loader, optimizer):
    """Train a full epoch with a token-weighted mean loss."""
    model.train()
    train_sum = train_targets = 0
    for tokens, labels in loader:
        tokens, labels = tokens.cuda(), labels.cuda()
        mask = labels != -100
        answers = labels[mask]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens, mask)
            loss = F.cross_entropy(logits, answers)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        train_sum += loss.item() * answers.numel()
        train_targets += answers.numel()
    return train_sum / train_targets


def score_test(model, settings):
    """Generate the held-out split only after selecting the epoch and learning rate."""
    task, config = settings["task"], settings["config"]
    data = TASKS[task](**config, num_examples=settings["eval_examples"], seed=settings["data_seed"] + 2)
    loader = DataLoader(TensorDataset(*data), batch_size=settings["batch"])
    metrics = evaluate(model, loader, task)
    metrics.update(baseline(task, *data, config))
    return metrics


def train(args):
    """Save the best validation epoch and optionally defer testing for LR selection."""
    config = json.loads(args.config.read_text())[args.task]
    torch.manual_seed(args.seed)
    model = RecallModel(args.architecture, config["vocab_size"], args.width, args.depth).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.98))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loaders = []
    for split, count in enumerate((args.train_examples, args.eval_examples)):
        data = TASKS[args.task](**config, num_examples=count, seed=args.data_seed + split)
        loaders.append(DataLoader(TensorDataset(*data), batch_size=args.batch, shuffle=split == 0,
                                  generator=torch.Generator().manual_seed(args.data_seed)))
    train_data, validation = loaders
    settings = vars(args).copy()
    settings.pop("checkpoint")
    settings.pop("validation_only", None)
    settings.update(environment(), config=config, commit=git_commit(),
                    parameters=sum(p.numel() for p in model.parameters()))
    print(json.dumps({"settings": settings}), flush=True)
    best_loss = math.inf
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_data, optimizer)
        schedule.step()
        metrics = evaluate(model, validation, args.task)
        if metrics["loss"] < best_loss:
            best_epoch, best_loss = epoch, metrics["loss"]
            best_weights = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        print(json.dumps(dict(epoch=epoch, train_loss=train_loss, validation=metrics,
                              elapsed_s=perf_counter() - started)), flush=True)
    result = dict(best_epoch=best_epoch)
    if not args.validation_only:
        model.load_state_dict(best_weights)
        result["test"] = score_test(model, settings)
    if args.checkpoint:
        path = args.checkpoint
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        torch.save(dict(settings=settings, epoch=best_epoch, model=best_weights), tmp)
        tmp.replace(path)
        result["checkpoint_sha256"] = file_hash(path)
    print(json.dumps(result, allow_nan=False), flush=True)


def main():
    """Train one architecture with explicit model and data seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=TRAINING_LAYERS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/tasks.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--width", type=positive_int, default=256)
    parser.add_argument("--depth", type=positive_int, default=2)
    parser.add_argument("--batch", type=positive_int, default=64)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--train-examples", type=positive_int, default=12800)
    parser.add_argument("--eval-examples", type=positive_int, default=1280)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-seed", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.data_seed <= 2**32 - 3:
        parser.error("--data-seed must fit three consecutive uint32 seeds")
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.weight_decay)
            and args.weight_decay >= 0):
        parser.error("Expected a positive learning rate and nonnegative weight decay")
    train(args)


if __name__ == "__main__":
    main()
