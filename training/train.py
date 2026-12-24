"""Train a sequence mixer on one synthetic task and evaluate held-out recall."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.measure import git_commit, positive_int
from src.models import LAYERS
from src.tasks import generate_mqar, generate_overwrite, generate_selective_copying
from training.model import RecallModel

TASKS = {"mqar": generate_mqar, "overwrite": generate_overwrite,
         "selective_copying": generate_selective_copying}


@torch.inference_mode()
def evaluate(model, loader, task):
    model.eval()
    loss_sum = correct = exact = targets = examples = changed = changed_correct = 0
    for tokens, labels in loader:
        tokens, labels = tokens.cuda(), labels.cuda()
        mask = labels != -100
        answers = labels[mask]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens, mask)
        loss_sum += F.cross_entropy(logits, answers, reduction="sum").item()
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


def train(args):
    config = json.loads(args.config.read_text())[args.task]
    torch.manual_seed(args.seed)
    model = RecallModel(args.architecture, config["vocab_size"], args.width, args.depth).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.98))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loaders = []
    for split, count in enumerate((args.train_examples, args.eval_examples, args.eval_examples)):
        data = TASKS[args.task](**config, num_examples=count, seed=args.data_seed + split)
        loaders.append(DataLoader(TensorDataset(*data), batch_size=args.batch, shuffle=split == 0,
                                  generator=torch.Generator().manual_seed(args.data_seed)))
    train_data, validation, test = loaders
    settings = vars(args) | {"config": config, "commit": git_commit() or os.getenv("STUDY_COMMIT"),
                             "gpu": torch.cuda.get_device_name(),
                             "parameters": sum(p.numel() for p in model.parameters())}
    print(json.dumps({"settings": settings}), flush=True)
    best_loss = math.inf
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_data, optimizer)
        schedule.step()
        metrics = evaluate(model, validation, args.task)
        if not math.isfinite(metrics["loss"]):
            raise FloatingPointError("Non-finite validation loss")
        if metrics["loss"] < best_loss:
            best_epoch, best_loss = epoch, metrics["loss"]
            best_weights = {key: value.cpu().clone() for key, value in model.state_dict().items()}
        print(json.dumps(dict(epoch=epoch, train_loss=train_loss, validation=metrics,
                              elapsed_s=perf_counter() - started)), flush=True)
    if target := os.getenv("RECALL_SAVE_WEIGHTS"):
        torch.save({"settings": settings, "epoch": best_epoch, "model": best_weights}, target + ".tmp")
        os.replace(target + ".tmp", target)
    if args.validation_only:
        print(json.dumps(dict(best_epoch=best_epoch, best_loss=best_loss)), flush=True)
        return
    model.load_state_dict(best_weights)
    print(json.dumps(dict(best_epoch=best_epoch, test=evaluate(model, test, args.task))), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=LAYERS, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/tasks.json"))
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
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.data_seed <= 2**32 - 3:
        parser.error("--data-seed must fit three consecutive uint32 seeds")
    train(args)


if __name__ == "__main__":
    main()
