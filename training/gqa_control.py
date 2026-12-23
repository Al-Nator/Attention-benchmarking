"""Paired CPU inference with identical SWA weights and a full GQA mask."""
import argparse
import csv
import hashlib
from pathlib import Path

import torch

from training.portable import predict
from training.recall_report import CONFIG, SEEDS
from training.transfer import TASKS, paired

# At 513, one pair of positions would differ. Use longer inputs for a clearer contrast.
LONG = {'mqar': 1024, 'overwrite': 1025, 'selective_copying': 1024}
N = 64


def inputs(task):
    x, y = TASKS[task](num_examples=1280, seed=102, **CONFIG[task])
    yield 'original', x[:N], y[:N]
    yield 'long', *paired(task, LONG[task], N)


@torch.inference_mode()
def measure(weights, x, y):
    outputs = []
    for arch in ('swa', 'full_gqa'):
        logits = torch.cat([predict(weights, arch, a, b != -100)
                            for a, b in zip(x.split(2), y.split(2))])
        if not logits.isfinite().all():
            raise ValueError(f'Non-finite logits in {arch}')
        outputs.append(logits)
    target = y[y != -100]
    a, b = [v.argmax(-1) for v in outputs]
    return dict(targets=len(target), swa_correct=int((a == target).sum()),
                gqa_correct=int((b == target).sum()), changed=int((a != b).sum()),
                max_abs=float((outputs[0] - outputs[1]).abs().max()))


def run(weights, out):
    torch.set_num_threads(4)
    hashes = {p: h for h, p in (line.split() for line in
              (weights / 'SHA256SUMS').read_text().splitlines())}
    rows = []
    for task in LONG:
        samples = list(inputs(task))
        for seed in SEEDS:
            path = weights / f'swa-{task}-{seed}.pt'
            if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
                raise ValueError(path)
            state = torch.load(path, weights_only=True, map_location='cpu')
            cfg = state['settings']
            if (cfg['architecture'], cfg['task'], cfg['seed'], cfg['config']) != (
                    'swa', task, seed, CONFIG[task]):
                raise ValueError(path)
            for split, x, y in samples:
                result = measure(state['model'], x, y)
                print(task, seed, split, result, flush=True)
                rows.append(dict(task=task, seed=seed, split=split, length=x.shape[1],
                                 examples=len(x), **result, sha256=hashes[path.name],
                                 torch=str(torch.__version__)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path('results/recall-6c7f63c'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.weights, args.out)
