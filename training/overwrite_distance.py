"""Evaluate the frozen Overwrite models on a fixed-length, paired memory test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.tasks import generate_overwrite
from training.portable import predict
from training.recall_report import CONFIG, MODELS, SEEDS

GAPS = (0, 1, 3, 7, 15)
PAIRS = 512
DATA_SEED = 7104


def paired_inputs(n=PAIRS, seed=DATA_SEED):
    """Move the update through the same stream of 30 distractor writes in every row."""
    rng = np.random.default_rng(seed)
    key = rng.integers(8, size=n)
    answer = rng.integers(8, 128, size=n)
    stale = 8 + (answer - 8 + rng.integers(1, 120, size=n)) % 120
    other_keys = (key[:, None] + rng.integers(1, 8, size=(n, 30))) % 8
    # Prevent an unrelated write from coincidentally providing the answer or stale value.
    values = rng.integers(8, 126, size=(n, 30))
    values += values >= np.minimum(stale, answer)[:, None]
    values += values >= np.maximum(stale, answer)[:, None]
    stream = np.stack((other_keys, values), axis=2)
    old = np.stack((key, stale), axis=1)[:, None, :]
    update = np.stack((key, answer), axis=1)[:, None, :]
    for gap in GAPS:
        p = 30 - gap
        pairs = np.concatenate((old, stream[:, :p], update, stream[:, p:]), axis=1)
        x = np.column_stack((pairs.reshape(n, 64), key))
        yield str(gap), torch.from_numpy(x), torch.from_numpy(answer)


def original():
    x, y = generate_overwrite(num_examples=1280, seed=102, **CONFIG["overwrite"])
    return x, y[:, -1]


def fingerprint(x):
    return hashlib.sha256(x.numpy().astype('<i8').tobytes()).hexdigest()


@torch.inference_mode()
def run(weights, out):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {name: h for h, name in (line.split() for line in
              (weights / 'SHA256SUMS').read_text().splitlines())}
    cases = [('original', *original()), *paired_inputs()]
    checksums = []
    for arch in MODELS:
        for seed in SEEDS:
            name = f'{arch}-overwrite-{seed}'
            path = weights / (name + '.pt')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != hashes[path.name]:
                raise ValueError(f'Checkpoint checksum mismatch: {path}')
            state = torch.load(path, map_location='cpu', weights_only=True)
            meta = state['settings']
            if (meta['architecture'], meta['task'], meta['seed'], meta['config']) != (
                    arch, 'overwrite', seed, CONFIG['overwrite']):
                raise ValueError(f'Unexpected checkpoint: {path}')
            result = dict(arch=arch, seed=seed, epoch=state['epoch'], sha256=digest,
                          backend='cpu-fp32', torch=str(torch.__version__), cases={})
            for label, inputs, _ in cases:
                blocks = []
                for block in inputs.split(16):
                    mask = torch.zeros_like(block, dtype=torch.bool)
                    mask[:, -1] = True
                    logits = predict(state['model'], arch, block, mask)
                    if not torch.isfinite(logits).all():
                        raise ValueError(f'Nonfinite logits: {name}')
                    blocks.extend(logits.argmax(-1).tolist())
                result['cases'][label] = dict(input_sha256=fingerprint(inputs), predictions=blocks)
            target = out / (name + '.json')
            temp = target.with_suffix('.tmp')
            temp.write_text(json.dumps(result, allow_nan=False) + '\n')
            temp.replace(target)
            checksums.append(f'{hashlib.sha256(target.read_bytes()).hexdigest()}  {target.name}\n')
            print(name, flush=True)
    (out / 'SHA256SUMS').write_text(''.join(checksums))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path('results/recall-6c7f63c'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.weights, args.out)
