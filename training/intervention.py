"""Exploratory paired MQAR ablation at inference, using frozen checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from training.portable import predict
from training.transfer import paired


def silence_compression(module, inputs, gates):
    # FLA 0.6.0 NSA uses contiguous triples of logits per head (cmp, slc, swa).
    result = gates.clone()
    result[..., ::3] = -torch.inf
    return result


@torch.inference_mode()
def measure(state, use_cuda, n):
    arch = state['settings']['architecture']
    assert state['settings']['task'] == 'mqar'
    lengths = {'nsa': (64, 72, 128, 512), 'swa': (512, 640, 1024)}[arch]
    if use_cuda:
        from training.model import RecallModel
        model = RecallModel(arch, 256, 1024, 2)
        model.load_state_dict(state['model'])
        model.cuda().eval()
    for length in lengths:
        x, y = paired('mqar', length, n)
        predictions = []
        for intervene in (False, True):
            hits = []
            hooks = []
            if use_cuda and intervene:
                for block in model.blocks:
                    layer = block[1].layer
                    if arch == 'nsa':
                        hooks.append(layer.g_proj.register_forward_hook(silence_compression))
                    else:
                        layer.window_size = None
            try:
                for a, b in zip(x.split(16 if use_cuda else 4), y.split(16 if use_cuda else 4)):
                    mask = b != -100
                    if use_cuda:
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            logits = model(a.cuda(), mask.cuda()).cpu()
                    else:
                        logits = predict(state['model'], arch, a, mask, intervene=intervene)
                    if not torch.isfinite(logits).all():
                        raise ValueError('Nonfinite output')
                    hits.append((logits.argmax(-1) == b[mask]).view(-1, 4))
            finally:
                for hook in hooks:
                    hook.remove()
                if use_cuda and arch == 'swa' and intervene:
                    for block in model.blocks:
                        block[1].layer.window_size = 512
            predictions.append(torch.cat(hits))
        original, changed = predictions
        yield dict(architecture=arch, length=length, examples=n, seed=state['settings']['seed'],
                   backend='cuda' if use_cuda else 'cpu',
                   intervention='no_compression' if arch == 'nsa' else 'no_window',
                   accuracy=original.float().mean().item(), ablated=changed.float().mean().item(),
                   gains=(~original & changed).sum().item(), losses=(original & ~changed).sum().item(),
                   per_example_delta=(changed.int()-original.int()).sum(1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path('results/recall-6c7f63c'))
    parser.add_argument('--cuda', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--n', type=int, default=128)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    sums = {v:k for k,v in (line.split() for line in (args.weights/'SHA256SUMS').read_text().splitlines())}
    for arch in ('nsa', 'swa'):
        for seed in range(42, 45):
            path = args.weights/f'{arch}-mqar-{seed}.pt'
            if hashlib.sha256(path.read_bytes()).hexdigest() != sums[path.name]:
                raise ValueError(path)
            state = torch.load(path, weights_only=True, map_location='cpu')
            rows = list(measure(state, args.cuda, args.n))
            dest = args.out/(path.stem+'.json')
            dest.write_text(json.dumps(rows, allow_nan=False)+'\n')
            print(path.stem, [(round(r['accuracy'],3), round(r['ablated'],3)) for r in rows], flush=True)


if __name__ == '__main__':
    main()
