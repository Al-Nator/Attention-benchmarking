"""Re-evaluate saved weights, with paired stress tests and an in-distribution control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from src.tasks import generate_mqar, generate_overwrite, generate_selective_copying
from training.portable import predict

TASKS = {'mqar': generate_mqar, 'overwrite': generate_overwrite,
         'selective_copying': generate_selective_copying}
LENGTHS = {'mqar': (64, 128, 192, 512, 1024), 'overwrite': (65, 129, 257, 513, 1025),
           'selective_copying': (256, 512, 1024, 2048)}


def paired(task, length, n, seed=103):
    """Fixed labels across lengths. Different distribution from the original test."""
    rng = np.random.default_rng(seed)
    y = torch.full((n, length), -100, dtype=torch.long)
    if task == 'mqar':
        # No accidental active key in distractors. Four queries in the last eight slots.
        x = torch.zeros_like(y)
        for i in range(n):
            keys = rng.choice(np.arange(1, 128), 4, replace=False)
            values = rng.choice(np.arange(128, 256), 4, replace=False)
            order = rng.permutation(4)
            x[i, :8:2], x[i, 1:8:2] = torch.from_numpy(keys), torch.from_numpy(values)
            x[i, -8::2], y[i, -8::2] = torch.from_numpy(keys[order]), torch.from_numpy(values[order])
            noise = np.random.default_rng(seed+10000+i)
            filler = noise.choice(np.setdiff1d(np.arange(256), keys), length)
            x[i] = torch.where(x[i] == 0, torch.from_numpy(filler), x[i])
    elif task == 'overwrite':
        # Force two distinct writes of a key, then keep that key out of the suffix.
        x = torch.empty_like(y)
        key = rng.integers(8, size=n)
        answer = rng.integers(8, 128, size=n)
        stale = 8 + (answer-8+rng.integers(1, 120, size=n)) % 120
        noise = np.random.default_rng(seed+1)
        x[:, :-1:2] = torch.from_numpy((noise.integers(1, 8, size=(n, length//2))+key[:, None]) % 8)
        x[:, 1::2] = torch.from_numpy(noise.integers(8, 128, size=(n, length//2)))
        x[:, 0] = x[:, 2] = x[:, -1] = torch.from_numpy(key)
        x[:, 1] = torch.from_numpy(stale)
        x[:, 3] = y[:, -1] = torch.from_numpy(answer)
    else:
        x = torch.full_like(y, 14)
        x[:, -17] = 15
        y[:, -16:] = torch.from_numpy(rng.integers(14, size=(n, 16)))
        # Grow the gaps proportionally, preserving both the content and its order.
        for i in range(n):
            idx = np.sort(rng.choice(239, 16, replace=False))
            x[i, idx*(length-18)//238] = y[i, -16:]
    return x, y


def logical_bytes(arch, length):
    """Per sequence, two layers, BF16 KV, FP32 recurrent matrices and BF16 KLA z."""
    if arch in ('flashrnn', 'pararnn'):
        # Two BF16 LSTM states or one FP32 GRU state per block.
        return 2 * 1024 * 4
    if arch == 'mamba':
        return 2 * (2 * 1024) * (4 + 16) * 2
    if arch in ('gdn', 'kda'):
        # FP32 delta matrix plus three BF16 short convolution buffers, width 4.
        return 2 * (16 * 64 * 64 * 4 + 3 * 1024 * 4 * 2)
    if arch == 'mla':
        return 2 * length * (512 + 64) * 2
    if arch in ('linear', 'gla'):
        return 2 * (16 * 64 * 64 * 4 + (16 * 64 * 2 if arch == 'linear' else 0))
    heads = {'swa': 4, 'nsa': 1, 'full_mha': 16, 'full_gqa': 4, 'full_mqa': 1}[arch]
    retained = min(length, 512) if arch == 'swa' else length
    return 2 * retained * heads * 64 * 2 * 2


@torch.inference_mode()
def evaluate(state, args):
    settings = state['settings']
    task, arch, seed = [settings[k] for k in ('task','architecture','seed')]
    if (settings['width'], settings['depth']) != (1024, 2):
        raise ValueError('Expected the 1024 x 2 recall study')
    if args.backend == 'cuda':
        from training.model import RecallModel
        model = RecallModel(arch, settings['config']['vocab_size'], 1024, 2)
        model.load_state_dict(state['model'])
        model.cuda().eval()
    for length in (None, *LENGTHS[task]):
        if length and arch == 'nsa' and args.backend == 'cpu' and length > 1024:
            continue
        if length is None:
            x, y = TASKS[task](num_examples=1280, seed=102, **settings['config'])
            x, y = x[:args.n], y[:args.n]
        else:
            x, y = paired(task, length, args.n)
        n, size = x.shape
        def predict_batches(batch):
            correct = []
            invalid = 0
            for a, b in zip(x.split(batch), y.split(batch)):
                mask = b != -100
                if args.backend == 'cuda':
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(a.cuda(), mask.cuda()).cpu()
                else:
                    logits = predict(state['model'], arch, a, mask)
                invalid += (~torch.isfinite(logits).view(len(a), -1).all(1)).sum().item()
                correct.append((logits.argmax(-1) == b[mask]).view(len(a), -1))
            return torch.cat(correct), invalid

        ok, invalid = predict_batches(args.batch)
        diagnostic = {}
        if invalid:
            if arch != "pararnn" or length is None or args.backend != "cuda":
                raise ValueError('nonfinite logits')
            # Keep failures explicit. Re-evaluate the entire stress condition with
            # the same tensors and Apple's sequential GRU, never patch individual answers.
            from pararnn.rnn_cell.rnn_cell_application import RNNCellApplicationMode as Mode
            for block in model.blocks:
                block[1].cell.mode = Mode.SEQUENTIAL
            try:
                ok, bad = predict_batches(256)
                if bad:
                    raise ValueError("nonfinite sequential GRU")
            finally:
                for block in model.blocks:
                    block[1].cell.mode = Mode.PARALLEL_FUSED
            diagnostic = dict(parallel_invalid_examples=invalid, evaluation="sequential",
                              sequential_batch=256)
            print("GRU sequential control", task, seed, length, invalid, flush=True)
        yield dict(architecture=arch, task=task, seed=seed, epoch=state['epoch'],
                   condition='paired' if length else 'original', length=size,
                   examples=n, targets=ok.numel(), accuracy=ok.float().mean().item(),
                   exact=ok.all(1).float().mean().item(), position=ok.float().mean(0).tolist(),
                   parameters=settings['parameters'], logical_bytes=logical_bytes(arch,size),
                   backend=args.backend, torch=str(torch.__version__), **diagnostic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,default=Path('results/recall-6c7f63c'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--backend',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--n',type=int,default=64)
    parser.add_argument('--batch',type=int,default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--rnn', action='store_true', help='Use the 18 nonlinear RNN checkpoints')
    group.add_argument('--extra', action='store_true', help='Use the 27 GDN, KDA and MLA CUDA checkpoints')
    group.add_argument('--extension', action='store_true', help='Use the 27 GQA, MQA and Mamba CUDA checkpoints')
    args = parser.parse_args()
    if not 1 <= args.n <= 1280 or args.batch < 1:
        parser.error('n must be 1..1280 and batch must be positive')
    torch.set_num_threads(4)
    args.out.mkdir(parents=True,exist_ok=True)
    sums = {v:k for k,v in (line.split() for line in (args.weights/'SHA256SUMS').read_text().splitlines())}
    files = sorted(args.weights.glob('*.pt'), key=lambda p:p.stem.split('-')[::-1])
    if args.extra or args.extension or args.rnn:
        cohort = ('gdn', 'kda', 'mla') if args.extra else ('full_gqa', 'full_mqa', 'mamba')
        if args.rnn:
            cohort = ('flashrnn', 'pararnn')
        expected = {f'{a}-{t}-{s}' for a in cohort for t in TASKS for s in (42,43,44)}
        if args.backend != 'cuda' or {p.stem for p in files} != expected:
            parser.error(f'Expected CUDA and all {len(expected)} checkpoints')
    elif len(files) != 45:
        raise ValueError('Expected all 45 checkpoints')
    for f in files:
        dest = args.out/(f.stem+'.json')
        if hashlib.sha256(f.read_bytes()).hexdigest()!=sums[f.name]:
            raise ValueError(f'Bad checksum {f}')
        if dest.exists():
            old = json.loads(dest.read_text())
            if old[0]['examples'] != args.n or old[0]['backend'] != args.backend:
                raise ValueError('Use a new output directory')
            continue
        state = torch.load(f,weights_only=True,map_location='cpu')
        rows = list(evaluate(state,args))
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')
        tmp.replace(dest)
        print(f.stem, [round(r['accuracy'],3) for r in rows],flush=True)


if __name__ == '__main__':
    main()
