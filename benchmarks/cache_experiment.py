"""Matched, interleaved full-layer decode chains, with and without KV reallocation."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch

from benchmarks.sparse_checks import cache_metrics, compare
from src.reserved_cache import ReservedCache


@torch.inference_mode()
def measure(batch, length, steps=128, trials=9):
    from src.models import build
    torch.manual_seed(42)
    model = build('full_mha').eval()
    x = torch.randn(batch, length + steps, 1024, device='cuda', dtype=torch.bfloat16)
    expected = model(x)[:, length:].clone()
    prefix = x[:, :length]
    tokens = x[:, length:].split(1, dim=1)
    names = ['fla', 'copy', 'triton']
    data = {n: dict(prefill_ms=[], step_ms=[], total_ms=[], peak_bytes=[]) for n in names}
    for trial in range(trials + 1):
        order = names[trial % 3:] + names[:trial % 3]
        for name in order:
            row = data[name]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            if name == 'fla':
                out, state = model.prefill(prefix, reserve=steps)
            else:
                out, state = model.decode_step(prefix, ReservedCache(steps, name))
            del out
            torch.cuda.synchronize()
            prefilled = time.perf_counter()
            outputs = []
            for token in tokens:
                y, state = model.decode_step(token, state)
                outputs.append(y)
            torch.cuda.synchronize()
            finished = time.perf_counter()
            peak = torch.cuda.max_memory_allocated() - before
            if trial:
                row['prefill_ms'].append(1000 * (prefilled - start))
                row['step_ms'].append(1000 * (finished - prefilled) / steps)
                row['total_ms'].append(1000 * (finished - start))
                row['peak_bytes'].append(peak)
            else:
                actual = torch.cat(outputs, dim=1)
                row['rms'] = compare(actual, expected, 'chain', x.dtype)
                row['state_bytes'] = cache_metrics(state)['state_allocated_bytes']
                if name == 'fla':
                    baseline = actual
                elif not torch.equal(actual, baseline):
                    raise AssertionError(f'{name} differs from the original decode')
                if state.get_seq_length(0) != length + steps:
                    raise AssertionError('Wrong cache position')
                del actual
            del state, y, outputs
    return dict(batch=batch, length=length, steps=steps, trials=trials, bitwise_equal=True,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                commit=os.environ.get('STUDY_COMMIT'), data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/cache-study'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for batch in (1, 4):
        for length in (512, 4096, 16384, 32768):
            dest = args.out / f'b{batch}-l{length}.json'
            row = measure(batch, length)
            dest.write_text(json.dumps(row, allow_nan=False) + '\n')
            print(dest.stem, {k: round(statistics.median(v['step_ms']), 4)
                              for k, v in row['data'].items()}, flush=True)


if __name__ == '__main__':
    main()
