"""One-GPU study. All workloads are sequential. No training runs in the background."""
import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from benchmarks.sparse_config import Case, MODES
from benchmarks.sparse_checks import cache_metrics, compare, NumericalFailure

ARCH = ('full_mha', 'swa', 'linear', 'gla', 'nsa', 'full_gqa', 'full_mqa')


def compact(cache):
    """The final normalizer slice can be contiguous and still alias the entire prefix."""
    data = cache[0]
    kv, z = data['recurrent_state']
    if z.untyped_storage().nbytes() > z.nbytes:
        data['recurrent_state'] = (kv, z.clone(memory_format=torch.contiguous_format))
    return cache


def grid():
    for batch in (1, 4, 16):
        for length in (512, 1024, 2048, 4096, 8192, 16384, 32768):
            if batch * length > 131072:
                continue
            for name in ARCH:
                for mode in MODES:
                    yield Case(name, mode, batch, length)
    for window in (128, 1024):
        for mode in MODES:
            yield Case('swa', mode, 1, 4096, window=window)
    for dim in (32, 128):
        for name in ('full_mha','swa','linear','gla'):
            for mode in MODES:
                yield Case(name, mode, 1, 4096, heads=1024//dim, head_dim=dim)


@torch.no_grad()
def probe(name, length, steps=128):
    from src.models import build
    torch.manual_seed(42)
    layer = build(name).eval()
    x = torch.randn(1, length+steps, 1024, device='cuda', dtype=torch.bfloat16)
    prefix = x[:, :length]
    expected = layer(x)[:, length:].clone()
    outputs = {}
    stats = {}
    for variant in (['original','compact'] if name == 'linear' else ['original']):
        timings = []
        for trial in range(6):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y, state = layer.prefill(prefix, reserve=steps)
            if variant == 'compact':
                compact(state)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if trial == 0:
                stats[variant] = {'before':cache_metrics(state)}
                if name == 'linear':
                    z = state[0]['recurrent_state'][1]
                    stats[variant].update(z_offset=z.storage_offset(),z_strides=list(z.stride()),
                                          z_storage=z.untyped_storage().nbytes())
            result = []
            for token in x[:,length:].split(1,1):
                y, state = layer.decode_step(token, state)
                result.append(y)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            if trial == 0:
                outputs[variant] = torch.cat(result,1)
                stats[variant]['after'] = cache_metrics(state)
                stats[variant]['rms'] = compare(outputs[variant], expected, 'chain', x.dtype)
            else:
                timings.append([(t1-t0)*1000,(t2-t1)*1000/steps,(t2-t0)*1000])
            del state, result, y
        stats[variant].update(zip(('prefill_ms','step_ms','total_ms'),map(statistics.median,zip(*timings))))
        stats[variant]['trials_ms'] = timings
    if name == 'linear':
        if not torch.equal(outputs['original'],outputs['compact']):
            raise NumericalFailure('compaction changed output')
        stats['bitwise_equal'] = True
    return dict(architecture=name, length=length, steps=steps, variants=stats)


def profile(name):
    from src.models import build
    from torch.profiler import profile as profiler, ProfilerActivity
    torch.manual_seed(42)
    layer = build(name).eval()
    x = torch.randn(1,4096,1024,device='cuda',dtype=torch.bfloat16)
    with torch.no_grad():
        _, state = layer.prefill(x)
        for _ in range(4):
            _, state = layer.decode_step(x[:,:1],state)
        torch.cuda.synchronize()
        with profiler(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True) as p:
            for _ in range(16):
                _, state = layer.decode_step(x[:,:1],state)
            torch.cuda.synchronize()
    ops = sorted(p.key_averages(),key=lambda e:e.self_device_time_total,reverse=True)
    return dict(architecture=name, steps=16, length=4096,
                ops=[dict(name=e.key,calls=e.count,self_gpu_us=e.self_device_time_total,
                          self_cpu_us=e.self_cpu_time_total) for e in ops[:20]])


def train_step(name):
    from training.model import RecallModel
    from src.tasks import generate_mqar
    torch.manual_seed(42)
    model = RecallModel(name,256,1024,2).cuda().train()
    opt = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.1,betas=(0.9,0.98))
    x,y = (a.cuda() for a in generate_mqar(num_examples=64, vocab_size=256,
                                          seq_len=64,num_kv_pairs=4,seed=100))
    mask = y != -100
    labels = y[mask]
    times, losses = [], []
    for i in range(100):
        torch.cuda.synchronize()
        t = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits = model(x,mask)
            loss = torch.nn.functional.cross_entropy(logits,labels)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(1000*(time.perf_counter()-t))
        losses.append(loss.item())
        if not torch.isfinite(loss):
            raise NumericalFailure('training diverged')
    return dict(architecture=name,train_step_ms=statistics.median(times[10:]),batch=64,
                length=64,losses=losses,final_batch_accuracy=(logits.argmax(-1)==labels).float().mean().item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['chain','profile','train','grid','retry'])
    parser.add_argument('--out',type=Path,default=Path('results/gpu-study'))
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    jobs = {}
    if args.stage in ('grid','retry'):
        from benchmarks.sparse_layers import initial_record, run
        cfg = SimpleNamespace(warmup=10, warmup_ms=150, repeats=30, series=3, series_ms=150)
        for case in grid():
            if args.stage=='retry':
                src = args.out/'grid'/(case.config_id+'.json')
                if not src.exists() or json.loads(src.read_text()).get('timing_stable'):
                    continue
                cfg.series_ms = 600
                cfg.warmup_ms = 500
            def one(c=case):
                row = initial_record(c)
                row['commit'] = row['commit'] or os.getenv('STUDY_COMMIT')
                run(c,cfg,row)
                return row
            jobs[case.config_id] = one
    elif args.stage=='chain':
        for name in ARCH[:5]:
            for length in (512,4096,16384):
                jobs[f'{name}-{length}'] = lambda a=name,l=length:probe(a,l)
    else:
        for name in ARCH[:5]:
            jobs[name] = lambda a=name: (train_step if args.stage=='train' else profile)(a)
    if args.dry_run:
        print(len(jobs))
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required')
    root = args.out/args.stage
    root.mkdir(exist_ok=True,parents=True)
    for k,fn in jobs.items():
        dest = root/(k+'.json')
        if dest.exists() and json.loads(dest.read_text())['status']=='OK':
            continue
        gc.collect()
        torch.cuda.empty_cache()
        row = dict(status='OK',gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                   commit=os.getenv('STUDY_COMMIT'), job=k,stage=args.stage)
        try:
            row.update(fn())
        except Exception as e:
            row.update(status='OOM' if isinstance(e,torch.cuda.OutOfMemoryError) else
                       'NUMERICAL_FAIL' if isinstance(e,NumericalFailure) else 'ERROR',
                       error=f'{type(e).__name__}: {e}')
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(row,allow_nan=False)+'\n')
        tmp.replace(dest)
        print(time.strftime('%FT%T'),k,row['status'],row.get('error',''),flush=True)


if __name__ == '__main__':
    main()
