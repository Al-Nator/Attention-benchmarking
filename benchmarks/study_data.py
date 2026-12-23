"""Recompute the evidence tables. Fail closed on missing jobs and incompatible samples."""
import csv
from dataclasses import asdict
import hashlib
import json
import math
from statistics import median, mean, stdev

import numpy as np

from benchmarks.study import ARCH, MODES, grid
from benchmarks.overwrite_report import summarize as overwrite_summary
from benchmarks.decode_cpu import load_cpu
from training.gqa_control import LONG, N, inputs as gqa_inputs
from training.recall_report import audit, summary, MODELS, TASKS, SEEDS
from training.transfer import LENGTHS, logical_bytes

NAMES = dict(MODELS, full_gqa="GQA", full_mqa="MQA")
LENS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
BATCH = (1, 4, 16)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text())


def export(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def check_run(r, c):
    require(r['case'] == asdict(c) and r['config_id'] == c.config_id, c.config_id)
    if r['status'] != 'OK':
        return
    a = np.array(r['latency_samples_ms'], dtype=np.float32)
    require(a.shape == (3, r['repeats']) and a.shape[1] >= 30 and np.isfinite(a).all()
            and a.min() > 0, c.config_id)
    quantiles = np.quantile(a, [0.1, 0.5, 0.9])
    require(np.allclose(quantiles, [r[f'latency_p{n}_ms'] for n in (10, 50, 90)],
                        rtol=2e-5), f'quantile mismatch {c.config_id}')
    # torch.median returns the lower of the two central samples for even counts.
    m = np.sort(a, axis=1)[:, (a.shape[1]-1)//2].astype(float)
    require((np.ptp(m)/r['latency_p50_ms'] <= 0.1) == r['timing_stable'], c.config_id)
    tokens = c.batch * (1 if c.mode == 'decode' else c.length)
    require(math.isclose(tokens * 1000 / r['latency_p50_ms'], r['throughput_tokens_s']),
            'wrong token count')
    check = r['correctness']
    require(r['phase'] == 'complete' and 'actual_shape' in check, c.config_id)
    steps = check.get('decode_step_rms', [])
    require(len(steps) == (32 if c.mode=='decode' else 0), 'decode coverage')
    errors = [check['forward_rms'], check['causality_rms'], check.get('prefill_rms',0.0),
              check.get('dynamic_forward_rms',0.0), *steps]
    require(all(0 <= v <= 0.02 for v in errors), 'output RMS')
    require(check['gradient_rms'] and all(0 <= v <= 0.05 for v in check['gradient_rms'].values()),
            'gradient RMS')


def timings(root, partial=False):
    base = root/'gpu-study'
    records, source = [], set()
    for c in grid():
        first = base/'grid'/(c.config_id+'.json')
        if partial and not first.exists():
            continue
        r = read(first)
        retry = base/'retry'/first.name
        first_state = r['status'] if r['status'] != 'OK' else ('stable' if r['timing_stable'] else 'unstable')
        require(partial or retry.exists() == (first_state != 'stable'), 'retry policy '+c.config_id)
        for path in [first] + ([retry] if retry.exists() else []):
            r = read(path)
            if r.get('case') is not None:
                check_run(r, c)
            if r['status'] == 'OK':
                source.add(tuple(r[k] for k in ('gpu_uuid','environment_id','source_sha256','commit')))
        stable = r['status'] == 'OK' and r['timing_stable']
        row = dict(id=c.config_id, arch=c.architecture, mode=c.mode, batch=c.batch, length=c.length,
                   dim=c.head_dim, heads=c.heads, window=c.window, initial=first_state,
                   retry=retry.exists(), status=r['status'], stable=stable, error=r.get('error'))
        for key in ('latency_p10_ms','latency_p50_ms','latency_p90_ms','throughput_tokens_s',
                    'peak_allocated_bytes','incremental_peak_bytes','state_logical_bytes',
                    'state_allocated_bytes','series_spread_fraction','num_parameters'):
            row[key] = r.get(key)
        check = r.get('correctness', {})
        row.update(forward_rms=check.get('forward_rms'), causality_rms=check.get('causality_rms'),
                   max_gradient_rms=max(check.get('gradient_rms',{}).values(), default=None),
                   max_decode_rms=max(check.get('decode_step_rms',[]), default=None))
        records.append(row)
    require(len(source) == 1, 'Expected one GPU, environment, source and commit')
    return records


def default(row):
    return row['dim'] == 64 and row['window'] == 512


def pairs(rows):
    by_key = {(r['arch'], r['mode'], r['batch'], r['length']): r for r in rows if default(r)}
    data = []
    for mode in MODES:
        for b in BATCH:
            for arch, base in [(a, 'full_mha') for a in ARCH[1:]] + [('swa','full_gqa'),('nsa','full_mqa')]:
                previous = False
                for l in LENS:
                    a, ref = [by_key.get((v, mode, b, l)) for v in (arch, base)]
                    if not a or not ref or not a['stable'] or not ref['stable']:
                        previous = False
                        continue
                    ratio = ref['latency_p50_ms'] / a['latency_p50_ms']
                    win = a['latency_p90_ms'] < ref['latency_p10_ms']
                    data.append(dict(arch=arch, baseline=base, mode=mode, batch=b, length=l,
                                     speedup=ratio, separated=win, consecutive=bool(previous and win)))
                    previous = win
    return data


def transfer(root, runs, backend='cuda', *, positions=None):
    rows = []
    for run in runs:
        a, t, s = run['model'], run['task'], run['seed']
        data = read(root/f'transfer-{backend}'/f'{a}-{t}-{s}.json')
        lengths = [l for l in LENGTHS[t] if not (backend == 'cpu' and a == 'nsa' and l > 1024)]
        require([r['length'] for r in data[1:]] == lengths and data[0]['condition'] == 'original', a)
        for i, r in enumerate(data):
            require((r['architecture'], r['task'], r['seed'], r['backend'], r['epoch'])
                    == (a, t, s, backend, run['epoch']), f'wrong checkpoint {a} {t} {s}')
            require(r['examples'] == (1280 if backend == 'cuda' else 64)
                    and r['logical_bytes'] == logical_bytes(a, r['length'])
                    and r['targets'] == r['examples'] * len(r['position'])
                    and 0 <= r['exact'] <= r['accuracy'] <= 1
                    and abs(mean(r['position'])-r['accuracy']) < 1e-6, 'transfer metrics')
            require(not i or r['condition'] == 'paired', 'wrong condition')
            rows.append(r)
    groups = []
    for key in sorted({(r['task'],r['condition'],r['length'],r['architecture']) for r in rows}):
        task, cond, l, a = key
        subset = [r for r in rows if (r['task'], r['condition'], r['length'], r['architecture']) == key]
        require(sorted(r['seed'] for r in subset) == list(SEEDS), key)
        acc = [r['accuracy'] for r in sorted(subset, key=lambda x: x['seed'])]
        if positions is not None and task == 'selective_copying':
            require(all(len(r['position']) == 16 for r in subset), 'copy length')
            for start in range(0, 16, 4):
                block = [mean(r['position'][start:start+4]) for r in subset]
                positions.append(dict(arch=a, condition=cond, length=l, first=start+1,
                                      last=start+4, accuracy=mean(block), sd=stdev(block)))
        groups.append(dict(task=task, condition=cond, length=l, arch=a, state_KiB=logical_bytes(a,l)/1024,
                           accuracy=mean(acc), sd=stdev(acc), exact=mean(r['exact'] for r in subset),
                           seed42=acc[0], seed43=acc[1], seed44=acc[2]))
    return groups


def on_frontier(row, rows):
    return not any(x['state_KiB'] <= row['state_KiB'] and x['accuracy'] >= row['accuracy']
                   and (x['state_KiB'] < row['state_KiB'] or x['accuracy'] > row['accuracy'])
                   for x in rows if (x['task'],x['condition'],x['length']) ==
                   (row['task'],row['condition'],row['length']))


def intervention(root, backend='cuda'):
    rows = []
    for arch, lengths in [('nsa', (64,72,128,512)), ('swa', (512,640,1024))]:
        experiments = [read(root/f'intervention-{backend}'/f'{arch}-mqar-{s}.json') for s in SEEDS]
        for j, l in enumerate(lengths):
            group = [exp[j] for exp in experiments]
            for r, seed in zip(group, SEEDS):
                require((r['architecture'],r['seed'],r['backend'],r['length'],r['examples'])
                        == (arch,seed,backend,l,1280 if backend=='cuda' else 128), 'mismatched study')
                require(sum(r['per_example_delta']) == r['gains']-r['losses']
                        and len(r['per_example_delta']) == r['examples'], 'unpaired results')
            delta = np.asarray([r['per_example_delta'] for r in group])/4
            require(np.allclose(delta.mean(1), [r['ablated']-r['accuracy'] for r in group],atol=1e-7),
                    'incorrect difference')
            # Keep all model seeds together for each resampled example.
            rng = np.random.default_rng(42)
            samples = rng.choice(delta.mean(0), (2000,delta.shape[1]), replace=True).mean(1)
            lo, hi = np.quantile(samples,[.025,.975])
            rows.append(dict(arch=arch,length=l,accuracy=mean(r['accuracy'] for r in group),
                             ablated=mean(r['ablated'] for r in group),delta=delta.mean(),
                             lo=lo,hi=hi,seed_sd=stdev(delta.mean(1))))
    return rows


def lr_sweep(root):
    results = []
    for arch in MODELS:
        for task in ('mqar','overwrite'):
            folder = root/'lr'/f'{arch}-{task}'
            selected = read(folder/'selected.json')
            losses = {}
            for lr in ('0.001', '0.0003', '0.0001'):
                data = [json.loads(s) for s in (folder/(lr+'.jsonl')).read_text().splitlines()]
                settings = data[0]['settings']
                require((settings['architecture'],settings['task'],settings['lr'],settings['seed'],
                         settings['train_examples'],settings['eval_examples']) ==
                        (arch,task,float(lr),42,4096,640), 'wrong sweep settings')
                best = min(data[1:-1],key=lambda x:x['validation']['loss'])
                require('test' not in data[-1] and len(data)==12
                        and data[-1]['best_epoch']==best['epoch']
                        and data[-1]['best_loss']==best['validation']['loss'], 'wrong epoch')
                losses[lr] = (data[-1]['best_loss'],best['epoch'])
            lr = min(losses, key=lambda x:(losses[x][0],x))
            require((selected['architecture'],selected['task'],selected['lr'],selected['epoch'],
                     selected['test_seed'],selected['test']['examples']) ==
                    (arch,task,lr,losses[lr][1],104,1280), 'wrong validation selection')
            results.append(dict(arch=arch,task=task,lr=lr,epoch=selected['epoch'],
                                accuracy=selected['test']['accuracy'],
                                **{'loss_'+k:v[0] for k,v in losses.items()}))
    return results


def cache_study(root):
    rows = []
    for b in (1,4):
        for l in (512,4096,16384,32768):
            r = read(root/'cache-study'/f'b{b}-l{l}.json')
            require((r['batch'], r['length'], r['steps'], r['trials']) == (b,l,128,9)
                    and r['bitwise_equal'], 'KV cache check')
            for k in ('fla','copy','triton'):
                v = r['data'][k]
                require(len(v['step_ms'])==9 and v['rms']<=.02 and
                        v['state_bytes']==b*(l+128)*4096, 'cache metrics')
                rows.append(dict(batch=b,length=l,variant=k,prefill=median(v['prefill_ms']),
                                 step=median(v['step_ms']),total=median(v['total_ms']),
                                 peak_MiB=median(v['peak_bytes'])/2**20,rms=v['rms'],
                                 speedup=median(r['data']['fla']['step_ms'])/median(v['step_ms'])))
    return rows


def verify_manifest(root, manifest):
    checked = 0
    for line in manifest.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        path = (root/name).resolve()
        require(path.is_relative_to(root.resolve()) and path.is_file(), name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
        checked += 1
    require(checked > 0, 'Empty manifest')
    return checked


def gqa_summary(path, weights):
    hashes = {p: h for h, p in (line.split() for line in
              (weights/'SHA256SUMS').read_text().splitlines())}
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len(LONG)*2*len(SEEDS) and len({r['torch'] for r in rows}) == 1,
            'Incomplete GQA controls or mixed PyTorch versions')
    result = []
    for task in LONG:
        for split, x, y in gqa_inputs(task):
            part = [r for r in rows if (r['task'], r['split']) == (task, split)]
            require(sorted(int(r['seed']) for r in part) == sorted(SEEDS), 'GQA seeds')
            n = int((y != -100).sum())
            for r in part:
                name = f"swa-{task}-{r['seed']}.pt"
                a, b, changed = (int(r[k]) for k in ('swa_correct', 'gqa_correct', 'changed'))
                error = float(r['max_abs'])
                require(r['sha256'] == hashes[name] and int(r['examples']) == N and
                        int(r['length']) == x.shape[1] and int(r['targets']) == n and
                        0 <= a <= n and 0 <= b <= n and abs(a-b) <= changed <= min(n, 2*n-a-b)
                        and math.isfinite(error) and error >= 0 and (error > 0 or changed == 0),
                        f'Invalid GQA comparison for {name}')
            result.append(dict(task=task, split=split, length=x.shape[1], targets=n*len(part),
                               swa=mean(int(r['swa_correct'])/n for r in part),
                               gqa=mean(int(r['gqa_correct'])/n for r in part),
                               changed=sum(int(r['changed']) for r in part),
                               max_abs=max(float(r['max_abs']) for r in part)))
    return result


def load(root, weights):
    if (root/'STUDY_SHA256SUMS').exists():
        verify_manifest(root, root/'STUDY_SHA256SUMS')
    runs = audit(weights, False, False, original=weights.name=='recall-6c7f63c')
    for line in (weights/'SHA256SUMS').read_text().splitlines():
        sha, name = line.split()
        if name.endswith('.jsonl'):
            require(hashlib.sha256((weights/name).read_bytes()).hexdigest()==sha, name)
    rows = timings(root)
    base = root/'gpu-study'
    chain, train, profile = [], [], []
    for arch in MODELS:
        a = read(base/'train'/f'{arch}.json')
        p = read(base/'profile'/f'{arch}.json')
        require(a['status']==p['status']=='OK' and len(a['losses'])==100, arch)
        train.append(dict(arch=arch,step=a['train_step_ms'],loss=a['losses'][-1],
                          accuracy=a['final_batch_accuracy']))
        op = p['ops'][0]
        profile.append(dict(arch=arch,op=op['name'],us=op['self_gpu_us']/p['steps']))
        for l in (512,4096,16384):
            c = read(base/'chain'/f'{arch}-{l}.json')
            require(c['status']=='OK' and c['steps']==128, c['job'])
            for k,v in c['variants'].items():
                if k=='bitwise_equal':
                    require(v, 'changed predictions')
                    continue
                chain.append(dict(arch=arch,length=l,variant=k,prefill=v['prefill_ms'],
                                  step=v['step_ms'],total=v['total_ms'],rms=v['rms'],
                                  before=v['before']['state_allocated_bytes']/1024,
                                  after=v['after']['state_allocated_bytes']/1024))
    positions = []
    paired = transfer(root, runs, positions=positions)
    for r in paired:
        r['pareto'] = on_frontier(r, paired)
        r['accuracy_pp_per_MiB'] = 100*r['accuracy']*1024/r['state_KiB']
    controls = []
    if (root/'transfer-control').is_dir() and (root/'transfer-cpu').is_dir():
        for run in runs:
            name = "{model}-{task}-{seed}.json".format(**run)
            cpu = read(root/'transfer-cpu'/name)
            cuda = read(root/'transfer-control'/name)
            for x in cpu:
                y, = [v for v in cuda if (v['condition'],v['length'])==(x['condition'],x['length'])]
                require(x['examples']==y['examples']==64 and x['targets']==y['targets'] and
                        x['epoch']==y['epoch']==run['epoch'], name)
                controls.append(dict(arch=run['model'],task=run['task'],seed=run['seed'],
                                     length=x['length'],condition=x['condition'],cpu=x['accuracy'],
                                     cuda=y['accuracy'],abs_pp=100*abs(x['accuracy']-y['accuracy'])))
    extra = {}
    extension = root/'extra-4090'
    if (extension/'SHA256SUMS').is_file():
        from benchmarks import extra_report
        extra_report.verify_inventory(extension)
        extra['gpu_4090'] = extra_report.timings(extension/'extra-gpu')
        training_dir = extension/'recall'/'main'
        if (training_dir/'SHA256SUMS').is_file():
            extra_report.verify_hashes(training_dir, weights=False)
            new_runs = extra_report.trained(training_dir)
            extra['quality_4090'] = extra_report.summary(new_runs)
            if (extension/'transfer-cuda'/'SHA256SUMS').is_file():
                folder = extension/'transfer-cuda'
                files = {f"{r['model']}-{r['task']}-{r['seed']}.json" for r in new_runs}
                manifest = folder/'SHA256SUMS'
                require({line.split()[1] for line in manifest.read_text().splitlines()} == files
                        and verify_manifest(folder, manifest) == len(files), 'RTX transfer manifest')
                extra['transfer_4090'] = transfer(extension, new_runs)
    confirmation_root = root/'confirmation-4090'
    if (confirmation_root/'SHA256SUMS').is_file():
        from benchmarks.confirmation_report import confirmation
        extra.update(confirmation(confirmation_root, extra['gpu_4090']))
    if (root/'decode-cpu').is_dir():
        extra['decode_cpu'] = load_cpu(root/'decode-cpu')
    if (root/'gqa-control').is_dir():
        extra['gqa_control'] = gqa_summary(root/'gqa-control'/'paired.csv', weights)
    distance_dir = root/'overwrite-distance'
    if distance_dir.is_dir():
        manifest = distance_dir/'SHA256SUMS'
        expected = {f'{a}-overwrite-{s}.json' for a in MODELS for s in SEEDS}
        require({line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()} == expected
                and verify_manifest(distance_dir, manifest) == len(expected), 'distance manifest')
        extra['overwrite_distance'] = overwrite_summary(distance_dir, weights, runs)
    return dict(timing=rows, speedup=pairs(rows), transfer=paired, positions=positions, lr=lr_sweep(root),
                intervention=intervention(root), cache=cache_study(root), train=train, profile=profile,
                chain=chain, runs=runs, groups=summary(runs), **extra,
                **({'control':controls} if controls else {}))
