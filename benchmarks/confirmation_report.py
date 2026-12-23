"""Audit the follow-up RTX run independently of the original timing selection."""
from pathlib import Path
import json

from benchmarks.confirmation import COHORT, plan
from benchmarks.extra_report import DEVICE, summary, trained, validate, verify_hashes
from benchmarks.study_data import require, transfer, verify_manifest
from training.transfer import logical_bytes

REVISION = "832b9fd536a9f5dda1ff6bad2b76ba8509bf20c4"


def confirmation(base, original, weights=False):
    prior = {(r['architecture'], r['mode'], r['B'], r['length']): r for r in original}
    require((base/'revision').read_text().strip() == REVISION, 'RTX revision')
    folder = base/'recall/main'
    verify_hashes(folder, weights=weights, cohort=COHORT)
    runs = trained(folder, weights=weights, cohort=COHORT, revision=REVISION)
    expected = {'gpu.txt','revision','checks.txt','packages.txt','recall/main/SHA256SUMS'}
    expected.update('transfer-cuda/{model}-{task}-{seed}.json'.format(**r) for r in runs)
    cases = plan(original)
    expected.update('layers/{}-{}-b{}-l{}.json'.format(*j) for j in cases)
    manifest = base/'SHA256SUMS'
    require({line.split()[1] for line in manifest.read_text().splitlines()} == expected
            and verify_manifest(base, manifest) == len(expected), 'confirmation manifest')
    rows = []
    for job, repeated in cases.items():
        name, mode, batch, length = job
        old = prior.get(job)
        require(repeated == bool(old and not old['stable']), 'repeat flag')
        r = json.loads((base/'layers'/'{}-{}-b{}-l{}.json'.format(*job)).read_text())
        validate(r, job, True)
        require(r['gpu'] == DEVICE and r['commit'] == REVISION and r['original_unstable'] == repeated
                and r['environment_id'] == f'{DEVICE}:torch-2.9.1+cu128:cuda-12.8'
                and r['warmup'] == 20 and r['repeats'] == 60, 'confirmation metadata')
        if mode == 'decode' and name in COHORT:
            require(logical_bytes(name,length) == 2*r['state_logical_bytes'], name)
        fields = ('architecture','mode','backend','num_parameters','latency_p50_ms','latency_p10_ms',
                  'latency_p90_ms','throughput_tokens_s','peak_allocated_bytes','state_logical_bytes',
                  'state_allocated_bytes','workspace_bytes','spread','stable','original_unstable')
        rows.append(dict(length=length, batch=batch, prior_spread=old['spread'] if old else None,
                         **{k:r[k] for k in fields}))
    return dict(confirmation=rows, quality_extension=summary(runs, COHORT),
                transfer_extension=transfer(base, runs))


if __name__ == '__main__':
    from benchmarks.extra_report import timings
    root = Path('results')
    records = confirmation(root/'confirmation-4090', timings(root/'extra-4090/extra-gpu'), True)
    for name, rows in records.items():
        print(name, len(rows))
    print("Repeated and stable", sum(r['stable'] and r['original_unstable'] for r in records['confirmation']))
