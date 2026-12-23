"""Audit timing and resume behavior without requiring CUDA."""
from pathlib import Path

import pytest

from benchmarks.extra_gpu import jobs, spread
from training.transfer import logical_bytes
from benchmarks.extra_report import timings, validate, verify_inventory, verify_hashes, trained, summary


def test_grid():
    plan = list(jobs())
    assert len(set(plan)) == len(plan) == 54
    assert {a for a, *_ in plan} == {'gdn', 'kda', 'mla', 'full_gqa', 'gla', 'full_mha'}
    assert {length for *_, length in plan} == {512, 4096, 16384}


def test_quantiles_and_retry_validation():
    job = ('gdn', 'decode', 1, 512)
    samples = [[1.] * 30 for _ in range(3)]
    point = dict(architecture='gdn', mode='decode', B=1, L=512, retry=False, dtype='bf16',
                 seed=42, d_model=1024, timing_method='cuda_events', status='OK',
                 latency_samples_ms=samples, latency_p10_ms=1., latency_p50_ms=1.,
                 latency_p90_ms=1., spread=0., stable=True, throughput_tokens_s=1000.,
                 state_allocated_bytes=100, state_logical_bytes=100, check_relative_rms=0.)
    validate(point, job, False)
    for k, v in [('L', 513), ('stable', False), ('latency_p50_ms', .99), ('retry', True),
                 ('check_relative_rms', .1), ('state_allocated_bytes', 99),
                 ('throughput_tokens_s', 500.), ('latency_samples_ms', [[1.]*30])]:
        with pytest.raises(ValueError):
            validate(dict(point, **{k: v}), job, False)
    assert spread([[1.]*30, [1.]*30, [1.2]*30]) == pytest.approx(.2)


def test_published_extra_grid():
    root = Path(__file__).resolve().parents[1] / 'results' / 'extra-4090'
    if not (root/'SHA256SUMS').exists():
        pytest.skip("Requires the published measurements")
    verify_inventory(root)
    rows = timings(root/'extra-gpu')
    assert all(r['gpu'] == "NVIDIA GeForce RTX 4090" for r in rows)
    for r in rows:
        if r['mode'] == 'decode' and r['architecture'] in ('gdn','kda','mla'):
            assert 2 * r['state_logical_bytes'] == logical_bytes(r['architecture'], r['length'])
        if r['mode'] == 'decode' and r['architecture'] in ('gdn', 'kda'):
            assert r['state_logical_bytes'] >= 16*64*64*4


def test_published_extra_training():
    root = Path(__file__).resolve().parents[1] / 'results' / 'extra-4090' / 'recall' / 'main'
    if not (root/'SHA256SUMS').exists():
        pytest.skip("Requires the published training logs")
    verify_hashes(root, weights=False)
    groups = summary(trained(root))
    assert len(groups) == 9
    assert all(r["n"] == 3 and 0 <= r["exact"] <= r["accuracy"] <= 1 for r in groups)
