"""Regression checks for non-overlapping bands, missing shapes and Pareto selection."""
from benchmarks.study_data import on_frontier, pairs


def sample(arch, length, lo, mid, hi, stable=True):
    return dict(arch=arch, length=length, mode="decode", batch=1, window=512, dim=64,
                latency_p10_ms=lo, latency_p50_ms=mid, latency_p90_ms=hi, stable=stable)


def test_require_adjacent_stable_wins():
    rows = []
    for l in [512, 1024, 2048, 4096, 8192, 32768]:
        rows += [sample('full_mha', l, 4, 5, 6),
                 sample('swa', l, 1, 2, 4 if l == 1024 else 3, l != 2048)]
    values = pairs(rows)
    assert [r['length'] for r in values if r['consecutive']] == [8192]
    assert all(r['speedup']==2.5 for r in values)
    assert not values[1]['separated']


def test_pareto_compares_only_same_inputs():
    def point(b, acc, length=128):
        return dict(task='mqar', condition='paired', length=length, state_KiB=b, accuracy=acc)
    rows = [point(32,.1), point(64,.5), point(128,.3), point(64,.5), point(32,.9,64)]
    assert [on_frontier(r, rows) for r in rows] == [True,True,False,True,True]


def test_manifest_checks_raw_data(tmp_path):
    import hashlib
    import pytest
    from benchmarks.study_data import verify_manifest
    f = tmp_path / 'record.json'
    f.write_text('{"accuracy":0.95}')
    manifest = tmp_path / 'SHA256SUMS'
    manifest.write_text(hashlib.sha256(f.read_bytes()).hexdigest()+'  record.json\n')
    assert verify_manifest(tmp_path,manifest) == 1
    f.write_text('{"accuracy":1}')
    with pytest.raises(ValueError):
        verify_manifest(tmp_path,manifest)
