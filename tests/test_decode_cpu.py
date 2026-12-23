import json
from pathlib import Path

import pytest
import torch

from benchmarks.decode_cpu import case, check, delta, load_cpu, summarize

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["MHA", "GQA", "MQA", "MLA", "GDN", "KDA"])
def test_query_vs_fp64(name):
    assert check(name) < 1e-4


def test_delta_gate_axis():
    op, (q, k, v, g, beta), (s,) = case('GDN', None)
    a = op(q, k, v, g, beta, s)
    b = delta(q, k, v, g.expand_as(k), beta, s)
    torch.testing.assert_close(a, b)
    varied = g.expand_as(k).clone()
    varied[:, ::2] -= 2
    assert not torch.allclose(delta(q, k, v, varied, beta, s), a)
    with pytest.raises(ValueError):
        case('KDA', 512)


def test_timing_validation():
    row = dict(name='GDN', length=None, state_bytes=262144, check_relative_rms=0.,
               samples_us=[[1.]*30, [1.]*30, [1.2]*30])
    assert summarize(row)['spread'] == pytest.approx(.2)
    with pytest.raises(ValueError):
        summarize(dict(row, state_bytes=1024))
    row['samples_us'][0][0] = float('nan')
    with pytest.raises(ValueError):
        summarize(row)


def test_retry_integrity(tmp_path):
    base = ROOT/'results/decode-cpu'
    if not base.exists():
        pytest.skip("Published records excluded from image")
    rows = load_cpu(base)
    assert len(rows) == 14
    assert sum(r['retry'] for r in rows) == 2
    assert [(r['name'], r['length']) for r in rows if not r['stable']] == [('GQA', 16384)]
    (tmp_path/'reference.json').write_bytes((base/'reference.json').read_bytes())
    data = json.loads((base/'retry.json').read_text())
    data['rows'].reverse()
    (tmp_path/'retry.json').write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Unexpected retry'):
        load_cpu(tmp_path)


def test_extra_cuda_subset_uses_team_grid():
    quick, team = [json.loads((ROOT/'configs'/p).read_text())
                   for p in ('extra_layers_quick.json', 'layers.json')]
    assert set(quick['lengths']) <= set(team['lengths'])
    assert set(quick['modes']) == set(team['modes'])
    for mode, batches in quick['modes'].items():
        assert batches == {'1': max(quick['lengths'])}
        assert batches['1'] <= team['modes'][mode]['1']
