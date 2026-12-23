"""Shared-weight controls for grouped attention on CPU."""
from pathlib import Path

import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from benchmarks.study_data import gqa_summary
from training.portable import swa


def test_window_boundary():
    q = torch.zeros(1, 4, 513, 8)
    k = torch.zeros(1, 1, 513, 8)
    v = torch.zeros_like(k)
    v[:, :, 0] = 1
    full = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    local = swa(q, k, v)
    torch.testing.assert_close(local[:, :, :512], full[:, :, :512])
    assert (local[:, :, -1] == 0).all()
    torch.testing.assert_close(full[:, :, -1], torch.full_like(full[:, :, -1], 1/513))


def test_short_gqa_gradients():
    generator = torch.Generator().manual_seed(7)
    q, k, v = [torch.randn(1, heads, 65, 16, generator=generator, requires_grad=True)
               for heads in (8, 2, 2)]
    full = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    local = swa(q, k, v)
    torch.testing.assert_close(local, full)
    gradients = [torch.autograd.grad(x.square().mean(), (q, k, v)) for x in (local, full)]
    torch.testing.assert_close(*gradients)


def test_published_gqa(tmp_path):
    root = Path(__file__).resolve().parents[1] / 'results'
    if not (root/'gqa-control').exists():
        pytest.skip('Docker image does not include published data')
    path = root/'gqa-control'/'paired.csv'
    weights = root/'recall-6c7f63c'
    rows = gqa_summary(path, weights)
    assert sum(r['targets'] for r in rows if r['split'] == 'original') == 4032
    for r in rows:
        if r['split'] == 'original':
            assert r['swa'] == r['gqa'] and r['changed'] == r['max_abs'] == 0
        else:
            assert r['changed'] > 0
    broken = tmp_path/'incomplete.csv'
    broken.write_text('\n'.join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match='Incomplete GQA'):
        gqa_summary(broken, weights)
