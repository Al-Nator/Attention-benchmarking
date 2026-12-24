"""Compare both optimized scans with explicit sequential recurrences."""
import pytest
import torch

from src.metrics import relative_rms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("name", ["flashrnn", "pararnn"])
def test_nonlinear_recurrence(name):
    pytest.importorskip(name)
    from src.models import build

    torch.manual_seed(42)
    layer = build(name)
    x = torch.randn(2, 65, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y, cache = layer.prefill(x)
    assert layer.state_bytes(cache) == 2 * 1024 * 4
    expected = []
    if name == "flashrnn":
        h = c = x.new_zeros(2, 16, 64).float()
        for u in layer.proj(x).float().unflatten(-1, (4, 16, 64)).unbind(1):
            gates = u + torch.einsum("bhi,ghoi->bgho", h, layer.recurrent.float()) + layer.bias.float()
            i, f, z, o = gates.unbind(1)
            c = f.sigmoid() * c + i.sigmoid() * z.tanh()
            h = o.sigmoid() * c.tanh()
            expected.append(h.flatten(1))
    else:
        h = x.new_zeros(2, 1024).float()
        for token in x.float().unbind(1):
            h = layer.cell.impl_type.recurrence_step(token, h, layer.cell.system_parameters)
            expected.append(h)
    ref = torch.stack(expected, dim=1)
    assert relative_rms(y, ref) < .02
    upstream = torch.randn_like(y)
    dx, = torch.autograd.grad(y, x, upstream)
    ref_dx, = torch.autograd.grad(ref, x, upstream.float())
    assert relative_rms(dx, ref_dx) < .03

    if name == "flashrnn":
        # Strong negative writes force c below -44, where exp(-2*c) overflows FP32.
        with torch.no_grad():
            layer.proj.weight.zero_()
            layer.recurrent.zero_()
            layer.bias.fill_(16)
            layer.bias[2].fill_(-16)
        extreme = layer(x)
        assert torch.isfinite(extreme).all() and (extreme[:, -1] < -.99).all()
        grad, = torch.autograd.grad(extreme, x, upstream)
        assert torch.isfinite(grad).all()
