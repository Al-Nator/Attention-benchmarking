import pytest
import torch

from benchmarks.recurrent_checks import recurrence


@pytest.mark.parametrize("gated", [False, True])
def test_recurrence_matches_explicit_causal_matrix_and_gradients(gated):
    torch.manual_seed(7)
    q, k, v = [torch.rand(2, 7, 2, 3, requires_grad=True) for _ in range(3)]
    g = (-torch.rand_like(q)).requires_grad_() if gated else None
    out, _ = recurrence(q, k, v, g=g, normalize=not gated)
    rows = []
    for i in range(7):
        weights = []
        for j in range(i + 1):
            decay = g[:, j+1:i+1].sum(1).exp() if gated else 1
            weights.append((q[:, i] * k[:, j] * decay).sum(-1) * 3 ** -0.5)
        w = torch.stack(weights, 1)
        row = (w.unsqueeze(-1) * v[:, :i+1]).sum(1)
        rows.append(row if gated else row / (w.sum(1).unsqueeze(-1) + 1e-10))
    expected = torch.stack(rows, 1)
    torch.testing.assert_close(out, expected)
    inputs = (q, k, v, g) if gated else (q, k, v)
    a = torch.autograd.grad(out.sum(), inputs, retain_graph=True)
    b = torch.autograd.grad(expected.sum(), inputs)
    for actual, reference in zip(a, b):
        torch.testing.assert_close(actual, reference)
