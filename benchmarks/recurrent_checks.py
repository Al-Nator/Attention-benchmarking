"""FP32 PyTorch recurrence oracle; projections and output normalization are shared."""

from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

import torch

from benchmarks.sparse_checks import NumericalFailure, compare
from src.metrics import relative_rms


def recurrence(q, k, v, g=None, gk=None, scale=None, normalize=False,
               initial_state=None, output_final_state=False, **kwargs):
    if initial_state is not None or kwargs.get("cu_seqlens") is not None:
        raise NotImplementedError("Oracle is for an unpadded empty-state sequence")
    dtype = v.dtype
    q, k, v = q.float(), k.float(), v.float()
    scale = q.size(-1) ** -0.5 if scale is None else scale
    decay = g if g is not None else gk
    state = q.new_zeros(q.size(0), q.size(2), q.size(3), v.size(3))
    z = torch.zeros_like(k[:, 0])
    outputs = []
    for i in range(q.size(1)):
        if decay is not None:
            state = state * decay[:, i].float().exp().unsqueeze(-1)
        state = state + k[:, i].unsqueeze(-1) * v[:, i].unsqueeze(-2)
        out = torch.einsum("bhk,bhkv->bhv", q[:, i] * scale, state)
        if normalize:
            z = z + k[:, i]
            # FLA rounds the unnormalized numerator to the input dtype first.
            out = out.to(dtype).float() / ((q[:, i] * scale * z).sum(-1, keepdim=True) + 1e-10)
        outputs.append(out.to(dtype))
    final = (state, z) if normalize else state
    return torch.stack(outputs, dim=1), final if output_final_state else None


def reference_gate_recurrent(layer, case, length=None):
    length = min(case.length, 129) if length is None else length
    dtype = next(layer.parameters()).dtype
    x = torch.randn(1, length, case.width, device="cuda", dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    reference = deepcopy(layer)
    layer.train()
    reference.train()
    module, suffix = ("linear_attn", "linear_attn") if case.architecture == "linear" else ("gla", "gla")
    y = layer(x)
    with ExitStack() as stack:
        for prefix in ("chunk", "fused_chunk", "fused_recurrent"):
            stack.enter_context(patch(f"fla.layers.{module}.{prefix}_{suffix}", recurrence))
        yr = reference(xr)
    checks = {"forward_rms": compare(y, yr, "recurrent oracle", dtype),
              "reference_length": length,
              "oracle_note": "FP32 recurrence; shared BF16 projections, feature maps and output norm/gate"}
    upstream = torch.randn_like(y)
    actual = torch.autograd.grad(y, (x, *layer.parameters()), upstream)
    expected = torch.autograd.grad(yr, (xr, *reference.parameters()), upstream)
    checks["gradient_rms"] = {
        name: compare(a, b, name, dtype, gradient=True)
        for name, a, b in zip(["input", *dict(layer.named_parameters())], actual, expected)
    }
    with torch.no_grad():
        layer.eval()
        original = layer(x.detach())
        changed = x.detach().clone()
        half = length // 2
        changed[:, half:] = torch.randn_like(changed[:, half:])
        error = relative_rms(layer(changed)[:, :half], original[:, :half])
        if not error <= 1e-3:
            raise NumericalFailure(f"Causality RMS={error}")
    checks["causality_rms"] = error
    return checks
