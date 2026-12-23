"""Numerical gates shared by the sparse-layer worker and GPU tests."""

from copy import deepcopy
from functools import partial
from unittest.mock import patch
import warnings

import torch

from src.metrics import relative_rms


class NumericalFailure(RuntimeError):
    pass


def finite(tensor, label):
    if tensor is None or not torch.isfinite(tensor).all():
        raise NumericalFailure(f"{label}: missing or non-finite tensor")


def compare(actual, expected, label, dtype, gradient=False):
    finite(actual, label)
    finite(expected, f"{label} reference")
    error = relative_rms(actual, expected)
    tolerance = (0.05 if gradient else 0.02) if dtype == torch.bfloat16 else (0.02 if gradient else 0.01)
    absolute = (actual.float() - expected.float()).abs().max().item()
    scale = expected.float().abs().max().item()
    max_error = absolute / max(scale, 1e-12)
    max_tolerance = 0.1 if dtype == torch.bfloat16 else 0.05
    if error > tolerance or max_error > max_tolerance:
        raise NumericalFailure(
            f"{label}: relative RMS={error:.5g}, normalized max={max_error:.5g}; "
            f"limits={tolerance},{max_tolerance}"
        )
    return error


def state_tensors(state):
    if isinstance(state, torch.Tensor):
        yield state
    elif isinstance(state, dict):
        for item in state.values():
            yield from state_tensors(item)
    elif isinstance(state, (tuple, list)):
        for item in state:
            yield from state_tensors(item)


def cache_metrics(cache):
    """Count useful tensor elements and unique underlying storage separately."""
    tensors = list({(str(t.device), t.untyped_storage().data_ptr(), t.storage_offset(),
                     tuple(t.shape), tuple(t.stride()), t.dtype): t
                    for t in state_tensors(cache[0])}.values())
    storages = {(str(t.device), t.untyped_storage().data_ptr()): t.untyped_storage().nbytes()
                for t in tensors}
    return {
        "state_logical_bytes": sum(t.nbytes for t in tensors),
        "state_allocated_bytes": sum(storages.values()),
        "state_dtype": sorted({str(t.dtype) for t in tensors}),
        "state_layout": [{"shape": list(t.shape), "dtype": str(t.dtype)} for t in tensors],
    }


def check_cache(cache, case, length):
    if cache.get_seq_length(0) != length:
        raise NumericalFailure("Wrong cache position")
    if case.architecture in ("linear", "gla"):
        tensors = list(state_tensors(cache[0].get("recurrent_state")))
        expected = case.batch * case.heads * case.head_dim * case.head_dim
        if case.architecture == "linear":
            expected += case.batch * case.heads * case.head_dim
        if sum(t.numel() for t in tensors) != expected:
            raise NumericalFailure("Wrong fixed recurrent-state size")
        for tensor in tensors:
            finite(tensor, "recurrent cache")
        return
    expected_length = min(length, case.window) if case.architecture == "swa" else length
    for tensor in cache[0]["attn_state"]:
        finite(tensor, "cache")
        if tensor.shape[1] != expected_length:
            raise NumericalFailure("Wrong retained cache length")
    if case.architecture == "swa":
        sizes = cache_metrics(cache)
        if sizes["state_allocated_bytes"] != sizes["state_logical_bytes"]:
            raise NumericalFailure("SWA retains storage outside its logical window")


def reference_gate(layer, case, length=None):
    """Same-weight forward and all-parameter backward against an oracle.

    NSA dynamic selection is checked for forward. Its gradient comparison fixes
    identical block indices in both paths, since top-k is discrete. NSA's oracle
    shares upstream pooling and FA2 window kernels; it is not an independent CPU oracle.
    """
    if case.architecture in ("linear", "gla"):
        from benchmarks.recurrent_checks import reference_gate_recurrent
        return reference_gate_recurrent(layer, case, length)

    from src.kernels.attention import eager_attention

    dtype = next(layer.parameters()).dtype
    if length is None:
        length = min(case.length, case.window + 1 if case.architecture == "swa" else 193)
    x = torch.randn(1, length, case.width, device="cuda", dtype=dtype, requires_grad=True)
    reference = deepcopy(layer)
    if case.architecture != "nsa":
        reference.float()
    xr = x.detach().to(next(reference.parameters()).dtype).requires_grad_()
    layer.train()
    reference.train()

    def dense_reference():
        base = reference.layer
        q, k, v = (p(xr).unflatten(-1, (-1, case.head_dim))
                   for p in (base.q_proj, base.k_proj, base.v_proj))
        q, k = base.rotary(q, k, max_seqlen=length)
        return base.o_proj(eager_attention(q, k, v, window=base.window_size).flatten(2))

    checks = {}
    if case.architecture == "nsa":
        from fla.ops.nsa.naive import naive_nsa
        from fla.ops.nsa.parallel import parallel_nsa

        # Include enough blocks for top-k to actually exclude history on long cases.
        dynamic_length = min(case.length, case.block_size * (case.block_counts + 1) + 1)
        with torch.no_grad():
            xd = torch.randn(1, dynamic_length, case.width, device="cuda", dtype=dtype)
            actual = layer(xd)
            with patch("fla.layers.nsa.parallel_nsa", naive_nsa):
                expected = reference(xd)
            checks["dynamic_forward_rms"] = compare(actual, expected, "NSA dynamic", dtype)
        del xd, actual, expected
        current = torch.arange(length, device=x.device) // case.block_size
        indices = (current[:, None] - torch.arange(case.block_counts - 1, -1, -1, device=x.device))
        indices = indices.clamp_min(-1)[None, :, None, :].expand(1, -1, case.kv_heads, -1).contiguous()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*overriding the selection.*")
            with patch("fla.layers.nsa.parallel_nsa", partial(parallel_nsa, block_indices=indices)):
                y = layer(x)
            with patch("fla.layers.nsa.parallel_nsa", partial(naive_nsa, block_indices=indices)):
                yr = reference(xr)
    else:
        y, yr = layer(x), dense_reference()
    checks["forward_rms"] = compare(y, yr, "oracle forward", dtype)
    upstream = torch.randn_like(y)
    names = ["input", *dict(layer.named_parameters())]
    grads = torch.autograd.grad(y, (x, *layer.parameters()), upstream)
    refs = torch.autograd.grad(yr, (xr, *reference.parameters()), upstream.to(yr.dtype))
    checks["gradient_rms"] = {
        name: compare(g, r, name, dtype, gradient=True)
        for name, g, r in zip(names, grads, refs)
    }
    with torch.no_grad():
        layer.eval()
        original = layer(x.detach())
        changed = x.detach().clone()
        half = length // 2
        changed[:, half:] = torch.randn_like(changed[:, half:])
        changed_out = layer(changed)
        error = relative_rms(changed_out[:, :half], original[:, :half])
        if not error <= 1e-3:
            raise NumericalFailure(f"Causality RMS={error}")
    checks.update(reference_length=length, causality_rms=error)
    return checks
