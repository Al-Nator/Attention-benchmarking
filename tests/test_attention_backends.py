"""GPU comparisons for the additional attention backends and compressed MLA."""

import pytest
import torch

from src.kernels.attention import fa2_attention, fa4_attention, sdpa_attention
from src.metrics import relative_rms

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("kv_heads", [16, 4, 1], ids=["mha", "gqa", "mqa"])
@pytest.mark.parametrize("backend", ["sdpa", "fa4"])
def test_extra_full_attention_backends_match_fa2(backend, kv_heads):
    if backend == "fa4":
        pytest.importorskip("flash_attn.cute")
    torch.manual_seed(42)
    q, k, v = (
        torch.randn(1, 127, heads, 64, device="cuda", dtype=torch.bfloat16)
        for heads in (16, kv_heads, kv_heads)
    )
    expected = fa2_attention(q, k, v)
    if backend == "fa4":
        actual = fa4_attention(q, k, v)
    else:
        actual = sdpa_attention(q, k, v, backend="FLASH_ATTENTION")
    assert relative_rms(actual, expected) < 0.02


@pytest.mark.parametrize("fixed_indices", [True, False], ids=["fixed", "dynamic"])
def test_nsa_kernel_matches_fla_reference(fixed_indices):
    # FLA's reference uses FA2 for the local branch, so keep its inputs in BF16.
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/nsa/naive.py
    from fla.ops.nsa.naive import naive_nsa
    from fla.ops.nsa.parallel import parallel_nsa

    torch.manual_seed(42)
    length = 193
    q, k, v = (
        torch.randn(1, length, heads, 32, device="cuda", dtype=torch.bfloat16)
        for heads in (16, 1, 1)
    )
    gates = tuple(torch.rand(1, length, 16, device="cuda", dtype=q.dtype) for _ in range(3))
    inputs = (q, k, v, *gates)
    params = {"block_size": 32, "block_counts": 4, "window_size": 48}
    if fixed_indices:
        current = torch.arange(length, device="cuda") // params["block_size"]
        indices = current[:, None] - torch.arange(3, -1, -1, device="cuda")
        params["block_indices"] = indices.clamp_min(-1)[None, :, None, :].contiguous()

    if fixed_indices:
        with pytest.warns(UserWarning, match="overriding the selection"):
            actual = parallel_nsa(*inputs, **params)
        with pytest.warns(UserWarning, match="overriding the selection"):
            expected = naive_nsa(*inputs, **params)
    else:
        actual = parallel_nsa(*inputs, **params)
        expected = naive_nsa(*inputs, **params)
    assert relative_rms(actual, expected) < 0.02


@torch.no_grad()
def test_swa_prefill_releases_storage_outside_window():
    from src.models import build

    layer = build("swa").eval()
    x = torch.randn(1, 600, 1024, device="cuda", dtype=torch.bfloat16)
    _, cache = layer.prefill(x)
    for t in cache[0]["attn_state"]:
        assert t.size(1) == layer.layer.window_size
        assert t.untyped_storage().nbytes() == t.nbytes


@pytest.mark.parametrize("backend", ["sdpa_math", "flashinfer"])
@torch.no_grad()
def test_mla_compressed_cache_matches_expanded_layer(backend):
    from src.models import build
    from src.models.mla.naive import NaiveLatentDecode
    from src.models.mla.optimized import PAGE_SIZE

    if backend == "flashinfer":
        pytest.importorskip("flashinfer.mla")
    torch.manual_seed(42)
    layer = build("mla").eval()
    if backend == "sdpa_math":
        layer = NaiveLatentDecode(layer.layer).eval()
    prefix_len = PAGE_SIZE - 1
    x = torch.randn(2, prefix_len + 4, 1024, device="cuda", dtype=torch.bfloat16)
    expanded = layer(x)
    prefilled, cache = layer.prefill(x[:, :prefix_len], reserve=4)
    assert relative_rms(prefilled, expanded[:, :prefix_len]) < 0.02
    assert cache["ckv"].shape == (2, 2, PAGE_SIZE, 512)
    assert cache["kpe"].shape == (2, 2, PAGE_SIZE, 64)
    assert layer.state_bytes(cache) == 2 * 2 * PAGE_SIZE * (512 + 64) * x.element_size()

    outputs = []
    for position in range(prefix_len, x.size(1)):
        output, cache = layer.decode_step(x[:, position:position + 1], cache)
        outputs.append(output)
    assert cache["length"] == x.size(1)
    assert relative_rms(torch.cat(outputs, dim=1), expanded[:, prefix_len:]) < 0.02
