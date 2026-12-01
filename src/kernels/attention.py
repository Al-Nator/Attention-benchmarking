"""Adapters for published attention kernels with a common [B, T, H, D] layout."""

from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import pad, scaled_dot_product_attention


# FLA 0.6.0 eager softmax attention reference for sequence inputs.
# https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/attn/naive.py
def eager_attention(q, k, v, *, window=None):
    from fla.ops.attn.naive import naive_parallel_attn

    return naive_parallel_attn(q, k, v, window_size=window)[0]


# FlashAttention 2.8.3 public API. The V padding adapts expanded MLA to FA2's layout.
# https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/flash_attn/flash_attn_interface.py
def fa2_attention(q, k, v, *, scale=None):
    from flash_attn import flash_attn_func

    value_dim = v.size(-1)
    if value_dim < q.size(-1):
        v = pad(v, (0, q.size(-1) - value_dim))
    return flash_attn_func(q, k, v, causal=True, softmax_scale=scale)[..., :value_dim]


# PyTorch SDPA with an explicitly selected backend, including the MATH reference.
# https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html
def sdpa_attention(q, k, v, *, backend, causal=True, scale=None):
    if causal and q.size(1) != k.size(1):
        raise ValueError("This SDPA baseline requires equal query and key sequence lengths")
    with sdpa_kernel(getattr(SDPBackend, backend)):
        return scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=causal, enable_gqa=q.size(2) != k.size(2), scale=scale,
        ).transpose(1, 2)


# FlashAttention 4.0.0b40 CuTe DSL API.
# https://github.com/Dao-AILab/flash-attention/blob/68bd095cdd338c5171bccb9c200529f3620b85c9/flash_attn/cute/interface.py
def fa4_attention(q, k, v):
    from flash_attn.cute import flash_attn_func

    out, _ = flash_attn_func(q, k, v, causal=True)
    return out
