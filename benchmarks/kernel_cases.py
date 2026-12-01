"""Inputs and backend selection for the kernel comparison command."""

from functools import partial

import torch
import torch.nn.functional as F

from src.kernels.attention import eager_attention, fa2_attention, fa4_attention, sdpa_attention

FULL_KV_HEADS = {"full_mha": 16, "full_gqa": 4, "full_mqa": 1}
RECURRENT = ("linear", "gla", "gdn", "kda")
ARCHITECTURES = (*FULL_KV_HEADS, "mla", "nsa", *RECURRENT)
BACKENDS = ("eager", "fa2", "sdpa", "fa4", "fla", "reference")
SDPA_BACKENDS = ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH")


class UnsupportedKernel(Exception):
    """The selected backend cannot run the requested case."""


def kernel_for(architecture, backend, sdpa_backend):
    if architecture in FULL_KV_HEADS or architecture == "mla":
        kernels = {"eager": eager_attention, "fa2": fa2_attention}
        if architecture in FULL_KV_HEADS:
            kernels.update(fa4=fa4_attention, sdpa=partial(sdpa_attention, backend=sdpa_backend))
        if backend in kernels:
            return kernels[backend]
    elif architecture == "nsa" and backend in ("reference", "fla"):
        # FLA 0.6.0 NSA reference and Triton paths. The reference itself uses
        # upstream pooling and FA2 for the local branch.
        # https://github.com/fla-org/flash-linear-attention/tree/v0.6.0/fla/ops/nsa
        from fla.ops.nsa.naive import naive_nsa
        from fla.ops.nsa.parallel import parallel_nsa

        kernel = naive_nsa if backend == "reference" else parallel_nsa
        return partial(kernel, block_size=64, block_counts=16, window_size=512)
    elif architecture in RECURRENT and backend in ("eager", "fla"):
        return recurrent_kernel(architecture, backend)
    raise UnsupportedKernel(f"{backend} is unavailable for {architecture}")


def recurrent_kernel(architecture, backend):
    if architecture == "linear":
        # https://github.com/fla-org/flash-linear-attention/tree/v0.6.0/fla/ops/linear_attn
        from fla.ops.linear_attn import chunk_linear_attn
        from fla.ops.linear_attn.naive import naive_chunk_linear_attn

        if backend == "eager":
            def linear_reference(q, k, v):
                inputs = tuple(pad_to_chunk(t.float()) for t in (q, k, v))
                return naive_chunk_linear_attn(*inputs, normalize=True)[:, :q.size(1)].to(v.dtype)
            return linear_reference
        return lambda q, k, v: chunk_linear_attn(q, k, v, normalize=True)[0]
    if architecture == "gla":
        # https://github.com/fla-org/flash-linear-attention/tree/v0.6.0/fla/ops/gla
        from fla.ops.gla import chunk_gla
        from fla.ops.gla.naive import naive_recurrent_gla

        op = naive_recurrent_gla if backend == "eager" else chunk_gla
        return lambda q, k, v, g: op(q, k, v, g)[0]

    if architecture == "gdn":
        # https://github.com/fla-org/flash-linear-attention/tree/v0.6.0/fla/ops/gated_delta_rule
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.gated_delta_rule.naive import naive_chunk_gated_delta_rule

        op = naive_chunk_gated_delta_rule if backend == "eager" else chunk_gated_delta_rule
        return lambda q, k, v, g, beta: op(q, k, v, g=g, beta=beta)[0].to(v.dtype)

    # https://github.com/fla-org/flash-linear-attention/tree/v0.6.0/fla/ops/kda
    from fla.ops.kda import chunk_kda
    from fla.ops.kda.naive import naive_chunk_kda

    if backend == "eager":
        def kda_reference(q, k, v, g, beta):
            q_pad, k_pad, v_pad, g_pad, beta_pad = map(pad_to_chunk, (q, k, v, g, beta))
            out, _ = naive_chunk_kda(q_pad, k_pad, v_pad, g=g_pad, beta=beta_pad)
            return out[:, :q.size(1)]
        return kda_reference
    return lambda q, k, v, g, beta: chunk_kda(q, k, v, g=g, beta=beta)[0]


def pad_to_chunk(tensor):
    """Pad only the sequence axis for the FLA references requiring full 64-token chunks."""
    padding = -tensor.size(1) % 64
    if padding:
        return F.pad(tensor, (0, 0) * (tensor.ndim - 2) + (0, padding))
    return tensor


def head_counts(architecture):
    return 16, FULL_KV_HEADS.get(architecture, 1 if architecture == "nsa" else 16)


def make_inputs(architecture, batch, length, head_dim, dtype, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    query_heads, kv_heads = head_counts(architecture)
    key_dim = 2 * head_dim if architecture == "mla" else head_dim

    def random(heads, *dims):
        return torch.randn(batch, length, heads, *dims, generator=generator, device=device)

    q, k = random(query_heads, key_dim), random(kv_heads, key_dim)
    v = random(kv_heads, head_dim)
    if architecture == "linear":
        q, k = F.elu(q) + 1, F.elu(k) + 1
    elif architecture in ("gdn", "kda"):
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    inputs = q.to(dtype), k.to(dtype), v.to(dtype)

    if architecture == "nsa":
        return (*inputs, *(random(query_heads).sigmoid().to(dtype) for _ in range(3)))
    if architecture == "gla":
        return (*inputs, (F.logsigmoid(random(query_heads, head_dim)) / 16).to(dtype))
    if architecture in ("gdn", "kda"):
        dims = (head_dim,) if architecture == "kda" else ()
        decay = F.logsigmoid(random(query_heads, *dims)) / 16
        return (*inputs, decay, random(query_heads).sigmoid())
    return inputs
