"""Checks the optimized kernels against naive references of the same algorithm.

Attention is compared with our eager reference; the recurrent kernels with the
naive versions shipped by FLA. Needs a GPU.
"""

from copy import deepcopy

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)

import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, naive_recurrent_gated_delta_rule
from fla.ops.gla import chunk_gla
from fla.ops.gla.naive import naive_recurrent_gla
from fla.ops.kda import chunk_kda
from fla.ops.kda.naive import naive_recurrent_kda
from fla.ops.linear_attn import chunk_linear_attn
from fla.ops.linear_attn.naive import naive_recurrent_linear_attn

from src.kernels.attention import eager_attention
from src.metrics import relative_rms
from src.models.full_attention.optimized import FlashAttention

BATCH, LENGTH, HEADS, HEAD_DIM = 2, 200, 4, 64
OUTPUT_TOLERANCE, GRADIENT_TOLERANCE = 2e-2, 5e-2  # bf16, section 8.3 of the protocol


@pytest.mark.parametrize(
    "config",
    [
        {},  # MHA
        {"num_kv_heads": 4},  # GQA
        {"num_kv_heads": 1},  # MQA
        {"num_kv_heads": 4, "window": 64},  # SWA
    ],
    ids=["mha", "gqa", "mqa", "swa"],
)
def test_attention_matches_naive(config):
    torch.manual_seed(42)
    layer = FlashAttention(1024, 16, **config).to("cuda", torch.bfloat16)
    reference = deepcopy(layer.layer).float()

    x = torch.randn(BATCH, LENGTH, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_reference = x.detach().float().requires_grad_()
    q, k, v = (
        projection(x_reference).unflatten(-1, (-1, reference.head_dim))
        for projection in (reference.q_proj, reference.k_proj, reference.v_proj)
    )
    q, k = reference.rotary(q, k, max_seqlen=LENGTH)
    y = layer(x)
    attention = eager_attention(q, k, v, window=reference.window_size)
    y_reference = reference.o_proj(attention.flatten(2))

    upstream = torch.randn_like(y)
    y.backward(upstream)
    y_reference.backward(upstream.float())

    assert relative_rms(y, y_reference) < OUTPUT_TOLERANCE
    assert relative_rms(x.grad, x_reference.grad) < GRADIENT_TOLERANCE


def kernel_inputs(*shape):
    """Random bf16 tensor of shape [BATCH, LENGTH, HEADS, *shape]."""
    return torch.randn(BATCH, LENGTH, HEADS, *shape, device="cuda", dtype=torch.bfloat16)


def test_linear_attention_matches_naive():
    q, k = F.elu(kernel_inputs(HEAD_DIM)) + 1, F.elu(kernel_inputs(HEAD_DIM)) + 1
    v = kernel_inputs(HEAD_DIM)

    out, _ = chunk_linear_attn(q, k, v, normalize=True)
    reference, _ = naive_recurrent_linear_attn(q.float(), k.float(), v.float(), normalize=True)

    assert relative_rms(out, reference) < OUTPUT_TOLERANCE


def test_gla_matches_naive():
    q, k, v = kernel_inputs(HEAD_DIM), kernel_inputs(HEAD_DIM), kernel_inputs(HEAD_DIM)
    decay = F.logsigmoid(kernel_inputs(HEAD_DIM).float()) / 16  # per-channel log decay

    out, _ = chunk_gla(q, k, v, decay.to(q.dtype))
    reference, _ = naive_recurrent_gla(q.float(), k.float(), v.float(), decay)

    assert relative_rms(out, reference) < OUTPUT_TOLERANCE


@pytest.mark.parametrize(
    "kernel, naive, decay_shape",
    [
        (chunk_gated_delta_rule, naive_recurrent_gated_delta_rule, ()),  # one decay per head
        (chunk_kda, naive_recurrent_kda, (HEAD_DIM,)),  # one decay per channel
    ],
    ids=["gdn", "kda"],
)
def test_delta_rule_matches_naive(kernel, naive, decay_shape):
    q = F.normalize(kernel_inputs(HEAD_DIM).float(), dim=-1)
    k = F.normalize(kernel_inputs(HEAD_DIM).float(), dim=-1)
    v = kernel_inputs(HEAD_DIM).float()
    decay = F.logsigmoid(kernel_inputs(*decay_shape).float()) / 16
    beta = kernel_inputs().float().sigmoid()  # how strongly each token overwrites the memory

    half = [t.bfloat16() for t in (q, k, v)]
    out, _ = kernel(*half, g=decay, beta=beta)
    reference, _ = naive(q, k, v, g=decay, beta=beta)

    assert relative_rms(out, reference) < OUTPUT_TOLERANCE
