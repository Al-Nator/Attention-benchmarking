"""Checks the optimized kernels against naive references of the same algorithm.

Attention is compared with our eager reference; the recurrent kernels with the
naive versions shipped by their own libraries. Needs a GPU.
"""

import pytest
import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, naive_recurrent_gated_delta_rule
from fla.ops.gla import chunk_gla
from fla.ops.gla.naive import naive_recurrent_gla
from fla.ops.kda import chunk_kda
from fla.ops.kda.naive import naive_recurrent_kda
from fla.ops.linear_attn import chunk_linear_attn
from fla.ops.linear_attn.naive import naive_recurrent_linear_attn
from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

from src.metrics import relative_rms
from src.models.full_attention.naive import NaiveAttention
from src.models.full_attention.optimized import FlashAttention

BATCH, LENGTH, HEADS, HEAD_DIM = 2, 200, 4, 64
OUTPUT_TOLERANCE, GRADIENT_TOLERANCE = 2e-2, 5e-2  # bf16, section 8.3 of the protocol


@pytest.mark.parametrize(
    "config",
    [
        {},  # MHA
        {"num_kv_heads": 4},  # GQA
        {"num_kv_heads": 4, "window": 64},  # SWA
    ],
    ids=["mha", "gqa", "swa"],
)
def test_attention_matches_naive(config):
    torch.manual_seed(42)
    layer = FlashAttention(1024, 16, **config).to("cuda", torch.bfloat16)
    reference = NaiveAttention(1024, 16, **config).cuda()
    reference.load_state_dict(layer.state_dict())  # same weights, kept in fp32

    x = torch.randn(BATCH, LENGTH, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_reference = x.detach().float().requires_grad_()
    y, y_reference = layer(x), reference(x_reference)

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


def test_mamba2_ssd_matches_minimal():
    state_dim, chunk = 64, 64
    x = kernel_inputs(HEAD_DIM).float()
    dt = F.softplus(kernel_inputs().float() - 4)
    A = -torch.rand(HEADS, device="cuda").exp()
    B = torch.randn(BATCH, LENGTH, 1, state_dim, device="cuda")
    C = torch.randn(BATCH, LENGTH, 1, state_dim, device="cuda")

    # the minimal SSD needs a whole number of chunks
    whole = LENGTH - LENGTH % chunk
    x, dt, B, C = x[:, :whole], dt[:, :whole], B[:, :whole], C[:, :whole]

    out = mamba_chunk_scan_combined(x, dt, A, B, C, chunk, D=None)
    reference, _ = ssd_minimal_discrete(x * dt.unsqueeze(-1), A * dt, B, C, chunk)

    # both run in fp32, but Triton multiplies fp32 on tensor cores in TF32 by default
    assert relative_rms(out, reference) < OUTPUT_TOLERANCE
