"""Checks that every layer behaves as a causal layer with a working decode path.

Follows docs/benchmark_protocol.md, section 8. Needs a GPU.
"""

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("requires a CUDA device", allow_module_level=True)


from src.metrics import relative_rms
from src.models import LAYERS, build

# The length is not a multiple of any chunk size and is longer than the SWA window (512),
# so decoding has to wrap around its ring buffer.
BATCH, LENGTH, D_MODEL = 2, 600, 1024
TOLERANCE = 2e-2  # relative RMS allowed for bf16 outputs, section 8.3


def random_input(length):
    return torch.randn(BATCH, length, D_MODEL, device="cuda", dtype=torch.bfloat16)


@pytest.fixture(params=LAYERS)
def layer(request):
    if request.param in ("pararnn", "flashrnn"):
        pytest.importorskip(request.param)
    if request.param == "mamba":
        pytest.importorskip("mamba_ssm", reason="Install the optional Mamba extension")
    torch.manual_seed(42)
    return build(request.param, D_MODEL)


def test_forward_and_backward(layer):
    x = random_input(LENGTH).requires_grad_()
    y = layer(x)
    y.backward(torch.randn_like(y))

    assert y.shape == x.shape
    assert y.isfinite().all()
    assert x.grad.isfinite().all()


def test_causality(layer):
    """Changing future tokens must not change the outputs before them."""
    half = LENGTH // 2
    x = random_input(LENGTH)
    changed = x.clone()
    changed[:, half:] = random_input(LENGTH - half)

    layer.eval()
    with torch.no_grad():
        y, y_changed = layer(x), layer(changed)

    assert relative_rms(y_changed[:, :half], y[:, :half]) < 1e-3


def test_decode_matches_forward(layer):
    """Prefill followed by step-by-step decoding must reproduce one full pass."""
    if getattr(layer, "decode_backend", None) == "flashinfer_fa2":
        pytest.importorskip("flashinfer.mla")
    steps = 32
    x = random_input(LENGTH + steps)

    layer.eval()
    with torch.no_grad():
        expected = layer(x)
        y, state = layer.prefill(x[:, :LENGTH], reserve=steps)
        assert relative_rms(y, expected[:, :LENGTH]) < TOLERANCE
        outputs = []
        for t in range(LENGTH, LENGTH + steps):
            y_t, state = layer.decode_step(x[:, t : t + 1], state)
            assert relative_rms(y_t, expected[:, t : t + 1]) < TOLERANCE
            outputs.append(y_t)

    assert relative_rms(torch.cat(outputs, dim=1), expected[:, LENGTH:]) < TOLERANCE
    assert layer.state_bytes(state) > 0
