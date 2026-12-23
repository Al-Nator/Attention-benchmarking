import pytest
import torch

from benchmarks.sparse_config import Case
from benchmarks.sparse_checks import reference_gate
from benchmarks.sparse_layers import build_layer, validate_actual_shape

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("architecture", ["linear", "gla"])
@pytest.mark.parametrize("length,seed,batch", [(63, 42, 1), (129, 43, 2), (511, 44, 1)])
def test_recurrent_oracle_and_decode(architecture, length, seed, batch):
    torch.manual_seed(seed)
    case = Case(architecture, "decode", length=length, seed=seed, batch=batch)
    layer = build_layer(case)
    reference_gate(layer, case, length=min(length, 129))
    x = torch.randn(batch, length + 32, case.width, device="cuda", dtype=torch.bfloat16)
    validate_actual_shape(layer, x, case)
