"""SWA/NSA ownership checks: three seeds, oracle gradients and cache boundaries."""

import pytest
import torch

from benchmarks.sparse_config import Case
from benchmarks.sparse_checks import reference_gate
from benchmarks.sparse_layers import build_layer, validate_actual_shape

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("architecture", ["full_mha", "full_gqa", "full_mqa", "swa", "nsa"])
@pytest.mark.parametrize("length,seed,batch", [(63, 42, 1), (129, 43, 2), (511, 44, 1)])
def test_sparse_layer_oracle_and_decode(architecture, length, seed, batch):
    torch.manual_seed(seed)
    case = Case(architecture, "decode", length=length, seed=seed, batch=batch)
    layer = build_layer(case)
    reference_gate(layer, case, length=length)
    x = torch.randn(batch, length + 32, case.width, device="cuda", dtype=torch.bfloat16)
    validate_actual_shape(layer, x, case)


def test_nsa_dynamic_selection_with_more_history_than_topk_budget():
    torch.manual_seed(44)
    case = Case("nsa", "prefill", length=1089, batch=1, seed=44)
    reference_gate(build_layer(case), case)
