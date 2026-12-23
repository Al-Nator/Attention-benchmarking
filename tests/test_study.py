"""Small deterministic tests without FLA, a GPU or any saved weights."""
import hashlib
import json

import pytest
import torch

from benchmarks.study import grid
from src.compact import compact
from training.recall_suite import complete, manifest
from training.transfer import LENGTHS, logical_bytes, paired


def test_grid_has_unique_jobs_and_matched_modes():
    cases = list(grid())
    assert len({c.config_id for c in cases}) == len(cases) == 429
    assert all(c.batch * c.length <= 131072 and c.width == 1024 for c in cases)
    assert all(sum(c.mode == mode for c in cases) == 143
               for mode in ("forward_backward", "prefill", "decode"))


def test_contiguous_slice_retains_prefix_storage():
    prefix = torch.randn(1, 257, 16, 64, dtype=torch.bfloat16)
    z = prefix[:, -1:].contiguous()
    assert z.untyped_storage().nbytes() == prefix.nbytes
    kv = torch.zeros(1, 16, 64, 64)
    cache = [{"recurrent_state": (kv, z)}]
    new_kv, new_z = compact(cache)[0]["recurrent_state"]
    assert kv is new_kv and torch.equal(z, new_z)
    assert new_z.untyped_storage().nbytes() == z.nbytes
    assert compact(cache)[0]["recurrent_state"][1] is new_z


@pytest.mark.parametrize("task", LENGTHS)
def test_paired_examples(task):
    labels = None
    for length in LENGTHS[task]:
        x, y = paired(task, length, 16)
        assert x.shape == y.shape == (16, length)
        assert torch.equal(x, paired(task, length, 16)[0])
        if labels is None:
            labels = y[y != -100]
        assert torch.equal(labels, y[y != -100])
        for row, target in zip(x, y):
            if task == "mqar":
                table = dict(zip(row[:8:2].tolist(), row[1:8:2].tolist()))
                assert len(table) == 4 and not set(table).intersection(row[8:-8].tolist())
                assert [table[k] for k in row[-8::2].tolist()] == target[-8::2].tolist()
            elif task == "overwrite":
                assert row[0] == row[2] == row[-1]
                assert row[1] != row[3] == target[-1]
                assert row[-1] not in row[4:-1:2]
            else:
                assert row[-17] == 15 and (row[-16:] == 14).all()
                assert torch.equal(row[row < 14], target[-16:])


def test_two_layer_state_budget():
    assert logical_bytes("linear", 64) == logical_bytes("linear", 2048) == 516 * 1024
    assert logical_bytes("gla", 64) == logical_bytes("full_mha", 64) == 512 * 1024
    assert logical_bytes("swa", 1024) == logical_bytes("swa", 512) == 1024**2
    assert logical_bytes("nsa", 2048) == 1024**2


def test_resume_requires_valid_test_summary(tmp_path):
    p = tmp_path / "run.jsonl"
    for text in ("", '{"test":', '{}', '{"test":{"accuracy":1,"loss":null,"targets":4}}'):
        p.write_text(text)
        assert not complete(p)
    p.write_text(json.dumps({"test": {"accuracy": 0.5, "loss": 1.0, "targets": 4}}))
    assert complete(p)
    manifest(tmp_path)
    assert (tmp_path / "SHA256SUMS").read_text().split() == [
        hashlib.sha256(p.read_bytes()).hexdigest(), p.name]


@pytest.mark.parametrize("backend", ["copy", "triton"])
@torch.inference_mode()
def test_append_does_not_change_prefix(backend):
    from src.reserved_cache import ReservedCache
    if backend == "triton" and not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    device = "cuda" if backend == "triton" else "cpu"
    cache = ReservedCache(3, backend)
    args = dict(layer_idx=0, cache_kwargs={})
    pairs = [torch.randn(3, 10, 271, device=device, dtype=torch.bfloat16) for _ in range(2)]
    cache.update(attn_state=tuple(t[:, :6] for t in pairs), offset=6, **args)
    ptr = [t.data_ptr() for t in cache.storage]
    for i in range(6, 9):
        state = cache.update(attn_state=tuple(t[:, i:i+1] for t in pairs), offset=1, **args)
        assert [t.data_ptr() for t in state["attn_state"]] == ptr
        for expected, actual in zip(pairs, state["attn_state"]):
            assert torch.equal(actual, expected[:, :i+1])
    with pytest.raises(BufferError):
        cache.update(attn_state=tuple(t[:, 9:] for t in pairs), offset=1, **args)
    assert cache.get_seq_length() == 9


def test_swa_intervention_restores_first_value_only_beyond_window():
    from training.portable import swa
    q = torch.zeros(1, 4, 513, 8)
    k = torch.zeros(1, 1, 513, 8)
    v = torch.zeros_like(k)
    v[:, :, 0] = 1
    local = swa(q, k, v)
    full = swa(q, k, v, intervene=True)
    torch.testing.assert_close(local[:, :, :512], full[:, :, :512])
    assert not local[:, :, 512].any()
    torch.testing.assert_close(full[:, :, 512], torch.full_like(full[:, :, 512], 1/513))


def test_silence_only_compression_gate():
    from training.intervention import silence_compression
    logits = torch.randn(4, 17, 48)
    masked = silence_compression(None, None, logits).sigmoid().unflatten(-1, (16, 3))
    assert not masked[..., 0].any()
    assert torch.equal(masked[..., 1:], logits.sigmoid().unflatten(-1, (16, 3))[..., 1:])


@pytest.mark.parametrize("gated", [True, False])
def test_portable_reference_matches_token_updates(gated):
    from training.portable import recurrent
    torch.manual_seed(7)
    q, k, v = torch.rand(3, 2, 4, 65, 8)
    gate = -torch.rand_like(q) if gated else None
    state = torch.zeros(2, 4, 8, 8)
    expected = []
    for i in range(65):
        if gated:
            state *= gate[:, :, i].exp().unsqueeze(-1)
        state += k[:, :, i, :, None] * v[:, :, i, None, :]
        out = (q[:, :, i:i+1] @ state) / 8**0.5
        if not gated:
            out /= (q[:, :, i:i+1] * k[:, :, :i+1].sum(2, keepdim=True)).sum(-1, keepdim=True) / 8**0.5 + 1e-10
        expected.append(out)
    torch.testing.assert_close(recurrent(q, k, v, gate), torch.cat(expected, 2))
