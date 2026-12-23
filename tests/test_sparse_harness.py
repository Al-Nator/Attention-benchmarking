"""CPU regression tests for experiment isolation, accounting and reporting."""

import json
from pathlib import Path
import sys

import pytest
import torch

from benchmarks.sparse_config import Case, expand_suite
from benchmarks.sparse_checks import NumericalFailure, cache_metrics, compare
from benchmarks.sparse_report import crossovers, speedups
from benchmarks.sparse_suite import load_records, run_process


def test_protocol_series_caps_and_matched_heads():
    config = json.loads(Path("configs/swa_nsa_af.json").read_text())
    cases = list(expand_suite(config))
    assert len(cases) == len({case.config_id for _, case in cases})
    assert all(c.length <= 8192 for series, c in cases if series == "A" and c.batch == 16)
    assert all(c.length <= 32768 for series, c in cases if series == "A" and c.batch == 4)
    assert all(c.length <= 16384 for series, c in cases if series == "F" and c.batch == 32)
    assert Case("swa", "decode").kv_heads == Case("full_gqa", "decode").kv_heads
    assert Case("nsa", "decode").kv_heads == Case("full_mqa", "decode").kv_heads


def test_invalid_nsa_group_and_selection_budget_fail_early():
    with pytest.raises(ValueError):
        Case("nsa", "prefill", heads=8)
    with pytest.raises(ValueError):
        Case("nsa", "prefill", block_counts=33)


def test_memory_counts_retained_storage_and_deduplicates_aliases():
    backing = torch.zeros(100)
    view = backing[10:20]
    metrics = cache_metrics([{"attn_state": (view, view)}])
    assert metrics["state_logical_bytes"] == 40
    assert metrics["state_allocated_bytes"] == 400


def test_decode_error_is_detected_without_prefill_dilution():
    expected = torch.ones(1, 608, 4)
    actual = expected.clone()
    actual[:, 600:] *= 1.08
    compare(actual, expected, "old aggregate", torch.bfloat16)
    with pytest.raises(NumericalFailure):
        compare(actual[:, 600:], expected[:, 600:], "decode suffix", torch.bfloat16)


def test_worker_timeout_and_missing_result_are_explicit(tmp_path):
    result = run_process([sys.executable, "-c", "import time; time.sleep(10)"],
                         0.1, tmp_path / "timeout.log")
    assert result["status"] == "TIMEOUT"
    result = run_process([sys.executable, "-c", "print('compiler output')"],
                         5, tmp_path / "bad.log")
    assert result["status"] == "ERROR"


def test_worker_result_survives_compiler_logging(tmp_path):
    script = 'import json; print("build log"); print(json.dumps({"status":"OK"}))'
    result = run_process([sys.executable, "-c", script], 5, tmp_path / "good.log")
    assert result["status"] == "OK"


def test_resume_recovers_only_a_torn_final_record(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text('{"status":"OK"}\n{"sta')
    assert load_records(path) == [{"status": "OK"}]
    assert path.read_text() == '{"status":"OK"}\n'
    path.write_text('{bad json}\n{"status":"OK"}\n')
    with pytest.raises(ValueError):
        load_records(path)


def test_oom_baseline_is_not_an_infinite_speedup():
    from dataclasses import asdict
    def row(architecture, length, status, latency):
        return {"architecture": architecture, "mode": "prefill", "B": 4, "dtype": "bf16",
                "case": asdict(Case(architecture, "prefill", length=length)), "status": status,
                "latency_p50_ms": latency, "latency_p10_ms": latency, "latency_p90_ms": latency,
                "timing_stable": True}
    rows = [row("swa", n, "OK", 1) for n in (128, 512, 1024)]
    rows += [row("full_gqa", 128, "OK", 2), row("full_gqa", 512, "OOM", None),
             row("full_gqa", 1024, "OK", 2)]
    ratios = speedups(rows)
    assert ratios[1]["speedup"] is None
    assert crossovers(ratios)[0]["first_sustained_win_length"] is None


def test_decode_repeats_restore_both_values_and_position(monkeypatch):
    from types import SimpleNamespace
    from benchmarks.sparse_layers import workload

    class FakeCache(list):
        @classmethod
        def from_legacy_cache(cls, states, seen_tokens):
            obj = cls(states)
            obj.position = seen_tokens
            return obj

    class FakeLayer:
        def eval(self):
            return self

        def prefill(self, x, reserve=1):
            return x, FakeCache.from_legacy_cache(({"attn_state": (torch.ones(1),)},), x.size(1))

        def decode_step(self, x, cache):
            cache[0]["attn_state"][0].add_(1)
            cache.position += 1
            return x, cache

    monkeypatch.setitem(sys.modules, "fla.models.utils", SimpleNamespace(Cache=FakeCache))
    case = Case("swa", "decode", length=128, batch=1)
    layer = FakeLayer()
    _, initial = layer.prefill(torch.zeros(1, 128, 1))
    prepare, call = workload(layer, torch.zeros(1, 1, 1), case, initial)
    for _ in range(3):
        cache = prepare()
        assert cache.position == 128
        assert cache[0]["attn_state"][0].item() == 1
        _, updated = call(cache)
        assert updated.position == 129
        assert updated[0]["attn_state"][0].item() == 2
    assert initial.position == 128
    assert initial[0]["attn_state"][0].item() == 1


def test_suite_blocks_failed_smoke_and_resumes_completed_work(tmp_path, monkeypatch):
    from benchmarks import sparse_suite
    config = {"architectures": ["swa", "nsa"], "series": [
        {"name": "A", "modes": ["prefill"], "batches": [1], "lengths": [512]}]}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "synthetic-test-only"
    monkeypatch.setattr(sparse_suite, "preflight", lambda: {"gpu": "SYNTHETIC TEST"})
    calls = []

    def fake_worker(command, timeout, log):
        case = json.loads(command[command.index("--case") + 1])
        calls.append(case)
        return {"status": "UNSUPPORTED" if case["architecture"] == "nsa" else "OK"}

    monkeypatch.setattr(sparse_suite, "run_process", fake_worker)
    argv = ["suite", "--config", str(path), "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    assert sparse_suite.main() == 1
    assert len(calls) == 5  # two smoke shapes per architecture + one admitted measurement
    assert len(json.loads((output / "blocked_cases.json").read_text())) == 1
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    assert sparse_suite.main() == 1
    assert len(calls) == 5
