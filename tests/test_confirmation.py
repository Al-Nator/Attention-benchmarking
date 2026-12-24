"""Protocol checks for the independent RTX confirmation set."""
from pathlib import Path

import pytest

from benchmarks.confirmation import COHORT, plan
from training.transfer import logical_bytes


def test_extension_state_bytes():
    assert logical_bytes("mamba", 512) == logical_bytes("mamba", 2048) == 160 * 1024
    for length in (32, 512, 2048):
        assert logical_bytes("full_mqa", length) * 4 == logical_bytes("full_gqa", length)
        assert logical_bytes("full_gqa", length) * 4 == logical_bytes("full_mha", length)


def test_confirmation_selection():
    if not Path("results/study/gpu_4090.csv").exists():
        pytest.skip("Needs the first study table")
    cases = plan()
    assert len(cases) == 47 and sum(cases.values()) == 15
    for arch in COHORT:
        assert sum(name == arch for name, *_ in cases) == 9
    for _, mode, batch, length in cases:
        assert ("full_mha", mode, batch, length) in cases


def test_archived_confirmation():
    root = Path("results/confirmation-4090")
    if not (root / "SHA256SUMS").exists():
        pytest.skip("Needs the completed follow-up study")
    from benchmarks.confirmation_report import confirmation
    from benchmarks.extra_report import timings

    original = timings(Path("results/extra-4090/extra-gpu"))
    assert plan(original) == plan()
    tables = confirmation(root, original)
    rows = tables["confirmation"]
    assert len(rows) == 47 and sum(r["original_unstable"] for r in rows) == 15
    assert len(tables["warmup"]) == 47 and all(r['warmup'] == 100 for r in tables['warmup'])
    assert len(tables["quality_extension"]) == 9
    assert sum(r["n"] for r in tables["quality_extension"]) == 27
    assert len(tables["transfer_extension"]) == 51
