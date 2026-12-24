from benchmarks.unified import ARCHS, MODES, grid
from training.transfer import logical_bytes


def test_equal_grid():
    jobs = list(grid())
    assert len(set(jobs)) == len(jobs) == 195
    assert len(ARCHS) == 13
    for model in ARCHS:
        for mode in MODES:
            assert {(b, l) for a, m, b, l in jobs if (a, m) == (model, mode)} == {
                (1, 512), (1, 4096), (1, 16384), (4, 512), (4, 4096)}


def test_nonlinear_state_size_for_two_layers():
    for model in ("flashrnn", "pararnn"):
        assert logical_bytes(model, 512) == logical_bytes(model, 16384) == 8192


def test_prior_training_cohorts():
    from pathlib import Path
    from benchmarks.unified_report import archive, logs

    import pytest
    if not Path("results/recall-6c7f63c/SHA256SUMS").is_file():
        pytest.skip("Training logs excluded from runtime container")
    runs = logs(archive(Path("results")), weights=False)
    assert len({(r["model"], r["task"], r["seed"]) for r in runs}) == 99


def test_reject_device_mix():
    from pathlib import Path
    import json
    import pytest
    from benchmarks.unified_report import sample

    base = Path("results/unified-a100")
    if not (base/"SHA256SUMS").is_file():
        pytest.skip("Unified measurements are not bundled")
    job = next(grid())
    row = json.loads((base/"layers"/"{}-{}-b{}-l{}.json".format(*job)).read_text())
    meta = json.loads((base/"manifest.json").read_text())
    sample(row, job, meta)
    with pytest.raises(ValueError):
        sample(dict(row, device_uuid="another-device"), job, meta)
    with pytest.raises(ValueError):
        sample(dict(row, warmup=1), job, meta)
    row["latency_samples_ms"][0].pop()
    with pytest.raises(ValueError):
        sample(row, job, meta)
