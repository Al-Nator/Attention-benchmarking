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
