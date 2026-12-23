"""CPU checks for numerical validation, including degenerate references."""

import math

import pytest
import torch

from src.metrics import relative_rms


def test_identical_zero_tensors_have_zero_error():
    assert relative_rms(torch.zeros(8), torch.zeros(8)) == 0


def test_nonzero_output_against_zero_reference_fails_tolerance():
    assert relative_rms(torch.ones(8), torch.zeros(8)) > 0.02


def test_relative_error_is_scale_invariant_away_from_zero():
    reference = torch.tensor([1.0, -2.0, 3.0])
    assert relative_rms(reference * 1.1, reference) == pytest.approx(0.1)
    assert relative_rms(reference * 11, reference * 10) == pytest.approx(0.1)


def test_broadcastable_shapes_are_rejected():
    with pytest.raises(ValueError, match="Shape mismatch"):
        relative_rms(torch.ones(2, 1), torch.ones(2, 3))


def test_nan_is_not_reported_as_a_match():
    assert math.isnan(relative_rms(torch.tensor([float("nan")]), torch.ones(1)))
