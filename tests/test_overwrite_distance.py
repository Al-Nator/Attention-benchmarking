"""Check the Overwrite data and report without model weights or CUDA."""
import pytest
import torch

from benchmarks.overwrite_report import distance, predictions, summarize
from training.overwrite_distance import GAPS, original, paired_inputs
from training.recall_report import audit


def test_update_moves_without_changing_distractors():
    reference = None
    for label, x, y in paired_inputs(n=64):
        pairs = x[:, :-1].view(64, 32, 2)
        query = x[:, -1]
        match = pairs[:, :, 0] == query[:, None]
        assert (match.sum(1) == 2).all() and match[:, 0].all()
        assert (distance(x, y) == int(label)).all()
        old = pairs[:, 0, 1]
        assert (old != y).all()
        stream = pairs[~match].view(64, 30, 2)
        assert not (stream[:, :, 1] == y[:, None]).any()
        assert not (stream[:, :, 1] == old[:, None]).any()
        assert ((x[:, -2] == y) == (int(label) == 0)).all()
        row = torch.cat((stream.flatten(1), old[:, None], query[:, None], y[:, None]), dim=1)
        if reference is None:
            reference = row
        torch.testing.assert_close(row, reference)


def test_original_test_partition_and_targets():
    x, y = original()
    gap = distance(x, y)
    assert [(gap == 0).sum(), ((gap > 0) & (gap <= 3)).sum(),
            ((gap >= 4) & (gap <= 7)).sum(), (gap >= 8).sum()] == [211, 427, 324, 318]
    assert (x[:, -2] == y).sum() == 218
    with pytest.raises(ValueError, match='last write'):
        distance(x, y+1)
    x[:, -1] = -1
    with pytest.raises(ValueError, match='Missing'):
        distance(x, y)


@pytest.mark.parametrize('bad', [[128], [-1], [1.5], [2, 3]])
def test_prediction_audit(bad):
    row = {'cases': {'0': {'predictions': bad, 'input_sha256': 'x'}}}
    with pytest.raises(ValueError):
        predictions(row, '0', 'x', 1)
    with pytest.raises(ValueError):
        predictions(row, '0', 'wrong', len(bad))


def test_published_distance_report():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / 'results'
    if not (root / 'overwrite-distance').exists():
        pytest.skip('Docker image does not include published data')
    weights = root / 'recall-6c7f63c'
    rows = summarize(root / 'overwrite-distance', weights, audit(weights, False, False))
    assert len(rows) == (len(GAPS)+6)*6
    for row in rows:
        if row['arch'] == 'last_value':
            assert row['predict_last'] == 1
            if row['protocol'] == 'paired':
                assert row['accuracy'] == float(row['gap'] == '0')
        elif row['protocol'] == 'paired' and row['gap'] != '0':
            assert row['predict_last'] + row['accuracy'] <= 1 + 1e-12
        if row['gap'] == '0':
            assert row['accuracy'] == pytest.approx(row['predict_last'])
