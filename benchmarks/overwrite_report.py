"""Audit per-example predictions and group them by the distance to the last write."""
import json
from statistics import mean, stdev

import numpy as np

from training.overwrite_distance import GAPS, fingerprint, original, paired_inputs
from training.recall_report import MODELS, SEEDS


def distance(x, y):
    """Count complete writes after the last occurrence of the queried key."""
    keys = x[:, :-1:2].numpy()
    matches = keys == x[:, -1:].numpy()
    if not matches.any(axis=1).all():
        raise ValueError("Missing query key")
    gap = matches[:, ::-1].argmax(axis=1)
    values = x[:, 1::2].numpy()
    if not np.array_equal(values[np.arange(len(x)), -1-gap], y.numpy()):
        raise ValueError("Target differs from last write")
    return gap


def predictions(row, label, digest, size):
    case = row['cases'][label]
    pred = np.asarray(case['predictions'])
    if (case['input_sha256'] != digest or pred.shape != (size,)
            or pred.dtype.kind not in 'iu' or (pred < 0).any() or (pred >= 128).any()):
        raise ValueError(f'Invalid predictions for {label}')
    return pred


def summarize(folder, weights, runs):
    hashes = {name: h for h, name in (line.split() for line in
              (weights / 'SHA256SUMS').read_text().splitlines())}
    epochs = {(r['model'], r['seed']): r['epoch'] for r in runs if r['task'] == 'overwrite'}
    predictions_by_model = {}
    versions = set()
    for arch in MODELS:
        records = []
        for seed in SEEDS:
            name = f'{arch}-overwrite-{seed}'
            r = json.loads((folder / (name + '.json')).read_text())
            if ((r['arch'], r['seed'], r['epoch'], r['backend'], r['sha256']) !=
                    (arch, seed, epochs[arch, seed], 'cpu-fp32', hashes[name + '.pt'])
                    or set(r['cases']) != {'original', *map(str, GAPS)}):
                raise ValueError(f'Unmatched checkpoint or evaluation grid: {name}')
            versions.add(r['torch'])
            records.append(r)
        predictions_by_model[arch] = records
    if len(versions) != 1:
        raise ValueError('Mixed PyTorch versions in distance experiment')

    rows = []
    for label, x, y in [('original', *original()), *paired_inputs()]:
        gap = distance(x, y)
        target, last = y.numpy(), x[:, -2].numpy()
        if label == 'original':
            masks = {'0': gap == 0, '1-3': (gap >= 1) & (gap <= 3),
                     '4-7': (gap >= 4) & (gap <= 7), '8+': gap >= 8,
                     'all': gap >= 0, 'different': target != last}
        else:
            if not (gap == int(label)).all():
                raise ValueError('Misplaced update')
            masks = {label: gap == int(label)}
        digest = fingerprint(x)
        for arch in [*MODELS, 'last_value']:
            pred = (last[None, :] if arch == 'last_value' else
                    np.stack([predictions(r, label, digest, len(x))
                              for r in predictions_by_model[arch]]))
            for bucket, mask in masks.items():
                scores = (pred[:, mask] == target[mask]).mean(axis=1).tolist()
                rows.append(dict(protocol='original' if label == 'original' else 'paired',
                                 gap=bucket, arch=arch, n=int(mask.sum()), accuracy=mean(scores),
                                 sd=stdev(scores) if len(scores) > 1 else None,
                                 predict_last=float((pred[:, mask] == last[mask]).mean()),
                                 **{f'seed{s}': scores[j] if len(scores) > 1 else None
                                    for j, s in enumerate(SEEDS)}))
    return rows
