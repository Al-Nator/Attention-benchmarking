"""Associative retrieval with last-write semantics."""

import numpy as np
import torch


# Adapted from Imanol Schlag's Fast Weight Transformers (MIT), DataLoader.get_batch.
# https://github.com/ischlag/fast-weight-transformers/blob/ebe13ea2e6409da91d12d22175f4f6efe8bf2f0a/synthetic/associativeRetrievalDataset.py
def generate_overwrite(
    *,
    num_examples: int,
    vocab_size: int,
    seq_len: int,
    seed: int,
    num_keys: int | None = None,
    replace: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave key/value pairs and supervise the last value at the final query.

    The query is sampled uniformly from the write positions as in the original
    task. With replacement, a smaller key vocabulary makes updates more frequent.
    """
    if num_examples < 1:
        raise ValueError("num_examples must be positive")
    if seq_len < 3 or seq_len % 2 == 0:
        raise ValueError("seq_len must fit one or more key/value pairs and a final query")
    num_pairs = (seq_len - 1) // 2
    if num_keys is None:
        num_keys = vocab_size // 2
    if not 0 < num_keys < vocab_size:
        raise ValueError("num_keys must leave at least one key and one value in the vocabulary")
    if not replace and num_pairs > min(num_keys, vocab_size - num_keys):
        raise ValueError("sampling without replacement needs at least num_pairs keys and values")

    rng = np.random.default_rng(seed)
    value_choices = np.arange(num_keys, vocab_size)
    inputs = np.empty((num_examples, seq_len), dtype=np.int64)
    labels = np.full_like(inputs, -100)
    for row in range(num_examples):
        keys = rng.choice(num_keys, num_pairs, replace=replace)
        values = rng.choice(value_choices, num_pairs, replace=replace)
        query = rng.choice(keys)
        last_match = np.flatnonzero(keys == query)[-1]
        inputs[row, :-1:2] = keys
        inputs[row, 1::2] = values
        inputs[row, -1] = query
        labels[row, -1] = values[last_match]
    return torch.from_numpy(inputs), torch.from_numpy(labels)
