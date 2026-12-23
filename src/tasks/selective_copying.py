import numpy as np
import torch


# Adapted from MAD-Lab (MIT), the selective branch of generate_copying_instance.
# https://github.com/athms/mad-lab/blob/0f49a452b84ca0d13f8eb9c1ffa649032376fb1b/mad/data/instances.py
def generate_selective_copying(
    *,
    num_examples: int,
    vocab_size: int,
    seq_len: int,
    seed: int,
    num_tokens_to_copy: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Insert blanks among source tokens and supervise the blank tail in order."""
    if min(num_examples, num_tokens_to_copy) < 1:
        raise ValueError("num_examples and num_tokens_to_copy must be positive")
    if vocab_size < 3:
        raise ValueError("vocab_size must include a content token, a blank and a copy marker")
    num_blanks = seq_len - 2 * num_tokens_to_copy - 1
    if num_blanks < 1:
        raise ValueError("seq_len must fit the source, blanks, copy marker and output positions")

    rng = np.random.default_rng(seed)
    blank, marker = vocab_size - 2, vocab_size - 1
    marker_pos = seq_len - num_tokens_to_copy - 1
    inputs = np.full((num_examples, seq_len), blank, dtype=np.int64)
    inputs[:, marker_pos] = marker
    labels = np.full_like(inputs, -100)
    for row in range(num_examples):
        to_copy = rng.choice(blank, size=num_tokens_to_copy, replace=True)
        insert_indices = rng.integers(0, num_tokens_to_copy, size=num_blanks)
        inputs[row, :marker_pos] = np.insert(to_copy, insert_indices, blank)
        labels[row, marker_pos + 1:] = to_copy
    return torch.from_numpy(inputs), torch.from_numpy(labels)
