"""Ordered copying with uniform positions or the MAD blank distribution."""

import numpy as np
import torch


# Adapted from MAD-Lab (MIT), the selective branch of generate_copying_instance.
# https://github.com/athms/mad-lab/blob/0f49a452b84ca0d13f8eb9c1ffa649032376fb1b/mad/data/instances.py
# Uniform sampling follows S4 variable copying, retaining the MAD marker and labels.
# https://github.com/state-spaces/s4/blob/e757cef57d89e448c413de7325ed5601aceaac13/src/dataloaders/datasets/copying.py#L27-L51
def generate_selective_copying(
    *,
    num_examples: int,
    vocab_size: int,
    seq_len: int,
    seed: int,
    num_tokens_to_copy: int = 16,
    layout: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample content before placement so paired layouts and lengths share targets."""
    if layout not in ("uniform", "mad"):
        raise ValueError("layout must be uniform or mad")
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
    content = rng.integers(blank, size=(num_examples, num_tokens_to_copy))
    labels[:, marker_pos + 1:] = content
    for row, tokens in enumerate(content):
        if layout == "uniform":
            positions = rng.choice(marker_pos, num_tokens_to_copy, replace=False)
            inputs[row, np.sort(positions)] = tokens
        else:
            indices = rng.integers(num_tokens_to_copy, size=num_blanks)
            inputs[row, :marker_pos] = np.insert(tokens, indices, blank)
    return torch.from_numpy(inputs), torch.from_numpy(labels)
