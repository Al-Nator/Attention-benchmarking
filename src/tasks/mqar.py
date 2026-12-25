"""Multi-query associative recall with a sampled query delay."""

import numpy as np
import torch


# Adapted from Zoology (Apache-2.0). Changes: local RNGs, fixed repeated
# contexts, validation and a tensor batch in place of Zoology's DataSegment.
# https://github.com/HazyResearch/zoology/blob/1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb/zoology/data/multiquery_ar.py
def generate_mqar(
    *,
    num_examples: int,
    vocab_size: int,
    seq_len: int,
    seed: int,
    num_kv_pairs: int | list[int] = 8,
    power_a: float = 0.01,
    num_passes: int = 1,
    random_non_queries: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Query each key once. A list splits the example budget evenly across pair counts."""
    if isinstance(num_kv_pairs, list):
        sizes = num_kv_pairs
        if not sizes or len(set(sizes)) != len(sizes) or num_examples < len(sizes):
            raise ValueError("Provide distinct pair counts and at least one example per count")
        count, extra = divmod(num_examples, len(sizes))
        groups = []
        for i, pairs in enumerate(sizes):
            # Derive a separate stream per split and size, without reusing the next split's seed.
            child = np.random.SeedSequence([seed, pairs]).generate_state(1).item()
            groups.append(generate_mqar(
                num_examples=count + (i < extra), vocab_size=vocab_size, seq_len=seq_len,
                seed=child, num_kv_pairs=pairs, power_a=power_a, num_passes=num_passes,
                random_non_queries=random_non_queries))
        return tuple(torch.cat(parts) for parts in zip(*groups))

    if min(num_examples, num_kv_pairs, num_passes) < 1:
        raise ValueError("num_examples, num_kv_pairs and num_passes must be positive")
    if seq_len % 2 or seq_len < 2 * num_kv_pairs * (num_passes + 1):
        raise ValueError("seq_len must be even and fit the context and query pairs")
    if vocab_size <= seq_len:
        raise ValueError("vocab_size must exceed seq_len, as in Zoology")
    if not np.isfinite(power_a) or power_a <= 0:
        raise ValueError("power_a must be finite and positive")

    rng = np.random.RandomState(seed)
    split = vocab_size // 2
    key_choices = np.arange(1, split)
    value_choices = np.arange(split, vocab_size)
    keys = np.stack([rng.choice(key_choices, num_kv_pairs, replace=False) for _ in range(num_examples)])
    values = np.stack([
        rng.choice(value_choices, num_kv_pairs, replace=False) for _ in range(num_examples)
    ])
    context = np.stack((keys, values), axis=-1).reshape(num_examples, -1)
    context = np.tile(context, (1, num_passes))
    context_len = context.shape[1]

    slots = (seq_len - context_len) // 2
    weights = np.arange(1, slots + 1, dtype=np.float64) ** (power_a - 1)
    probs = weights / weights.sum()
    gaps = np.stack([
        rng.choice(slots, num_kv_pairs, replace=False, p=probs) for _ in range(num_examples)
    ])
    query_positions = context_len + 2 * gaps
    inputs = np.zeros((num_examples, seq_len), dtype=np.int64)
    inputs[:, :context_len] = context
    np.put_along_axis(inputs, query_positions, keys, axis=1)
    labels = np.full_like(inputs, -100)
    np.put_along_axis(labels, query_positions, values, axis=1)

    inputs = torch.from_numpy(inputs)
    if random_non_queries:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        filler = torch.randint(vocab_size, inputs.shape, generator=generator, device="cpu")
        inputs = torch.where(inputs == 0, filler, inputs)
    return inputs, torch.from_numpy(labels)
