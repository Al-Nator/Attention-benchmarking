"""Common interface of every benchmarked layer."""

import torch
from torch import nn


class SequenceLayer(nn.Module):
    """One token-mixing layer: [B, T, d_model] -> [B, T, d_model].

    A layer is used in three ways, and each is measured separately:
      forward      whole sequence at once (training)
      prefill      whole prefix at once, also returning the state for generation
      decode_step  one new token per sequence, reading and updating that state

    The state is whatever the layer has to remember between steps: a KV-cache
    for attention, a fixed-size matrix or SSM state for recurrent layers.
    """

    backend: str  # library whose kernel does the work, written to the results

    def forward(self, x):
        raise NotImplementedError

    def prefill(self, x, reserve=1):
        """Return (y, state). `reserve` is how many decode steps will follow;
        only layers with a growing cache need it."""
        raise NotImplementedError

    def decode_step(self, x_t, state):
        """x_t: [B, 1, d_model]. Return (y_t, state)."""
        raise NotImplementedError

    def state_bytes(self, state):
        """Memory held by the state, in bytes."""
        return sum(t.numel() * t.element_size() for t in tensors_in(state))

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


def tensors_in(obj):
    """Yield every tensor inside nested tuples, lists and dicts."""
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        yield from tensors_in(list(obj.values()))
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from tensors_in(item)
