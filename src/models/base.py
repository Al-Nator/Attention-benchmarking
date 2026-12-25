"""Common interface for full passes, prompt processing and single-token decoding."""

import torch
from torch import nn

# https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/models/cache_utils.py
from fla.models.utils import Cache


def tensors_in(obj):
    """Walk the nested tensor containers used by FLA and MLA caches."""
    if isinstance(obj, dict):
        obj = tuple(obj.values())
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from tensors_in(item)


class SequenceLayer(nn.Module):
    """One sequence mixer with input and output shape [batch, length, width]."""

    backend: str

    def forward(self, x):
        """Process a sequence without retaining a generation cache."""
        raise NotImplementedError

    def prefill(self, x, reserve=1):
        """Return output and state with room for at least reserve decoding steps."""
        raise NotImplementedError

    def decode_step(self, x_t, state):
        """Append one token per sequence and return output and updated state."""
        raise NotImplementedError

    def state_bytes(self, state):
        """Count each backing storage once, excluding the decoder workspace."""
        contents = state if isinstance(state, dict) else state[0]
        storage = (t.untyped_storage() for t in tensors_in(contents))
        return sum({s.data_ptr(): s.nbytes() for s in storage}.values())

    @property
    def num_parameters(self):
        """Number of scalar parameters, including gates and projections."""
        return sum(p.numel() for p in self.parameters())


class FLAWrapper(SequenceLayer):
    """Adapt the shared forward and Cache API of FLA layers."""

    backend = "fla"

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        """Use the library training path without a cache."""
        return self.layer(x, attention_mask=None)[0]

    def prefill(self, x, reserve=1):
        """Fill an empty FLA cache and release unused prefix storage."""
        y, cache = self.decode_step(x, Cache())
        # At B=1, contiguous() can leave the SWA window or the last running
        # key sum of Linear Attention backed by the entire prefix.
        # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/ops/linear_attn/utils.py
        state = cache[0]
        for key in ("attn_state", "recurrent_state"):
            tensors = state.get(key)
            if isinstance(tensors, tuple):
                state[key] = tuple(t.clone() if t.untyped_storage().nbytes() > t.nbytes else t
                                   for t in tensors)
        return y, cache

    def decode_step(self, x_t, state):
        """Advance the existing FLA state."""
        y, _, state = self.layer(x_t, attention_mask=None, past_key_values=state, use_cache=True)
        return y, state
