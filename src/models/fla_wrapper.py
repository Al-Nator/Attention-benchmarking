"""Layers taken ready-made from flash-linear-attention (fla)."""

from fla.models.utils import Cache

from src.models.base import SequenceLayer


class FLAWrapper(SequenceLayer):
    """Adapts any fla layer to our interface.

    fla layers share one calling convention: the state is kept in fla's Cache,
    passed in as `past_key_values` and returned updated. The wrapped layer must
    be built with layer_idx=0, which is its slot in that cache.
    """

    backend = "fla"

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x, attention_mask=None)[0]

    def prefill(self, x, reserve=1):
        return self.decode_step(x, Cache())

    def decode_step(self, x_t, state):
        y, _, state = self.layer(x_t, attention_mask=None, past_key_values=state, use_cache=True)
        return y, state

    def state_bytes(self, state):
        return super().state_bytes(state[0])
