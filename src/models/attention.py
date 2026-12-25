"""FA2-backed full and sliding-window attention using FLA's published layer."""

from fla.layers import Attention

from src.models.base import FLAWrapper


# FLA 0.6.0 Attention handles MHA, GQA, MQA and SWA, including its own KV cache.
# https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/attn.py
class FlashAttention(FLAWrapper):
    """Use FA2 for dense or windowed attention with configurable KV sharing."""

    backend = "fla_fa2"

    def __init__(self, d_model, num_heads, num_kv_heads=None, window=None):
        layer = Attention(hidden_size=d_model, num_heads=num_heads, num_kv_heads=num_kv_heads,
                          window_size=window, layer_idx=0)
        super().__init__(layer)
