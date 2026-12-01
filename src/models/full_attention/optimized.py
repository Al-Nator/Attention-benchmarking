"""FA2-backed full and sliding-window attention using FLA's published layer."""

from fla.layers import Attention

from src.models.fla_wrapper import FLAWrapper


# FLA 0.6.0 Attention handles MHA, GQA, MQA and SWA, including its own KV cache.
# https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/attn.py
class FlashAttention(FLAWrapper):
    backend = "fla_fa2"

    def __init__(self, d_model, num_heads, num_kv_heads=None, window=None):
        super().__init__(Attention(
            hidden_size=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            window_size=window,
            layer_idx=0,
        ))

    def prefill(self, x, reserve=1):
        y, cache = super().prefill(x, reserve)
        if self.layer.window_size is not None:
            # FLA slices the window and calls contiguous(). At B=1 the slice can
            # already be contiguous and still retain the original prefix storage.
            state = cache[0]
            state["attn_state"] = tuple(
                t.clone() if t.untyped_storage().nbytes() > t.nbytes else t
                for t in state["attn_state"]
            )
        return y, cache
