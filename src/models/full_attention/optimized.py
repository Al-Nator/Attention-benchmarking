"""Causal softmax attention on FlashAttention-2 kernels."""

from fla.modules import RotaryEmbedding
from flash_attn import flash_attn_func, flash_attn_with_kvcache
from torch import nn

from src.models.base import SequenceLayer


class FlashAttention(SequenceLayer):
    """Full attention (MHA). GQA when num_kv_heads < num_heads, SWA when window is set."""

    backend = "flash_attn_2"

    def __init__(self, d_model, num_heads, num_kv_heads=None, window=None):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = d_model // num_heads
        self.window = window  # how many last tokens are visible, None = all

        kv_dim = self.num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.rotary = RotaryEmbedding(self.head_dim)

    def project(self, x, position=0):
        """x -> q [B, T, H, D], k and v [B, T, H_kv, D]. `position` is the index of x[:, 0]."""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        q, k = self.rotary(q, k, seqlen_offset=position, max_seqlen=position + T)
        return q, k, v

    def attend(self, q, k, v):
        """Causal attention over a whole sequence. The naive reference overrides this."""
        window = (-1, -1) if self.window is None else (self.window - 1, 0)
        return flash_attn_func(q, k, v, causal=True, window_size=window)

    def forward(self, x):
        q, k, v = self.project(x)
        return self.o_proj(self.attend(q, k, v).flatten(2))

    def prefill(self, x, reserve=1):
        q, k, v = self.project(x)
        y = self.o_proj(self.attend(q, k, v).flatten(2))

        # The KV-cache is a ring buffer: the token at position p lives in slot p % capacity.
        # Full attention never wraps around; SWA overwrites its oldest token.
        B, T = x.shape[:2]
        capacity = self.window or T + reserve
        positions = range(max(0, T - capacity), T)
        slots = [p % capacity for p in positions]
        state = {
            "k": k.new_zeros(B, capacity, self.num_kv_heads, self.head_dim),
            "v": v.new_zeros(B, capacity, self.num_kv_heads, self.head_dim),
            "length": T,
        }
        state["k"][:, slots] = k[:, positions]
        state["v"][:, slots] = v[:, positions]
        return y, state

    def decode_step(self, x_t, state):
        position = state["length"]
        capacity = state["k"].shape[1]
        assert self.window or position < capacity, "KV-cache is full: prefill with a larger reserve"

        q, k, v = self.project(x_t, position)
        state["k"][:, position % capacity] = k[:, 0]
        state["v"][:, position % capacity] = v[:, 0]
        state["length"] = position + 1

        filled = min(position + 1, capacity)
        out = flash_attn_with_kvcache(q, state["k"], state["v"], cache_seqlens=filled)
        return self.o_proj(out.flatten(2)), state
