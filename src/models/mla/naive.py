"""Eager decode for a layer using the paged MLA cache."""

import torch

from src.kernels.attention import sdpa_attention
from src.models.mla.optimized import LatentAttention


# PyTorch SDPA MATH is the oracle for the FlashInfer kernel over the same latent inputs.
# https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html
class NaiveLatentDecode(LatentAttention):
    """Decode with the same paged cache and projections using PyTorch SDPA MATH."""

    decode_backend = "sdpa_math"

    def attend_cache(self, q_latent, q_rope, state, length):
        c_kv = state["ckv"].flatten(1, 2)[:, :length]
        k_rope = state["kpe"].flatten(1, 2)[:, :length]
        query = torch.cat((q_latent, q_rope), dim=-1).unsqueeze(1)
        key = torch.cat((c_kv, k_rope), dim=-1).unsqueeze(2)
        return sdpa_attention(
            query, key, c_kv.unsqueeze(2), backend="MATH", causal=False, scale=self.layer.scaling
        )[:, 0]
