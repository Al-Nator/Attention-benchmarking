"""MLA with FA2 sequence attention and FlashInfer decoding over a latent cache."""

import torch

from flash_attn import flash_attn_func
from torch.nn.functional import pad

from src.models.base import FLAWrapper

PAGE_SIZE = 16
WORKSPACE_BYTES = 128 * 1024**2  # Recommended by FlashInfer for split-K intermediates.


# FLA 0.6.0 provides the MLA layer and projections. The adapter retains the normalized
# compressed KV during prefill and supplies paged storage for the FlashInfer decoder.
# https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/mla.py
class LatentAttention(FLAWrapper):
    """Reuse the FLA layer and its weights, with a paged (c_kv, k_rope) inference cache."""

    backend = "fla_fa2"
    decode_backend = "flashinfer_fa2"

    def project(self, x, position=0):
        """Separate the content and rotary components at the absolute position."""
        layer = self.layer
        q = layer.q_proj(x).unflatten(-1, (layer.num_heads, layer.qk_head_dim))
        q_content, q_rope = q.split((layer.qk_nope_head_dim, layer.qk_rope_head_dim), dim=-1)
        c_kv = layer.kv_proj[1](layer.kv_proj[0](x))
        k_rope = layer.k_rope(x).unsqueeze(2)
        q_rope, k_rope = layer.rotary(
            q_rope, k_rope, seqlen_offset=position, max_seqlen=position + x.size(1)
        )
        return q_content, q_rope, c_kv, k_rope

    def prefill(self, x, reserve=1):
        """Use expanded FA2 for the prompt and retain only latent and rotary keys."""
        layer = self.layer
        q_content, q_rope, c_kv, k_rope = self.project(x)
        kv = layer.kv_proj[2](c_kv).unflatten(-1, (layer.num_heads, -1))
        k_content, v = kv.split((layer.qk_nope_head_dim, layer.v_head_dim), dim=-1)
        q = torch.cat((q_content, q_rope), dim=-1)
        k = torch.cat((k_content, k_rope.expand_as(q_rope)), dim=-1)
        # FA2 requires equal head dimensions. Only the original value channels reach o_proj.
        values = pad(v, (0, q.size(-1) - v.size(-1)))
        y = flash_attn_func(q, k, values, causal=True, softmax_scale=layer.scaling)
        y = layer.o_proj(y[..., :v.size(-1)].flatten(2))

        batch, length, _ = x.shape
        pages = (length + reserve + PAGE_SIZE - 1) // PAGE_SIZE
        state = {"length": length}
        for name, tokens in (("ckv", c_kv), ("kpe", k_rope.squeeze(2))):
            cache = tokens.new_empty((batch, pages, PAGE_SIZE, tokens.size(-1)))
            cache.flatten(1, 2)[:, :length].copy_(tokens)
            state[name] = cache
        return y, state

    # Matrix absorption from DeepSeek-V3 MLA's absorb branch, with the FLA weights.
    # https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py#L479-L496
    def decode_step(self, x_t, state):
        """Absorb key weights into the query and project values after attention."""
        if x_t.size(1) != 1:
            raise ValueError("MLA decode expects one new token per sequence")
        layer = self.layer
        position = state["length"]
        if position >= state["ckv"].size(1) * PAGE_SIZE:
            raise ValueError("MLA cache is full: call prefill with a larger reserve")

        q_content, q_rope, c_kv, k_rope = self.project(x_t, position)
        up = layer.kv_proj[2].weight.unflatten(0, (layer.num_heads, -1))
        w_k, w_v = up.split((layer.qk_nope_head_dim, layer.v_head_dim), dim=1)
        q_latent = torch.einsum("bhd,hdr->bhr", q_content[:, 0], w_k)

        page, slot = divmod(position, PAGE_SIZE)
        state["ckv"][:, page, slot].copy_(c_kv[:, 0])
        state["kpe"][:, page, slot].copy_(k_rope[:, 0, 0])
        latent = self.attend_cache(q_latent, q_rope[:, 0], state, position + 1)
        # Value up-projection happens once per output head instead of once per cached token.
        values = torch.einsum("bhr,hdr->bhd", latent, w_v)
        output = layer.o_proj(values.flatten(1)).unsqueeze(1)
        state["length"] = position + 1
        return output, state

    # FlashInfer 0.6.1 paged MLA API. A single query sees every token in its valid cache.
    # https://github.com/flashinfer-ai/flashinfer/blob/v0.6.1/flashinfer/mla.py
    def attend_cache(self, q_latent, q_rope, state, length):
        """Plan a single query over the valid pages of every sequence."""
        from flashinfer.mla import BatchMLAPagedAttentionWrapper

        ckv, kpe = state["ckv"], state["kpe"]
        batch, capacity = ckv.shape[:2]
        used = (length + PAGE_SIZE - 1) // PAGE_SIZE
        if "wrapper" not in state:
            workspace = torch.empty(WORKSPACE_BYTES, device=ckv.device, dtype=torch.int8)
            state["wrapper"] = BatchMLAPagedAttentionWrapper(workspace, backend="fa2")
        wrapper = state["wrapper"]
        q_indptr = torch.arange(batch + 1, dtype=torch.int32, device="cpu")
        page_ids = (
            q_indptr[:-1, None] * capacity + torch.arange(used, dtype=torch.int32, device="cpu")
        ).flatten()
        kv_lengths = torch.full((batch,), length, dtype=torch.int32, device="cpu")
        wrapper.plan(
            q_indptr, q_indptr * used, page_ids, kv_lengths,
            q_latent.size(1), ckv.size(-1), kpe.size(-1), PAGE_SIZE, False, self.layer.scaling,
            q_latent.dtype, ckv.dtype,
        )
        return wrapper.run(
            q_latent.contiguous(), q_rope.contiguous(), ckv.flatten(0, 1), kpe.flatten(0, 1)
        )
