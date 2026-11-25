"""Eager PyTorch reference for softmax attention, used to check the optimized kernel."""

import math

import torch

from src.models.full_attention.optimized import FlashAttention


class NaiveAttention(FlashAttention):
    """Same weights and projections as FlashAttention, but plain matmul -> mask -> softmax."""

    backend = "pytorch_eager"

    def attend(self, q, k, v):
        T = q.shape[1]

        # GQA: every KV head serves `groups` consecutive query heads
        groups = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(groups, dim=2)
        v = v.repeat_interleave(groups, dim=2)

        scores = torch.einsum("bthd,bshd->bhts", q, k) / math.sqrt(self.head_dim)

        # distance[t, s] = how far key s is behind query t
        index = torch.arange(T, device=q.device)
        distance = index[:, None] - index[None, :]
        visible = distance >= 0
        if self.window is not None:
            visible &= distance < self.window

        weights = scores.masked_fill(~visible, float("-inf")).softmax(dim=-1)
        return torch.einsum("bhts,bshd->bthd", weights, v)
