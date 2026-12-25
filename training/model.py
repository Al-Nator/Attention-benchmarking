"""A common pre-norm residual stack for the synthetic tasks."""

import torch
from torch import nn

from src.models import HEAD_DIM, TRAINING_LAYERS


class RecallModel(nn.Module):
    """Swap only the mixer between runs of the same pre-norm model."""

    def __init__(self, architecture, vocab_size, width, depth):
        super().__init__()
        heads = width // HEAD_DIM
        if width % HEAD_DIM or heads < 1:
            raise ValueError(f"width must be a positive multiple of {HEAD_DIM}")
        if architecture in ("swa", "full_gqa") and heads % 4:
            raise ValueError("SWA and GQA need a multiple of four heads")
        if architecture == "nsa" and heads % 16:
            raise ValueError("NSA needs a multiple of sixteen heads")
        self.embedding = nn.Embedding(vocab_size, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), TRAINING_LAYERS[architecture](width, heads))
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab_size, bias=False)

    def forward(self, tokens, mask):
        """Classify supervised positions only, with no causal label shift."""
        x = self.embedding(tokens).to(torch.bfloat16)
        for block in self.blocks:
            x = x + block(x)
        return self.head(self.norm(x[mask])).float()
