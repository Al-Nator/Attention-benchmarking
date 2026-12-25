"""The benchmarked layers, with the base parameters of docs/benchmark_protocol.md, section 5."""

import torch
from fla import layers as fla

from src.models.base import FLAWrapper
from src.models.attention import FlashAttention
from src.models.mla import LatentAttention

HEAD_DIM = 64
SWA_WINDOW = 512

# MLA: per head, keys have 64 content + 64 rotary dims and values have 64
MLA_SIZES = {"qk_nope_head_dim": 64, "qk_rope_head_dim": 64, "qk_head_dim": 128, "v_head_dim": 64}
# NSA: 16 blocks of 64 tokens are selected per query, plus a local window
NSA_SIZES = {"head_dim": HEAD_DIM, "block_size": 64, "block_counts": 16, "window_size": 512}


def fla_layer(layer_class, d_model, num_heads, **args):
    """Wrap a published FLA mixer with its cache in slot zero."""
    return FLAWrapper(layer_class(hidden_size=d_model, num_heads=num_heads, layer_idx=0, **args))


# name -> function(d_model, num_heads) creating the layer
LAYERS = {
    # FLA 0.6.0 Attention + FlashAttention-2, with each variant selected by configuration.
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/attn.py
    "full_mha": lambda d, h: FlashAttention(d, h),
    "full_gqa": lambda d, h: FlashAttention(d, h, num_kv_heads=h // 4),
    "full_mqa": lambda d, h: FlashAttention(d, h, num_kv_heads=1),
    "swa": lambda d, h: FlashAttention(d, h, num_kv_heads=h // 4, window=SWA_WINDOW),
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/mla.py
    "mla": lambda d, h: LatentAttention(
        fla.MultiheadLatentAttention(
            hidden_size=d, num_heads=h, q_lora_rank=None, kv_lora_rank=512, layer_idx=0, **MLA_SIZES
        )
    ),
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/nsa.py
    "nsa": lambda d, h: fla_layer(
        fla.NativeSparseAttention, d, h, num_kv_heads=h // 16, **NSA_SIZES
    ),
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/linear_attn.py
    "linear": lambda d, h: fla_layer(
        fla.LinearAttention, d, h, feature_map="elu", do_feature_map_norm=True
    ),
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/gla.py
    "gla": lambda d, h: fla_layer(fla.GatedLinearAttention, d, h, expand_k=1, expand_v=1),
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/gated_deltanet.py
    "gdn": lambda d, h: fla_layer(fla.GatedDeltaNet, d, h, head_dim=d // h, expand_v=1),
    # https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/kda.py
    "kda": lambda d, h: fla_layer(fla.KimiDeltaAttention, d, h, head_dim=d // h, expand_v=1),
}


# Training control only. Keep the ten-layer performance grid unchanged.
# https://github.com/fla-org/flash-linear-attention/blob/v0.6.0/fla/layers/gla.py
TRAINING_LAYERS = {
    **LAYERS,
    "gla_conv": lambda d, h: fla_layer(
        fla.GatedLinearAttention, d, h, expand_k=1, expand_v=1, use_short_conv=True, conv_size=4
    ),
}


def build(name, d_model=1024, *, heads=None, window=None):
    """Create a layer from LAYERS on the GPU in bf16, the main precision of the protocol."""
    heads = heads or d_model // HEAD_DIM
    if window is not None:
        if name != "swa":
            raise ValueError("Only SWA accepts a window")
        layer = FlashAttention(d_model, heads, num_kv_heads=heads // 4, window=window)
    else:
        layer = LAYERS[name](d_model, heads)
    return layer.to("cuda", torch.bfloat16)
