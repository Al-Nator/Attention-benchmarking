"""The benchmarked layers, with the base parameters of docs/benchmark_protocol.md, section 5."""

import torch
from fla import layers as fla

from src.models.fla_wrapper import FLAWrapper
from src.models.full_attention.optimized import FlashAttention
from src.models.mamba2 import Mamba2Layer

HEAD_DIM = 64

# MLA: per head, keys have 64 content + 64 rotary dims and values have 64
MLA_SIZES = {"qk_nope_head_dim": 64, "qk_rope_head_dim": 64, "qk_head_dim": 128, "v_head_dim": 64}
# NSA: 16 blocks of 64 tokens are selected per query, plus a local window
NSA_SIZES = {"head_dim": HEAD_DIM, "block_size": 64, "block_counts": 16, "window_size": 512}


def fla_layer(layer_class, d_model, num_heads, **args):
    """An fla layer. These three arguments mean the same for every one of them."""
    return FLAWrapper(layer_class(hidden_size=d_model, num_heads=num_heads, layer_idx=0, **args))


# name -> function(d_model, num_heads) creating the layer
LAYERS = {
    "full_mha": lambda d, h: FlashAttention(d, h),
    "full_gqa": lambda d, h: FlashAttention(d, h, num_kv_heads=h // 4),
    "swa": lambda d, h: FlashAttention(d, h, num_kv_heads=h // 4, window=512),
    "mla": lambda d, h: fla_layer(
        fla.MultiheadLatentAttention, d, h, q_lora_rank=None, kv_lora_rank=512, **MLA_SIZES
    ),
    "nsa": lambda d, h: fla_layer(
        fla.NativeSparseAttention, d, h, num_kv_heads=h // 16, **NSA_SIZES
    ),
    "linear": lambda d, h: fla_layer(
        fla.LinearAttention, d, h, feature_map="elu", do_feature_map_norm=True
    ),
    "gla": lambda d, h: fla_layer(fla.GatedLinearAttention, d, h, expand_k=1, expand_v=1),
    "gdn": lambda d, h: fla_layer(fla.GatedDeltaNet, d, h, head_dim=HEAD_DIM, expand_v=1),
    "kda": lambda d, h: fla_layer(fla.KimiDeltaAttention, d, h, head_dim=HEAD_DIM, expand_v=1),
    "mamba2": lambda d, h: Mamba2Layer(d, d_state=128, headdim=HEAD_DIM, expand=2, chunk_size=256),
}


def build(name, d_model=1024):
    """Create a layer from LAYERS on the GPU in bf16, the main precision of the protocol."""
    return LAYERS[name](d_model, d_model // HEAD_DIM).to("cuda", torch.bfloat16)
