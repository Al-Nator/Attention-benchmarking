"""Optional post-prefill storage compaction for FLA LinearAttention 0.6.0."""
import torch


def compact(cache):
    """The final normalizer slice can be contiguous and still alias the entire prefix."""
    data = cache[0]
    kv, z = data['recurrent_state']
    if z.untyped_storage().nbytes() > z.nbytes:
        data['recurrent_state'] = (kv, z.clone(memory_format=torch.contiguous_format))
    return cache
