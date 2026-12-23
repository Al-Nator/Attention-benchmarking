"""One-layer, equal-length MHA inference cache compatible with FLA 0.6.0."""
import torch


class ReservedCache:
    """Reserve generation slots once. Only the initialized prefix is visible to FA2."""

    def __init__(self, reserve, backend="copy"):
        if reserve < 0 or backend not in ("copy", "triton"):
            raise ValueError("Invalid capacity or backend")
        self.reserve, self.backend = reserve, backend
        self.length = 0
        self.storage = None

    def get_seq_length(self, layer_idx=0):
        if layer_idx != 0:
            raise IndexError(layer_idx)
        return self.length

    def __getitem__(self, index):
        self.get_seq_length(index)
        if self.storage is None:
            raise IndexError("Empty cache")
        return {"attn_state": tuple(t[:, :self.length] for t in self.storage)}

    def update(self, *, attn_state, layer_idx, offset, cache_kwargs):
        start = self.get_seq_length(layer_idx)
        k, v = attn_state
        if torch.is_grad_enabled() or cache_kwargs.get("window_size") is not None:
            raise ValueError("Only inference with unwindowed KV is supported")
        if (k.ndim != 3 or k.shape != v.shape or offset != k.size(1) or offset < 1
                or k.dtype != v.dtype or k.device != v.device):
            raise ValueError("Expected matching [batch, offset, hidden] keys and values")
        end = start + offset
        if not start:
            shape = (k.size(0), offset + self.reserve, k.size(2))
            self.storage = (k.new_empty(shape), v.new_empty(shape))
        buf, _ = self.storage
        if (buf.shape[::2] != k.shape[::2] or buf.device != k.device or buf.dtype != k.dtype):
            raise ValueError("Batch, width, dtype and device must remain fixed")
        if end > buf.size(1):
            raise BufferError("Reserved cache exhausted")
        if self.backend == "triton" and start and offset == 1:
            from src.kernels.append_kv import append
            append(k, v, *self.storage, start)
        else:
            for dst, src in zip(self.storage, (k, v)):
                dst[:, start:end].copy_(src)
        self.length = end
        return self[layer_idx]
