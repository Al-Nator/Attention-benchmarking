"""Mamba-2 from the authors' mamba-ssm package (SSD kernel written in Triton)."""

from types import SimpleNamespace

from mamba_ssm import Mamba2

from src.models.base import SequenceLayer


class Mamba2Layer(SequenceLayer):
    backend = "mamba_ssm"

    def __init__(self, d_model, **mamba_args):
        super().__init__()
        self.mixer = Mamba2(d_model, layer_idx=0, **mamba_args)

    def forward(self, x):
        return self.mixer(x)

    def prefill(self, x, reserve=1):
        # Mamba2 writes its final states into the cache object it is given, under layer_idx
        cache = SimpleNamespace(seqlen_offset=0, key_value_memory_dict={})
        y = self.mixer(x, inference_params=cache)
        return y, cache.key_value_memory_dict[0]  # (conv_state, ssm_state)

    def decode_step(self, x_t, state):
        y, conv_state, ssm_state = self.mixer.step(x_t, *state)
        return y, (conv_state, ssm_state)
