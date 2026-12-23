"""Mamba-1 from state-spaces/mamba, using its native selective scan and single step."""
from types import SimpleNamespace

from src.models.base import SequenceLayer


class MambaLayer(SequenceLayer):
    backend = "mamba_ssm"
    decode_backend = "mamba_ssm_step"

    def __init__(self, width):
        super().__init__()
        from mamba_ssm.modules.mamba_simple import Mamba
        self.layer = Mamba(d_model=width, d_state=16, d_conv=4, expand=2, layer_idx=0)

    def forward(self, x):
        return self.layer(x)

    def prefill(self, x, reserve=1):
        # The convolution and SSM buffers are independent of prefix length.
        cache = SimpleNamespace(seqlen_offset=0, key_value_memory_dict={})
        y = self.layer(x, inference_params=cache)
        conv, ssm = cache.key_value_memory_dict[0]
        return y, [{"conv_state": conv, "ssm_state": ssm}]

    def decode_step(self, x_t, state):
        conv, ssm = state[0]["conv_state"], state[0]["ssm_state"]
        y, conv, ssm = self.layer.step(x_t, conv, ssm)
        return y, [{"conv_state": conv, "ssm_state": ssm}]
