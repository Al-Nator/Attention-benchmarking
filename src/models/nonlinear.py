"""Adapters for the upstream NX-AI and Apple implementations."""
import math

import torch
from torch import nn

from src.models.base import SequenceLayer


class FlashLSTM(SequenceLayer):
    backend = "flashrnn_lstm_triton_fused"

    def __init__(self, width, heads):
        super().__init__()
        from flashrnn import flashrnn

        self.kernel = flashrnn
        self.heads = heads
        self.dim = width // heads
        self.proj = nn.Linear(width, 4 * width, bias=False)
        self.recurrent = nn.Parameter(torch.empty(4, heads, self.dim, self.dim))
        nn.init.uniform_(self.recurrent, -1 / math.sqrt(self.dim), 1 / math.sqrt(self.dim))
        self.bias = nn.Parameter(torch.zeros(4, heads, self.dim))
        nn.init.ones_(self.bias[1])  # forget gate

    def _run(self, x, state=None):
        wx = self.proj(x).unflatten(-1, (4, self.heads, self.dim))
        states, last = self.kernel(wx, self.recurrent.to(wx.dtype), self.bias.to(wx.dtype),
                                   states=state, function="lstm", backend="triton_fused",
                                   dtype="bfloat16")
        return states[0].flatten(-2), last

    def forward(self, x):
        return self._run(x)[0]

    def prefill(self, x, reserve=1):
        y, last = self._run(x)
        # Upstream returns a slice of the full scan, including padded batches.
        return y, [{"hc": last.clone(memory_format=torch.contiguous_format)}]

    def decode_step(self, x_t, state):
        y, last = self._run(x_t, state[0]["hc"])
        return y, [{"hc": last.clone(memory_format=torch.contiguous_format)}]


class ParaGRU(SequenceLayer):
    backend = "pararnn_gru_diag_parallel_FUSED"
    decode_backend = "pararnn_gru_diag_recurrence_step"

    def __init__(self, width, heads):
        super().__init__()
        from pararnn.rnn_cell.gru_diag_mh import GRUDiagMH, GRUDiagMHConfig

        self.cell = GRUDiagMH(GRUDiagMHConfig(
            state_dim=width, input_dim=width, num_heads=heads,
            device=torch.device("cuda"), mode="parallel_FUSED"))

    def scan(self, x):
        with torch.autocast("cuda", enabled=False):
            return self.cell(x.float())

    def forward(self, x):
        return self.scan(x).to(x.dtype)

    def prefill(self, x, reserve=1):
        hidden = self.scan(x)
        return hidden.to(x.dtype), [{"h": hidden[:, -1].clone()}]

    def decode_step(self, x_t, state):
        with torch.autocast("cuda", enabled=False):
            h = self.cell.impl_type.recurrence_step(
                x_t[:, 0].float(), state[0]["h"], self.cell.system_parameters)
        return h[:, None].to(x_t.dtype), [{"h": h}]
