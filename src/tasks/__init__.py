"""Synthetic tasks returning CPU LongTensors (inputs, labels) of shape [B, T].

Labels are aligned with the logits at the same positions. Use ignore_index=-100.
"""

from .mqar import generate_mqar
from .overwrite import generate_overwrite
from .selective_copying import generate_selective_copying

__all__ = ["TASKS", "generate_mqar", "generate_overwrite", "generate_selective_copying"]

TASKS = {
    "mqar": generate_mqar,
    "overwrite": generate_overwrite,
    "selective_copying": generate_selective_copying,
}
