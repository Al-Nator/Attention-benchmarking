"""Serializable cases for SWA/NSA and matched FA2 layer baselines."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

ARCHITECTURES = ("full_mha", "full_gqa", "full_mqa", "swa", "nsa", "linear", "gla")
MODES = ("forward_backward", "prefill", "decode")


def source_digest():
    root = Path(__file__).resolve().parents[1]
    paths = [root / "pyproject.toml", root / "uv.lock"]
    for folder in ("src", "benchmarks", "tests", "configs"):
        paths.extend(p for p in (root / folder).rglob("*") if p.suffix in (".py", ".json"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class Case:
    architecture: str
    mode: str
    batch: int = 4
    length: int = 4096
    heads: int = 16
    head_dim: int = 64
    dtype: str = "bf16"
    window: int = 512
    block_size: int = 64
    block_counts: int = 16
    seed: int = 42

    def __post_init__(self):
        if self.architecture not in ARCHITECTURES or self.mode not in MODES:
            raise ValueError("Unknown architecture or mode")
        for name in ("batch", "length", "heads", "head_dim", "window", "block_size", "block_counts"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.dtype not in ("bf16", "fp16"):
            raise ValueError("dtype must be bf16 or fp16")
        if self.architecture in ("swa", "full_gqa") and self.heads % 4:
            raise ValueError("GQA requires a multiple of four query heads")
        if self.architecture == "nsa":
            if self.heads % 16 or self.head_dim not in (32, 64, 128):
                raise ValueError("NSA requires heads divisible by 16 and D in 32,64,128")
            if self.block_size & (self.block_size - 1):
                raise ValueError("NSA block_size must be a power of two")
            if self.block_size < 2 * (1 << (self.block_counts - 1).bit_length()):
                raise ValueError("NSA block_size must be >= 2*next_power_of_two(block_counts)")

    @property
    def kv_heads(self):
        if self.architecture in ("swa", "full_gqa"):
            return self.heads // 4
        if self.architecture == "nsa":
            return self.heads // 16
        return 1 if self.architecture == "full_mqa" else self.heads

    @property
    def width(self):
        return self.heads * self.head_dim

    @property
    def config_id(self):
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]
        return f"{self.architecture}-{self.mode}-b{self.batch}-l{self.length}-{digest}"


def expand_suite(config):
    """Expand named A/F series; caps apply independently to each batch size."""
    for series in config["series"]:
        for mode in series["modes"]:
            for batch in series["batches"]:
                for length in series["lengths"]:
                    if length > series.get("max_length_by_batch", {}).get(str(batch), length):
                        continue
                    for architecture in config["architectures"]:
                        yield series["name"], Case(
                            **config.get("defaults", {}), architecture=architecture,
                            mode=mode, batch=batch, length=length,
                        )
