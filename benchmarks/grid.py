"""Expand the performance grid without importing GPU libraries."""

from itertools import product
from typing import NamedTuple


class Point(NamedTuple):
    """One full layer measurement at width 1024."""

    name: str
    mode: str
    batch: int
    length: int
    heads: int = 16
    window: int | None = None

    def validate(self):
        """Guard against unsupported layouts and duplicate baselines."""
        if self.heads not in (8, 16, 32):
            raise ValueError("Expected 8, 16 or 32 heads")
        if self.window is not None and (self.name != "swa" or self.window not in (128, 1024)):
            raise ValueError("Extra windows require SWA with 128 or 1024 tokens")
        if self.heads != 16 and self.name not in ("full_mha", "full_gqa", "linear", "gla", "gdn", "kda"):
            raise ValueError(f"{self.name} requires 16 heads")

    @property
    def series(self):
        """Keep controls separate from the length sweeps."""
        if self.window is not None:
            return "W"
        if self.heads != 16:
            return "E"
        return "F" if self.mode == "decode" else "A"

    @property
    def id(self):
        """Keep baseline IDs stable for logs and retries."""
        suffix = {"E": f"-h{self.heads}", "W": f"-w{self.window}"}.get(self.series, "")
        return f"{self.name}-{self.mode}-b{self.batch}-len{self.length}{suffix}"


def points(grid, architectures):
    """Run the main grid first, then controls that share its baseline shapes."""
    shapes = [(mode, int(batch), length) for mode, batches in grid["modes"].items()
              for batch, limit in batches.items() for length in grid["lengths"] if length <= limit]
    for name, shape in product(architectures, shapes):
        yield Point(name, *shape)

    for key in ("heads", "windows"):
        if key not in grid:
            continue
        subset = grid[key]
        names = subset["architectures"] if key == "heads" else ["swa"]
        selected = [name for name in names if name in architectures]
        for name, shape in product(selected, shapes):
            _, batch, length = shape
            if batch not in subset["batches"] or length not in subset["lengths"]:
                continue
            for value in subset["values"]:
                if key == "heads":
                    yield Point(name, *shape, heads=value)
                else:
                    yield Point(name, *shape, window=value)
