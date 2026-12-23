"""Error metrics of docs/benchmark_protocol.md, section 8.3."""


def relative_rms(actual, reference):
    """||actual - reference|| / ||reference||, computed in fp32."""
    if actual.shape != reference.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} != {reference.shape}")
    actual, reference = actual.float(), reference.float()
    # Keep identical zero outputs valid. Near zero, callers should additionally
    # check an absolute tolerance, as specified by the benchmark protocol.
    return ((actual - reference).norm() / reference.norm().clamp_min(1e-12)).item()
