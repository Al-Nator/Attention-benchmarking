"""Error metrics of docs/benchmark_protocol.md, section 8.3."""


def relative_rms(actual, reference):
    """||actual - reference|| / ||reference||, computed in fp32."""
    actual, reference = actual.float(), reference.float()
    return ((actual - reference).norm() / reference.norm()).item()
