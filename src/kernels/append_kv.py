"""Append one token of K and V in one launch. Shapes checked by ReservedCache."""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["position"])
def _append(K, V, K_BUF, V_BUF, position, stride_k: tl.constexpr, stride_v: tl.constexpr,
            capacity: tl.constexpr, width: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    k = tl.load(K + batch * stride_k + i, mask=i < width, other=0.)
    v = tl.load(V + batch * stride_v + i, mask=i < width, other=0.)
    dst = (batch * capacity + position) * width + i
    tl.store(K_BUF + dst, k, mask=i < width)
    tl.store(V_BUF + dst, v, mask=i < width)


def append(k, v, k_buf, v_buf, position):
    if not k.is_cuda or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("Triton append needs CUDA tensors with unit last stride")
    width, block = k.size(2), 256
    _append[(k.size(0), triton.cdiv(width, block))](
        k, v, k_buf, v_buf, position, k.stride(0), v.stride(0), k_buf.size(1), width, block)
