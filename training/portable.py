"""FP32 study reference for the saved two-layer recall checkpoints (FLA 0.6.0).

No CUDA imports. The NSA simplification is valid only when all causal blocks fit
in the selection budget. See docs/study.md for numerical validation limits.
"""
import torch
from torch.nn import functional as F


def rope(x):
    theta = 10000.0 ** (-torch.arange(0, 64, 2, device=x.device) / 64)
    angle = torch.outer(torch.arange(x.size(2), device=x.device), theta)
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()), -1)


def attention(q, k, v, window=None):
    if window is None or q.size(2) <= window:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    t = torch.arange(q.size(2), device=q.device)
    delta = t[:, None] - t
    return F.scaled_dot_product_attention(q, k, v, attn_mask=(delta >= 0) & (delta < window))


def swa(q, k, v, *, intervene=False):
    """Keep the grouped KV projections fixed when removing only the local mask."""
    k, v = [t.repeat_interleave(4, dim=1) for t in (k, v)]
    return attention(q, k, v, None if intervene else 512)


def nsa(q, k, v, gates):
    # FLA 0.6.0 naive_nsa: only completed 64-token blocks enter compression.
    length = q.size(2)
    if length > 16 * 64:
        raise ValueError("NSA reference supports at most 16 blocks")
    dense = attention(q, k, v)
    local = dense if length <= 512 else attention(q, k, v, 512)
    count = length // 64
    pooled = torch.zeros_like(dense)
    if count:
        kc, vc = [a[:, :, :count*64].unflatten(2, (count, 64)).mean(3) for a in (k, v)]
        ends = torch.arange(1, count+1, device=q.device) * 64 - 1
        mask = torch.arange(63, length, device=q.device)[:, None] >= ends
        pooled[:, :, 63:] = F.scaled_dot_product_attention(q[:, :, 63:], kc, vc, attn_mask=mask)
    cmp, slc, swa = gates.sigmoid().chunk(3, -1)
    return cmp * pooled + slc * dense + swa * local


def recurrent(q, k, v, gate=None):
    # Explicit FP32 recurrence in short tiles. Avoid materializing B x T x H x D x D.
    state = q.new_zeros(*q.shape[:2], q.size(-1), v.size(-1))
    parts = []
    for start in range(0, q.size(2), 32):
        sl = slice(start, start + 32)
        a, b, c = q[:, :, sl] * (q.size(-1)**-0.5), k[:, :, sl], v[:, :, sl]
        if gate is None:
            scores = (a @ b.transpose(-1, -2)).tril()
            parts.append(a @ state + scores @ c)
            state = state + b.transpose(-1, -2) @ c
        else:
            # Sequential updates avoid overflow for very negative gate logits.
            for i, decay in enumerate(gate[:, :, sl].exp().unbind(2)):
                state = state * decay.unsqueeze(-1) + b[:, :, i, :, None] * c[:, :, i, None, :]
                parts.append(a[:, :, i:i+1] @ state)
    out = torch.cat(parts, 2)
    if gate is None:
        out = out / ((q * (q.size(-1)**-0.5) * k.cumsum(2)).sum(-1, keepdim=True) + 1e-10)
    return out


def predict(weights, arch, tokens, mask, *, intervene=False):
    """For the MQAR diagnostic only, remove SWA masking or silence NSA compression."""
    if intervene and arch not in {"swa", "nsa"}:
        raise ValueError(arch)

    def norm(x, base):
        return F.layer_norm(x, (1024,), weights[base+'.weight'], weights[base+'.bias'])

    def heads(x, d=64):
        return x.unflatten(-1, (-1, d)).transpose(1, 2)

    x = F.embedding(tokens, weights['embedding.weight'])
    for i in range(2):
        prefix = f'blocks.{i}.1.layer.'
        h = norm(x, f'blocks.{i}.0')

        def proj(name, inputs=h):
            return F.linear(inputs, weights[prefix+name+'.weight'], weights.get(prefix+name+'.bias'))

        q, k, v = [heads(proj(c+'_proj')) for c in 'qkv']
        if arch in ('full_mha', 'full_gqa', 'swa', 'nsa'):
            q, k = rope(q), rope(k)
            if arch == 'nsa':
                gates = heads(proj('g_proj'), 3)
                if intervene:
                    gates[..., 0] = -torch.inf
                o = nsa(q, k, v, gates)
            elif arch == 'swa':
                o = swa(q, k, v, intervene=intervene)
            elif arch == 'full_gqa':
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                o = attention(q, k, v)
        elif arch == 'linear':
            o = recurrent(F.elu(q)+1, F.elu(k)+1, v)
            o = F.rms_norm(o, (64,), weights[prefix+'norm.weight'], eps=1e-5)
        elif arch == 'gla':
            g = heads(proj('gk_proj.1', proj('gk_proj.0')))
            o = recurrent(q, k, v, F.logsigmoid(g)/16)
            o = F.rms_norm(o, (64,), weights[prefix+'g_norm_swish_gate.weight'], eps=1e-5)
            o = o * F.silu(heads(proj('g_proj')))
        else:
            raise ValueError(arch)
        x = x + proj('o_proj', o.transpose(1, 2).flatten(2))
    return F.linear(norm(x[mask], 'norm'), weights['head.weight'])
