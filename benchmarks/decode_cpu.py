"""Single-query PyTorch CPU reference. Excludes layer projections and cache construction."""
import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import normalize

HEADS, DIM, RANK = 16, 64, 512
KV = {"MHA": 16, "GQA": 4, "MQA": 1}
LENGTHS = (512, 4096, 16384)
FIXED = ("GDN", "KDA")


def dense(q, k, v):
    # A single query sees the entire supplied history. Do not copy shared KV heads.
    groups = k.size(0)
    scores = q.reshape(groups, -1, DIM) @ k.transpose(-2, -1)
    return ((scores / DIM**0.5).softmax(-1) @ v).reshape(HEADS, DIM)


def latent(q, qr, wk, wv, c, kr):
    # Absorb Wk and apply Wv only to the pooled value. Same dimensions as LatentAttention.
    q_abs = torch.einsum("hd,hdr->hr", q, wk)
    scores = (q_abs @ c.T + qr @ kr.T) / (2 * DIM)**0.5
    return torch.einsum("hr,hdr->hd", scores.softmax(-1) @ c, wv)


def delta(q, k, v, log_decay, beta, state):
    # Head-wise decay for GDN, channel-wise decay for KDA. Inputs already projected.
    decayed = state * log_decay.exp().unsqueeze(-1)
    residual = v - torch.bmm(k[:, None], decayed).squeeze(1)
    update = (beta * k).unsqueeze(-1) * residual.unsqueeze(1)
    return torch.bmm(q[:, None], decayed + update).squeeze(1) / DIM**0.5


def case(name, length, seed=42):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32, device="cpu")

    q = rand(HEADS, DIM)
    if name in FIXED:
        if length is not None:
            raise ValueError("A synthetic fixed state has no measured prefix")
        k, v = rand(HEADS, DIM), rand(HEADS, DIM)
        state = rand(HEADS, DIM, DIM)
        beta = rand(HEADS, 1).sigmoid()
        g = torch.nn.functional.logsigmoid(rand(HEADS, 1 if name == 'GDN' else DIM)) / 16
        return delta, (normalize(q), normalize(k), v, g, beta), (state,)
    if name == "MLA":
        params = (q, rand(HEADS, DIM), rand(HEADS, DIM, RANK)/RANK**0.5,
                  rand(HEADS, DIM, RANK)/RANK**0.5)
        return latent, params, (rand(length, RANK), rand(length, DIM))
    return dense, (q,), (rand(KV[name], length, DIM), rand(KV[name], length, DIM))


def oracle(name, inputs, cache):
    """Independent small FP64 formulation with explicit K/V or a delta transition matrix."""
    q, *other = (t.double() for t in inputs)
    if name in FIXED:
        k, v, g, beta = other
        eye = torch.eye(DIM, dtype=q.dtype)
        transition = (eye - beta.unsqueeze(-1) * k.unsqueeze(-1) * k.unsqueeze(1))
        s = transition @ (cache[0].double() * g.exp().unsqueeze(-1))
        s += beta.unsqueeze(-1) * k.unsqueeze(-1) * v.unsqueeze(1)
        return torch.einsum('hd,hdv->hv', q, s) / DIM**0.5
    a, b = (t.double() for t in cache)
    if name == "MLA":
        qr, wk, wv = other
        q = torch.cat((q, qr), -1)
        k = torch.cat((a @ wk.transpose(-1, -2), b.expand(HEADS, -1, -1)), -1)
        v = a @ wv.transpose(-1, -2)
    else:
        k, v = (t.repeat_interleave(HEADS // KV[name], 0) for t in (a, b))
    return torch.nn.functional.scaled_dot_product_attention(q[:, None], k, v).squeeze(1)


def check(name):
    op, inputs, cache = case(name, None if name in FIXED else 73)
    expected = oracle(name, inputs, cache)
    actual = op(*inputs, *cache).double()
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-6)
    return float((actual-expected).norm()/expected.norm())


@torch.inference_mode()
def measure(name, length):
    error = check(name)
    op, inputs, cache = case(name, length)
    args = inputs + cache
    for _ in range(10):
        result = op(*args)
    if result.shape != (HEADS, DIM) or not result.isfinite().all():
        raise ValueError(name)
    samples = []
    for _ in range(3):
        series = []
        for _ in range(30):
            start = perf_counter_ns()
            op(*args)
            series.append((perf_counter_ns()-start)/1000)
        samples.append(series)
    return dict(name=name, length=length, state_bytes=sum(t.nbytes for t in cache),
                check_relative_rms=error, samples_us=samples)


def summarize(row):
    name, length = row['name'], row['length']
    if name in FIXED:
        elements = HEADS * DIM * DIM
    elif name == 'MLA':
        elements = length * (RANK + DIM)
    else:
        elements = 2 * KV[name] * DIM * length
    if row['state_bytes'] != 4*elements or not 0 <= row['check_relative_rms'] < 1e-4:
        raise ValueError("Invalid cache size or reference check")
    times = torch.tensor(row['samples_us'], dtype=torch.float64)
    if times.shape != (3, 30) or not times.isfinite().all() or times.min() <= 0:
        raise ValueError("Expected three series of 30 positive times")
    medians = [median(series) for series in row['samples_us']]
    p10, p50, p90 = torch.quantile(times, times.new_tensor([.1, .5, .9])).tolist()
    return dict(name=row['name'], length=row['length'], state_KiB=row['state_bytes']/1024,
                p10_us=p10, p50_us=p50, p90_us=p90, spread=(max(medians)-min(medians))/p50,
                check_relative_rms=row['check_relative_rms'])


def cases():
    for length in LENGTHS:
        for name in (*KV, "MLA"):
            yield name, length
    for name in FIXED:
        yield name, None


def records(data):
    rows = data['rows']
    if [(r['name'], r['length']) for r in rows] != list(cases()):
        raise ValueError("Unexpected grid")
    return [summarize(r) for r in rows]


def load_cpu(folder):
    initial = json.loads((folder/'reference.json').read_text())
    retry = json.loads((folder/'retry.json').read_text())
    if any(retry[k] != initial[k] for k in initial if k != 'rows'):
        raise ValueError('Different CPU environment')
    if (initial['dtype'], initial['threads'], initial['batch']) != ('float32', 1, 1):
        raise ValueError('Unexpected CPU protocol')
    results = records(initial)
    unstable = [i for i, r in enumerate(results) if r['spread'] > .1]
    for i, raw in zip(unstable, retry['rows'], strict=True):
        if any(results[i][k] != raw[k] for k in ('name', 'length')):
            raise ValueError('Unexpected retry')
        results[i] = summarize(raw)
    return [dict(row, retry=i in unstable, stable=row['spread'] <= .1,
                 machine=initial['machine'], os=initial['os'], torch=initial['torch'])
            for i, row in enumerate(results)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retry", type=Path, help="Repeat only unstable jobs from the first file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = dict(os=platform.system(), machine=platform.machine(), torch=str(torch.__version__),
                dtype="float32", threads=torch.get_num_threads(), batch=1, seed=42, rows=[])
    jobs = list(cases())
    if args.retry:
        original = json.loads(args.retry.read_text())
        if any(original[k] != data[k] for k in data if k != 'rows'):
            raise ValueError("Different CPU environment")
        jobs = [(s['name'], s['length']) for s in records(original) if s['spread'] > .1]
    for name, length in jobs:
        row = measure(name, length)
        data["rows"].append(row)
        s = summarize(row)
        print(name, length, s['state_KiB'], round(s['p50_us'], 2), round(s['spread'], 3))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
