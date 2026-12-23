"""Export measured curves, smoke matrix and matched-baseline speedups for one run."""

import argparse
import csv
import json
from pathlib import Path

BASELINES = {"swa": "full_gqa", "nsa": "full_mqa", "linear": "full_mha", "gla": "full_mha"}


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def match_key(row):
    case = row["case"]
    return tuple(case[k] for k in ("mode", "batch", "length", "heads", "head_dim", "dtype", "seed"))


def speedups(rows):
    index = {(r["architecture"], match_key(r)): r for r in rows if r["status"] == "OK"}
    results = []
    for row in rows:
        architecture = row["architecture"]
        if architecture not in BASELINES:
            continue
        baseline = index.get((BASELINES[architecture], match_key(row)))
        value = {"architecture": architecture, "baseline": BASELINES[architecture],
                 "mode": row["mode"], "batch": row["B"], "length": row["case"]["length"],
                 "dtype": row["dtype"], "speedup": None, "conservative_speedup": None,
                 "stable_win": False, "status": row["status"]}
        if row["status"] == "OK" and baseline is not None:
            value["speedup"] = baseline["latency_p50_ms"] / row["latency_p50_ms"]
            value["conservative_speedup"] = baseline["latency_p10_ms"] / row["latency_p90_ms"]
            value["stable_win"] = (value["conservative_speedup"] > 1 and
                                   row.get("timing_stable", False) and baseline.get("timing_stable", False))
        elif baseline is None:
            value["status"] = "NO_VALID_BASELINE"
        results.append(value)
    return results


def crossovers(rows):
    results = []
    groups = sorted({(r["architecture"], r["mode"], r["batch"], r["dtype"]) for r in rows})
    for group in groups:
        points = sorted((r for r in rows if (r["architecture"], r["mode"], r["batch"], r["dtype"]) == group),
                        key=lambda r: r["length"])
        first = next((i for i in range(len(points) - 1)
                      if points[i]["stable_win"] and points[i + 1]["stable_win"]), None)
        lower = None if first is None or first == 0 else points[first - 1]
        results.append({"architecture": group[0], "mode": group[1], "batch": group[2], "dtype": group[3],
                        "first_sustained_win_length": None if first is None else points[first]["length"],
                        "previous_measured_length": lower["length"] if lower and lower["speedup"] is not None else None,
                        "note": "Two adjacent measured wins beyond p10/p90 noise; no exact crossover inferred"})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    rows = [json.loads(line) for line in (args.run / "results.jsonl").read_text().splitlines() if line.strip()]
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ["stage", "architecture", "mode", "B", "T", "L", "dtype", "status", "error",
              "latency_p50_ms", "latency_p10_ms", "latency_p90_ms", "throughput_tokens_s",
              "peak_allocated_bytes", "state_logical_bytes", "state_allocated_bytes", "timing_stable", "log"]
    write_csv(args.output / "summary.csv", rows, fields)
    write_csv(args.output / "smoke_matrix.csv", [r for r in rows if r["stage"] == "smoke"], fields[:10])
    measured = [r for r in rows if r["stage"] == "measurement"]
    ratios = speedups(measured)
    write_csv(args.output / "speedups.csv", ratios,
              ["architecture", "baseline", "mode", "batch", "length", "dtype", "speedup",
               "conservative_speedup", "stable_win", "status"])
    (args.output / "crossovers.json").write_text(json.dumps(crossovers(ratios), indent=2) + "\n")
    ok = [r for r in measured if r["status"] == "OK"]
    if not ok:
        print("Saved status tables. No successful measurement rows: no performance plots generated.")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("latency_p50_ms", "Latency (ms)", 1),
               ("throughput_tokens_s", "Throughput (tokens/s)", 1),
               ("peak_allocated_bytes", "Peak allocated (MiB)", 1024**2),
               ("state_allocated_bytes", "Allocated state (MiB)", 1024**2),
               ("state_logical_bytes", "Logical state (MiB)", 1024**2)]
    for mode, batch in sorted({(r["mode"], r["B"]) for r in ok}):
        group = [r for r in ok if r["mode"] == mode and r["B"] == batch]
        for metric, label, factor in metrics:
            usable = [r for r in group if r.get(metric) is not None and r[metric] > 0]
            if not usable:
                continue
            fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
            for architecture in sorted({r["architecture"] for r in usable}):
                points = sorted((r for r in usable if r["architecture"] == architecture),
                                key=lambda r: r["case"]["length"])
                xs, ys = [r["case"]["length"] for r in points], [r[metric] / factor for r in points]
                ax.plot(xs, ys, "o-", label=architecture)
                if metric == "latency_p50_ms":
                    ax.fill_between(xs, [r["latency_p10_ms"] for r in points],
                                     [r["latency_p90_ms"] for r in points], alpha=0.15)
                unstable = [r for r in points if not r.get("timing_stable", False)]
                ax.scatter([r["case"]["length"] for r in unstable],
                           [r[metric] / factor for r in unstable], color="red", marker="x", zorder=5)
            ax.set(xscale="log", yscale="log", xlabel="History L" if mode == "decode" else "Sequence T",
                   ylabel=label, title=f"{manifest['environment']['gpu']} · layer · {mode} · B={batch}\n"
                   f"{usable[0]['dtype']} · H={usable[0]['H_q']} · D={usable[0]['d_k']} · red ×: unstable timing")
            ax.grid(True, which="both", alpha=0.2)
            ax.legend()
            stem = args.output / f"{mode}-b{batch}-{metric}"
            fig.savefig(stem.with_suffix(".png"), dpi=160)
            fig.savefig(stem.with_suffix(".svg"))
            plt.close(fig)
    print(f"Saved measured plots and tables to {args.output}")


if __name__ == "__main__":
    main()
