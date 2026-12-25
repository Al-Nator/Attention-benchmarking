"""Summarize layer measurements and held-out recall runs without loading GPU weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.grid import points

LATENCY = "latency_p50_ms"
KEY = ["mode", "B", "length", "H_q"]
TRANSFER_GROUPS = ["task", "condition", "architecture", "length", "num_kv_pairs"]


def read_layers(path):
    """Keep the first success, expose failures and validate timings against raw samples."""
    records = {}
    protocol = None
    for line in path.read_text().splitlines():
        row = json.loads(line)
        requested = row.get("requested_repeats", row["repeats"])
        run = (row["environment_id"], row["dtype"], row["seed"], row["warmup"],
               row["repeat_series"], requested, row.get("sweep"))
        if protocol is not None and run != protocol:
            raise ValueError(f"{path}: mixed devices or protocols")
        protocol = run
        key = row["config_id"]
        row["length"] = row["L"] or row["T"]
        samples = row.pop("latency_samples_ms", None)
        row.pop("sweep", None)
        if row["status"] == "OK":
            times = np.asarray(samples, dtype=float)
            quantiles = [row[f"latency_p{p}_ms"] for p in (10, 50, 90)]
            count = row["repeats"]
            valid_count = count >= 30 if requested is None else count == requested
            if (not valid_count or times.shape != (row["repeat_series"], count) or
                    not np.isfinite(times).all() or times.min() <= 0 or
                    not np.allclose(np.quantile(times, [.1, .5, .9]), quantiles, rtol=1e-5)):
                raise ValueError(f"{key}: inconsistent CUDA samples")
            spread = np.ptp(np.median(times, axis=1)) / row[LATENCY]
            row["stable"] = len(times) >= 3 and spread <= .1
        else:
            row["stable"] = False
        if row.get("retry"):
            first = records[key]
            first["retry_status"] = row["status"]
            first["retry_ms"] = row[LATENCY]
            if row["status"] == "OK":
                first["retry_change_pct"] = 100 * (row[LATENCY] / first[LATENCY] - 1)
        elif key in records and records[key]["status"] == "OK":
            raise ValueError(f"Duplicate primary measurement: {key}")
        else:
            records[key] = row
    if not records:
        raise ValueError(f"No measurements in {path}")
    frame = pd.DataFrame(records.values())
    for column in (LATENCY, "latency_p10_ms", "latency_p90_ms"):
        frame[column] = pd.to_numeric(frame[column])
    sweep = protocol[-1]
    if sweep:
        grid = sweep["grid"]
        names = sweep.get("architectures", frame.architecture.unique())
        expected = {p.id for p in points(grid, names)}
        if records.keys() - expected:
            raise ValueError(f"{path}: unexpected layer configuration")
        if len(frame) != len(expected):
            print(f"Partial layer grid: {len(frame)} of {len(expected)}")
    return frame, sorted(grid["lengths"] if sweep else frame.length.unique())


def compare(frame, reference, lengths):
    """Accept an advantage only at two adjacent lengths with disjoint p10–p90."""
    ref = frame[frame.architecture == reference].set_index(KEY)
    cols = [LATENCY, "latency_p10_ms", "stable"]
    data = frame.join(ref[cols].add_prefix("ref_"), on=KEY)
    valid = data.stable.eq(True) & data.ref_stable.eq(True)
    data[f"speedup_{reference}"] = (data["ref_" + LATENCY] / data[LATENCY]).where(valid)
    data["win"] = valid & (data.ref_latency_p10_ms > data.latency_p90_ms)
    intervals = []
    baseline = data[data.series.isin(["A", "F"])]
    for (arch, mode, batch), group in baseline.groupby(["architecture", "mode", "B"]):
        wins = group.set_index("length").win.reindex(lengths, fill_value=False)
        for i in range(len(lengths) - 1):
            if wins.iloc[i] and wins.iloc[i + 1]:
                intervals.append(dict(architecture=arch, mode=mode, B=batch, reference=reference,
                                      first_win=lengths[i], confirmed_at=lengths[i + 1]))
                break
    frame[f"speedup_{reference}"] = data[f"speedup_{reference}"]
    return intervals


def read_quality(folder, grid):
    """Verify model selection and join transfer records only to their source run."""
    runs, transfer = [], []
    protocols = {}
    controls = {}
    for path in sorted((folder / "training").glob("*.jsonl")):
        start, *epochs, end = map(json.loads, path.read_text().splitlines())
        settings = start["settings"]
        task = settings["task"]
        key = dict(architecture=settings["architecture"], task=task, seed=settings["seed"])
        protocol = {k: v for k, v in settings.items() if k not in (*key, "parameters", "commit")}
        if protocols.setdefault(task, protocol) != protocol:
            raise ValueError(f"{path}: mixed training protocols")
        if ([e["epoch"] for e in epochs] != list(range(1, settings["epochs"] + 1)) or
                min(epochs, key=lambda e: e["validation"]["loss"])["epoch"] != end["best_epoch"]):
            raise ValueError(f"{path}: incomplete epochs or invalid validation selection")
        test = end["test"]
        mixed = isinstance(settings["config"].get("num_kv_pairs"), list)
        if not valid_metrics(test, settings["eval_examples"], mixed=mixed):
            raise ValueError(f"{path}: invalid test metrics")
        key.update(width=settings["width"], depth=settings["depth"])
        runs.append(dict(**key, parameters=settings["parameters"], gpu=settings["gpu"],
                         length=settings["config"]["seq_len"], epoch=end["best_epoch"],
                         **test))
        control = folder / "transfer" / path.with_suffix(".json").name
        if control.exists():
            obj = json.loads(control.read_text())
            meta = obj["settings"]
            if (meta["checkpoint_sha256"] != end["checkpoint_sha256"] or
                    any(meta[k] != v for k, v in key.items()) or meta["config"] != settings["config"]):
                raise ValueError(f"{control}: wrong checkpoint")
            expected_pairs = grid.get("eval_pairs", []) if task == "mqar" else []
            if (meta["lengths"] != grid["eval_lengths"][task] or
                    meta.get("eval_pairs", []) != expected_pairs):
                raise ValueError(f"{control}: transfer grid differs from --config")
            signature = [meta[k] for k in ("transfer_seed", "lengths", "eval_batch", "environment_id")]
            signature.append(meta.get("eval_pairs", []))
            if controls.setdefault(task, signature) != signature:
                raise ValueError(f"{control}: mixed transfer protocols")
            lengths = {settings["config"]["seq_len"], *meta["lengths"]}
            conditions = {"mqar": ["tail"], "overwrite": ["paired"],
                          "selective_copying": ["mad", "uniform"]}
            if task == "mqar" and key["architecture"] == "swa":
                conditions["mqar"].append("tail_no_window")
            pairs = meta["config"].get("num_kv_pairs", 8) if task == "mqar" else None
            tail = min(pairs) if mixed else pairs
            expected = {(c, length, tail) for c in conditions[task] for length in lengths}
            expected.update(("capacity", meta["config"]["seq_len"], k)
                            for k in meta.get("eval_pairs", []))
            actual = {(r["condition"], r["length"], r.get("num_kv_pairs", tail))
                      for r in obj["rows"]}
            if actual != expected or len(actual) != len(obj["rows"]):
                raise ValueError(f"{control}: incomplete or duplicate transfer conditions")
            for row in obj["rows"]:
                row.setdefault("num_kv_pairs", tail)
                if task == "mqar" and row["targets"] != row["examples"] * row["num_kv_pairs"]:
                    raise ValueError(f"{control}: incorrect MQAR pair count")
                if not valid_metrics(row, settings["eval_examples"]):
                    raise ValueError(f"{control}: invalid transfer metrics")
                transfer.append(dict(**key, **row))
    return pd.DataFrame(runs), pd.DataFrame(transfer)


def valid_metrics(row, examples, *, mixed=False):
    """With variable target counts, sequence accuracy can exceed token accuracy."""
    return (row["examples"] == examples and np.isfinite(row["loss"]) and row["loss"] >= 0
            and 0 <= row["exact_match"] <= 1 and 0 <= row["accuracy"] <= 1
            and (mixed or row["exact_match"] <= row["accuracy"]))


def summarize(frame, groups, seeds):
    """Average over model initializations, with sample standard deviations."""
    if frame.duplicated(groups + ["seed"]).any():
        raise ValueError("Duplicate seed in a result group")
    metrics = ["accuracy", "exact_match", "changed_accuracy", "loss"]
    agg = {"seed": ["size", lambda values: set(values) == seeds]}
    for col in metrics:
        if col in frame:
            agg[col] = ["mean", "std"]
    for col in ("parameters", "gpu", "baseline_accuracy", "baseline_exact", "changed_examples"):
        if col in frame:
            agg[col] = "first"
    table = frame.groupby(groups, dropna=False).agg(agg)
    table.columns = ["runs", "complete"] + [
        col + ("_sd" if op == "std" else "") for col, op in table.columns[2:]
    ]
    return table.reset_index()


def state_bytes(row):
    """Logical BF16 inference state per sequence, including FP32 recurrent matrices."""
    arch, width, length = row.architecture, row.width, row.length
    if arch in ("linear", "gla", "gla_conv", "gdn", "kda"):
        # One 64x64 matrix per head, plus a key sum or three width-4 conv buffers.
        extra = {"linear": 2, "gla": 0, "gla_conv": 24, "gdn": 24, "kda": 24}
        size = width * (64 * 4 + extra[arch])
    elif arch == "mla":
        size = length * (512 + 64) * 2
    else:
        if arch == "swa" and row.condition != "tail_no_window":
            length = min(length, 512)
        kv_width = {"full_mha": width, "full_gqa": width // 4, "full_mqa": 64,
                    "swa": width // 4, "nsa": width // 16}
        size = length * kv_width[arch] * 2 * 2
    return row.depth * size


def pareto(tables):
    """Mark undominated complete runs, keeping exact ties on the frontier."""
    keys = ["task", "condition", "length", "num_kv_pairs", "width", "depth"]
    cols = keys + ["architecture", "runs", "complete", "accuracy", "accuracy_sd"]
    frame = pd.concat(tables, ignore_index=True)[cols]
    frame["state_bytes"] = [state_bytes(row) for row in frame.itertuples()]
    frame["pareto"] = pd.NA
    # The unwindowed SWA checkpoint is a paired diagnostic, not another competitor.
    candidates = frame[frame.complete & frame.condition.ne("tail_no_window")]
    for _, group in candidates.groupby(keys, dropna=False):
        # At each budget keep all tied leaders, provided they beat every cheaper option.
        best = group.groupby("state_bytes").accuracy.max()
        previous = best.cummax().shift(fill_value=-np.inf)
        frontier = best[best > previous]
        frame.loc[group.index, "pareto"] = group.accuracy.eq(group.state_bytes.map(frontier))
    return frame.sort_values(keys + ["state_bytes", "architecture"])


def main():
    """Export available experiments independently and flag missing coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/training.json"))
    args = parser.parse_args()
    folder = args.root / "metrics"
    layers = folder / "layers.jsonl"
    if layers.exists():
        frame, lengths = read_layers(layers)
        cross = []
        for ref in ("full_mha", "full_gqa"):
            cross.extend(compare(frame, ref, lengths))
        columns = ["architecture", "mode", "B", "reference", "first_win", "confirmed_at"]
        pd.DataFrame(cross, columns=columns).to_csv(folder / "crossovers.csv", index=False)
        frame.to_csv(folder / "layers.csv", index=False)
        print("Layer measurements", frame.status.value_counts().to_dict())

    grid = json.loads(args.config.read_text()) if (folder / "training").exists() else {}
    runs, transfer = read_quality(folder, grid)
    if not runs.empty:
        seeds = set(grid["seeds"])
        print("Training runs", len(runs))
        observed = runs[["architecture", "task"]].drop_duplicates()
        controls = grid.get("controls", {})
        expected = sum(len(controls.get(arch, grid["eval_lengths"]))
                       for arch in runs.architecture.unique())
        if len(observed) != expected:
            print(f"Partial training: {len(observed)} of {expected} architecture/task pairs")
        keys = ["architecture", "task", "seed"]
        found = 0 if transfer.empty else len(transfer.drop_duplicates(keys))
        if found != len(runs):
            print(f"Partial transfer: {found} of {len(runs)} checkpoints")
        runs.to_csv(folder / "runs.csv", index=False)
        tables = []
        for name, data, groups in [("quality", runs, ["task", "architecture", "length"]),
                                   ("transfer", transfer, TRANSFER_GROUPS)]:
            if data.empty:
                continue
            table = summarize(data, groups + ["width", "depth"], seeds)
            missing = (~table.complete).sum()
            if missing:
                print(f"Partial {name}: {missing} groups differ from configured seeds {seeds}")
            if name == "transfer":
                table["num_kv_pairs"] = table["num_kv_pairs"].astype("Int64")
            else:
                table = table.assign(condition="test", num_kv_pairs=pd.NA)
            table.to_csv(folder / f"{name}.csv", index=False)
            tables.append(table)
        pareto(tables).to_csv(folder / "pareto.csv", index=False)
    if not layers.exists() and runs.empty:
        parser.error(f"No layer or training logs under {folder}")


if __name__ == "__main__":
    main()
