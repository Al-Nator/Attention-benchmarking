"""Run isolated SWA/NSA experiments, with smoke gating, timeouts and resume."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from benchmarks.sparse_config import Case, MODES, expand_suite, source_digest

ROOT = Path(__file__).resolve().parents[1]


def run_process(command, timeout, log):
    """Use a file for output: compiler/test logs cannot exhaust parent memory."""
    started = time.monotonic()
    with log.open("w") as stream:
        with subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                              start_new_session=True) as process:
            def stop():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            try:
                returncode = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop()
                return {"status": "TIMEOUT", "error": f"Exceeded {timeout}s", "log": str(log)}
            except BaseException:
                stop()
                raise
    result = None
    # Worker writes exactly one result, but dependencies may also write to stdout.
    with log.open(errors="replace") as stream:
        for line in stream:
            try:
                value = json.loads(line)
                if isinstance(value, dict) and "status" in value:
                    result = value
            except ValueError:
                continue
    if result is None:
        result = {"status": "ERROR", "error": f"Worker exited {returncode} without JSON"}
    elif returncode != 0 and result["status"] == "OK":
        result.update(status="ERROR", error=f"Worker exited {returncode} after result")
    result.update(log=str(log), worker_exit_code=returncode,
                  process_wall_seconds=time.monotonic() - started)
    return result


def load_records(path):
    """Recover only a torn final write; corruption inside a run is an error."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records, offset = [], 0
    for i, line in enumerate(lines):
        try:
            if line.strip():
                records.append(json.loads(line))
        except ValueError:
            if i == len(lines) - 1 and not line.endswith(b"\n"):
                path.write_bytes(data[:offset])
                return records
            raise
        offset += len(line)
    if data and not data.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return records


def preflight():
    # A CUDA preflight fails the whole launch, rather than producing hundreds of skips.
    code = """
import json, platform, subprocess, torch
from importlib.metadata import version
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. Use a Linux NVIDIA GPU host.')
import fla, flash_attn
p = torch.cuda.get_device_properties(0)
driver = subprocess.run(['nvidia-smi', '--query-gpu=uuid,driver_version', '--format=csv,noheader'],
    capture_output=True, text=True, timeout=15, check=False)
print(json.dumps(dict(gpu=p.name, uuid=str(getattr(p, 'uuid', 'unknown')),
    gpu_memory_bytes=p.total_memory, python=platform.python_version(),
    driver=driver.stdout.strip(), compute_capability=[p.major, p.minor],
    torch=torch.__version__, cuda=torch.version.cuda,
    fla=version('flash-linear-attention'), fa2=version('flash-attn'), triton=version('triton'))))
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                            text=True, timeout=120, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout.splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse completed records of the same run")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cases = list(expand_suite(config))
    if len({c.config_id for _, c in cases}) != len(cases):
        raise ValueError("Duplicate cases in suite")
    timeout = config.get("timeout_seconds", 900)
    measurement = config.get("measurement", {})
    allowed = {"warmup", "warmup_ms", "repeats", "series", "series_ms"}
    if set(measurement) - allowed or any(not isinstance(v, int) or v < 1 for v in measurement.values()):
        raise ValueError("Invalid measurement options")
    if not isinstance(timeout, int) or timeout < 1:
        raise ValueError("timeout_seconds must be positive")
    # Gate each architecture/mode/parameter set on both required smoke shapes.
    smoke = {}
    gate_cases = [case for _, case in cases] or [
        Case(**config.get("defaults", {}), architecture=a, mode=m)
        for a in config["architectures"] for m in MODES
    ]
    for case in gate_cases:
        for batch, length in ((1, 128), (4, 4096)):
            probe = replace(case, batch=batch, length=length)
            smoke[probe.config_id] = probe
    if args.dry_run:
        print(json.dumps({"cases": len(cases), "smoke_cases": len(smoke),
                          "architectures": config["architectures"],
                          "modes": sorted({c.mode for c in gate_cases}),
                          "timeout_seconds_per_case": timeout,
                          "note": "No GPU measurement or output files created"}, indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required except for --dry-run")
    environment = preflight()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    identity = {"config": config, "source_sha256": source_digest(), "environment": environment}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if not args.resume:
            raise ValueError("Output exists: choose a new directory or use --resume")
        if any(previous[key] != value for key, value in identity.items()):
            raise ValueError("Resume requires identical config, source and GPU environment")
    else:
        if any(output.iterdir()):
            raise ValueError("Output directory is nonempty and has no manifest")
        manifest_path.write_text(json.dumps({**identity, "created_utc": datetime.now(timezone.utc).isoformat()},
                                            indent=2) + "\n")
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    records_path = output / "results.jsonl"
    prior = {}
    for row in load_records(records_path):
        prior[(row["stage"], row["config_id"])] = row

    def execute(case, stage, series):
        if source_digest() != identity["source_sha256"]:
            raise ValueError("Source/config changed during the run; use a new output directory")
        key = (stage, case.config_id)
        if key in prior:
            return prior[key]
        command = [sys.executable, "-m", "benchmarks.sparse_layers", "--case", json.dumps(asdict(case))]
        for name, value in measurement.items():
            command.extend(["--" + name.replace("_", "-"), str(value)])
        log = logs / f"{stage}-{case.config_id}.log"
        print(f"{stage}: {case.config_id}", flush=True)
        result = run_process(command, timeout, log)
        for name, value in {
            "architecture": case.architecture, "mode": case.mode, "level": "layer",
            "B": case.batch, "T": None if case.mode == "decode" else case.length,
            "L": case.length if case.mode == "decode" else None, "dtype": case.dtype,
            "H_q": case.heads, "H_kv": case.kv_heads, "d_k": case.head_dim,
            "d_v": case.head_dim, "d_model": case.width,
            "source_sha256": identity["source_sha256"], "gpu": environment["gpu"],
            "latency_p50_ms": None, "latency_p10_ms": None, "latency_p90_ms": None,
            "throughput_tokens_s": None, "state_logical_bytes": None,
            "state_allocated_bytes": None, "peak_allocated_bytes": None,
        }.items():
            result.setdefault(name, value)
        result.update(stage=stage, series=series, config_id=case.config_id, case=asdict(case))
        with records_path.open("a") as stream:
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        prior[key] = result
        print(f"  {result['status']}: {result.get('error') or 'completed'}", flush=True)
        return result

    for case in smoke.values():
        execute(case, "smoke", "smoke")
    blocked = []
    for series, case in cases:
        probes = [prior[("smoke", replace(case, batch=b, length=l).config_id)]
                  for b, l in ((1, 128), (4, 4096))]
        if any(p["status"] != "OK" for p in probes):
            # Keep the original failure category; don't disguise NUMERICAL_FAIL as UNSUPPORTED.
            blocked.append({"case": asdict(case), "config_id": case.config_id,
                            "reason": "smoke gate failed", "smoke_statuses": [p["status"] for p in probes]})
            continue
        execute(case, "measurement", series)
    (output / "blocked_cases.json").write_text(json.dumps(blocked, indent=2) + "\n")
    print(f"Saved {records_path}; blocked by smoke: {len(blocked)}", flush=True)
    return int(bool(blocked) or any(row["status"] != "OK" for row in prior.values()))


if __name__ == "__main__":
    sys.exit(main())
