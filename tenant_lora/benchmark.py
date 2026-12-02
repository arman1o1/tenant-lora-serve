"""Freeze one arrival trace, replay each configuration, and keep the timestamps."""

import asyncio
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from .report import write_report
from .runtime import Dispatcher, replay
from .simulator import simulate
from .workload import Request, hot_adapters, make_workload


def read_lines(path, allow_torn_tail=False):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()
                and (not allow_torn_tail or line.endswith("\n"))]


def write_json(path, data):
    # Readers must see a complete file even if the trial is killed mid-write.
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(path)


def write_line(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def gpu_settings(args):
    return dict(model=args.model, adapter_dir=str(args.adapter_dir.resolve()), slots=args.slots,
                concurrency=args.concurrency, gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len, seed=args.seed)


async def gpu_trial(directory, label):
    from .gpu import GPUBackend

    spec = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    trace = [Request(**row) for row in read_lines(directory / "trace.jsonl")]
    config = spec["configurations"][label]
    backend = GPUBackend(**spec["engine"])
    dispatcher = None
    try:
        if backend.adapter_count != spec["adapters"]:
            raise ValueError("Set --adapters to the number in the prepared adapter catalog")
        await backend.warmup()
        write_json(directory / f"{label}.engine.json", backend.metadata)
        with (directory / f"{label}.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
            dispatcher = Dispatcher(backend, config["policy"], spec["slots"], spec["concurrency"], config["wait_ms"])
            await replay(dispatcher, trace, lambda row: write_line(stream, row))
    finally:
        try:
            if dispatcher is not None:
                await dispatcher.close()
        finally:
            backend.close()


def run_gpu_worker(directory, label, timeout_s):
    # Isolate the engine and its CUDA workers. A wedged initialization or
    # shutdown must release the same resources as an interrupted replay.
    posix = os.name == "posix"
    with subprocess.Popen([sys.executable, "-m", "tenant_lora.benchmark", str(directory), label],
                          start_new_session=posix) as child:
        try:
            return child.wait(timeout=timeout_s)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if posix:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                child.kill()
            child.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            print(f"{label} exceeded the {timeout_s:g}s trial deadline", file=sys.stderr)
            return 124


def benchmark(args):
    real_gpu = args.command == "benchmark"
    backend_name = "vllm" if real_gpu else "simulator"
    configs = {"stock": {"policy": "stock", "wait_ms": 0}, "grouped": {"policy": "grouped", "wait_ms": 0}}
    for wait_ms in args.wait_ms:
        suffix = int(wait_ms) if wait_ms.is_integer() else wait_ms
        configs[f"fair-{suffix}ms"] = {"policy": "fair", "wait_ms": wait_ms}
    trace = make_workload(args.requests, args.adapters, args.rate, args.seed, args.output_tokens)
    now = datetime.now(timezone.utc)
    directory = args.output or Path("runs") / f"{backend_name}-{now:%Y%m%dT%H%M%S%fZ}"
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    trace_file = directory / "trace.jsonl"
    with trace_file.open("x", encoding="utf-8", newline="\n") as stream:
        for request in trace:
            write_line(stream, asdict(request))
    meta = dict(backend=backend_name, request_count=len(trace), adapters=args.adapters, rate_rps=args.rate,
                output_tokens_per_request=args.output_tokens, seed=args.seed, slots=args.slots,
                concurrency=args.concurrency, hot_groups=[hot_adapters(args.adapters, phase) for phase in (0, 1)],
                trace_sha256=hashlib.sha256(trace_file.read_bytes()).hexdigest(), configurations=configs,
                started_utc=now.isoformat(), python=platform.python_version())
    if real_gpu:
        meta.update(engine=gpu_settings(args), trial_timeout_s=args.trial_timeout_s)
    else:
        meta["simulated_costs_ms"] = dict(load_ms=args.load_ms, prefill_ms=args.prefill_ms, token_ms=args.token_ms)
    write_json(directory / "run.json", meta)
    results, engines, exit_codes = {}, {}, {}
    failed = False
    for label, config in configs.items():
        path = directory / f"{label}.jsonl"
        if real_gpu:
            # The process boundary releases CUDA allocations and resets worker caches between policies.
            exit_code = run_gpu_worker(directory, label, args.trial_timeout_s)
            exit_codes[label] = exit_code
            engine_info = directory / f"{label}.engine.json"
            if engine_info.exists():
                engines[label] = json.loads(engine_info.read_text(encoding="utf-8"))
            results[label] = read_lines(path, allow_torn_tail=exit_code != 0) if path.exists() else []
            failed = exit_code != 0
        else:
            rows = simulate(trace, config["policy"], args.slots, args.concurrency,
                            config["wait_ms"], **meta["simulated_costs_ms"])
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    write_line(stream, row)
            results[label] = rows
        failed = failed or len(results[label]) != len(trace) or any(
            row["error"] or row["output_tokens"] != args.output_tokens for row in results[label]
        )
        if failed:
            break
    if real_gpu:
        meta["measured_engines"] = engines
        meta["worker_exit_codes"] = exit_codes
        write_json(directory / "run.json", meta)
    write_report(directory, results, meta)
    print(directory / "report.md", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        asyncio.run(gpu_trial(Path(sys.argv[1]), sys.argv[2]))
    except (RuntimeError, ValueError, TimeoutError, ImportError) as exc:
        sys.exit(f"GPU trial failed ({type(exc).__name__}): {exc}")
