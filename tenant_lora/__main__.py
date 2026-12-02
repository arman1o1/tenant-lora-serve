import argparse
import math
from pathlib import Path

from .adapters import DEFAULT_MODEL
from .benchmark import benchmark, gpu_settings


def main(argv=None):
    parser = argparse.ArgumentParser(description="Single-GPU multi-tenant LoRA serving and replay")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("simulate", "compare policies using the discrete-event model"),
        ("benchmark", "replay a fixed trace on fresh single-GPU vLLM engines"),
        ("serve", "run the local HTTP completion service"),
    ]:
        p = commands.add_parser(command, help=help_text)
        p.add_argument("--slots", type=int, default=4)
        p.add_argument("--concurrency", type=int, default=16)
        p.add_argument("--seed", type=int, default=7)
        if command in {"benchmark", "serve"}:
            p.add_argument("--model", default=DEFAULT_MODEL)
            p.add_argument("--adapter-dir", type=Path, default=Path("adapters"))
            p.add_argument("--max-model-len", type=int, default=1024)
            p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
        if command in {"simulate", "benchmark"}:
            p.add_argument("--requests", type=int, default=640)
            p.add_argument("--adapters", type=int, default=64)
            p.add_argument("--rate", type=float, default=60, help="offered requests per second")
            p.add_argument("--output-tokens", type=int, default=32)
            p.add_argument("--wait-ms", nargs="+", type=float, default=[100.0])
            p.add_argument("--output", type=Path, help="new directory for all run artifacts")
        if command == "simulate":
            p.add_argument("--load-ms", type=float, default=20.0)
            p.add_argument("--prefill-ms", type=float, default=6.0)
            p.add_argument("--token-ms", type=float, default=2.0)
        if command == "benchmark":
            p.add_argument("--trial-timeout-s", type=float, default=1800)
        if command == "serve":
            p.add_argument("--policy", choices=["stock", "grouped", "fair"], default="fair")
            p.add_argument("--wait-ms", type=float, default=100.0)
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8080)
            p.add_argument("--max-outstanding", type=int, default=512)
            p.add_argument("--timeout-s", type=float, default=120)
    args = parser.parse_args(argv)
    if min(args.slots, args.concurrency) < 1 or not 0 <= args.seed < 2**32:
        parser.error("Use positive capacity limits and a 32-bit unsigned seed")
    waits = args.wait_ms if isinstance(args.wait_ms, list) else [args.wait_ms]
    if any(not math.isfinite(t) or t < 0 for t in waits):
        parser.error("--wait-ms must be finite and nonnegative")
    if args.command == "simulate" and any(not math.isfinite(t) or t < 0 for t in
                                          (args.load_ms, args.prefill_ms, args.token_ms)):
        parser.error("Simulated costs must be finite and nonnegative")
    if args.command != "simulate":
        if args.max_model_len < 2 or not 0 < args.gpu_memory_utilization <= 1:
            parser.error("Use a context length >= 2 and GPU memory utilization in (0, 1]")
    if args.command == "benchmark":
        if args.output_tokens >= args.max_model_len or not 0 < args.trial_timeout_s < math.inf:
            parser.error("Output tokens must fit the context and the trial timeout must be positive and finite")
    if args.command == "serve" and (args.max_outstanding < 1 or not 0 < args.timeout_s < math.inf
                                    or not 1 <= args.port <= 65535):
        parser.error("Invalid outstanding-request, timeout, or port setting")
    try:
        if args.command == "serve":
            from .service import serve
            serve(args, gpu_settings(args))
            return 0
        return benchmark(args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
