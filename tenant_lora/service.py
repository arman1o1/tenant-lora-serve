"""Local HTTP completions for adapters registered at startup."""

import asyncio
import itertools
from dataclasses import dataclass

from aiohttp import web

from .runtime import Dispatcher
from .workload import Request


@dataclass(frozen=True)
class CompletionRequest(Request):
    ignore_eos: bool = False


def make_app(dispatcher, adapter_count, max_tokens, max_outstanding, timeout_s):
    counter = itertools.count()
    scheduler = dispatcher.scheduler

    async def health(_):
        try:
            await dispatcher.backend.check_health()
        except Exception as exc:
            return web.json_response({"error": f"Engine unavailable: {type(exc).__name__}"}, status=503)
        return web.json_response({
            "policy": scheduler.policy, "adapters": adapter_count, "slots": scheduler.slots,
            "queued": scheduler.pending, "inflight": scheduler.inflight,
        })

    async def complete(http_request):
        try:
            data = await http_request.json()
        except (ValueError, UnicodeError):
            return web.json_response({"error": "Expected a JSON object"}, status=400)
        if not isinstance(data, dict):
            return web.json_response({"error": "Expected a JSON object"}, status=400)
        prompt, adapter = data.get("prompt"), data.get("adapter")
        limit = data.get("max_tokens", min(32, max_tokens))
        if not isinstance(prompt, str) or not prompt.strip():
            return web.json_response({"error": "prompt must be a nonempty string"}, status=400)
        if type(adapter) is not int or not 0 <= adapter < adapter_count:
            return web.json_response({"error": f"adapter must be an integer from 0 to {adapter_count - 1}"}, status=400)
        if type(limit) is not int or not 1 <= limit <= max_tokens:
            return web.json_response({"error": f"max_tokens must be an integer from 1 to {max_tokens}"}, status=400)
        if scheduler.pending + scheduler.inflight >= max_outstanding:
            return web.json_response({"error": "Request queue is full"}, status=429)
        request = CompletionRequest(id=next(counter), adapter=adapter, arrival_ms=dispatcher.now_ms(),
                                    prompt=prompt, output_tokens=limit, phase=0, rare=False)
        future = dispatcher.submit(request, collect_text=True)
        try:
            result = await asyncio.wait_for(future, timeout_s)
        except TimeoutError:
            dispatcher.cancel(request)
            return web.json_response({"error": "Request deadline exceeded"}, status=504)
        except asyncio.CancelledError:
            dispatcher.cancel(request)
            raise
        row = result.row
        if row["error"]:
            status = 400 if row["error"].startswith("ValueError:") else 503
            return web.json_response({"error": row["error"]}, status=status)
        return web.json_response({
            "id": request.id, "adapter": adapter, "text": result.text, "output_tokens": row["output_tokens"],
            "ttft_ms": row["first_token_ms"] - row["arrival_ms"],
            "queue_ms": row["dispatch_ms"] - row["arrival_ms"],
        })

    app = web.Application(client_max_size=256 * 1024)
    app.router.add_get("/health", health)
    app.router.add_post("/completions", complete)
    return app


def serve(args, gpu_settings):
    from .gpu import GPUBackend

    async def startup():
        backend = GPUBackend(**gpu_settings)
        try:
            await backend.warmup()
            dispatcher = Dispatcher(backend, args.policy, args.slots, args.concurrency, args.wait_ms)
            app = make_app(dispatcher, backend.adapter_count, args.max_model_len - 1,
                           args.max_outstanding, args.timeout_s)
        except BaseException:
            backend.close()
            raise

        async def shutdown(_):
            try:
                await dispatcher.close()
            finally:
                backend.close()

        app.on_cleanup.append(shutdown)
        return app

    web.run_app(startup(), host=args.host, port=args.port, handler_cancellation=True)
