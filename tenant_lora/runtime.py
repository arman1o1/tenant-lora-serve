"""Run both the service and the open-loop benchmark through the same admission path."""

import asyncio
import time
from dataclasses import dataclass

from .scheduler import Scheduler


@dataclass
class Result:
    row: dict
    text: str


class Dispatcher:
    def __init__(self, backend, policy, slots, concurrency, max_wait_ms):
        self.backend = backend
        self.scheduler = Scheduler(policy, slots, concurrency, max_wait_ms)
        self._origin = time.perf_counter()
        self._tickets = {}
        self._tasks = {}
        self._closing = False

    def now_ms(self):
        return (time.perf_counter() - self._origin) * 1000

    def submit(self, request, collect_text=False):
        if self._closing:
            raise RuntimeError("Dispatcher is shutting down")
        if request.id in self._tickets:
            raise ValueError(f"Duplicate active request ID {request.id}")
        future = asyncio.get_running_loop().create_future()
        self.scheduler.submit(request)
        self._tickets[request.id] = (request, future, collect_text)
        self._pump()
        return future

    def _pump(self):
        if self._closing:
            return
        for request in self.scheduler.ready(self.now_ms()):
            collect = self._tickets[request.id][2]
            task = asyncio.create_task(self._generate(request, self.now_ms(), collect))
            self._tasks[request.id] = task
            task.add_done_callback(lambda finished, req=request: self._finished(req, finished))

    async def _generate(self, request, dispatch_ms, collect_text):
        first_token_ms = None
        chunks = []

        def first_token():
            nonlocal first_token_ms
            if first_token_ms is None:
                first_token_ms = self.now_ms()

        count, error = 0, None
        try:
            count = await self.backend.generate(request, first_token, chunks.append if collect_text else None)
            if count < 1 or first_token_ms is None:
                raise RuntimeError("Engine finished without reporting a first token")
            if getattr(request, "ignore_eos", True) and count != request.output_tokens:
                raise RuntimeError(f"Fixed-length replay generated {count} of {request.output_tokens} tokens")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        return Result({
            "id": request.id, "adapter": request.adapter, "phase": request.phase, "rare": request.rare,
            "arrival_ms": request.arrival_ms, "dispatch_ms": dispatch_ms, "first_token_ms": first_token_ms,
            "end_ms": self.now_ms(), "output_tokens": count, "error": error,
        }, "".join(chunks))

    def _finished(self, request, task):
        _, future, _ = self._tickets.pop(request.id)
        del self._tasks[request.id]
        self.scheduler.complete(request)
        if not future.done():
            if task.cancelled():
                future.cancel()
            elif task.exception() is not None:
                future.set_exception(task.exception())
            else:
                future.set_result(task.result())
        self._pump()

    def cancel(self, request):
        ticket = self._tickets.get(request.id)
        if ticket is None:
            return
        if self.scheduler.cancel_pending(request):
            del self._tickets[request.id]
            ticket[1].cancel()
            self._pump()
        else:
            self._tasks[request.id].cancel()

    async def close(self):
        self._closing = True
        for request, _, _ in list(self._tickets.values()):
            self.cancel(request)
        await asyncio.gather(*list(self._tasks.values()), return_exceptions=True)


async def replay(dispatcher, requests, on_result):
    """Arrivals follow the trace even when earlier requests are still queued."""
    async def record(future):
        result = await future
        on_result(result.row)

    async with asyncio.TaskGroup() as group:
        for request in requests:
            # The event loop may wake timers up to one clock tick early.
            while (delay := (request.arrival_ms - dispatcher.now_ms()) / 1000) > 0:
                await asyncio.sleep(delay)
            group.create_task(record(dispatcher.submit(request)))
