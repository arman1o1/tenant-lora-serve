"""Request admission in front of a serving engine. Times are monotonic milliseconds."""

from __future__ import annotations

import math
from collections import Counter, deque
from typing import Protocol


class RequestLike(Protocol):
    id: int
    adapter: int
    arrival_ms: float


class Scheduler:
    """Submit requests as they arrive, then call ready after arrivals and completions.

    Stock hands every arrival to the engine. Fair bounds admitted concurrent work
    and groups adapters. max_wait_ms only changes priority; in-flight work runs
    to completion. The engine retains control of actual adapter residency.
    """

    def __init__(self, policy: str, slots: int, concurrency: int, max_wait_ms: float):
        if policy not in {"stock", "grouped", "fair"}:
            raise ValueError("policy must be stock, grouped, or fair")
        if slots < 1 or concurrency < 1:
            raise ValueError("slots and concurrency must be positive")
        if not math.isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("max_wait_ms must be finite and nonnegative")
        self.policy = policy
        self.slots = slots
        self.concurrency = concurrency
        self.max_wait_ms = max_wait_ms
        self._stock = deque()
        self._queues: dict[int, deque] = {}
        self._active: dict[int, int] = {}  # request ID -> adapter
        self._active_counts: Counter = Counter()
        self._live_ids: set[int] = set()
        self._order = 0
        self._pending = 0
        self._draining: int | None = None
        self._now = -math.inf

    @property
    def pending(self) -> int:
        return self._pending

    @property
    def inflight(self) -> int:
        return len(self._active)

    def submit(self, request: RequestLike) -> None:
        if request.id in self._live_ids:
            raise ValueError(f"duplicate live request ID {request.id}")
        if not math.isfinite(request.arrival_ms) or request.arrival_ms < 0:
            raise ValueError("arrival_ms must be finite and nonnegative")
        self._live_ids.add(request.id)
        if self.policy == "stock":
            self._stock.append(request)
        else:
            queue = self._queues.setdefault(request.adapter, deque())
            queue.append((request.arrival_ms, self._order, request))
        self._order += 1
        self._pending += 1

    def _choose_adapter(self, now_ms: float) -> int | None:
        heads = self._queues
        oldest = min(heads, key=lambda a: heads[a][0][:2])
        room = len(self._active_counts) < self.slots
        overdue = self.policy == "fair" and now_ms - heads[oldest][0][0] >= self.max_wait_ms
        if overdue and (room or oldest in self._active_counts):
            self._draining = None
            return oldest
        if overdue:
            # Stop refilling one adapter so the oldest waiter can claim its slot.
            # Keeping this choice across arrivals guarantees that the slot drains.
            if self._draining not in self._active_counts:
                self._draining = min(
                    self._active_counts,
                    key=lambda a: (self._active_counts[a], len(heads.get(a, ())), a),
                )
        else:
            self._draining = None

        eligible = (
            adapter for adapter in heads
            if adapter != self._draining and (room or adapter in self._active_counts)
        )
        return min(
            eligible,
            key=lambda a: (a not in self._active_counts, -len(heads[a]), heads[a][0][:2]),
            default=None,
        )

    def ready(self, now_ms: float) -> list[RequestLike]:
        if not math.isfinite(now_ms) or now_ms < self._now:
            raise ValueError("ready requires a finite nondecreasing clock")
        self._now = now_ms
        batch = []
        while self._pending:
            if self.policy == "stock":
                request = self._stock.popleft()
            else:
                if self.inflight >= self.concurrency:
                    break
                adapter = self._choose_adapter(now_ms)
                if adapter is None:
                    break
                queue = self._queues[adapter]
                _, _, request = queue.popleft()
                if not queue:
                    del self._queues[adapter]
            self._active[request.id] = request.adapter
            self._active_counts[request.adapter] += 1
            self._pending -= 1
            batch.append(request)
        return batch

    def complete(self, request: RequestLike) -> None:
        if self._active.get(request.id) != request.adapter or request.id not in self._active:
            raise ValueError(f"request {request.id} is not active on adapter {request.adapter}")
        del self._active[request.id]
        self._live_ids.remove(request.id)
        self._active_counts[request.adapter] -= 1
        if not self._active_counts[request.adapter]:
            del self._active_counts[request.adapter]
            if self._draining == request.adapter:
                self._draining = None

    def cancel_pending(self, request: RequestLike) -> bool:
        if request.id not in self._live_ids or request.id in self._active:
            return False
        if self.policy == "stock":
            queue = self._stock
            items = (r for r in queue if r.id == request.id and r.adapter == request.adapter)
        else:
            queue = self._queues.get(request.adapter)
            if not queue:
                return False
            items = (item for item in queue if item[2].id == request.id)
        item = next(items, None)
        if item is None:
            return False
        queue.remove(item)
        if self.policy != "stock" and not queue:
            del self._queues[request.adapter]
        self._live_ids.remove(request.id)
        self._pending -= 1
        return True

    def next_deadline(self) -> float | None:
        """Next future age threshold; a timer is optional for work-conserving admission."""
        deadlines = (q[0][0] + self.max_wait_ms for q in self._queues.values())
        return min((time for time in deadlines if time > self._now), default=None)
