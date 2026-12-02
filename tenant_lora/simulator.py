"""Discrete-event scheduling experiment. Its timing constants are synthetic."""

from __future__ import annotations

import heapq
import math
from collections import Counter, OrderedDict, deque

from .scheduler import Scheduler


def simulate(
    requests, policy: str, slots: int, concurrency: int, max_wait_ms: float, *,
    load_ms: float = 20.0, prefill_ms: float = 6.0, token_ms: float = 2.0,
) -> list[dict]:
    """Run one open-loop trace through the selected policy and shared service model.

    Service lanes are independent. Each pays fixed prefill to produce the first
    token, then token_ms per subsequent token. Adapter copies share a transfer
    lane and overlap computation. LRU evicts only adapters without active work.
    The engine scans in arrival order, deferring a request when its adapter
    cannot fit, as in vLLM's max_loras check. This discrete-event model holds
    lanes for whole requests and omits token-level iteration and KV preemption.
    """
    scheduler = Scheduler(policy, slots, concurrency, max_wait_ms)
    for cost in (load_ms, prefill_ms, token_ms):
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("simulated costs must be finite and nonnegative")
    arrivals = sorted(requests, key=lambda r: r.arrival_ms)
    if len({r.id for r in arrivals}) != len(arrivals):
        raise ValueError("trace request IDs must be unique")
    for request in arrivals:
        if not math.isfinite(request.arrival_ms) or request.arrival_ms < 0:
            raise ValueError("trace arrivals must be finite and nonnegative")
        if request.output_tokens < 1:
            raise ValueError("output_tokens must be positive")

    next_arrival = 0
    engine_queue = deque()
    completions = []  # (finish time, request id, request)
    active = Counter()
    resident = OrderedDict()  # adapter -> when its copy finishes, in LRU order
    transfer_free = 0.0
    rows = {}
    while next_arrival < len(arrivals) or completions:
        arrival_time = arrivals[next_arrival].arrival_ms if next_arrival < len(arrivals) else math.inf
        finish_time = completions[0][0] if completions else math.inf
        now = min(arrival_time, finish_time)
        while completions and completions[0][0] <= now:
            _, _, request = heapq.heappop(completions)
            active[request.adapter] -= 1
            scheduler.complete(request)
        while next_arrival < len(arrivals) and arrivals[next_arrival].arrival_ms <= now:
            scheduler.submit(arrivals[next_arrival])
            next_arrival += 1

        for request in scheduler.ready(now):
            engine_queue.append(request)
            rows[request.id] = {
                "id": request.id, "adapter": request.adapter, "phase": request.phase,
                "rare": request.rare, "arrival_ms": request.arrival_ms, "dispatch_ms": now,
                "output_tokens": request.output_tokens, "error": None,
            }
        deferred = []
        while engine_queue and len(completions) < concurrency:
            request = engine_queue.popleft()
            adapter = request.adapter
            cold = adapter not in resident
            if cold and len(resident) >= slots:
                victim = next((a for a in resident if active[a] == 0), None)
                if victim is None:
                    deferred.append(request)
                    continue
                del resident[victim]
            if cold:
                transfer_free = max(transfer_free, now) + load_ms
                resident[adapter] = transfer_free
            resident.move_to_end(adapter)
            first = max(now, resident[adapter]) + prefill_ms
            end = first + (request.output_tokens - 1) * token_ms
            active[adapter] += 1
            rows[request.id].update(
                backend_start_ms=now, adapter_load=cold, first_token_ms=first, end_ms=end,
            )
            heapq.heappush(completions, (end, request.id, request))
        # Restore blocked arrivals ahead of any requests the scan never reached.
        engine_queue.extendleft(reversed(deferred))

    if engine_queue or scheduler.pending or scheduler.inflight:
        raise RuntimeError("simulation stopped with unfinished requests")
    return [rows[request.id] for request in arrivals]
