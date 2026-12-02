"""Seeded open-loop requests for a population of shifting LoRA tenants."""

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    id: int
    adapter: int
    phase: int
    rare: bool
    arrival_ms: float
    prompt: str
    output_tokens: int


PROMPTS = (
    "Explain how a heat exchanger works in two short sentences.",
    "Suggest two ways to reduce the latency of a database query.",
    "Summarize what happens when an electric motor starts.",
    "Describe a practical use for a moving average.",
    "Explain why a team might use a rolling deployment.",
    "Give two examples of useful statistics for a time series.",
    "Describe how a controller uses feedback to correct an error.",
    "Explain why measuring a percentile can be useful.",
)


def hot_adapters(adapters: int, phase: int) -> tuple[int, ...]:
    """Hot group moves halfway across the tenant population in phase 1."""
    if adapters < 1 or phase not in (0, 1):
        raise ValueError("Expected positive adapter count and phase 0 or 1")
    start = phase * (adapters // 2)
    return tuple(range(start, start + max(1, adapters // 16)))


def _balanced_draw(population: list[int], size: int, rng: random.Random) -> list[int]:
    """Draw in shuffled cycles so every tenant receives comparable coverage."""
    draws = []
    while len(draws) < size:
        cycle = population.copy()
        rng.shuffle(cycle)
        draws.extend(cycle[:size - len(draws)])
    return draws


def make_workload(
    count: int, adapters: int, rate: float, seed: int, output_tokens: int
) -> list[Request]:
    """Rate is offered requests per second. Times are offsets from the first arrival."""
    if min(count, adapters, output_tokens) < 1 or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Count, adapters, output_tokens, and rate must be positive and finite")
    tenants = random.Random(f"{seed}:tenants")
    arrivals = random.Random(f"{seed}:arrivals")
    prompts = random.Random(f"{seed}:prompts")
    requests = []
    arrival_ms = 0.0
    for phase, size in enumerate(((count + 1) // 2, count // 2)):
        hot = hot_adapters(adapters, phase)
        rare = sorted(set(range(adapters)).difference(hot))
        rare_count = round(0.4 * size) if rare else 0
        assignments = _balanced_draw(list(hot), size - rare_count, tenants)
        assignments += _balanced_draw(rare, rare_count, tenants)
        tenants.shuffle(assignments)
        for adapter in assignments:
            if requests:
                arrival_ms += arrivals.expovariate(rate) * 1000
            requests.append(Request(
                id=len(requests), adapter=adapter, phase=phase, rare=adapter not in hot,
                arrival_ms=arrival_ms, prompt=prompts.choice(PROMPTS), output_tokens=output_tokens,
            ))
    return requests
