"""Latency and throughput reporting shared by simulated and GPU replays."""

import json
import math
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path


def _p95(values):
    """Nearest-rank p95, also well-defined for a single observation."""
    return sorted(values)[math.ceil(0.95 * len(values)) - 1] if values else None


def _timestamp(row, field):
    value = row.get(field)
    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
        return value
    return None


def summarize(rows, expected_count=None):
    """TTFT starts at planned arrival. Only completed, ordered streams contribute latencies."""
    ids = set()
    timings = []
    waits = []
    rare_timings = defaultdict(list)
    groups = {}
    origins = []
    ends = []
    failed = incomplete = tokens = 0
    for row in rows:
        request_id = row["id"]
        if request_id in ids:
            raise ValueError(f"Duplicate request ID {request_id}")
        if expected_count is not None and not 0 <= request_id < expected_count:
            raise ValueError(f"Request ID {request_id} outside expected trace")
        ids.add(request_id)
        phase, adapter, rare = row["phase"], row["adapter"], row["rare"]
        group = groups.setdefault((phase, adapter), {
            "phase": phase, "adapter": adapter, "rare": rare, "requests": 0,
            "failed": 0, "incomplete": 0, "samples": [],
        })
        if group["rare"] != rare:
            raise ValueError(f"Inconsistent rare label for tenant {adapter} in phase {phase}")
        group["requests"] += 1
        arrival = _timestamp(row, "arrival_ms")
        dispatch = _timestamp(row, "dispatch_ms")
        first = _timestamp(row, "first_token_ms")
        end = _timestamp(row, "end_ms")
        if arrival is not None:
            origins.append(arrival)
            if end is not None and end >= arrival:
                ends.append(end)
        if row.get("error") is not None:
            group["failed"] += 1
            failed += 1
            continue
        output = row.get("output_tokens")
        if (None in (arrival, dispatch, first, end) or not arrival <= dispatch <= first <= end
                or not isinstance(output, int) or output < 1):
            group["incomplete"] += 1
            incomplete += 1
            continue
        ttft = first - arrival
        group["samples"].append(ttft)
        timings.append(ttft)
        waits.append(dispatch - arrival)
        tokens += output
        if rare:
            rare_timings[adapter].append(ttft)

    total = len(ids)
    missing = None if expected_count is None else expected_count - total
    full_timing = total and len(origins) == len(ends) == total and not (incomplete or missing)
    duration = (max(ends) - min(origins)) / 1000 if full_timing else None
    per_tenant = []
    for _, group in sorted(groups.items()):
        samples = group.pop("samples")
        per_tenant.append({**group, "completed": len(samples), "p95_ttft_ms": _p95(samples)})
    tenant_p95s = [_p95(values) for values in rare_timings.values()]
    rare_samples = [sample for values in rare_timings.values() for sample in values]
    return {
        "expected_requests": expected_count, "observed_requests": total,
        "completed": len(timings), "failed": failed, "incomplete": incomplete, "missing": missing,
        "output_tokens": tokens, "duration_s": duration,
        "throughput_rps": len(timings) / duration if duration else None,
        "output_tokens_per_s": tokens / duration if duration else None,
        "p95_ttft_ms": _p95(timings), "p95_admission_wait_ms": _p95(waits),
        "rare_requests_completed": len(rare_samples), "rare_p95_ttft_ms": _p95(rare_samples),
        "rare_tenants_sampled": len(tenant_p95s),
        "rare_tenant_median_p95_ttft_ms": statistics.median(tenant_p95s) if tenant_p95s else None,
        "per_tenant_phase": per_tenant,
    }


def _display(value):
    if value is None:
        return "—"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _plot(summaries, backend):
    points = [(name, s["throughput_rps"], s["rare_tenant_median_p95_ttft_ms"])
              for name, s in summaries.items() if s["throughput_rps"] is not None
              and s["rare_tenant_median_p95_ttft_ms"] is not None]
    left, top, right, bottom = 88, 66, 540, 324
    height = max(395, 112 + 24 * len(points))
    width = max(765, 620 + max((len(name) for name, _, _ in points), default=10) * 8)
    xmax = max((x for _, x, _ in points), default=1) * 1.1 or 1
    ymax = max((y for _, _, y in points), default=1) * 1.1 or 1
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">Throughput and rare-tenant latency ({escape(str(backend))})</title>',
        '<desc id="desc">Higher requests per second and lower median rare-tenant p95 time to first token are better.</desc>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<g font-family="system-ui,sans-serif" font-size="12" fill="#22354a">',
        f'<text x="{left}" y="32" font-size="18" font-weight="bold">Throughput and rare-tenant latency · {escape(str(backend))}</text>',
    ]
    for tick in range(6):
        fraction = tick / 5
        x, y = left + (right - left) * fraction, bottom - (bottom - top) * fraction
        svg.extend([
            f'<path d="M{x:.2f} {top} V{bottom} M{left} {y:.2f} H{right}" stroke="#dce3ea" fill="none"/>',
            f'<text x="{x:.2f}" y="{bottom + 20}" text-anchor="middle">{xmax * fraction:.3g}</text>',
            f'<text x="{left - 8}" y="{y + 4:.2f}" text-anchor="end">{ymax * fraction:.3g}</text>',
        ])
    svg.extend([
        f'<text x="{(left + right)/2}" y="{bottom + 48}" text-anchor="middle">Completed requests / second</text>',
        '<text transform="translate(17,195) rotate(-90)" text-anchor="middle">Median rare-tenant p95 TTFT (ms)</text>',
    ])
    colors = ("#0072b2", "#d55e00", "#008348", "#a54a84", "#7750aa")
    centers = []
    for idx, (name, x, y) in enumerate(points):
        cx = left + (right - left) * x / xmax
        cy = bottom - (bottom - top) * y / ymax
        color = colors[idx % len(colors)]
        label = escape(name)
        overlaps = sum(math.hypot(cx - px, cy - py) < 2 for px, py in centers)
        centers.append((cx, cy))
        radius = 5 + 4 * overlaps
        fill = "none" if overlaps else color
        svg.extend([
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{radius}" fill="{fill}" stroke="{color}" stroke-width="2"><title>{label}: {x:.3g} req/s, {y:.3g} ms</title></circle>',
            f'<circle cx="575" cy="{top + 24 * idx + 5}" r="5" fill="{color}"/>',
            f'<text x="589" y="{top + 24 * idx + 9}">{label}</text>',
        ])
    if not points:
        svg.append('<text x="315" y="190" text-anchor="middle">No runs with both metrics available</text>')
    return "\n".join([*svg, "</g></svg>"])


def _row(*values):
    return "| " + " | ".join(_display(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |"


def write_report(run_dir: Path, results: dict[str, list[dict]], metadata: dict):
    """Render results from the same frozen trace, including partial and failed runs."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    expected = metadata.get("request_count")
    policies = {name: summarize(rows, expected) for name, rows in results.items()}
    worker_exits = metadata.get("worker_exit_codes", {})
    for name, code in worker_exits.items():
        summary = policies[name]
        summary["worker_exit_code"] = code
        if code:
            # Retained rows describe observed requests, including runs that
            # flushed every request and then failed during engine shutdown.
            summary.update(duration_s=None, throughput_rps=None, output_tokens_per_s=None)
    backend = metadata.get("backend", "unspecified backend")
    payload = {"metadata": metadata, "policies": policies}
    (run_dir / "summary.json").write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "tradeoff.svg").write_text(_plot(policies, backend) + "\n", encoding="utf-8")
    lines = [
        "# Multi-tenant LoRA serving benchmark", "",
        f"Backend **{backend}**. Target arrival rate **{_display(metadata.get('rate_rps', metadata.get('rate')))} requests/s**.",
        "",
    ]
    if backend == "simulator":
        lines.extend(["The simulator scans the engine queue in arrival order and skips temporarily blocked adapters so compatible requests can start. "
                      "Each request holds its lane through completion. Transfer, prefill and decoding times are synthetic. GPU performance requires the vLLM run.", ""])
    for name, code in worker_exits.items():
        if code:
            lines.extend([
                f"**Incomplete GPU trial — {name} exited with code {code}.** "
                "Latency statistics cover only the saved, successful requests. Throughput is unavailable.", "",
            ])
    unstarted = [name for name in metadata.get("configurations", {}) if name not in results]
    if unstarted:
        lines.extend([f"Configurations without a trial include {', '.join(unstarted)}.", ""])
    lines += [
        "| Configuration | Completed | Failed | Incomplete | Missing | Req/s | Output tok/s | All p95 TTFT (ms) | Pooled rare p95 (ms) | Median rare-tenant p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in policies.items():
        label = f"{name} (incomplete trial)" if worker_exits.get(name) else name
        lines.append(_row(label, s["completed"], s["failed"], s["incomplete"], s["missing"],
                          s["throughput_rps"], s["output_tokens_per_s"], s["p95_ttft_ms"],
                          s["rare_p95_ttft_ms"], s["rare_tenant_median_p95_ttft_ms"]))
    lines += [
        "", "![Throughput versus rare-tenant latency](tradeoff.svg)", "",
        "The hot group changes halfway through the trace. A request is rare when its adapter is outside its phase’s hot group. "
        "The pooled p95 weights requests equally. The median rare-tenant p95 computes a nearest-rank p95 per adapter "
        "over its rare requests, then gives each sampled adapter equal weight.", "",
        "TTFT starts at scheduled arrival and includes late dispatch, scheduler queueing and engine time. "
        "Throughput counts successful completions from first scheduled arrival through the last terminal event, including failures. "
        "Failed or incomplete streams are excluded from latency percentiles. Missing requests, incomplete streams or missing terminal times suppress throughput. "
        "A dash indicates unavailable data.", "",
        "## Per-tenant latency by phase", "",
        "At fewer than 20 successful samples, nearest-rank p95 is the largest observed wait. Use these counts when interpreting small cohorts.", "",
    ]
    for name, s in policies.items():
        lines.extend([
            f"<details><summary>{escape(name)}</summary>", "",
            "| Phase | Adapter | Cohort | Completed | Failed | Incomplete | p95 TTFT (ms) |",
            "|---:|---:|---|---:|---:|---:|---:|",
        ])
        for g in s["per_tenant_phase"]:
            lines.append(_row(g["phase"], g["adapter"], "rare" if g["rare"] else "hot",
                              g["completed"], g["failed"], g["incomplete"], g["p95_ttft_ms"]))
        lines.extend(["", "</details>", ""])
    (run_dir / "report.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
