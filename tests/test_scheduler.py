from dataclasses import dataclass
import unittest

from tenant_lora.scheduler import Scheduler
from tenant_lora.simulator import simulate


@dataclass(frozen=True)
class Req:
    id: int
    adapter: int
    arrival_ms: float = 0.0
    output_tokens: int = 2
    phase: int = 0
    rare: bool = False
    prompt: str = "test"


class SchedulingTests(unittest.TestCase):
    def test_stock_submits_all_in_arrival_order(self):
        scheduler = Scheduler("stock", slots=1, concurrency=1, max_wait_ms=5)
        requests = [Req(20 - i, i) for i in range(12)]
        for request in requests:
            scheduler.submit(request)
        self.assertEqual(scheduler.ready(0), requests)
        self.assertEqual(scheduler.inflight, 12)

    def test_ageing_drains_a_slot_during_hot_traffic(self):
        scheduler = Scheduler("fair", slots=1, concurrency=2, max_wait_ms=5)
        hot1, hot2, rare, hot3, hot4 = Req(1, 0), Req(2, 0), Req(3, 1, 1), Req(4, 0, 2), Req(5, 0, 2)
        for req in [hot1, hot2]:
            scheduler.submit(req)
        self.assertEqual(scheduler.ready(0), [hot1, hot2])
        for req in [rare, hot3, hot4]:
            scheduler.submit(req)
        scheduler.complete(hot1)
        self.assertEqual(scheduler.ready(3), [hot3])
        scheduler.complete(hot2)
        self.assertEqual(scheduler.ready(6), [])
        scheduler.complete(hot3)
        self.assertEqual(scheduler.ready(8), [rare])
        scheduler.complete(rare)
        self.assertEqual(scheduler.ready(15), [hot4])

    def test_same_timestamp_overdue_tie_follows_submission_order(self):
        scheduler = Scheduler("fair", slots=1, concurrency=1, max_wait_ms=0)
        requests = [Req(i, i) for i in [12, 2, 0]]
        for request in requests:
            scheduler.submit(request)
        for request in requests:
            self.assertEqual(scheduler.ready(20), [request])
            scheduler.complete(request)

    def test_cancel_removes_pending_only_and_releases_queue_pressure(self):
        for policy in ["stock", "fair"]:
            with self.subTest(policy=policy):
                scheduler = Scheduler(policy, slots=1, concurrency=1, max_wait_ms=5)
                running, queued, other = Req(0, 0), Req(1, 1), Req(2, 1)
                scheduler.submit(running)
                self.assertEqual(scheduler.ready(0), [running])
                scheduler.submit(queued)
                self.assertTrue(scheduler.cancel_pending(queued))
                self.assertFalse(scheduler.cancel_pending(queued))
                self.assertFalse(scheduler.cancel_pending(running))
                self.assertFalse(scheduler.cancel_pending(other))
                self.assertEqual(scheduler.pending, 0)
                scheduler.complete(running)
                self.assertEqual(scheduler.ready(10), [])

    def test_duplicate_requests_and_foreign_completions_rejected(self):
        scheduler = Scheduler("fair", slots=1, concurrency=1, max_wait_ms=5)
        req = Req(1, 7)
        scheduler.submit(req)
        with self.assertRaises(ValueError):
            scheduler.submit(req)
        scheduler.ready(0)
        with self.assertRaises(ValueError):
            scheduler.complete(Req(1, 8))
        scheduler.complete(req)
        with self.assertRaises(ValueError):
            scheduler.complete(req)


class SimulatorTests(unittest.TestCase):
    def test_concurrent_same_adapter_shares_one_copy(self):
        reqs = [Req(1, 0), Req(2, 0)]
        for policy in ["stock", "fair"]:
            rows = simulate(reqs, policy, 1, 2, 10, load_ms=10, prefill_ms=2, token_ms=3)
            self.assertEqual([r["first_token_ms"] for r in rows], [12, 12])
            self.assertEqual([r["end_ms"] for r in rows], [15, 15])
            self.assertEqual([r["adapter_load"] for r in rows], [True, False])

    def test_scan_skips_incompatible_heads_and_preserves_deferred_order(self):
        reqs = [Req(i, adapter) for i, adapter in enumerate((1, 2, 3, 1, 2, 3))]
        rows = simulate(reqs, "stock", 1, 3, 50, load_ms=3, prefill_ms=2, token_ms=1)
        self.assertEqual([r["dispatch_ms"] for r in rows], [0] * 6)
        self.assertEqual([r["backend_start_ms"] for r in rows], [0, 6, 12, 0, 6, 12])
        self.assertEqual([r["adapter_load"] for r in rows], [True, True, True, False, False, False])

    def test_serial_transfers_and_warm_idle_adapter(self):
        reqs = [Req(0, 0), Req(1, 1), Req(2, 0, 100)]
        rows = simulate(reqs, "stock", 2, 2, 50, load_ms=10, prefill_ms=3, token_ms=2)
        self.assertEqual([r["first_token_ms"] for r in rows], [13, 23, 103])
        self.assertEqual([r["adapter_load"] for r in rows], [True, True, False])

    def test_zero_duration_work_terminates(self):
        reqs = [Req(i, i) for i in range(20)]
        results = simulate(reqs, "fair", 1, 1, 0, load_ms=0, prefill_ms=0, token_ms=0)
        self.assertEqual(len(results), len(reqs))
        self.assertTrue(all(r["end_ms"] == 0 for r in results))
