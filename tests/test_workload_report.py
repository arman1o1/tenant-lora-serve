import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from tenant_lora.report import summarize, write_report
from tenant_lora.workload import hot_adapters, make_workload


def success(i, adapter=0, rare=True, latency=25, end=50, phase=0):
    return dict(id=i, adapter=adapter, phase=phase, rare=rare, arrival_ms=0.,
                dispatch_ms=10., first_token_ms=latency, end_ms=end,
                output_tokens=5, error=None)


class WorkloadTests(unittest.TestCase):
    def test_open_loop_replay_and_shifting_popularity(self):
        requests = make_workload(640, 64, 12., 19, 20)
        self.assertEqual(requests, make_workload(640, 64, 12., 19, 20))
        self.assertNotEqual(requests, make_workload(640, 64, 12., 20, 20))
        self.assertEqual([r.id for r in requests], list(range(640)))
        self.assertEqual(requests[0].arrival_ms, 0.)
        self.assertTrue(all(a.arrival_ms < b.arrival_ms for a, b in zip(requests, requests[1:])))
        self.assertEqual([r.arrival_ms for r in requests],
                         [r.arrival_ms for r in make_workload(640, 2, 12., 19, 99)])
        self.assertTrue(set(hot_adapters(64, 0)).isdisjoint(hot_adapters(64, 1)))
        for phase in (0, 1):
            group = [r for r in requests if r.phase == phase]
            self.assertEqual(len(group), 320)
            self.assertEqual(sum(r.rare for r in group), 128)
            counts = Counter(r.adapter for r in group if r.rare)
            self.assertEqual(len(counts), 60)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
            self.assertTrue(all(r.rare == (r.adapter not in hot_adapters(64, phase)) for r in group))

    def test_single_adapter_and_invalid_inputs(self):
        self.assertFalse(any(r.rare for r in make_workload(13, 1, 5., 0, 2)))
        self.assertEqual(len(make_workload(1, 1, 5., 0, 2)), 1)
        for rate in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                make_workload(1, 1, rate, 0, 2)


class ReportTests(unittest.TestCase):
    def test_failed_worker_discloses_incomplete_results_even_with_all_rows_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            meta = {"backend": "vllm", "request_count": 1, "worker_exit_codes": {"stock": 124},
                    "configurations": {"stock": {}, "grouped": {}}}
            write_report(out, {"stock": [success(0)]}, meta)
            stats = json.loads((out / "summary.json").read_text(encoding="utf-8"))["policies"]["stock"]
            self.assertEqual(stats["completed"], 1)
            self.assertEqual(stats["worker_exit_code"], 124)
            self.assertIsNone(stats["throughput_rps"])
            self.assertEqual(stats["rare_p95_ttft_ms"], 25)
            body = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("stock exited with code 124", body)
            self.assertIn("stock (incomplete trial)", body)
            self.assertIn("without a trial include grouped", body)
            self.assertIn("No runs with both metrics", (out / "tradeoff.svg").read_text(encoding="utf-8"))

    def test_equal_tenant_and_request_weighting_are_distinct(self):
        rows = [success(i, latency=20) for i in range(20)]
        rows.append(success(20, adapter=1, latency=900, end=1000))
        rows.append(success(21, adapter=1, rare=False, latency=20, phase=1))
        metrics = summarize(rows, 22)
        self.assertEqual(metrics["rare_p95_ttft_ms"], 20)
        self.assertEqual(metrics["rare_tenant_median_p95_ttft_ms"], 460)
        self.assertEqual(metrics["throughput_rps"], 22)
        self.assertEqual(metrics["p95_admission_wait_ms"], 10)
        self.assertEqual(metrics["per_tenant_phase"][0]["completed"], 20)
        self.assertEqual(metrics["rare_requests_completed"], 21)

    def test_missing_failed_partial_and_duplicate_rows(self):
        rows = [success(0), {**success(1), "error": "engine error", "end_ms": 2000}]
        metrics = summarize(rows, 2)
        self.assertEqual(metrics["throughput_rps"], .5)
        self.assertEqual(metrics["failed"], 1)
        self.assertEqual(metrics["rare_requests_completed"], 1)
        metrics = summarize(rows + [{**success(2), "first_token_ms": None}], 4)
        self.assertEqual((metrics["incomplete"], metrics["missing"]), (1, 1))
        self.assertIsNone(metrics["throughput_rps"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "outside expected"):
            summarize(rows, expected_count=1)

    def test_all_artifacts_for_multiple_configurations(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            configs = {"stock": [success(0)], "fair<25": [success(0)], "fair&100": []}
            write_report(out, configs, {"backend": "simulator", "request_count": 1, "rate_rps": 12})
            doc = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(set(doc["policies"]), set(configs))
            self.assertEqual(doc["policies"]["fair&100"]["missing"], 1)
            svg = ET.fromstring((out / "tradeoff.svg").read_text(encoding="utf-8"))
            markers = [c for c in svg.iter("{http://www.w3.org/2000/svg}circle") if len(c)]
            self.assertEqual([(c.get("cx"), c.get("cy")) for c in markers], [(markers[0].get("cx"), markers[0].get("cy"))] * 2)
            self.assertEqual(len({c.get("r") for c in markers}), 2)
            self.assertIn("rare-tenant", (out / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
