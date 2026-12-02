import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tenant_lora.__main__ import main
from tenant_lora.runtime import Dispatcher, replay
from tenant_lora.workload import Request

try:
    from aiohttp.test_utils import TestClient, TestServer
    from tenant_lora.service import make_app
except ImportError:
    TestClient = None


def request(i, adapter):
    return Request(id=i, adapter=adapter, phase=0, rare=False, arrival_ms=0,
                   prompt="hello", output_tokens=2)


class TestEngine:
    def __init__(self):
        self.release = asyncio.Event()
        self.started = asyncio.Event()
        self.seen = []
        self.fail = False

    async def check_health(self):
        if self.fail:
            raise RuntimeError("test engine unavailable")

    async def generate(self, req, first, text=None):
        self.seen.append(req.id)
        self.started.set()
        await self.release.wait()
        if self.fail:
            raise RuntimeError("test engine failure")
        first()
        if text:
            text("adapter ")
            text(str(req.adapter))
        return req.output_tokens


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_timer_waking_early_preserves_planned_arrival(self):
        req = Request(id=0, adapter=0, phase=0, rare=False, arrival_ms=10.0,
                      prompt="hello", output_tokens=2)
        dispatcher = Mock()
        clock = [0.0]
        wake_times = iter((9.9, 10.0))

        async def early_timer(_):
            clock[0] = next(wake_times)

        dispatcher.now_ms.side_effect = lambda: clock[0]
        done = asyncio.get_running_loop().create_future()
        done.set_result(Mock(row={}))
        dispatcher.submit.return_value = done
        with patch("tenant_lora.runtime.asyncio.sleep", side_effect=early_timer):
            await replay(dispatcher, [req], lambda _: None)
        self.assertEqual(req.arrival_ms, clock[0])
        dispatcher.submit.assert_called_once_with(req)

    async def test_stock_forwards_before_previous_request_completes(self):
        backend = TestEngine()
        dispatcher = Dispatcher(backend, "stock", 1, 1, 100)
        rows = []
        run = asyncio.create_task(replay(dispatcher, [request(0, 0), request(1, 1)], rows.append))
        await asyncio.wait_for(backend.started.wait(), 2)
        await asyncio.sleep(0)
        self.assertEqual([0, 1], backend.seen)
        backend.release.set()
        await asyncio.wait_for(run, 2)
        self.assertEqual({0, 1}, {r["id"] for r in rows})
        for row in rows:
            self.assertLessEqual(row["dispatch_ms"], row["first_token_ms"])
            self.assertLessEqual(row["first_token_ms"], row["end_ms"])
        await dispatcher.close()

    async def test_cancellations_release_queued_and_active_slots(self):
        for policy in ("fair", "grouped"):
            backend = TestEngine()
            dispatcher = Dispatcher(backend, policy, 1, 1, 20)
            first, queued, next_request = request(0, 0), request(1, 1), request(2, 2)
            running, cancelled = dispatcher.submit(first), dispatcher.submit(queued)
            result = dispatcher.submit(next_request, collect_text=True)
            dispatcher.cancel(queued)
            dispatcher.cancel(first)  # Includes cancellation before generate starts.
            backend.release.set()
            self.assertEqual("adapter 2", (await asyncio.wait_for(result, 2)).text)
            self.assertTrue(running.cancelled() and cancelled.cancelled())
            self.assertEqual([2], backend.seen)
            self.assertEqual(0, dispatcher.scheduler.inflight)
            await dispatcher.close()


@unittest.skipIf(TestClient is None, "Install aiohttp to run loopback HTTP tests")
class HTTPTests(unittest.IsolatedAsyncioTestCase):
    async def start_service(self, timeout_s):
        self.backend = TestEngine()
        self.dispatcher = Dispatcher(self.backend, "fair", 1, 1, 20)
        app = make_app(self.dispatcher, adapter_count=4, max_tokens=32,
                       max_outstanding=2, timeout_s=timeout_s)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        await self.dispatcher.close()

    async def post(self, adapter=0):
        return await self.client.post("/completions", json={"adapter": adapter, "prompt": "hello", "max_tokens": 2})

    async def test_real_http_queue_routing_and_backpressure(self):
        await self.start_service(timeout_s=60)
        first = asyncio.create_task(self.post(2))
        await asyncio.wait_for(self.backend.started.wait(), 15)
        second = asyncio.create_task(self.post(1))
        for _ in range(100):
            data = await (await self.client.get("/health")).json()
            if data["queued"] == 1:
                break
        self.assertEqual((1, 1), (data["inflight"], data["queued"]))
        self.assertEqual(429, (await self.post()).status)
        self.backend.release.set()
        for adapter, task in ((2, first), (1, second)):
            response = await task
            self.assertEqual(200, response.status)
            body = await response.json()
            self.assertEqual((f"adapter {adapter}", 2), (body["text"], body["output_tokens"]))
            self.assertGreaterEqual(body["ttft_ms"], body["queue_ms"])

    async def test_invalid_input_engine_error_and_timeout_cleanup(self):
        await self.start_service(timeout_s=1)
        self.assertEqual(400, (await self.post(True)).status)
        self.assertEqual(400, (await self.post(5)).status)
        self.assertEqual(400, (await self.client.post("/completions", data="invalid")).status)
        self.assertEqual(504, (await self.post()).status)
        self.backend.release.set()
        self.backend.fail = True
        self.assertEqual(503, (await self.post()).status)
        self.assertEqual(503, (await self.client.get("/health")).status)
        self.backend.fail = False
        self.assertEqual(200, (await self.post()).status)


class CLITests(unittest.TestCase):
    def test_worker_failure_remains_visible_after_all_requests_complete(self):
        def fail_on_shutdown(directory, label, timeout_s):
            row = {"id": 0, "adapter": 0, "phase": 0, "rare": False, "arrival_ms": 0,
                   "dispatch_ms": 0, "first_token_ms": 10, "end_ms": 20, "output_tokens": 2, "error": None}
            (directory / f"{label}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            return 124

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "gpu-trial"
            with patch("tenant_lora.benchmark.run_gpu_worker", side_effect=fail_on_shutdown):
                status = main(["benchmark", "--requests", "1", "--adapters", "1", "--output-tokens", "2",
                               "--output", str(out)])
            self.assertEqual(1, status)
            run = json.loads((out / "run.json").read_text())
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual({"stock": 124}, run["worker_exit_codes"])
            self.assertEqual(run["worker_exit_codes"], report["metadata"]["worker_exit_codes"])
            self.assertEqual(1, report["policies"]["stock"]["completed"])

    def test_complete_run_and_directory_collision(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "trial"
            args = ["simulate", "--requests", "18", "--adapters", "4", "--slots", "1",
                    "--concurrency", "2", "--wait-ms", "0", "50", "--output", str(out)]
            self.assertEqual(0, main(args))
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual({"stock", "grouped", "fair-0ms", "fair-50ms"}, set(report["policies"]))
            for name, metrics in report["policies"].items():
                self.assertEqual(18, metrics["completed"])
                self.assertEqual(18, len((out / f"{name}.jsonl").read_text().splitlines()))
            with self.assertRaises(SystemExit):
                main(args)
