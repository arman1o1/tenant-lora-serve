import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from tenant_lora.report import write_report
from tenant_lora.simulator import simulate
from tenant_lora.workload import Request


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PublishedExampleTests(unittest.TestCase):
    def test_published_examples_replay_from_their_archived_trace(self):
        for name in ("60-rps", "120-rps"):
            with self.subTest(example=name), tempfile.TemporaryDirectory() as temp:
                directory = EXAMPLES / name
                spec = json.loads((directory / "run.json").read_text(encoding="utf-8"))
                configs = spec["configurations"]
                with zipfile.ZipFile(directory / "requests.zip") as raw:
                    self.assertCountEqual(raw.namelist(), ["trace.jsonl", *(f"{key}.jsonl" for key in configs)])
                    data = raw.read("trace.jsonl")
                    self.assertEqual(hashlib.sha256(data).hexdigest(), spec["trace_sha256"])
                    trace = [Request(**json.loads(line)) for line in data.splitlines()]
                    self.assertEqual(len(trace), spec["request_count"])
                    results = {}
                    for label, config in configs.items():
                        rows = simulate(trace, config["policy"], spec["slots"], spec["concurrency"],
                                        config["wait_ms"], **spec["simulated_costs_ms"])
                        with raw.open(f"{label}.jsonl") as saved:
                            for row, line in zip(rows, saved, strict=True):
                                self.assertEqual(row, json.loads(line), f"{name} {label} request {row['id']}")
                        results[label] = rows

                generated = Path(temp)
                write_report(generated, results, spec)
                for filename in ("summary.json", "report.md", "tradeoff.svg"):
                    with self.subTest(artifact=filename):
                        published = (directory / filename).read_text(encoding="utf-8")
                        self.assertEqual((generated / filename).read_text(encoding="utf-8"), published)
