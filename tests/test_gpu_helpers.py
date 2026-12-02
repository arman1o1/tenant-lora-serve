import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock

from tenant_lora.adapters import (
    CONFIG, DEFAULT_MODEL, WEIGHTS, import_adapters, load_catalog, prepare, tenant_name,
)
from tenant_lora.gpu import GPUBackend


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("safetensors"),
                     "adapter preparation requires numpy and safetensors")
class AdapterCatalogTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = self.root / "base"
        model.mkdir()
        cfg = dict(model_type="qwen2", hidden_size=16, num_attention_heads=4,
                   num_key_value_heads=2, num_hidden_layers=2)
        (model / "config.json").write_text(json.dumps(cfg))
        self.model = str(model)
        self.out = self.root / "adapters"

    def test_prepared_factors_are_nonzero_compatible_and_distinct(self):
        import numpy as np
        from safetensors.numpy import load_file

        manifest = prepare(self.model, self.out, count=2)
        self.assertEqual(prepare(self.model, self.out, count=2), manifest)
        self.assertEqual(prepare(self.model, self.root / "repeat", count=2), manifest)
        products = []
        for i in range(2):
            tensors = load_file(self.out / tenant_name(i) / WEIGHTS)
            self.assertEqual(len(tensors), 8)
            a = tensors["base_model.model.model.layers.1.self_attn.v_proj.lora_A.weight"]
            b = tensors["base_model.model.model.layers.1.self_attn.v_proj.lora_B.weight"]
            delta = b.astype("float32") @ a.astype("float32")
            self.assertEqual(delta.shape, (8, 16))
            self.assertGreater(float(np.linalg.norm(delta)), 0)
            products.append(delta)
        self.assertFalse(np.array_equal(*products))
        with self.assertRaises(ValueError):
            prepare(self.model, self.out, count=3)
        (self.out / tenant_name(0) / WEIGHTS).write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_catalog(self.out, self.model)

    def test_import_preserves_order_validates_rank_and_model(self):
        prepare(self.model, self.out, count=2)
        sources = [self.out / tenant_name(i) for i in (1, 0)]
        out = self.root / "real"
        data = import_adapters(self.model, out, sources)
        self.assertEqual(data, import_adapters(self.model, out, sources))
        self.assertEqual(data["files"][0], load_catalog(self.out, self.model)["files"][1])
        with self.assertRaisesRegex(ValueError, "different catalog"):
            import_adapters(self.model, out, reversed(sources))
        config = sources[0] / CONFIG
        values = json.loads(config.read_text())
        values["r"] = 4
        config.write_text(json.dumps(values))
        bad = self.root / "invalid"
        with self.assertRaisesRegex(ValueError, "incorrect shape"):
            import_adapters(self.model, bad, sources)
        self.assertFalse(bad.exists())
        values["base_model_name_or_path"] = "some-other-model"
        config.write_text(json.dumps(values))
        with self.assertRaisesRegex(ValueError, "selected base model"):
            import_adapters(self.model, bad, sources)

    def test_import_rejects_missing_targets_and_invalid_scaling_before_publish(self):
        prepare(self.model, self.out, count=1)
        source = self.out / tenant_name(0)
        path = source / CONFIG
        original = json.loads(path.read_text())
        destination = self.root / "trained"
        for key, value in (("target_modules", None), ("target_modules", []),
                           ("lora_alpha", "8"), ("lora_alpha", float("nan"))):
            with self.subTest(key=key, value=value):
                config = original.copy()
                if value is None:
                    del config[key]
                else:
                    config[key] = value
                path.write_text(json.dumps(config))
                with self.assertRaisesRegex(ValueError, key):
                    import_adapters(self.model, destination, [source])
                self.assertFalse(destination.exists())


class BackendStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_token_and_deltas_use_generated_ids_and_selected_adapter(self):
        backend = object.__new__(GPUBackend)
        backend.adapter_count = 2
        backend.loras = ["a", "b"]
        backend.sampling_params = dict
        backend.delta = "delta"
        args = {}

        async def stream(**kwargs):
            args.update(kwargs)
            for tokens, text in (([], ""), ([12, 20], "he"), ([9], "llo")):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens, text=text)])

        backend.engine = SimpleNamespace(generate=stream)
        req = SimpleNamespace(id=19, adapter=1, output_tokens=3, prompt="p")
        calls, text = [], []
        count = await backend.generate(req, lambda: calls.append(True), text.append)
        self.assertEqual((count, calls, "".join(text)), (3, [True], "hello"))
        self.assertEqual((args["request_id"], args["lora_request"]), ("19", "b"))
        self.assertTrue(args["sampling_params"]["ignore_eos"])
        req.adapter = -1
        with self.assertRaises(ValueError):
            await backend.generate(req, lambda: None)

    async def test_warmup_checks_worker_registration(self):
        backend = object.__new__(GPUBackend)
        backend.warmed = False
        backend.adapter_count = 2
        backend.loras = [SimpleNamespace(lora_int_id=i) for i in (1, 2)]
        backend.engine = SimpleNamespace(add_lora=AsyncMock(), list_loras=AsyncMock(return_value={1}))
        backend.generate = AsyncMock(return_value=2)
        with self.assertRaisesRegex(RuntimeError, "register"):
            await backend.warmup()
        backend.engine.list_loras.return_value = {1, 2}
        await backend.warmup()
        await backend.warmup()
        backend.generate.assert_awaited_once()


@unittest.skipUnless(os.environ.get("LORA_GPU_SMOKE_ADAPTER_DIR"), "opt-in live NVIDIA test")
class LiveGPUAdapterTest(unittest.IsolatedAsyncioTestCase):
    async def test_different_adapters_change_scores_and_reload_correctly(self):
        from vllm import SamplingParams

        backend = GPUBackend(os.environ.get("LORA_GPU_SMOKE_MODEL", DEFAULT_MODEL),
                             os.environ["LORA_GPU_SMOKE_ADAPTER_DIR"], 1, 2, 0.8, 512, 1)
        self.addCleanup(backend.close)
        await backend.warmup()
        self.assertGreaterEqual(backend.adapter_count, 2)
        scores = []
        for i, tenant in enumerate((0, 1, 0)):
            params = SamplingParams(max_tokens=1, temperature=0, logprobs=8)
            async for result in backend.engine.generate("The best starting point for", params,
                                                        f"probe-{i}", backend.loras[tenant]):
                output = result.outputs[0]
                if output.token_ids:
                    scores.append({k: v.logprob for k, v in output.logprobs[0].items()})
        self.assertEqual(len(scores), 3)
        self.assertNotEqual(scores[0], scores[1])
        self.assertEqual(scores[0].keys(), scores[2].keys())
        for token, score in scores[0].items():
            self.assertAlmostEqual(score, scores[2][token], places=4)
