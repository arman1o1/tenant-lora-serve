"""One vLLM V1 engine and a fixed catalog shared by every admission policy."""

from contextlib import aclosing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
from types import SimpleNamespace

from .adapters import digest, load_catalog, tenant_name


VLLM_VERSION = "0.11.0"


class GPUBackend:
    def __init__(self, model: str, adapter_dir: str, slots: int, concurrency: int,
                 gpu_memory_utilization: float, max_model_len: int, seed: int):
        if platform.system() != "Linux":
            raise RuntimeError("The vLLM GPU backend requires Linux and an NVIDIA CUDA GPU")
        try:
            installed = version("vllm")
        except PackageNotFoundError as exc:
            raise RuntimeError("Install requirements-gpu.txt in the GPU environment") from exc
        if installed != VLLM_VERSION:
            raise RuntimeError(f"Install vllm=={VLLM_VERSION} for this benchmark (found {installed})")
        import torch
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
        from vllm.lora.request import LoRARequest
        from vllm.sampling_params import RequestOutputKind

        if not torch.cuda.is_available() or not torch.version.cuda:
            raise RuntimeError("No NVIDIA CUDA device available")
        if torch.cuda.device_count() != 1:
            raise ValueError("Select exactly one GPU, for example with CUDA_VISIBLE_DEVICES=0")
        root = Path(adapter_dir).resolve()
        catalog = load_catalog(root, model)
        self.adapter_count = catalog["count"]
        self.loras = [
            LoRARequest(tenant_name(i), i + 1, str(root / tenant_name(i)))
            for i in range(self.adapter_count)
        ]
        self.sampling_params = SamplingParams
        self.delta = RequestOutputKind.DELTA
        self.warmed = False
        settings = dict(
            model=catalog["model"], revision=catalog["revision"],
            tokenizer_revision=catalog["revision"], tensor_parallel_size=1,
            dtype="float16", enable_lora=True, max_loras=slots,
            max_cpu_loras=max(self.adapter_count, slots), max_lora_rank=catalog["rank"],
            max_num_seqs=concurrency, max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization, seed=seed,
            enable_prefix_caching=False, scheduling_policy="fcfs",
            disable_log_stats=True,
        )
        props = torch.cuda.get_device_properties(0)
        self.metadata = {
            "vllm_version": installed, "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "gpu_name": props.name,
            "gpu_capacity_bytes": props.total_memory,
            "catalog_sha256": digest(root / "manifest.json"), "engine_args": settings,
        }
        self.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**settings))

    async def warmup(self):
        """Register and load every CPU adapter before measuring any policy."""
        if self.warmed:
            return
        for lora in self.loras:
            await self.engine.add_lora(lora)
        expected = {lora.lora_int_id for lora in self.loras}
        if await self.engine.list_loras() != expected:
            raise RuntimeError("vLLM workers did not register the entire adapter catalog")
        # All policies start with the same resident set. The final adapter was
        # touched last during registration, so this query preserves that order.
        request = SimpleNamespace(id="warmup", adapter=self.adapter_count - 1,
                                  prompt="Warmup", output_tokens=2)
        if await self.generate(request, lambda: None) != 2:
            raise RuntimeError("GPU warmup did not generate two tokens")
        self.warmed = True

    async def generate(self, request, on_token, on_text=None) -> int:
        if not 0 <= request.adapter < self.adapter_count:
            raise ValueError(f"Adapter index {request.adapter} is outside the prepared catalog")
        params = self.sampling_params(
            max_tokens=request.output_tokens, temperature=0,
            ignore_eos=getattr(request, "ignore_eos", True), output_kind=self.delta,
        )
        stream = self.engine.generate(
            prompt=request.prompt, sampling_params=params, request_id=str(request.id),
            lora_request=self.loras[request.adapter],
        )
        count = 0
        # Explicitly closing vLLM's async generator aborts unfinished work
        # when the client disconnects or either consumer callback raises.
        async with aclosing(stream):
            async for result in stream:
                for output in result.outputs:
                    n = len(output.token_ids)
                    if n and not count:
                        on_token()
                    count += n
                    if on_text is not None and output.text:
                        on_text(output.text)
        if not count:
            raise RuntimeError("vLLM returned no generated tokens")
        return count

    async def check_health(self):
        await self.engine.check_health()

    def close(self):
        if self.engine is not None:
            self.engine.shutdown()
            self.engine = None
