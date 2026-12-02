# Multi-tenant LoRA serving on one GPU

[![CPU tests](https://github.com/arman1o1/tenant-lora-serve/actions/workflows/ci.yml/badge.svg)](https://github.com/arman1o1/tenant-lora-serve/actions/workflows/ci.yml)

What happens to a quiet tenant when the busiest adapters keep all four GPU slots occupied? This project compares stock vLLM admission, adapter grouping, and grouping with a queue-age threshold. It includes a local HTTP completion service, a single-GPU benchmark for 64 adapters, and a CPU simulator that replays the same requests.

## Results

In a 6,400-request simulation at 120 offered requests/s, grouping by adapter pushed pooled rare-request p95 time to first token (TTFT) to **2,553 ms**. Giving older requests priority cut it to **767 ms**. The stock-style scheduler reached **717 ms** at essentially the same throughput. These are simulator measurements. Hardware performance is still unverified.

| Policy | 60 offered req/s · completed req/s | 60 offered req/s · rare p95 TTFT | 120 offered req/s · completed req/s | 120 offered req/s · rare p95 TTFT |
|---|---:|---:|---:|---:|
| Stock-style admission | 59.94 | 212 ms | 118.79 | 717 ms |
| Adapter grouping | 59.94 | 275 ms | 118.28 | 2,553 ms |
| Grouping with 100 ms aging | 59.94 | 209 ms | 118.76 | 767 ms |
| Grouping with 500 ms aging | 59.94 | 275 ms | 118.60 | 780 ms |

Both runs used seed 7, 64 adapters, four slots, 16 concurrent sequences and 32 output tokens per request. Each policy completed all 6,400 requests at both loads. The reports also show each tenant’s p95 and sample count. [60 req/s report](examples/60-rps/report.md) · [120 req/s report](examples/120-rps/report.md)

## Run on a CPU

From this directory with Python 3.11 or 3.12, run the simulator with the standard library.

```sh
python -m tenant_lora simulate --requests 6400 --rate 60 --wait-ms 100 500 --output runs/load-60
python -m tenant_lora simulate --requests 6400 --rate 120 --wait-ms 100 500 --output runs/load-120
```

Open the generated `report.md`. Each run also writes the frozen trace, raw timestamps by request, a machine-readable summary, a throughput/latency plot, and configuration metadata. Use a fresh output directory for each run.

## Run on one NVIDIA GPU

Use Linux, Python 3.11 and a CUDA-compatible driver for vLLM 0.11.0. Run these commands in the project directory. The adapter generator downloads the default model configuration, records its Hugging Face revision, and writes 64 deterministic rank-8 adapters. vLLM downloads the model weights on first launch. The generated adapters exercise real LoRA kernels with synthetic weights.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-gpu.txt
export CUDA_VISIBLE_DEVICES=0
python -m tenant_lora.adapters --output adapters --count 64
python -m tenant_lora benchmark --requests 6400 --rate 60 --wait-ms 100 500 --output runs/gpu-60
```

The benchmark runs each configuration in a fresh process, registers the same adapters, and performs a warm-up before starting its clock. All policies use the same engine limits, model revision, seed, and GPU memory budget. Each policy gets the same prompt, adapter ID, output length and planned arrival time for every request. The worker records the actual GPU, CUDA, PyTorch and vLLM versions and catalog hash. A failed run returns a nonzero exit code and preserves its completed rows. The default deadline is 30 minutes per configuration, including startup and shutdown.

To serve requests on the same setup, run the following command. The listener defaults to loopback.

```sh
python -m tenant_lora serve --policy fair --wait-ms 100 --adapter-dir adapters
```

In a second terminal, request a completion from adapter 17.

```sh
curl -s http://127.0.0.1:8080/completions -H 'Content-Type: application/json' \
  -d '{"adapter":17,"prompt":"Describe a heat exchanger.","max_tokens":32}'
curl -s http://127.0.0.1:8080/health
```

The completion includes text, token count, admission wait and engine-observed TTFT. HTTP generation can stop at EOS. Benchmark requests use fixed-length generation for matched work. The service returns HTTP 429 at the outstanding-request limit and cancels queued or running work on timeout or disconnect.

To serve trained PEFT adapters, import local checkpoints for the same base model. Their argument order sets the integer IDs used by the API. The importer checks the base model, factor shapes, and common GPU rank capacity, then copies the weights into a versioned catalog. This example maps `support` to adapter 0 and `summaries` to adapter 1.

```sh
python -m tenant_lora.adapters --model Qwen/Qwen2.5-0.5B-Instruct \
  --output trained-catalog --from-dirs checkpoints/support checkpoints/summaries
python -m tenant_lora serve --adapter-dir trained-catalog
```

## How admission works

| Policy | Decision |
|---|---|
| `stock` | Submit each arrival immediately. On GPU, unmodified vLLM handles scheduling and adapter residency. |
| `grouped` | Prefer adapters with active requests. When opening a slot, choose the eligible adapter with the largest backlog. Maintain FIFO order within each adapter. |
| `fair` | Start with grouping. When the oldest pending request reaches the aging threshold, prioritize its adapter. If all slots are occupied, stop refilling one active adapter until it drains. |

The aging threshold changes admission priority. A running sequence can keep its slot past the threshold. The application tracks admitted adapters, while vLLM manages physical GPU residency.

## What the benchmark measures

The seeded trace has two phases. Adapters 0–3 are hot in the first phase and 32–35 in the second. Each hot group receives 60% of its phase’s requests. The remaining 60 adapters share the other 40%. A tenant’s “rare” status follows the phase of each arrival. The input rate is open-loop, so queueing never slows down future arrivals.

TTFT runs from scheduled arrival to the first observed generated token, including admission and engine queueing. The tables use pooled rare-request p95. The plot uses the median of individual rare-tenant p95s so a tenant with more successful requests cannot dominate it. Throughput spans the whole trace, including its drain. GPU timestamps are taken inside the serving process and exclude HTTP transport.

The simulator holds each sequence lane through completion, lets compatible arrivals pass requests blocked on adapter capacity, and models an LRU adapter cache with serialized cold transfers. It uses fixed 20 ms transfers, 6 ms prefill and 2 ms per subsequent token. Real vLLM schedules token batches, so the GPU replay is needed to measure kernel time, batching and actual throughput. [Pinned vLLM scheduler](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/core/sched/scheduler.py) · [vLLM LoRA documentation](https://docs.vllm.ai/en/v0.11.0/features/lora.html)

## Verification

```sh
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

The CPU suite exercises scheduling, workload replay, reporting, adapter files, and the HTTP service with a controlled test engine. Each example report includes the simulation assumptions and the number of successful observations behind each percentile.

On the GPU host, enable the live adapter test after preparing the default catalog. It uses one GPU slot, switches from adapter 0 to 1 and back, and checks the model’s next-token log probabilities across both switches.

```sh
LORA_GPU_SMOKE_ADAPTER_DIR=adapters python -m unittest discover -s tests -p test_gpu_helpers.py -v
```

The archived traces and per-request timestamps for both example reports are available in the [60 req/s raw data](examples/60-rps/requests.zip) and [120 req/s raw data](examples/120-rps/requests.zip).
