# Ling-3.3-flash on AMD Instinct MI355X

This SGLang fork runs [Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash) with its original block-scaled FP8 weights and the [BF16 DSpark draft](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark). On four MI355X GPUs, single-client decode averaged **241–246 tokens/s** across uncached 1K, 8K and 32K travel prompts. At 1K input, throughput including prefill reached **233.25 output tokens/s**.

[Run the server](#run-the-server) · [Benchmark scripts and measurements](benchmark/ling33_gfx950) · [Upstream SGLang](https://github.com/sgl-project/sglang) · [License](LICENSE)

## Streaming benchmark

The target used TP4, EP2, BF16 KV, 8,192-token prefill chunks, a four-request limit and a 1,048,576-token context limit. Vision was enabled. DSpark proposed five tokens per step with a six-token verification window.

| Input tokens | Clients | Output tokens/s, aggregate | TTFT (ms) | TPOT (ms) | Decode tokens/s per client¹ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | **233.25** | 115.70 | 4.068 | **245.80** |
| 8,192 | 1 | **205.49** | 374.06 | 4.143 | **241.40** |
| 32,768 | 1 | **144.01** | 1,468.69 | 4.081 | **245.01** |
| 1,024 | 4 | 574.10 | 258.48 | 6.124 | 163.30 |
| 8,192 | 4 | 442.51 | 1,009.37 | 6.869 | 145.58 |
| 32,768 | 4 | 225.11 | 3,745.21 | 10.163 | 98.40 |

¹ Aggregate throughput counts all generated tokens over client wall time, including prefill. TTFT measures time to first token. TPOT measures the remaining time divided by 511. The last column is 1,000 divided by unrounded TPOT in milliseconds. At four clients the harness averages TPOT within each burst before taking the geometric mean.

The [client](benchmark/ling33_gfx950/bench_ling33.py) adapts the [SGLang cookbook](docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx) to the local endpoint and supported concurrency. Each shape starts with a 48-token warmup. Four timed rounds use seeded travel prompts, greedy decoding, EOS ignored and 512 output tokens per request. Each round runs three serial requests at one client or one simultaneous burst at four clients. All 48 timed batches reported zero cached input tokens. See the [trial log](benchmark/ling33_gfx950/cookbook.txt).

### Four-GPU FP8 reference

| Input, one client | MI355X decode | GB300 decode | MI355X including prefill | GB300 including prefill |
| ---: | ---: | ---: | ---: | ---: |
| 1K | 245.80 | 219.25 | 233.25 | 201.70 |
| 8K | 241.40 | 229.62 | 205.49 | 204.40 |
| 32K | 245.01 | 220.75 | 144.01 | 151.60 |

All rates are output tokens/s. The GB300 values come from the [published SGLang results](docs/cookbook/autoregressive/InclusionAI/Ling-3.3-flash.mdx) and [TPOT data](docs/src/snippets/configs/inclusionAI/ling-3.3-flash-benchmarks.jsx). That deployment used a four-token draft block, five verification tokens and a 32-request limit. The settings differ, so the comparison covers both hardware and serving configuration. At 32K the MI355X run took 1,469 ms to produce the first token versus 1,061 ms on GB300, which outweighed the faster subsequent decode.

### Short synthetic requests

The [second harness](benchmark/ling33_gfx950/benchmark_live.py) issued eight serial operations-log prompts with 329 input tokens, 320 cached tokens and 128 output tokens each. Mean per-request decode was **305.70 tokens/s**, median **286.89**, and the fastest request **413.65**. Pooling the 1,016 tokens after first tokens over total decode time gives **297.88 tokens/s**. Including prefill and client overhead gives **241.66 tokens/s**. The four-client run reached **465.07 aggregate output tokens/s**. [Per-request timings](benchmark/ling33_gfx950/synthetic.json) include cache and verification counts.

## Run the server

Use a Linux ROCm host with four accessible MI355X GPUs, Docker, and local checkpoint directories named `Ling-3.3-flash` and `Ling-3.3-flash-dspark`. The loader trusts model code. Use trusted snapshots. The measured revisions were [074dfae](https://huggingface.co/inclusionAI/Ling-3.3-flash/tree/074dfaeb977591ddd9a86e813f3426e76ac070cc) and [7516999](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark/tree/75169994ab632375fed7c84011b090390ab04abc).

```bash
git clone --single-branch --branch ling33-gfx950 https://github.com/jebchowDCGPU/sglang.git
cd sglang
MODELS=/absolute/path/to/models GPUS=0,1,2,3 NAME=ling33 bash benchmark/ling33_gfx950/launch.sh
docker logs -f ling33
```

The [launcher](benchmark/ling33_gfx950/launch.sh) mounts this branch's Python source over the ROCm image environment and serves on `127.0.0.1:30001`. It uses `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261214` by default. Model loading is offline. Wait for the server to become healthy, then run the following on an idle instance. The streaming benchmark flushes the prefix cache. For the warm synthetic workload, run the same prompts twice and check the cached token counts.

```bash
curl -fsS http://127.0.0.1:30001/health
docker exec ling33 python /opt/ling/bench/bench_ling33.py
docker exec ling33 python /opt/ling/bench/benchmark_live.py --out /tmp/cold.json
docker exec ling33 python /opt/ling/bench/benchmark_live.py --out /tmp/warm.json
docker cp ling33:/tmp/warm.json ./warm.json
```

## Implementation and validation

Based on [SGLang 2e17320](https://github.com/sgl-project/sglang/commit/2e17320e18093edbbc6f501ae5afb0f4637410de), this branch adds HIP and Triton support for compressed sparse attention and DSpark verification. The decode path combines KDA projections, rotary embedding with Hadamard and FP8 quantization, small-batch FP8 GEMMs, expert routing and sorting, and all-reduce with normalization and quantization.

The measurements above come from the Batch 16 deployment before the shared-expert fallback update. The update restores the ninth expert before generic AITER execution when the custom sorter declines deferred work. It also masks padded rows. The original GPU checks reported 12 shared-expert cases across EP2 and EP4 with and without padding. The full benchmark has not been repeated after this fix.

The deployment passed targeted text, concurrency and image checks. A single retrieval request returned the correct code from the start of a 1,048,533-token prompt in 56.23 seconds. Broader accuracy, concurrent million-token requests and other GPU models remain unverified.
