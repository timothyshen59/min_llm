# MinLLM

MinLLM is a minimalist, high-performance implementation of an LLM inference engine. Built from scratch, it implements continuous batching, paged KV cache, hash-chained prefix caching,
chunked prefill, decode-first scheduling, and FlashInfer kernels for some operations.

## Features

- Continuous batching with decode-first scheduling
- Paged KV cache, sized automatically from free GPU memory at startup
- Hash-chained prefix caching, reuses KV across requests sharing a prompt
- Chunked prefill for long prompts without blocking decode
- FlashInfer kernels for attention, RMSNorm, and RoPE embeddings 

## Setup
```
git clone https://github.com/timothyshen59/min_llm.git
cd mini-engine
pip install -r requirements.txt
pip install flashinfer-python
flashinfer download-kernels
hf download mistralai/Mistral-7B-Instruct-v0.3 --local-dir /tmp/models/mistral-7b
python3 benchmark.py
```

See [`docs/runpod_setup.md`](setuo/runpod_setup.md) for the full instructions
to run this on a RunPod instance. Includes directions on HF models to download for this repo. 

## Benchmark


| Model      | Engine      | Throughput |
|------------|-------------|-----------:|
| Mistral-7B | Mini-Engine | 1990 tok/s |
|            | vLLM        | 2090 tok/s |
| Llama-3-8B | Mini-Engine | 1670 tok/s |
|            | vLLM        | 1555 tok/s |

RTX 4090, Mistral-7B-Instruct-v0.3, bf16, 256 concurrent requests, 256-512
input tokens and 256-512 output tokens per request, seed 0. Both runs used
eager execution, no CUDA graph capture on either side.

Mini-Engine: `python3 benchmark.py`. Parameters are hardcoded in the file,
not passed as flags.

vLLM:

See runpod_setup.md for full setup of vLLM. Here's the benchmark command after setup. 

```
vllm bench throughput \
    --model /tmp/models/solar-10.7b \
    --load-format safetensors \
    --dtype bfloat16 \
    --dataset-name random \
    --num-prompts 256 \
    --random-input-len 384 \
    --random-output-len 384 \
    --random-range-ratio 0.3333333333333333 \
    --seed 0 \
    --enforce-eager \
    --disable-detokenize \
    --gpu-memory-utilization 0.90 \
    --max-model-len 4096 \
    --safetensors-load-strategy prefetch
```


## Work in Progress

### Distributed Serving
- [ ] Multi-GPU replica serving
- [ ] KV cache-aware request router
- [ ] Tensor parallelism

### Model & Inference Support
- [ ] Mixture-of-Experts (MoE) support
- [ ] Sliding window attention

### Serving Infrastructure
- [ ] OpenAI-compatible API endpoints
- [ ] Streaming token generation
- [ ] Asynchronous request handling

### Observability & Diagnostics
- [ ] Structured engine logging and detailed failure reporting
- [ ] Runtime performance metrics (TTFT, TPOT, throughput)
- [ ] KV cache utilization and scheduler state logging
- [ ] Per-replica health and performance monitoring
