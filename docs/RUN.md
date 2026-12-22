# Running this on RunPod

Reference doc. Check this before giving or following setup instructions from
memory or from chat — steps have been silently dropped before by summarizing
from memory instead of reading this file. Update it when something here goes
stale, rather than letting chat answers drift from it.

This machine (where the code is written) has no CUDA, no torch, no flashinfer.
Nothing in `engine/` has ever executed here — only `py_compile` and
`pytest.importorskip` skip-checks. Every GPU claim below is unverified until
it actually runs on the pod.

## 1. Pod

RTX 4090 (24GB), On-Demand, the official RunPod PyTorch template (ships CUDA
12.x + torch preinstalled). SSH in once it's running.

```
ssh root@<pod-ip> -p <port> -i ~/.ssh/<key>
```

## 2. Check what's actually on the box before installing anything

```
nvidia-smi
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
```

Write down the torch version and the CUDA version it was built against.
flashinfer's current releases require **CUDA 12.9 or newer** (toolkit, not just
driver). If this prints anything older, stop here: get a pod image with a
newer CUDA toolkit rather than fighting an install flashinfer doesn't support.

## 3. Get the code onto the pod

The repo has a remote now: `origin` → `github.com/timothyshen59/mini-engine.git`.

```
git clone https://github.com/timothyshen59/mini-engine.git /workspace/mini_engine
cd /workspace/mini_engine
```

Already cloned from a previous session? Pull instead:

```
cd /workspace/mini_engine && git pull
```

## 4. Install dependencies

```
pip install -r requirements.txt
```

`requirements.txt` covers `transformers`, `safetensors`, `huggingface_hub`,
`pytest`, and `accelerate` (needed by `AutoModelForCausalLM.from_pretrained(...,
device_map="cuda")` in `tests/test_golden.py`'s HF reference capture — without
it, that call raises `ValueError: Using a device_map ... requires accelerate`).

It deliberately excludes **torch** (already on the template; reinstalling
risks a version/CUDA mismatch) and **flashinfer** (no single correct pin — see
below). Both need their own step, every time, on every fresh pod:

```
pip install flashinfer-python

# optional: pre-fetch compiled kernels now instead of on first use, so the
# first real call in a test isn't also timing a JIT compile
flashinfer download-kernels

# verify: prints flashinfer/torch/CUDA versions and compilation status
flashinfer show-config
```

This is verified against flashinfer's current official install docs, not
recalled from memory — flashinfer's wrapper API and install method both churn
between releases, which is exactly the kind of thing that goes stale in a
chat answer. `flashinfer-python` is one PyPI package now; it compiles or
downloads the kernels it needs for the box it's on, no separate
per-torch/per-CUDA wheel index to hunt down. RTX 4090 is Ada Lovelace (SM 8.9),
explicitly listed as supported.

Record the exact flashinfer version `show-config` prints. `AttentionBackend`
in `engine/attention.py` was written against one specific wrapper shape
(`BatchPrefillWithPagedKVCacheWrapper`, `BatchDecodeWithPagedKVCacheWrapper`,
`"NHD"` layout); a future flashinfer release changing that shape is the most
likely source of a confusing failure that has nothing to do with the engine
code itself.

## 5. Get a model

### Mistral-7B-Instruct-v0.3 — the one model used everywhere now

Used by `tests/` and `benchmark.py` alike. `engine/model.py` supports the
standard RMSNorm + RoPE + GQA + gated-MLP shape; Mistral has no qkv bias and
no QK-Norm, so it falls through `from_hf`'s defaults cleanly (the only
special case there is Qwen2's q/k/v bias, which doesn't apply here). It does
**not** support QK-Norm, so a Qwen3 or OLMo2 checkpoint will silently run
without normalizing Q/K rather than erroring — stick to Mistral, Qwen2.5, or
Llama-family checkpoints. Mistral's `sliding_window` config is read and wired
into `layer_window_lefts` in `from_hf`, but this has not been verified
end-to-end on a real run yet — watch for it specifically if output quality
looks off at longer contexts.

```
hf download mistralai/Mistral-7B-Instruct-v0.3 --local-dir /workspace/models/mistral-7b
```

`tests/benchmark.py` has `model_dir` hardcoded on line 15, already pointed at
this path. Change it there if you switch models.

SmolLM2-135M-Instruct is still a reasonable fallback for a quick, cheap
wiring check (small, fast to download, same architecture family) — swap it
in only if you specifically want a faster, smaller run, not as the default.

## 6. Run the tests

```
cd /workspace/mini_engine
export MINI_ENGINE_MODEL_DIR=/workspace/models/mistral-7b
export MINI_ENGINE_SMOKE_MODEL_DIR=$MINI_ENGINE_MODEL_DIR   # test_smoke_runner.py's own var

python3 -m pytest tests/ -v -s
```

This runs, in order:
- the two scheduler bug-fix repro tests (always run, no GPU needed)
- `test_smoke_runner.py`'s two wiring-smoke tests (prefill→decode loop, mixed
  decode+chunked-prefill batch — no correctness check, just "does it crash")
- `test_golden.py`'s correctness check against a real HF reference

**`test_golden.py` runs in fp16, not bf16, on purpose.** This was found and
fixed while testing against SmolLM2-135M: bf16 failed because FlashInfer's
attention kernel and HF's own attention implementation round bf16
differently by about 1 ULP, close enough to flip an argmax tie on a model
that small, and every token after that diverges. fp16 had enough extra
precision for both sides to match exactly. Not an engine bug — two
independently-written kernels agreeing on math but not on rounding. This has
**not** been re-verified against Mistral-7B specifically; a bigger model's
wider logit margins could behave differently, so don't assume the same
finding transfers without checking. bf16 stays the production default
everywhere else; its accuracy is a benchmark question, not this test's job.

If you change the prompt set, the dtype, or anything else `capture()` depends
on, delete the cached oracle first or you'll be comparing against a stale
reference:

```
rm artifacts/golden.json
```

For the printed metadata `pytest` swallows by default, run
`test_smoke_runner.py` directly instead of through pytest:

```
python3 tests/test_smoke_runner.py /workspace/models/smollm2-135m
```

## 7. Run the benchmark

```
python3 tests/benchmark.py
```

Make sure `model_dir` on line 15 points at a checkpoint you actually
downloaded (see step 5) before running.

### vLLM comparison (tests/benchmark_vllm.py) — separate venv, do not install into the main one

vLLM pins an exact torch build its CUDA kernels are compiled against, and its
own install docs say to let `pip install vllm` resolve torch itself in a
fresh environment — the opposite of this setup's torch, which must stay
exactly what the RunPod template shipped for flashinfer to keep working.
Installing vllm into the main environment risks silently reinstalling torch
out from under the engine.

```
python3 -m venv ~/vllm-env
source ~/vllm-env/bin/activate
pip install vllm
python3 /workspace/mini_engine/tests/benchmark_vllm.py
deactivate
```

Same workload as `benchmark.py` (same prompt sizes, same per-request output
budgets, same "count actually emitted tokens" rule) so the two throughput
numbers are comparable. `model_dir` is hardcoded on line 10 — same path as
`benchmark.py`'s, update both if you switch models.

## 8. What to bring back

- Full output, pass or fail. If it crashes: the full traceback, and which
  test or which phase it crashed in — not just "it crashed."
- `test_golden.py`'s per-request `MATCH` / `DIVERGE at token N` lines.
- `test_smoke_runner.py`'s printed token ids and `qo_indptr`/`kv_indptr`/
  `last_page_len` arrays from the mixed tick.
- `benchmark.py`'s throughput line.
- The exact torch, CUDA, and flashinfer versions from steps 2 and 4, every
  time — a version drift is the most likely source of a failure that has
  nothing to do with the engine code.
- Whether generated token ids look like plausible model output or garbage —
  that alone distinguishes a wiring bug from a numerically wrong result.

## 9. Pushing changes back

```
git add -A && git commit -m "..." && git push
```

Then `git pull` on the pod (step 3) to pick them up — don't `rsync` over a
git-managed checkout, it'll fight the working tree.
