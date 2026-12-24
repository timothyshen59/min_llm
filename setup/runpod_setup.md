# RunPod setup

This machine has no CUDA, no torch, no flashinfer. Nothing in `engine/` has
run here, only `py_compile` syntax checks. Every step below is unverified
until it runs on the pod.

## 1. Pod

RTX 4090 (24GB), On-Demand, the official RunPod PyTorch template (CUDA 12.x +
torch preinstalled).

```
ssh root@<pod-ip> -p <port> -i ~/.ssh/<key>
```

## 2. Check the box

```
nvidia-smi
python3 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())"
```

flashinfer needs CUDA 12.9+ (toolkit, not driver). Older than that, get a
different pod image instead of fighting the install.

## 3. Get the code

```
git clone https://github.com/timothyshen59/mini-engine.git /tmp/mini_engine
cd /tmp/mini_engine
```

Already cloned? `cd /tmp/mini_engine && git pull` instead. `/tmp` doesn't
survive a pod stop, so a stopped (not terminated) pod needs this step again.

## 4. Install dependencies

```
pip install -r requirements.txt
pip install flashinfer-python
flashinfer download-kernels   # pre-fetch kernels instead of a first-call JIT
flashinfer show-config        # record the printed versions
```

`requirements.txt` excludes torch (already on the template) and flashinfer
(no single correct pin). Both get installed fresh every pod.

`AttentionBackend` in `engine/attention.py` targets one specific FlashInfer
wrapper shape (`BatchPrefillWithPagedKVCacheWrapper`,
`BatchDecodeWithPagedKVCacheWrapper`, `"NHD"` layout). A newer flashinfer
release changing that shape is the likely source of a failure that has
nothing to do with the engine code.

## 5. Get the model

Mistral-7B-Instruct-v0.3, used by `benchmark.py`. `engine/model.py` supports
standard RMSNorm + RoPE + GQA + gated-MLP, with no qkv bias and no QK-Norm,
so Mistral falls through `from_hf`'s defaults. Qwen3 and OLMo2 checkpoints
use QK-Norm, which isn't implemented. They'll run without erroring, with
wrong output. Stick to Mistral, Qwen2.5, or Llama-family checkpoints.

```
hf download mistralai/Mistral-7B-Instruct-v0.3 --local-dir /tmp/models/mistral-7b

hf auth login      #Llama requires repo. permission 
hf download meta-llama/Meta-Llama-3-8B-Instruct \
    --local-dir /tmp/models/llama-3-8b \
    --exclude "original/*" \
    --exclude "*.bin"
```

`benchmark.py` has `model_dir` hardcoded on line 11, already pointed at this
path.

## 6. Run the benchmark

### a) Mini-Engine

```
cd /tmp/mini_engine
python3 benchmark.py
```

Confirm `model_dir` on line 11 points at a checkpoint you downloaded in
step 5. There's no test suite anymore, just this.

### b) vLLM setup

Separate install, for the comparison benchmark in the README's table.
`vllm` pins its own torch build; installing it into the same environment
as the one above risks reinstalling torch out from under flashinfer, so
consider a separate venv if that happens.

```
pip install --ignore-installed PyJWT==2.7.0
pip install vllm
```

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

## 7. Bring back

- Full output, pass or fail, with the traceback if it crashed.
- The throughput line.
- The exact torch, CUDA, and flashinfer versions from steps 2 and 4. A
  version drift is the likely source of a failure unrelated to the engine.
- Whether generated tokens look like plausible output or garbage. That
  distinguishes a wiring bug from a numerically wrong result.

## 8. Push changes back

```
git add -A && git commit -m "..." && git push
```

Then `git pull` on the pod. Don't `rsync` over a git-managed checkout, it
fights the working tree.
