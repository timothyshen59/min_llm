# Running tests/test_smoke_runner.py on RunPod

This machine has no CUDA, no torch, no flashinfer. `test_smoke_runner.py`
cannot run here; it's only ever been checked by `py_compile` and by letting
`pytest.importorskip` confirm it skips cleanly. This is the first time any of
it actually executes. Treat the first run as a diagnosis session, not a demo.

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
newer CUDA toolkit rather than fighting an install flashinfer doesn't support,
or you'll spend the session debugging the wrong layer.

## 3. Install the rest

```
pip install -r requirements.txt
```

`requirements.txt` deliberately excludes torch (already on the template) and
flashinfer (no single correct pin, see below).

For flashinfer, verified against the current official install docs (not from
memory, since this is exactly the kind of fast-moving API this project has
flagged as a risk throughout):

```
pip install flashinfer-python

# optional: pre-fetch compiled kernels now instead of on first use, so the
# first real call in test_smoke_runner.py isn't also timing a JIT compile
flashinfer download-kernels

# verify: prints flashinfer/torch/CUDA versions and compilation status
flashinfer show-config
```

RTX 4090 is Ada Lovelace (SM 8.9), which flashinfer's architecture table lists
as supported directly (alongside L4, L40, and the rest of the RTX 40 series),
so the GPU itself is not the risk here, the CUDA toolkit version from step 2
is. There is no separate per-torch/per-CUDA wheel index to hunt down anymore;
`flashinfer-python` is one PyPI package that compiles or downloads the kernels
it needs for the box it's running on.

Record the exact flashinfer version `show-config` prints. `AttentionBackend`
in `engine/attention.py` was written against one specific wrapper shape
(`BatchPrefillWithPagedKVCacheWrapper`, `BatchDecodeWithPagedKVCacheWrapper`,
`"NHD"` layout), and a future flashinfer release changing that shape is the
most likely source of a confusing first failure that has nothing to do with
the engine code itself.

## 4. Get the code onto the pod

This project has no git remote yet. `scp` or `rsync` the `mini_engine/`
directory over, for example:

```
rsync -avz -e "ssh -p <port> -i ~/.ssh/<key>" /local/path/mini_engine/ root@<pod-ip>:/workspace/mini_engine/
```

## 5. Get a model

SmolLM2-135M-Instruct: small enough to download and load in well under a
minute, and architecturally a standard GQA transformer with RMSNorm, rotary
embeddings, and a gated MLP, which is exactly what `engine/model.py`'s
`HFDecoderForCausalLM` expects. Nothing in the engine is Qwen-specific; this
model works only because the shapes match, not because of anything
model-specific in the code.

```
huggingface-cli download HuggingFaceTB/SmolLM2-135M-Instruct \
  --local-dir /workspace/models/smollm2-135m
```

`engine/model.py`'s `from_hf` globs `*.safetensors` in the directory you give
it, so this has to be a local path with the weight files actually in it, not a
bare hub id.

## 6. Run it

```
cd /workspace/mini_engine
export MINI_ENGINE_SMOKE_MODEL_DIR=/workspace/models/smollm2-135m

python3 -m pytest tests/ -v
```

That runs the two already-passing scheduler bug-fix tests plus the two smoke
tests, which were skipped everywhere else. For the printed metadata the
pytest run swallows by default, run the script directly instead:

```
python3 tests/test_smoke_runner.py /workspace/models/smollm2-135m
```

This prints the generated token ids from the pure prefill-then-decode loop,
then `qo_indptr`, `kv_indptr`, `last_page_len`, and the sampled token ids
(`-1` for the mixed tick's prefill chunk, since it isn't the final chunk and
nothing is sampled for it yet) from the mixed decode+chunked-prefill batch.

## 7. What to bring back

- The full output of both commands in step 6, pass or fail.
- If it crashes: the full traceback. Say which of the two tests or which phase
  of the `__main__` script it crashed in, not just "it crashed."
- If it runs: the printed token ids and the three index arrays from the mixed
  tick, plus the exact torch, CUDA, and flashinfer versions from step 2 and 3.
- Either way, whether the generated token ids look like plausible SmolLM2
  output or like garbage — that alone distinguishes a wiring bug from a
  numerically wrong result, which is a different kind of bug to chase.
