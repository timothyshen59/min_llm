"""Same workload as benchmark.py, with NVTX ranges around each phase of a
step, and each sub-step of a layer's forward pass, so Nsight can report
them separately.

Phases: schedule, prepare_inputs, logit_offsets, run_model, sample,
postprocess. Per-layer, inside run_model: rmsnorm, qkv_projection, rope,
kv_cache_write, attention, mlp.

No file under engine/ is touched. instrument() wraps the Scheduler,
ModelRunner, and AttentionBackend phases by replacing the bound method on
the running LLMEngine's own instances, so LLMEngine.step() keeps driving
every call exactly as it already does, including its eos/length
bookkeeping. Per-layer modules (RMSNorm, the projections, RotaryEmbedding,
MLP) are nn.Module instances, so instrument() hooks those with
register_forward_pre_hook/register_forward_hook instead. That's PyTorch's
own mechanism for this, safer than patching .forward directly given
nn.Module.__call__'s internal dispatch. store_kvcache is a plain function
referenced by name inside engine.model's namespace, so instrument() patches
that one by reassigning the name on the imported module object, not the
file.

q_proj/k_proj/v_proj each get their own hook pair, all labeled
"qkv_projection": three adjacent ranges, not one continuous one. Nsight's
summary view totals them together under that one label regardless.
input_layernorm and post_attention_layernorm are both labeled "rmsnorm", so
that bucket is a combined pre+post total, not split.

This script's own overhead is not representative of benchmark.py's
unmodified throughput. The per-layer hooks run 32 times, one per decoder
layer, on every tick, and add real dispatch cost of their own. It's for
finding where time goes, not for re-measuring the tok/s number itself.

    nsys profile -o nvtx_profile python3 nvtx_profile.py
"""

import random
import time
from contextlib import contextmanager

import torch

import engine.model as model_module
from engine.config import EngineConfig
from engine.engine import LLMEngine, SamplingParams


@contextmanager
def nvtx_range(name: str):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def _wrap(instance, method_name: str, label: str) -> None:
    """Replace instance.method_name with an NVTX-wrapped call to the same
    bound method, found via the class before this runs. Scoped to this one
    instance; the class itself is never touched.
    """
    original = getattr(instance, method_name)

    def wrapped(*args, **kwargs):
        with nvtx_range(label):
            return original(*args, **kwargs)

    setattr(instance, method_name, wrapped)


def _hook_module(module: torch.nn.Module, label: str) -> None:
    """Bracket module's forward call with an NVTX range via PyTorch's own
    hook mechanism, since nn.Module.__call__'s dispatch isn't guaranteed to
    respect a plain instance-level override of .forward the way a bound
    method on an ordinary class does.

    Both hooks must return None explicitly (no bare lambda): a forward
    pre-hook that returns a value replaces the module's input with it, and
    a forward hook that returns a value replaces its output. range_push and
    range_pop both return the range depth as an int, so a lambda whose body
    is just the nvtx call would feed that int into the module as if it were
    the real input or output.
    """

    def pre_hook(mod, inp):
        torch.cuda.nvtx.range_push(label)

    def post_hook(mod, inp, out):
        torch.cuda.nvtx.range_pop()

    module.register_forward_pre_hook(pre_hook)
    module.register_forward_hook(post_hook)


def instrument(engine: LLMEngine) -> None:
    _wrap(engine.scheduler, "schedule", "schedule")
    _wrap(engine.runner, "_prepare_inputs", "prepare_inputs")
    _wrap(engine.runner, "_logit_offsets", "logit_offsets")
    _wrap(engine.runner, "_run_model", "run_model")
    _wrap(engine.runner, "_sample", "sample")
    _wrap(engine.scheduler, "postprocess", "postprocess")

    _wrap(engine.attn, "run", "attention")

    original_store_kvcache = model_module.store_kvcache

    def wrapped_store_kvcache(*args, **kwargs):
        with nvtx_range("kv_cache_write"):
            return original_store_kvcache(*args, **kwargs)

    model_module.store_kvcache = wrapped_store_kvcache

    for layer in engine.model.model.layers:
        _hook_module(layer.input_layernorm, "rmsnorm")
        _hook_module(layer.post_attention_layernorm, "rmsnorm")
        _hook_module(layer.self_attn.q_proj, "qkv_projection")
        _hook_module(layer.self_attn.k_proj, "qkv_projection")
        _hook_module(layer.self_attn.v_proj, "qkv_projection")
        _hook_module(layer.self_attn.rotary_emb, "rope")
        _hook_module(layer.mlp, "mlp")


def main():
    model_dir = "/tmp/models/mistral-7b"
    num_seqs = 256
    min_input_tokens, max_input_tokens = 256, 512
    min_output_tokens, max_output_tokens = 256, 512

    rng = random.Random(0)
    cfg = EngineConfig(model_dir=model_dir, graph_bs=())
    engine = LLMEngine(cfg)
    instrument(engine)

    prompts = [
        [rng.randint(1, 1000) for _ in range(rng.randint(min_input_tokens, max_input_tokens))]
        for _ in range(num_seqs)
    ]
    max_tokens = [rng.randint(min_output_tokens, max_output_tokens) for _ in range(num_seqs)]

    # Warmup, not part of the measured or timed window below.
    engine.add_request([1] * 32, SamplingParams(max_tokens=16))
    while engine.has_unfinished_requests():
        engine.step()

    for prompt, n in zip(prompts, max_tokens):
        engine.add_request(prompt, SamplingParams(max_tokens=n))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_tokens = 0
    steps = 0
    while engine.has_unfinished_requests():
        with nvtx_range("step"):
            out_tokens += len(engine.step())
        steps += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    print(
        f"Total: {out_tokens} tok in {steps} steps, "
        f"Time: {elapsed:.2f}s, Throughput: {out_tokens / elapsed:.2f} tok/s"
    )


if __name__ == "__main__":
    main()
