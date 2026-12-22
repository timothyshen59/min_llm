
"""Minimal smoke harness for ModelRunner.run(), with the Scheduler bypassed.

Drives BlockManager and Request directly to exercise the prefill -> decode
handoff and the mixed decode+prefill batch path with no scheduling policy in
the way. Not a correctness test: it has no golden output to check against,
only that the shapes and the wiring hold together.

Needs a real HF checkpoint, torch, flashinfer, and CUDA. None of that exists on
the machine this was written on, so the pytest case skips here and is meant to
run for real on the target GPU box: run with

    MINI_ENGINE_SMOKE_MODEL_DIR=/path/to/checkpoint python3 -m pytest tests/test_smoke_runner.py -s

or directly for the printed mixed-tick metadata:

    python3 tests/test_smoke_runner.py /path/to/checkpoint
"""

import os
import sys

import pytest

# Running this file as a script puts tests/ on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
pytest.importorskip("flashinfer")

from engine.attention import AttentionBackend  # noqa: E402
from engine.block_manager import BlockManager  # noqa: E402
from engine.model import HFDecoderForCausalLM  # noqa: E402
from engine.model_runner import ModelRunner  # noqa: E402
from engine.request import Request  # noqa: E402

BLOCK_SIZE = 16
NUM_BLOCKS = 64  # generous and fixed: this harness checks wiring, not capacity


def build_runner(model_dir: str) -> ModelRunner:
    device = torch.device("cuda")
    dtype = torch.bfloat16

    model = HFDecoderForCausalLM.from_hf(model_dir, dtype=dtype, device=device)
    attn_cfg = model.model.layers[0].self_attn
    num_layers = len(model.model.layers)

    attn = AttentionBackend(
        num_qo_heads=attn_cfg.num_heads,
        num_kv_heads=attn_cfg.num_kv_heads,
        head_dim=attn_cfg.head_dim,
        block_size=BLOCK_SIZE,
        dtype=dtype,
        device=device,
    )
    runner = ModelRunner(
        model=model,
        attn=attn,
        num_layers=num_layers,
        num_kv_heads=attn_cfg.num_kv_heads,
        head_dim=attn_cfg.head_dim,
        block_size=BLOCK_SIZE,
        dtype=dtype,
        device=device,
    )
    runner.init_kv_cache(num_blocks=NUM_BLOCKS)
    return runner


def prefill_to_first_token(runner: ModelRunner, bm: BlockManager, req: Request) -> int:
    """Tick 0: one-shot prefill of the whole prompt, mirroring
    Scheduler.postprocess's (fixed) prefill branch exactly, so this exercises
    the real transition instead of a hand-rolled copy of it.
    """
    if not bm.can_allocate(req):
        raise RuntimeError(f"req {req.req_id}: pool too small for its prompt")
    bm.allocate(req)
    req.status = "running"
    req.chunk_len = req.num_prompt_tokens

    next_tokens = runner.run(decode_reqs=[], prefill_reqs=[req])
    tok = next_tokens[0]

    req.num_computed += req.chunk_len
    req.chunk_len = 0
    req.token_ids.append(tok)
    bm.may_append(req)
    return tok


def decode_step(runner: ModelRunner, bm: BlockManager, req: Request) -> int:
    """One pure-decode tick, mirroring Scheduler's decode-first path: check
    can_append before the step, append + advance + may_append after.
    """
    if not bm.can_append(req):
        raise RuntimeError(f"req {req.req_id}: no free block for the next decode token")
    next_tokens = runner.run(decode_reqs=[req], prefill_reqs=[])
    tok = next_tokens[0]
    req.token_ids.append(tok)
    req.num_computed += 1
    bm.may_append(req)
    return tok


def run_smoke(model_dir: str, prompt_ids: list[int], max_new_tokens: int = 8) -> list[int]:
    runner = build_runner(model_dir)
    bm = BlockManager(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)

    req = Request(req_id=0, token_ids=list(prompt_ids), num_prompt_tokens=len(prompt_ids))
    generated = [prefill_to_first_token(runner, bm, req)]
    for _ in range(max_new_tokens - 1):
        generated.append(decode_step(runner, bm, req))
    return generated


def mixed_tick(model_dir: str, decoding_prompt: list[int], prefill_prompt: list[int]) -> None:
    """One batch holding a mid-decode request alongside a mid-chunked-prefill
    request, printing the CSR metadata the two requests produce together.
    """
    runner = build_runner(model_dir)
    bm = BlockManager(num_blocks=NUM_BLOCKS, block_size=BLOCK_SIZE)

    decoding_req = Request(req_id=0, token_ids=list(decoding_prompt), num_prompt_tokens=len(decoding_prompt))
    prefill_to_first_token(runner, bm, decoding_req)
    decode_step(runner, bm, decoding_req)  # now genuinely mid-decode, not just post-prefill

    prefill_req = Request(req_id=1, token_ids=list(prefill_prompt), num_prompt_tokens=len(prefill_prompt))
    if not bm.can_allocate(prefill_req):
        raise RuntimeError("pool too small for the mixed-tick prefill request")
    bm.allocate(prefill_req)
    prefill_req.chunk_len = min(BLOCK_SIZE, prefill_req.num_pending)  # force a real chunk, not the whole prompt

    decode_reqs, prefill_reqs = [decoding_req], [prefill_req]
    _, _, _, meta = runner._prepare_inputs(decode_reqs, prefill_reqs)
    print("qo_indptr:", meta.qo_indptr.tolist())
    print("kv_indptr:", meta.kv_indptr.tolist())
    print("last_page_len:", meta.last_page_len.tolist())

    next_tokens = runner.run(decode_reqs, prefill_reqs)
    print("sampled token ids:", next_tokens, "(-1 = prefill chunk not yet final, no token sampled)")


MODEL_DIR = os.environ.get("MINI_ENGINE_SMOKE_MODEL_DIR")


@pytest.mark.skipif(MODEL_DIR is None, reason="set MINI_ENGINE_SMOKE_MODEL_DIR to a local HF checkpoint")
def test_prefill_then_decode_loop_does_not_crash():
    tokens = run_smoke(MODEL_DIR, prompt_ids=list(range(50)), max_new_tokens=8)
    assert len(tokens) == 8
    assert all(isinstance(t, int) for t in tokens)


@pytest.mark.skipif(MODEL_DIR is None, reason="set MINI_ENGINE_SMOKE_MODEL_DIR to a local HF checkpoint")
def test_mixed_decode_and_chunked_prefill_batch_does_not_crash():
    mixed_tick(MODEL_DIR, decoding_prompt=list(range(40)), prefill_prompt=list(range(100, 153)))


if __name__ == "__main__":
    import sys

    model_dir = sys.argv[1] if len(sys.argv) > 1 else MODEL_DIR
    if not model_dir:
        raise SystemExit("usage: python3 tests/test_smoke_runner.py /path/to/checkpoint")

    print("--- phase 1: prefill then pure decode ---")
    print("generated:", run_smoke(model_dir, prompt_ids=list(range(50)), max_new_tokens=8))

    print("--- phase 2: mixed decode + chunked prefill tick ---")
    mixed_tick(model_dir, decoding_prompt=list(range(40)), prefill_prompt=list(range(100, 153)))

