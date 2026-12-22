"""Golden-output correctness oracle for the full engine.

Compares LLMEngine (real Scheduler: continuous batching, chunked prefill,
decode-first, prefix caching, interleaved requests) against a plain,
unbatched HF transformers greedy decode on the same prompts. Batching,
chunking, caching, and interleaving must not change a single sampled token
versus that ground truth; any divergence here is an engine bug, not a tuning
question. All prompts are generated together through one LLMEngine.generate()
call, on purpose, so they actually interleave.

Needs torch + flashinfer + a real checkpoint; cannot run on the machine this
was written on. See docs/RUN.md.

Usage:
    MINI_ENGINE_MODEL_DIR=/path/to/checkpoint python3 -m pytest tests/test_golden.py -s
    python3 tests/test_golden.py /path/to/checkpoint --mode capture
    python3 tests/test_golden.py /path/to/checkpoint --mode check
"""

import argparse
import json
import os
import sys
from pathlib import Path

import pytest

# Running this file as a script puts tests/ on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
pytest.importorskip("flashinfer")

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from engine.config import EngineConfig  # noqa: E402
from engine.engine import LLMEngine, SamplingParams  # noqa: E402

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
GOLDEN_FILE = ARTIFACTS_DIR / "golden.json"
BLOCK_SIZE = 16
MAX_NEW_TOKENS = 32
# bf16 is the production default (EngineConfig.dtype), but FlashInfer's and
# HF's attention kernels round bf16 differently by ~1 ULP, close enough to
# flip an argmax tie on this small a model. fp16 has enough extra precision
# that both sides agree exactly, so this test proves the engine's own logic
# (scheduling, paging, chunking, caching) rather than attention-kernel rounding
# order. bf16 accuracy is a benchmark question, not this test's job.
_DTYPE = torch.float16


def build_prompts(tokenizer, block_size: int) -> list[list[int]]:
    """Fixed prompt set, tokenized once so the HF oracle and the engine check
    consume identical token ids, not independently re-tokenized text.
    """

    def ids(text: str) -> list[int]:
        return tokenizer(text, return_tensors=None)["input_ids"]

    short = ids("The capital of France is")

    long_text = "Once upon a time, " + "the quick brown fox jumps over the lazy dog. " * 20
    long_prompt = ids(long_text)[: block_size * 3 + 5]  # forces a real chunked-prefill split

    # Exact block-size-multiple prefix shared by two otherwise different
    # prompts, so a hash collision or an off-by-one at the block boundary
    # shows up as a divergence here specifically, not somewhere unrelated.
    shared_prefix = ids("In the beginning, the universe was created.")[: block_size * 2]
    variant_a = shared_prefix + ids(" This has made a lot of people very angry.")
    variant_b = shared_prefix + ids(" Many believe this to be a mistake.")

    return [short, long_prompt, variant_a, variant_b]


def capture(model_dir: str, block_size: int, max_new_tokens: int) -> None:
    # local_files_only: model_dir is already a full local checkpoint; without
    # this, from_pretrained still hits the Hub for anything it thinks might
    # be missing (e.g. generation_config.json), even given a local path.
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompts = build_prompts(tokenizer, block_size)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=_DTYPE, device_map="cuda", local_files_only=True
    )
    model.eval()

    golden = []
    with torch.inference_mode():
        for prompt_ids in prompts:
            input_ids = torch.tensor([prompt_ids], device="cuda")
            out = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated = out[0, len(prompt_ids):].tolist()
            golden.append({"prompt_token_ids": prompt_ids, "generated_token_ids": generated})

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    GOLDEN_FILE.write_text(json.dumps(golden, indent=2))
    print(f"wrote {len(golden)} golden sequences to {GOLDEN_FILE}")


def check(model_dir: str, block_size: int, max_new_tokens: int) -> list[str]:
    """Returns one message per diverging request; empty iff every request
    matched the golden oracle exactly.
    """
    golden = json.loads(GOLDEN_FILE.read_text())

    cfg = EngineConfig(model_dir=model_dir, block_size=block_size, dtype=_DTYPE)
    engine = LLMEngine(cfg)
    outputs = engine.generate(
        [g["prompt_token_ids"] for g in golden],
        SamplingParams(max_tokens=max_new_tokens),
    )

    failures = []
    for g, out in zip(golden, outputs):
        expected = g["generated_token_ids"]
        actual = out.token_ids[len(out.prompt_token_ids):]
        first_diff = next((i for i, (e, a) in enumerate(zip(expected, actual)) if e != a), None)

        if first_diff is None and len(expected) == len(actual):
            print(f"req {out.req_id}: MATCH ({len(actual)} tokens)")
            continue

        diff_at = first_diff if first_diff is not None else min(len(expected), len(actual))
        msg = (
            f"req {out.req_id}: DIVERGE at token {diff_at} "
            f"(expected {expected[diff_at:diff_at + 5]}, got {actual[diff_at:diff_at + 5]}, "
            f"lengths {len(expected)} vs {len(actual)})"
        )
        print(msg)
        failures.append(msg)

    return failures


# Shared with test_smoke_runner.py's variable as a fallback, so a box already
# set up for that script doesn't need a second env var for the same checkpoint.
MODEL_DIR = os.environ.get("MINI_ENGINE_MODEL_DIR") or os.environ.get("MINI_ENGINE_SMOKE_MODEL_DIR")


@pytest.mark.skipif(MODEL_DIR is None, reason="set MINI_ENGINE_MODEL_DIR to a local HF checkpoint")
def test_engine_matches_hf_transformers_greedy_decode():
    if not GOLDEN_FILE.exists():
        capture(MODEL_DIR, BLOCK_SIZE, MAX_NEW_TOKENS)
    failures = check(MODEL_DIR, BLOCK_SIZE, MAX_NEW_TOKENS)
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("--mode", choices=["capture", "check"], default="check")
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = parser.parse_args()

    if args.mode == "capture":
        capture(args.model_dir, args.block_size, args.max_new_tokens)
    else:
        failures = check(args.model_dir, args.block_size, args.max_new_tokens)
        print("ALL MATCH" if not failures else f"{len(failures)} DIVERGENCE(S) FOUND")
        raise SystemExit(0 if not failures else 1)
