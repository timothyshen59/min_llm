import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.config import EngineConfig  # noqa: E402
from engine.engine import LLMEngine, SamplingParams  # noqa: E402


def main():
    model_dir = "/workspace/models/qwen2.5-7b"
    num_seqs = 256
    min_input_tokens, max_input_tokens = 256, 512
    min_output_tokens, max_output_tokens = 256, 512

    rng = random.Random(0)
    # num_blocks left unset: ModelRunner.allocate() measures real GPU headroom
    # (weights already loaded, worst-case activation overhead from an actual
    # warmup pass) and sizes the pool from that, instead of this script
    # guessing a worst-case workload size by hand.
    cfg = EngineConfig(model_dir=model_dir, graph_bs=())
    engine = LLMEngine(cfg)

    prompts = [
        [rng.randint(1, 1000) for _ in range(rng.randint(min_input_tokens, max_input_tokens))]
        for _ in range(num_seqs)
    ]
    max_tokens = [rng.randint(min_output_tokens, max_output_tokens) for _ in range(num_seqs)]

    # Warmup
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
