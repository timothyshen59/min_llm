import random
import time

import torch
from vllm import LLM, SamplingParams, TokensPrompt


def main():
    model_dir = "/workspace/models/qwen2.5-7b"
    num_seqs = 256
    min_input_tokens, max_input_tokens = 256, 512
    min_output_tokens, max_output_tokens = 256, 512

    rng = random.Random(0)
    llm = LLM(model=model_dir, dtype="bfloat16", gpu_memory_utilization=0.9)

    prompts = [
        [rng.randint(1, 1000) for _ in range(rng.randint(min_input_tokens, max_input_tokens))]
        for _ in range(num_seqs)
    ]
    max_tokens = [rng.randint(min_output_tokens, max_output_tokens) for _ in range(num_seqs)]

    # Warmup
    llm.generate([TokensPrompt(prompt_token_ids=[1] * 32)], SamplingParams(max_tokens=16))

    requests = [TokensPrompt(prompt_token_ids=p) for p in prompts]
    sampling = [SamplingParams(max_tokens=n) for n in max_tokens]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(requests, sampling)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)  # actually emitted, not requested budget
    print(f"Total: {out_tokens} tok, Time: {elapsed:.2f}s, Throughput: {out_tokens / elapsed:.2f} tok/s")


if __name__ == "__main__":
    main()
