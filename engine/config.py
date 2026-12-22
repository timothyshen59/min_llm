"""Groups LLMEngine's constructor arguments. One field per knob LLMEngine
actually reads; nothing speculative.
"""

from dataclasses import dataclass

import torch


@dataclass
class EngineConfig:
    model_dir: str
    block_size: int = 16
    num_blocks: int | None = None  # None: derive from free GPU memory, see ModelRunner.allocate
    gpu_memory_utilization: float = 0.8
    max_num_seqs: int = 256
    max_model_len: int = 4096
    max_num_batched_tokens: int = 2048
    max_chunk_tokens: int = 512
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    kv_dtype: torch.dtype | None = None
    graph_bs: tuple[int, ...] = ()
    eos_token_id: int | None = None