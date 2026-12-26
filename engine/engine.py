"""Drives Scheduler + ModelRunner to completion.

Scheduler.postprocess finishes a request against one shared eos_token_id and
max_tokens per call, but add_request takes per-request SamplingParams, so two
requests in the same step can have different budgets. step() disables
postprocess's own finish check with sentinels that can never trigger, and
decides per request itself, calling Scheduler.finish (shared with abort) when
a request's own limit is hit.
"""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoTokenizer

from .attention import AttentionBackend
from .block_manager import BlockManager
from .config import EngineConfig
from .kv_cache import KVCachePool
from .model import HFDecoderForCausalLM
from .model_runner import ModelRunner
from .request import Request
from .scheduler import Scheduler

_NEVER_A_REAL_TOKEN = -1  # token ids are always >= 0
_UNREACHABLE_LENGTH = float("inf")


@dataclass
class SamplingParams:
    max_tokens: int = 64


@dataclass(slots=True)
class StepOutput:
    req_id: int
    token_id: int
    finished: bool = False
    finish_reason: str | None = None


@dataclass(slots=True)
class RequestOutput:
    req_id: int
    prompt_token_ids: list[int]
    token_ids: list[int]
    finish_reason: str
    num_computed: int


class LLMEngine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(cfg.model_dir)
        self.eos_token_id: int | None = (
            cfg.eos_token_id if cfg.eos_token_id is not None else self.tokenizer.eos_token_id
        )

        self.model = HFDecoderForCausalLM.from_hf(cfg.model_dir, dtype=cfg.dtype, device=self.device)
        attn_cfg = self.model.model.layers[0].self_attn
        self.attn = AttentionBackend(
            num_qo_heads=attn_cfg.num_heads,
            num_kv_heads=attn_cfg.num_kv_heads,
            head_dim=attn_cfg.head_dim,
            block_size=cfg.block_size,
            dtype=cfg.dtype,
            device=self.device,
        )
        self.runner = ModelRunner(
            model=self.model,
            attn=self.attn,
            num_layers=len(self.model.model.layers),
            num_kv_heads=attn_cfg.num_kv_heads,
            head_dim=attn_cfg.head_dim,
            block_size=cfg.block_size,
            dtype=cfg.dtype,
            device=self.device,
            kv_dtype=cfg.kv_dtype,
            graph_bs=cfg.graph_bs,
            max_num_seqs=cfg.max_num_seqs,
            max_model_len=cfg.max_model_len,
            max_num_batched_tokens=cfg.max_num_batched_tokens,
        )
        num_blocks = self.runner.allocate(cfg.num_blocks, cfg.gpu_memory_utilization)
        self.kv_pool: KVCachePool = self.runner.kv_pool
        self.block_manager = BlockManager(num_blocks=num_blocks, block_size=cfg.block_size)
        self.scheduler = Scheduler(
            self.block_manager,
            max_num_batched_tokens=cfg.max_num_batched_tokens,
            max_chunk_tokens=cfg.max_chunk_tokens,
        )

        self.requests: dict[int, Request] = {}
        self._params: dict[int, SamplingParams] = {}
        self._finish_reason: dict[int, str | None] = {}
        self._req_counter: int = 0

    def add_request(self, prompt: str | list[int], params: SamplingParams) -> int:
        token_ids = self.tokenizer(prompt)["input_ids"] if isinstance(prompt, str) else list(prompt)

        req_id = self._req_counter
        self._req_counter += 1
        req = Request(req_id=req_id, token_ids=token_ids, num_prompt_tokens=len(token_ids))
        self.requests[req_id] = req
        self._params[req_id] = params
        self._finish_reason[req_id] = None
        self.scheduler.add(req)
        return req_id

    def abort(self, req_id: int) -> None:
        req = self.requests.get(req_id)
        if req is None or req.status == "finished":
            return
        self.scheduler.finish(req)
        self._finish_reason[req_id] = "abort"

    def has_unfinished_requests(self) -> bool:
        return bool(self.scheduler.waiting or self.scheduler.running)

    def step(self) -> list[StepOutput]:
        decode_reqs, prefill_reqs = self.scheduler.schedule()
        if not decode_reqs and not prefill_reqs:
            return []

        next_tokens = self.runner.run(decode_reqs, prefill_reqs)
        emitted = self.scheduler.postprocess(
            decode_reqs, prefill_reqs, next_tokens,
            eos_token_id=_NEVER_A_REAL_TOKEN, max_tokens=_UNREACHABLE_LENGTH,
        )

        outputs = []
        for req_id, token_id in emitted:
            req = self.requests[req_id]
            reason = None
            if token_id == self.eos_token_id:
                reason = "eos"
            elif req.num_generated_tokens >= self._params[req_id].max_tokens:
                reason = "length"
            if reason is not None:
                self.scheduler.finish(req)
                self._finish_reason[req_id] = reason
            outputs.append(
                StepOutput(req_id=req_id, token_id=token_id, finished=reason is not None, finish_reason=reason)
            )
        return outputs

    def generate(self, prompts: list[str | list[int]], params: SamplingParams) -> list[RequestOutput]:
        """Every prompt is added before stepping, so they can interleave
        through continuous batching instead of running one at a time.
        """
        req_ids = [self.add_request(p, params) for p in prompts]
        while self.has_unfinished_requests():
            self.step()
        return [self._build_output(req_id) for req_id in req_ids]

    def stats(self) -> dict[str, int | float]:
        return {
            "free_blocks": len(self.block_manager.free_block_ids),
            "num_running": len(self.scheduler.running),
            "num_waiting": len(self.scheduler.waiting),
        }

    def get_kv_events(self) -> list[tuple[str, int, int]]:
        return self.block_manager.get_events()

    def _build_output(self, req_id: int) -> RequestOutput:
        req = self.requests[req_id]
        return RequestOutput(
            req_id=req.req_id,
            prompt_token_ids=req.token_ids[: req.num_prompt_tokens],
            token_ids=req.token_ids,
            finish_reason=self._finish_reason[req_id],
            num_computed=req.num_computed,
        )
