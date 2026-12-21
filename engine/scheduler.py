from collections import deque

from .block_manager import BlockManager
from .request import Request


class Scheduler:
    def __init__(self, block_manager: BlockManager, max_num_batched_tokens: int, max_chunk_tokens: int = 512):
        self.block_manager = block_manager
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_chunk_tokens = max_chunk_tokens
        self.waiting: deque[Request] = deque()
        self.running: deque[Request] = deque()

    def add(self, req: Request) -> None:
        req.status = "waiting"
        self.waiting.append(req)

    def preempt(self, req: Request) -> None:
        self.block_manager.deallocate(req)
        req.chunk_len = 0
        req.status = "waiting"
        self.waiting.appendleft(req)

    def finish(self, req: Request) -> None:
        """Stop a request now and return its blocks, whether it is mid-decode,
        mid-prefill, or still unstarted. Shared by postprocess's own eos/length
        check and by an engine's explicit abort.
        """
        req.status = "finished"
        if req in self.running:
            self.running.remove(req)
        elif req in self.waiting:
            self.waiting.remove(req)
        self.block_manager.deallocate(req)

    def schedule(self) -> tuple[list[Request], list[Request]]:
        budget = self.max_num_batched_tokens
        decode_reqs: list[Request] = []
        prefill_reqs: list[Request] = []

        # 1. Decode-first over running
        for req in list(self.running):
            req.chunk_len = 0
            if budget < 1:
                break
            while not self.block_manager.can_append(req) and self.running:
                victim = self.running.pop()
                if victim is req:
                    self.preempt(victim)
                    req = None
                    break
                self.preempt(victim)
            if req is None:
                continue
            decode_reqs.append(req)
            budget -= 1

        # 2. Chunked prefill over waiting
        while self.waiting and budget > 0:
            req = self.waiting[0]
            if not req.block_table:
                if not self.block_manager.can_allocate(req):
                    break
                self.block_manager.allocate(req)
            pending = req.num_pending
            chunk_len = min(pending, budget, self.max_chunk_tokens)
            if chunk_len <= 0:
                self.waiting.popleft()
                continue
            req.chunk_len = chunk_len
            prefill_reqs.append(req)
            budget -= chunk_len
            if req.num_computed + chunk_len >= req.num_prompt_tokens:
                self.waiting.popleft()
                req.status = "running"
                self.running.append(req)
            else:
                break

        return decode_reqs, prefill_reqs

    def postprocess(
        self,
        decode_reqs: list[Request],
        prefill_reqs: list[Request],
        next_tokens: list[int],
        eos_token_id: int = -1,
        max_tokens: int = 2048,
    ) -> list[tuple[int, int]]:
        emitted: list[tuple[int, int]] = []
        idx = 0

        for req in decode_reqs:
            tok = next_tokens[idx]
            idx += 1
            req.token_ids.append(tok)
            req.num_computed += 1
            self.block_manager.may_append(req)
            emitted.append((req.req_id, tok))
            if tok == eos_token_id or (req.num_tokens - req.num_prompt_tokens) >= max_tokens:
                self.finish(req)

        for req in prefill_reqs:
            tok = next_tokens[idx]
            idx += 1
            req.num_computed += req.chunk_len
            req.chunk_len = 0
            if req.num_computed >= req.num_prompt_tokens:
                req.token_ids.append(tok)
                self.block_manager.may_append(req)
                emitted.append((req.req_id, tok))

        return emitted
