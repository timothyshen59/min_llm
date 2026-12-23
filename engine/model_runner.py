import torch

from .attention import AttentionBackend, AttentionMetadata
from .kv_cache import KVCachePool, allocate_kv_cache
from .model import HFDecoderForCausalLM
from .request import Request

_BYTES_PER_GB = 1024**3


class ModelRunner:
    """Packs mixed ticks, owns KVCachePool, and runs HFDecoderForCausalLM eagerly."""

    def __init__(
        self,
        model: HFDecoderForCausalLM,
        attn: AttentionBackend,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kv_dtype: torch.dtype | None = None,
        graph_bs: tuple[int, ...] = (),
        max_num_seqs: int = 256,
        max_model_len: int = 4096,
        max_num_batched_tokens: int = 2048,
    ):
        self.model = model
        self.attn = attn
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = device
        self.kv_dtype = kv_dtype or dtype
        self.graph_bs = tuple(sorted(graph_bs))
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens

        self.kv_pool: KVCachePool | None = None

    def init_kv_cache(self, num_blocks: int) -> KVCachePool:
        self.kv_pool = allocate_kv_cache(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
            kv_dtype=self.kv_dtype,
        )
        return self.kv_pool

    def allocate(self, num_blocks: int | None, gpu_memory_utilization: float) -> int:
        assert self.kv_pool is None, "allocate() must run before any KV pool exists"

        bytes_per_block = (
            2
            * self.num_layers
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * self.kv_dtype.itemsize
        )
        usable_bytes, activation_overhead = self._measure_usable_bytes(gpu_memory_utilization)

        if num_blocks is None:
            final_num_blocks = usable_bytes // bytes_per_block
            if final_num_blocks <= 0:
                raise RuntimeError(
                    "OVERALLOCATION: no room for a KV cache pool after reserving "
                    f"{activation_overhead / _BYTES_PER_GB:.2f} GB for measured warmup activation overhead"
                )
        else:
            requested_bytes = num_blocks * bytes_per_block
            if requested_bytes > usable_bytes:
                raise RuntimeError(
                    f"OVERALLOCATION: requested {requested_bytes / _BYTES_PER_GB:.2f} GB "
                    f"/ {usable_bytes / _BYTES_PER_GB:.2f} GB available"
                )
            final_num_blocks = num_blocks

        self.init_kv_cache(final_num_blocks)
        return final_num_blocks

    def _measure_usable_bytes(self, gpu_memory_utilization: float) -> tuple[int, int]:
        total = torch.cuda.get_device_properties(self.device).total_memory
        seq_len = min(self.max_num_batched_tokens, self.max_model_len)
        num_seqs = max(1, min(self.max_num_batched_tokens // seq_len, self.max_num_seqs))
        blocks_per_seq = -(-seq_len // self.block_size)

        self.init_kv_cache(num_seqs * blocks_per_seq)
        try:
            requests = []
            for seq_id in range(num_seqs):
                start = seq_id * blocks_per_seq
                req = Request(req_id=seq_id, token_ids=[0] * seq_len, num_prompt_tokens=seq_len)
                req.block_table = list(range(start, start + blocks_per_seq))
                req.chunk_len = seq_len
                requests.append(req)

            torch.cuda.synchronize(self.device)
            allocated_before = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            with torch.inference_mode():
                self.run(decode_reqs=[], prefill_reqs=requests)
            torch.cuda.synchronize(self.device)
            activation_overhead = max(0, torch.cuda.max_memory_allocated(self.device) - allocated_before)
        finally:
            self.kv_pool = None
            torch.cuda.empty_cache()

        free_now, _ = torch.cuda.mem_get_info(self.device)
        used_now = total - free_now
        target_budget = int(total * gpu_memory_utilization)
        usable_bytes = max(0, min(target_budget - used_now, free_now) - activation_overhead)

        return usable_bytes, activation_overhead

    def _prepare_inputs(
        self,
        decode_reqs: list[Request],
        prefill_reqs: list[Request],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, AttentionMetadata]:
        input_ids_list: list[int] = []
        positions_list: list[int] = []
        slots_list: list[int] = []

        qo_indptr_list = [0]
        kv_indptr_list = [0]
        kv_indices_list: list[int] = []
        last_page_len_list: list[int] = []

        # 1. Decode requests first (1 token each) so AttentionBackend.plan() slices align.
        for req in decode_reqs:
            pos = req.num_computed
            tok = req.token_ids[pos]

            input_ids_list.append(tok)
            positions_list.append(pos)
            slots_list.append(req.slot_mapping_at(pos, self.block_size))

            ctx_len = pos + 1
            needed_blocks = req.required_blocks(self.block_size, end_pos=ctx_len)
            pages = req.block_table[:needed_blocks]
            kv_indices_list.extend(pages)
            kv_indptr_list.append(kv_indptr_list[-1] + len(pages))
            last_page_len_list.append(((ctx_len - 1) % self.block_size) + 1)
            qo_indptr_list.append(qo_indptr_list[-1] + 1)

        # 2. Chunked prefill requests second.
        for req in prefill_reqs:
            start = req.num_computed
            end = start + req.chunk_len

            positions = range(start, end)
            input_ids_list.extend(req.token_ids[start:end])
            positions_list.extend(positions)
            bs = self.block_size
            slots_list.extend(req.block_table[p // bs] * bs + (p % bs) for p in positions)

            needed_blocks = req.required_blocks(self.block_size, end_pos=end)
            pages = req.block_table[:needed_blocks]
            kv_indices_list.extend(pages)
            kv_indptr_list.append(kv_indptr_list[-1] + len(pages))
            last_page_len_list.append(((end - 1) % self.block_size) + 1)
            qo_indptr_list.append(qo_indptr_list[-1] + req.chunk_len)

        # Pinned CPU staging + non_blocking transfer: a pageable-source
        # torch.tensor(..., device=...) call has to stage-copy through a
        # driver-managed pinned buffer and blocks until that's done. Building
        # already-pinned and transferring non_blocking skips the staging copy
        # and lets the CPU move on before the bytes have actually landed.
        input_ids = torch.tensor(input_ids_list, dtype=torch.long, pin_memory=True).to(self.device, non_blocking=True)
        positions = torch.tensor(positions_list, dtype=torch.long, pin_memory=True).to(self.device, non_blocking=True)
        slot_mapping = torch.tensor(slots_list, dtype=torch.long, pin_memory=True).to(self.device, non_blocking=True)

        meta = AttentionMetadata(
            slot_mapping=slot_mapping,
            qo_indptr=torch.tensor(qo_indptr_list, dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True),
            kv_indptr=torch.tensor(kv_indptr_list, dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True),
            kv_indices=torch.tensor(kv_indices_list, dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True),
            last_page_len=torch.tensor(last_page_len_list, dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True),
            num_decode=len(decode_reqs),
            dec_num_pages=kv_indptr_list[len(decode_reqs)],
            is_causal=True,
        )
        return input_ids, positions, slot_mapping, meta

    def _logit_offsets(
        self,
        decode_reqs: list[Request],
        prefill_reqs: list[Request],
    ) -> tuple[list[int], list[bool]]:
        """Which rows of this tick's hidden states actually get sampled from:
        every decode token, and only a prefill chunk's last token, and only
        when that chunk finishes its request.
        """
        offsets: list[int] = []
        offset = 0
        for _ in decode_reqs:
            offsets.append(offset)
            offset += 1

        final_mask: list[bool] = []
        for req in prefill_reqs:
            is_final = req.is_final_prefill_chunk
            if is_final:
                offsets.append(offset + req.chunk_len - 1)
            final_mask.append(is_final)
            offset += req.chunk_len

        return offsets, final_mask

    @torch.inference_mode()
    def _run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: AttentionMetadata,
        offsets: list[int],
    ) -> torch.Tensor:
        assert self.kv_pool is not None, "Call init_kv_cache() first"
        self.attn.plan(meta, window_left=-1)
        hidden = self.model.model(input_ids, positions, self.kv_pool, self.attn, meta)
        # lm_head is a hidden_size x vocab_size matmul, the priciest op per
        # token -- gather only the rows _sample will actually use first,
        # instead of running it over every prefill token and discarding
        # all but (at most) one per chunk.
        idx = torch.tensor(offsets, device=hidden.device, dtype=torch.long)
        return self.model.lm_head(hidden[idx])

    def _sample(
        self,
        logits: torch.Tensor,
        decode_reqs: list[Request],
        final_mask: list[bool],
    ) -> list[int]:
        # One argmax + one .tolist() for the whole batch instead of a
        # separate .item() per request -- each .item() is its own blocking
        # host-device sync, so N requests meant N stalls instead of one.
        toks = torch.argmax(logits, dim=-1).tolist() if logits.shape[0] else []

        next_tokens: list[int] = []
        it = iter(toks)
        for _ in decode_reqs:
            next_tokens.append(next(it))
        for is_final in final_mask:
            next_tokens.append(next(it) if is_final else -1)

        return next_tokens

    @torch.inference_mode()
    def run(self, decode_reqs: list[Request], prefill_reqs: list[Request]) -> list[int]:
        if not decode_reqs and not prefill_reqs:
            return []

        input_ids, positions, _, meta = self._prepare_inputs(decode_reqs, prefill_reqs)
        offsets, final_mask = self._logit_offsets(decode_reqs, prefill_reqs)
        logits = self._run_model(input_ids=input_ids, positions=positions, meta=meta, offsets=offsets)
        return self._sample(logits, decode_reqs, final_mask)
