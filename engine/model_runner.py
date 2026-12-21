import torch

from .attention import AttentionBackend, AttentionMetadata
from .kv_cache import KVCachePool, allocate_kv_cache
from .model import HFDecoderForCausalLM
from .request import Request


class ModelRunner:
    """Packs mixed ticks, owns KVCachePool, and runs HFDecoderForCausalLM eagerly."""

    def __init__(
        self,
        model: HFDecoderForCausalLM,
        attn: AttentionBackend,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        kv_dtype: torch.dtype | None = None,
        graph_bs: tuple[int, ...] = (),
        max_num_seqs: int = 256,
        max_model_len: int = 4096,
    ):
        self.model = model
        self.attn = attn
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self.kv_dtype = kv_dtype or dtype
        self.graph_bs = tuple(sorted(graph_bs))
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len

        self.kv_pool: KVCachePool | None = None

    def init_kv_cache(self, num_blocks: int) -> KVCachePool:
        self.kv_pool = allocate_kv_cache(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=self.page_size,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
            kv_dtype=self.kv_dtype,
        )
        return self.kv_pool

    def _warmup(self, warmup_tokens: int = 64) -> None:
        assert self.kv_pool is not None, "Call init_kv_cache() first"
        max_blocks_per_seq = (warmup_tokens + self.page_size - 1) // self.page_size
        meta = AttentionMetadata(
            slot_mapping=torch.arange(warmup_tokens, device=self.device, dtype=torch.long),
            qo_indptr=torch.tensor([0, warmup_tokens], device=self.device, dtype=torch.int32),
            kv_indptr=torch.tensor([0, max_blocks_per_seq], device=self.device, dtype=torch.int32),
            kv_indices=torch.arange(max_blocks_per_seq, device=self.device, dtype=torch.int32),
            last_page_len=torch.tensor(
                [(warmup_tokens - 1) % self.page_size + 1],
                device=self.device,
                dtype=torch.int32,
            ),
            num_decode=0,
            is_causal=True,
        )
        input_ids = torch.zeros(warmup_tokens, device=self.device, dtype=torch.long)
        positions = torch.arange(warmup_tokens, device=self.device, dtype=torch.long)

        with torch.inference_mode():
            self.attn.plan(meta, window_left=-1)
            _ = self.model(input_ids, positions, self.kv_pool, self.attn, meta)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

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
            slots_list.append(req.slot_mapping_at(pos, self.page_size))

            ctx_len = pos + 1
            needed_blocks = req.required_blocks(self.page_size, end_pos=ctx_len)
            pages = req.block_table[:needed_blocks]
            kv_indices_list.extend(pages)
            kv_indptr_list.append(kv_indptr_list[-1] + len(pages))
            last_page_len_list.append(((ctx_len - 1) % self.page_size) + 1)
            qo_indptr_list.append(qo_indptr_list[-1] + 1)

        # 2. Chunked prefill requests second.
        for req in prefill_reqs:
            start = req.num_computed
            end = start + req.chunk_len

            for pos in range(start, end):
                input_ids_list.append(req.token_ids[pos])
                positions_list.append(pos)
                slots_list.append(req.slot_mapping_at(pos, self.page_size))

            needed_blocks = req.required_blocks(self.page_size, end_pos=end)
            pages = req.block_table[:needed_blocks]
            kv_indices_list.extend(pages)
            kv_indptr_list.append(kv_indptr_list[-1] + len(pages))
            last_page_len_list.append(((end - 1) % self.page_size) + 1)
            qo_indptr_list.append(qo_indptr_list[-1] + req.chunk_len)

        input_ids = torch.tensor(input_ids_list, device=self.device, dtype=torch.long)
        positions = torch.tensor(positions_list, device=self.device, dtype=torch.long)
        slot_mapping = torch.tensor(slots_list, device=self.device, dtype=torch.long)

        meta = AttentionMetadata(
            slot_mapping=slot_mapping,
            qo_indptr=torch.tensor(qo_indptr_list, device=self.device, dtype=torch.int32),
            kv_indptr=torch.tensor(kv_indptr_list, device=self.device, dtype=torch.int32),
            kv_indices=torch.tensor(kv_indices_list, device=self.device, dtype=torch.int32),
            last_page_len=torch.tensor(last_page_len_list, device=self.device, dtype=torch.int32),
            num_decode=len(decode_reqs),
            is_causal=True,
        )
        return input_ids, positions, slot_mapping, meta

    @torch.inference_mode()
    def _run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: AttentionMetadata,
    ) -> torch.Tensor:
        assert self.kv_pool is not None, "Call init_kv_cache() first"
        self.attn.plan(meta, window_left=-1)
        hidden = self.model.model(input_ids, positions, self.kv_pool, self.attn, meta)
        return self.model.lm_head(hidden)

    def _sample(
        self,
        logits: torch.Tensor,
        decode_reqs: list[Request],
        prefill_reqs: list[Request],
    ) -> list[int]:
        next_tokens: list[int] = []
        offset = 0

        for _ in decode_reqs:
            tok = int(torch.argmax(logits[offset]).item())
            next_tokens.append(tok)
            offset += 1

        for req in prefill_reqs:
            if req.is_final_prefill_chunk:
                tok = int(torch.argmax(logits[offset + req.chunk_len - 1]).item())
            else:
                tok = -1
            next_tokens.append(tok)
            offset += req.chunk_len

        return next_tokens

    @torch.inference_mode()
    def run(self, decode_reqs: list[Request], prefill_reqs: list[Request]) -> list[int]:
        if not decode_reqs and not prefill_reqs:
            return []

        input_ids, positions, _, meta = self._prepare_inputs(decode_reqs, prefill_reqs)
        logits = self._run_model(input_ids=input_ids, positions=positions, meta=meta)
        return self._sample(logits, decode_reqs, prefill_reqs)
