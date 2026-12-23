from dataclasses import dataclass
import flashinfer
import torch

from .kv_cache import KVCachePool


@dataclass
class AttentionMetadata:
    slot_mapping: torch.Tensor      # [total_tokens] int64
    qo_indptr: torch.Tensor         # [batch_size + 1] int32
    kv_indptr: torch.Tensor         # [batch_size + 1] int32
    kv_indices: torch.Tensor        # [total_pages] int32
    last_page_len: torch.Tensor     # [batch_size] int32
    num_decode: int = 0
    # kv_indptr[num_decode] on the CPU side already, from _prepare_inputs's own
    # running total -- avoids a .item() sync to read the same value back off the GPU.
    dec_num_pages: int = 0
    is_causal: bool = True


class AttentionBackend:
    """FlashInfer paged attention wrapper (decode + prefill)."""

    def __init__(
        self,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
        workspace_bytes: int = 128 * 1024 * 1024,
    ):
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.dtype = dtype
        self.device = device

        self._workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
        self._decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            self._workspace, "NHD"
        )
        self._prefill_wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._workspace, "NHD"
        )
        self._planned_window_left: int | None = None

    def plan(self, meta: AttentionMetadata, window_left: int = -1) -> None:
        self._planned_window_left = window_left

        n_dec = meta.num_decode
        # The decode/prefill split below assumes the first n_dec batch entries are
        # the decode requests, one query token each. Check it instead of trusting it.
        for i, qo_len in enumerate(
            (meta.qo_indptr[1 : n_dec + 1] - meta.qo_indptr[:n_dec]).tolist()
        ):
            assert qo_len == 1, (
                f"batch entry {i} is inside the decode range (num_decode={n_dec}) but has "
                f"query length {qo_len}; decode requests must come first, one token each"
            )

        if n_dec > 0:
            dec_kv_indptr = meta.kv_indptr[: n_dec + 1]
            dec_last_page = meta.last_page_len[:n_dec]
            dec_kv_indices = meta.kv_indices[: meta.dec_num_pages]
            self._decode_wrapper.plan(
                dec_kv_indptr,
                dec_kv_indices,
                dec_last_page,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.block_size,
                data_type=self.dtype,
                q_data_type=self.dtype,
            )

        n_total = len(meta.last_page_len)
        if n_total > n_dec:
            pre_qo_indptr = meta.qo_indptr[n_dec:] - meta.qo_indptr[n_dec]
            pre_kv_indptr = meta.kv_indptr[n_dec:] - meta.kv_indptr[n_dec]
            pre_last_page = meta.last_page_len[n_dec:]
            pre_kv_indices = meta.kv_indices[meta.dec_num_pages :]
            self._prefill_wrapper.plan(
                pre_qo_indptr,
                pre_kv_indptr,
                pre_kv_indices,
                pre_last_page,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.block_size,
                causal=meta.is_causal,
                kv_data_type=self.dtype,
                q_data_type=self.dtype,
            )

    def run(
        self,
        q: torch.Tensor,              # [N, num_qo_heads, head_dim]
        pool: KVCachePool,
        layer_idx: int,
        meta: AttentionMetadata,
        window_left: int = -1,
    ) -> torch.Tensor:
        assert self._planned_window_left == window_left, "Call plan() with matching window_left"

        kv_pair = pool.kv_cache[layer_idx]
        n_dec = meta.num_decode
        # qo_indptr[n_dec] == n_dec always: each decode request contributes
        # exactly 1 query token, so this needs no GPU read at all.
        dec_tokens = n_dec
        outs = []

        if dec_tokens > 0:
            outs.append(self._decode_wrapper.run(q[:dec_tokens], kv_pair))
        if q.shape[0] > dec_tokens:
            outs.append(self._prefill_wrapper.run(q[dec_tokens:], kv_pair))

        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)