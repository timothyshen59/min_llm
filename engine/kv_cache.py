from dataclasses import dataclass
import torch


@dataclass
class KVCachePool:
    # [num_layers, num_blocks, 2, block_size, num_kv_heads, head_dim], k at index
    # 0 and v at index 1, so attention reads a per-layer slice with no copy.
    kv_cache: torch.Tensor
    block_size: int
    kv_dtype: torch.dtype
    k_scale: torch.Tensor | None = None  # optional per-layer/tensor FP8 scale
    v_scale: torch.Tensor | None = None


def allocate_kv_cache(
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    kv_dtype: torch.dtype | None = None,
) -> KVCachePool:
    storage_dtype = kv_dtype or dtype
    shape = (num_layers, num_blocks, 2, block_size, num_kv_heads, head_dim)
    kv_cache = torch.empty(shape, dtype=storage_dtype, device=device)
    return KVCachePool(
        kv_cache=kv_cache,
        block_size=block_size,
        kv_dtype=storage_dtype,
    )


def store_kvcache(
    k: torch.Tensor,          # [N, num_kv_heads, head_dim]
    v: torch.Tensor,          # [N, num_kv_heads, head_dim]
    pool: KVCachePool,
    layer_idx: int,
    slot_mapping: torch.Tensor,  # [N], physical slot = block_id * block_size + offset
) -> None:
    kv = pool.kv_cache[layer_idx]  # [num_blocks, 2, block_size, num_kv_heads, head_dim]
    block_ids = slot_mapping // pool.block_size
    offsets = slot_mapping % pool.block_size

    # Swap in FP8 quant/scale writes here later without changing callers.
    kv[block_ids, 0, offsets] = k.to(pool.kv_dtype)
    kv[block_ids, 1, offsets] = v.to(pool.kv_dtype)
