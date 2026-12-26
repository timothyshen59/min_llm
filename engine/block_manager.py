from collections import deque
from dataclasses import dataclass, field

from .request import Request


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    hash: int = -1
    parent_hash: int = -1
    token_ids: list[int] = field(default_factory=list)

    def update(self, hash: int, token_ids: list[int]) -> None:
        self.hash = hash
        self.token_ids = token_ids

    def reset(self) -> None:
        self.ref_count = 0
        self.hash = -1
        self.parent_hash = -1
        self.token_ids.clear()


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, track_block_events: bool = False):
        self.block_size = block_size
        self.blocks = [Block(block_id=i) for i in range(num_blocks)]
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.hash_to_block_id: dict[int, int] = {}
        self.block_events: list[tuple[str, int, int]] | None = [] if track_block_events else None

    @staticmethod
    def compute_hash(token_ids: list[int], prefix: int = -1) -> int:
        return hash((prefix, tuple(token_ids)))

    def _evict_hash(self, block_id: int) -> None:
        blk = self.blocks[block_id]
        if blk.hash != -1 and self.hash_to_block_id.get(blk.hash) == block_id:
            self._add_block_event("evict", blk.hash, -1)
            del self.hash_to_block_id[blk.hash]

    def _allocate_block(self, block_id: int) -> Block:
        blk = self.blocks[block_id]
        assert blk.ref_count == 0
        self._evict_hash(block_id)
        blk.reset()
        blk.ref_count = 1
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return blk

    def can_allocate(self, req: Request, reserved: int = 0) -> int:
        """Return prefix cache hit block count, or -1 if allocation cannot fit."""
        bs = self.block_size
        num_blocks = (req.num_tokens + bs - 1) // bs
        # Never treat the final/trailing prompt block as a sealed prefix hit.
        max_prefix_blocks = max(0, num_blocks - 1)

        h = -1
        num_cached = 0
        needed = num_blocks
        for i in range(max_prefix_blocks):
            tokens = req.token_ids[i * bs : (i + 1) * bs]
            h = self.compute_hash(tokens, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != tokens:
                break
            num_cached += 1
            if block_id in self.used_block_ids:
                needed -= 1

        if len(self.free_block_ids) - reserved < needed:
            return -1
        return num_cached

    def allocate(self, req: Request, num_cached_blocks: int) -> None:
        assert not req.block_table
        bs = self.block_size
        num_blocks = (req.num_tokens + bs - 1) // bs

        h = -1
        for i in range(num_cached_blocks):
            tokens = req.token_ids[i * bs : (i + 1) * bs]
            h = self.compute_hash(tokens, h)
            block_id = self.hash_to_block_id[h]
            blk = self.blocks[block_id]
            if block_id in self.used_block_ids:
                blk.ref_count += 1
            else:
                # Sitting in the free list with its hash/tokens still
                # intact; just reclaim the slot, nothing to re-seal.
                assert blk.ref_count == 0
                blk.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            req.block_table.append(block_id)

        for _ in range(num_cached_blocks, num_blocks):
            blk = self._allocate_block(self.free_block_ids[0])
            req.block_table.append(blk.block_id)

        req.num_cached_tokens = num_cached_blocks * bs
        req.num_computed = req.num_cached_tokens

    def hash_blocks(self, req: Request) -> None:
        """Register hashes for full blocks confirmed computed by req.num_computed."""
        bs = self.block_size
        start = req.num_cached_tokens // bs
        end = req.num_computed // bs
        if start >= end:
            return

        h = self.blocks[req.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            tokens = req.token_ids[i * bs : (i + 1) * bs]
            parent = h
            h = self.compute_hash(tokens, h)
            blk = self.blocks[req.block_table[i]]
            blk.update(h, tokens)
            blk.parent_hash = parent
            self.hash_to_block_id[h] = blk.block_id
            self._add_block_event("add", h, parent)
        req.num_cached_tokens = end * bs

    def deallocate(self, req: Request) -> None:
        for block_id in reversed(req.block_table):
            blk = self.blocks[block_id]
            blk.ref_count -= 1
            if blk.ref_count == 0:
                self.used_block_ids.discard(block_id)
                self.free_block_ids.append(block_id)
        req.block_table.clear()
        req.num_computed = 0
        req.num_cached_tokens = 0

    def needs_new_block(self, req: Request) -> bool:
        return (req.num_tokens % self.block_size) == 0

    def can_append(self, req: Request, reserved: int = 0) -> bool:
        if not self.needs_new_block(req):
            return True
        return len(self.free_block_ids) - reserved >= 1

    def may_append(self, req: Request) -> None:
        bs = self.block_size
        last_len = req.num_tokens % bs
        tail = req.token_ids[-(last_len or bs) :]

        if last_len == 1:
            blk = self._allocate_block(self.free_block_ids[0])
            blk.update(-1, tail)
            req.block_table.append(blk.block_id)
            
        elif last_len == 0:
            prev_hash = self.blocks[req.block_table[-2]].hash if len(req.block_table) >= 2 else -1
            h = self.compute_hash(tail, prev_hash)
            blk = self.blocks[req.block_table[-1]]
            blk.update(h, tail)
            blk.parent_hash = prev_hash
            self.hash_to_block_id[h] = blk.block_id
            self._add_block_event("add", h, prev_hash)
            
        else:
            blk = self.blocks[req.block_table[-1]]
            blk.update(blk.hash, tail)

    # GPU Replica Helpers: Tracking KV cache changes
    def _add_block_event(self, kind: str, h: int, parent_hash: int) -> None:
        if self.block_events is not None:
            self.block_events.append((kind, h, parent_hash))

    def get_events(self) -> list[tuple[str, int, int]]:
        if self.block_events is None:
            return []
        events, self.block_events = self.block_events, []
        return events
