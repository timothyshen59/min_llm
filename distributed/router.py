from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

from .transport import KVEvent
from .tree.radix_tree import RadixTree


@dataclass
class WorkerLoad:
    in_flight: int = 0
    num_running: int = 0
    num_waiting: int = 0
    free_blocks: int | None = None

    @property
    def effective_load(self) -> int:
        return max(self.in_flight, self.num_running + self.num_waiting)


class KVCacheRouter:
    def __init__(
        self,
        worker_loads: dict[int, WorkerLoad],
        *,
        min_prefix_hit: int = 1,
        spill_load_delta: int = 4,
        low_free_blocks_watermark: int = 8,
        rng: random.Random | None = None,
    ) -> None:
        self.tree = RadixTree(root_hash=-1)
        self.loads = worker_loads
        self.min_prefix_hit = min_prefix_hit
        self.spill_load_delta = spill_load_delta
        self.low_free_blocks_watermark = low_free_blocks_watermark
        self._rng = rng or random.Random()

    def initialize_load(self, worker_id: int) -> WorkerLoad:
        """Register a worker's load entry, or return its existing one."""
        return self.loads.setdefault(worker_id, WorkerLoad())

    def apply_kv_events(self, worker_id: int, events: Iterable[KVEvent]) -> None:
        for op, block_hash, prev_hash in events:
            if op == "add":
                self.tree.insert_node(block_hash, prev_hash, worker_id=worker_id)
            elif op == "evict":
                self.tree.remove_worker(block_hash, worker_id)

    def update_load(
        self,
        worker_id: int,
        *,
        free_blocks: int | None = None,
        num_running: int | None = None,
        num_waiting: int | None = None,
    ) -> None:
        load = self.loads.get(worker_id)
        if load is None:
            return
        if free_blocks is not None:
            load.free_blocks = free_blocks
        if num_running is not None:
            load.num_running = num_running
        if num_waiting is not None:
            load.num_waiting = num_waiting

    def prefix_matches(self, block_hashes: list[int]) -> dict[int, int]:
        hits: dict[int, int] = {wid: 0 for wid in self.loads}
        active_workers = set(self.loads)
        curr = self.tree.root

        for depth, block_hash in enumerate(block_hashes, start=1):
            nxt = curr.children.get(block_hash)
            if nxt is None:
                break
            active_workers &= nxt.workers
            if not active_workers:
                break
            for wid in active_workers:
                hits[wid] = depth
            curr = nxt

        return hits

    def select_worker(self, block_hashes: list[int]) -> int:
        if not self.loads:
            raise ValueError("No workers available for routing")

        hits = self.prefix_matches(block_hashes)
        min_load = min(load.effective_load for load in self.loads.values())

        best_worker: int | None = None
        best_hits = self.min_prefix_hit - 1
        best_load = 0

        for wid, depth in hits.items():
            if depth < self.min_prefix_hit:
                continue
            load = self.loads[wid]
            if (
                load.free_blocks is not None
                and load.free_blocks <= self.low_free_blocks_watermark
            ):
                continue
            if load.effective_load - min_load > self.spill_load_delta:
                continue

            if depth > best_hits or (
                depth == best_hits and load.effective_load < best_load
            ):
                best_worker = wid
                best_hits = depth
                best_load = load.effective_load

        if best_worker is not None:
            return best_worker

        candidates = [
            wid
            for wid, load in self.loads.items()
            if load.free_blocks is None
            or load.free_blocks > self.low_free_blocks_watermark
        ] or list(self.loads.keys())

        lowest_load = min(self.loads[wid].effective_load for wid in candidates)
        tied = [
            wid for wid in candidates if self.loads[wid].effective_load == lowest_load
        ]
        return self._rng.choice(tied)
