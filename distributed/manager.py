from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Iterable

from .router import KVCacheRouter, WorkerLoad
from .transport import KVEvent, ZMQEventSubscriber


@dataclass
class WorkerRecord:
    worker_id: str
    numeric_id: int
    load: WorkerLoad
    last_seq: int = -1
    healthy: bool = True


class ClusterManager:
    """Orchestrates worker membership, telemetry ingestion, and dispatch tracking."""

    def __init__(
        self,
        subscriber: ZMQEventSubscriber,
        *,
        router: KVCacheRouter | None = None,
        rng_seed: int | None = None,
    ) -> None:
        self.subscriber = subscriber
        self.workers: dict[str, WorkerRecord] = {}
        self.router = router or KVCacheRouter(
            {},
            rng=random.Random(rng_seed) if rng_seed is not None else None,
        )
        self._next_numeric_id = 0

    def register_worker(self, worker_id: str) -> WorkerRecord:
        existing = self.workers.get(worker_id)
        if existing is not None:
            existing.healthy = True
            return existing

        numeric_id = self._next_numeric_id
        self._next_numeric_id += 1
        load = self.router.initialize_load(numeric_id)
        record = WorkerRecord(
            worker_id=worker_id,
            numeric_id=numeric_id,
            load=load,
        )
        self.workers[worker_id] = record
        return record

    def mark_unhealthy(self, worker_id: str) -> None:
        record = self.workers.get(worker_id)
        if record is not None:
            record.healthy = False

    def poll_events(self, max_messages: int = 256) -> int:
        """Drain ZMQ SUB messages and apply KV events / stats snapshots."""
        batch = self.subscriber.poll_batch(max_messages=max_messages)
        for worker_id, seq, kind, _sent_at, payload in batch:
            record = self.register_worker(worker_id)
            if seq <= record.last_seq:
                continue
            record.last_seq = seq

            if kind == "kv_events":
                events: Iterable[KVEvent] = payload
                self.router.apply_kv_events(record.numeric_id, events)
            elif kind == "stats":
                self.update_worker_load(worker_id, payload)

        return len(batch)

    def update_worker_load(self, worker_id: str, stats: dict[str, int | float]) -> None:
        record = self.workers.get(worker_id)
        if record is None:
            return
        self.router.update_load(
            record.numeric_id,
            free_blocks=int(stats["free_blocks"]) if "free_blocks" in stats else None,
            num_running=int(stats["num_running"]) if "num_running" in stats else None,
            num_waiting=int(stats["num_waiting"]) if "num_waiting" in stats else None,
        )

    def route(self, block_hashes: list[int]) -> str:
        """Select a healthy worker_id without mutating in-flight counters."""
        healthy_loads = {
            rec.numeric_id: rec.load
            for rec in self.workers.values()
            if rec.healthy
        }
        if not healthy_loads:
            raise RuntimeError("No healthy workers registered")

        # Temporarily view only healthy workers through the router's load map.
        orig_loads = self.router.loads
        self.router.loads = healthy_loads
        try:
            chosen_numeric_id = self.router.select_worker(block_hashes)
        finally:
            self.router.loads = orig_loads

        for rec in self.workers.values():
            if rec.numeric_id == chosen_numeric_id:
                return rec.worker_id
        raise KeyError(f"Unknown numeric worker id: {chosen_numeric_id}")

    def dispatch(
        self,
        block_hashes: list[int],
        send_fn: Callable[[str], object],
    ) -> tuple[str, object]:
        """Route, increment in_flight optimistically, and always release in finally."""
        worker_id = self.route(block_hashes)
        record = self.workers[worker_id]
        record.load.in_flight += 1
        try:
            result = send_fn(worker_id)
            return worker_id, result
        finally:
            record.load.in_flight = max(0, record.load.in_flight - 1)

    def close(self) -> None:
        self.subscriber.close()
