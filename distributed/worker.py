from __future__ import annotations

import time
from typing import Any

from ..engine import LLMEngine, SamplingParams
from .transport import KVEvent, ZMQEventPublisher


class ReplicaWorker:
    def __init__(
        self,
        worker_id: str,
        gpu_id: int,
        engine: LLMEngine,
        pub: ZMQEventPublisher,
    ) -> None:
        self.worker_id = worker_id
        self.gpu_id = gpu_id
        self.engine = engine
        self.pub = pub
        self.seq = 0
        self.alive = True

    def active(self) -> bool:
        return self.alive

    def add_request(self, prompt: str | list[int], max_tokens: int = 64) -> int:
        return self.engine.add_request(prompt, SamplingParams(max_tokens=max_tokens))

    def step(self) -> list[Any]:
        outputs = self.engine.step()
        events: list[KVEvent] = self.engine.get_kv_events()
        if events:
            self.pub.send(self.worker_id, self.seq, events)
            self.seq += 1
        return outputs

    def run(self, idle_sleep_s: float = 0.005) -> None:
        try:
            while self.active():
                outputs = self.step()
                if not outputs and idle_sleep_s > 0:
                    time.sleep(idle_sleep_s)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if not self.alive:
            return
        self.alive = False
        events: list[KVEvent] = self.engine.get_kv_events()
        if events:
            self.pub.send(self.worker_id, self.seq, events)
            self.seq += 1
        self.pub.close()
