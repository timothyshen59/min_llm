from __future__ import annotations

import pickle
import time
from typing import Any, Literal

import zmq

KVEvent = tuple[str, int, int]  # (op, block_hash, prev_hash)
MessageKind = Literal["kv_events", "stats"]


class ZMQEventPublisher:
    """PUB socket wrapper for shipping KV events (and optional stats) from ReplicaWorker."""

    def __init__(
        self,
        endpoint: str,
        *,
        bind: bool = False,
        sndhwm: int = 1024,
        linger_ms: int = 100,
        ctx: zmq.Context[Any] | None = None,
    ) -> None:
        self._owns_ctx = ctx is None
        self.ctx = ctx or zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, sndhwm)
        self.sock.setsockopt(zmq.LINGER, linger_ms)

        if bind:
            self.sock.bind(endpoint)
        else:
            self.sock.connect(endpoint)

        self._closed = False

    def send(
        self,
        worker_id: str,
        seq: int,
        events: list[KVEvent],
        *,
        kind: MessageKind = "kv_events",
        payload: Any | None = None,
    ) -> None:
        if self._closed:
            return
        body = events if payload is None else payload
        meta = (seq, kind, time.monotonic())
        # Multipart frames: [worker_id, packed_meta, packed_body]
        self.sock.send_multipart(
            [
                worker_id.encode("utf-8"),
                pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL),
                pickle.dumps(body, protocol=pickle.HIGHEST_PROTOCOL),
            ],
            flags=zmq.NOBLOCK,
        )

    def send_stats(self, worker_id: str, seq: int, stats: dict[str, int | float]) -> None:
        self.send(worker_id, seq, events=[], kind="stats", payload=stats)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.sock.close()
        if self._owns_ctx:
            self.ctx.term()


class ZMQEventSubscriber:
    """SUB socket wrapper for draining worker KV events and stats in ClusterManager."""

    def __init__(
        self,
        endpoints: list[str] | tuple[str, ...],
        *,
        bind: bool = False,
        topics: list[str] | None = None,
        rcvhwm: int = 4096,
        ctx: zmq.Context[Any] | None = None,
    ) -> None:
        self._owns_ctx = ctx is None
        self.ctx = ctx or zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, rcvhwm)

        if topics:
            for t in topics:
                self.sock.setsockopt_string(zmq.SUBSCRIBE, t)
        else:
            self.sock.setsockopt_string(zmq.SUBSCRIBE, "")

        for ep in endpoints:
            if bind:
                self.sock.bind(ep)
            else:
                self.sock.connect(ep)

        self._closed = False

    def poll_batch(
        self, max_messages: int = 256
    ) -> list[tuple[str, int, MessageKind, float, Any]]:
        """Non-blocking drain returning (worker_id, seq, kind, sent_at, payload)."""
        out: list[tuple[str, int, MessageKind, float, Any]] = []
        for _ in range(max_messages):
            try:
                topic_b, meta_b, body_b = self.sock.recv_multipart(flags=zmq.NOBLOCK)
            except zmq.Again:
                break
            worker_id = topic_b.decode("utf-8")
            seq, kind, sent_at = pickle.loads(meta_b)
            payload = pickle.loads(body_b)
            out.append((worker_id, seq, kind, sent_at, payload))
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.sock.close()
        if self._owns_ctx:
            self.ctx.term()
