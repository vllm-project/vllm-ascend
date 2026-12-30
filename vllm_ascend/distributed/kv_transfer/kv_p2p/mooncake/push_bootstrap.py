# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Read-only, per-DP discovery for layerwise Mooncake Push."""

import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event, Lock
from typing import Any
from urllib.parse import urlsplit

import msgspec
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorHandshakeMetadata
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket
from zmq.constants import Flag, PollEvent, SocketType
from zmq.sugar.context import Context

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    GET_PREFILL_WORKER_MSG,
    MooncakePPTransferMetadata,
    MooncakeTransferMetadata,
)

GET_PREFILL_WORKERS = b"get_prefill_workers"
_WARMUP_INTERVAL_SECONDS = 1.0


class PrefillWorker(msgspec.Struct, frozen=True):
    rank: tuple[int, int, int]  # PP, PCP, TP
    address: str
    generation: str
    layer_names: tuple[str, ...]


class PrefillSnapshot(msgspec.Struct, frozen=True):
    engine_id: str
    generation: str
    dp_rank: int
    pp_size: int
    pcp_size: int
    tp_size: int
    dcp_size: int
    workers: tuple[PrefillWorker, ...]

    def __post_init__(self) -> None:
        if not self.engine_id or not self.generation or self.dp_rank < 0:
            raise ValueError("Missing prefill engine identity")
        sizes = (self.pp_size, self.pcp_size, self.tp_size)
        if min(*sizes, self.dcp_size) < 1 or len(self.workers) != self.pp_size * self.pcp_size * self.tp_size:
            raise ValueError("Incomplete prefill worker registration")
        if len({w.rank for w in self.workers}) != len(self.workers):
            raise ValueError("Duplicate prefill rank")
        if len({w.address for w in self.workers}) != len(self.workers):
            raise ValueError("Duplicate prefill worker endpoint")
        for worker in self.workers:
            if not worker.generation or any(r < 0 or r >= size for r, size in zip(worker.rank, sizes, strict=True)):
                raise ValueError("Invalid prefill worker registration")
            _validate_address(worker.address)


def _validate_address(address: str) -> None:
    if not isinstance(address, str):
        raise ValueError("Mooncake bootstrap address must be a string")
    url = urlsplit(address)
    if (
        url.scheme != "tcp"
        or not url.hostname
        or not url.port
        or url.path
        or url.query
        or url.fragment
        or "@" in url.netloc
    ):
        raise ValueError("Expected a Mooncake bootstrap address of the form tcp://host:port")


def register_prefill_workers(
    stages: dict[int, MooncakePPTransferMetadata], metadata: Iterable[KVConnectorHandshakeMetadata]
) -> tuple[PrefillWorker, ...]:
    """Publish the scheduler's validated rank set without exposing KV addresses or block tables."""
    generations = {
        (worker.local_ip, worker.handshake_port): worker.prefill_generation
        for worker in metadata
        if isinstance(worker, MooncakeTransferMetadata)
    }
    return tuple(
        PrefillWorker(
            (pp, pcp, tp),
            make_zmq_path("tcp", worker.local_ip, worker.handshake_port),
            generations[worker.local_ip, worker.handshake_port],
            tuple(stage.layer_names[index] for index in worker.layer_indices),
        )
        for pp, stage in stages.items()
        for pcp, partition in stage.metadata_by_pcp_rank.items()
        for tp, worker in partition.metadata_by_tp_rank.items()
    )


class PrefillDiscovery:
    """One configured P scheduler per D client. Revalidate before returning a cached layout."""

    def __init__(self, address: str) -> None:
        _validate_address(address)
        self.address = address
        self._next_warmup = 0.0
        self._cache: PrefillSnapshot | None = None
        self._closed = Event()
        self._lock = Lock()
        self._pending: Future[PrefillSnapshot] | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="MooncakePrefillDiscovery")

    def warm(self) -> None:
        """Bound speculative probes on the scheduler thread, even under sustained load."""
        now = time.monotonic()
        if now >= self._next_warmup:
            self.discover()
            self._next_warmup = now + _WARMUP_INTERVAL_SECONDS

    def discover(self) -> Future[PrefillSnapshot]:
        """Coalesce concurrent lookups without blocking the scheduler thread."""
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Prefill discovery is closed")
            if self._pending is None or self._pending.done():
                self._pending = self._executor.submit(self._refresh)
            return self._pending

    def _receive(self, sock: Any, deadline: float) -> bytes:
        # Shutdown must also finish promptly when the old P address is unreachable.
        while not self._closed.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out discovering Mooncake prefiller at {self.address}")
            if sock.poll(min(100, max(1, int(remaining * 1000))), PollEvent.POLLIN):
                return sock.recv()
        raise RuntimeError("Prefill discovery is closed")

    def _refresh(self) -> PrefillSnapshot:
        previous, self._cache = self._cache, None
        generation = previous.generation if previous is not None else None
        deadline = time.monotonic() + envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT
        try:
            ctx = Context.instance()
            with make_zmq_socket(ctx, self.address, SocketType.REQ, bind=False, linger=0) as sock:
                sock.send(msgspec.msgpack.encode((GET_PREFILL_WORKERS, generation)), flags=Flag.DONTWAIT)
                payload = self._receive(sock, deadline)
            if previous is not None and payload == msgspec.msgpack.encode(previous.generation):
                snapshot = previous
            else:
                snapshot = msgspec.msgpack.decode(payload, type=PrefillSnapshot)
            # A worker can restart before its scheduler receives a new handshake.
            # Validate even a warm table against the live worker incarnations.
            self._check_workers(snapshot, deadline)
        except Exception:
            if not self._closed.is_set():
                logger.warning("Failed to discover Mooncake prefiller at %s", self.address, exc_info=True)
            raise
        self._cache = snapshot
        return snapshot

    def _check_workers(self, snapshot: PrefillSnapshot, deadline: float) -> None:
        """Send probes in parallel. The timeout covers the whole discovery."""
        message = msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, snapshot.engine_id))
        with ExitStack() as stack:
            pending = []
            for worker in snapshot.workers:
                sock = stack.enter_context(
                    make_zmq_socket(Context.instance(), worker.address, SocketType.REQ, bind=False, linger=0)
                )
                sock.send(message, flags=Flag.DONTWAIT)
                pending.append((sock, worker))
            for sock, worker in pending:
                reply = msgspec.msgpack.decode(self._receive(sock, deadline))
                if reply != {
                    "engine_id": snapshot.engine_id,
                    "rank": list(worker.rank),
                    "generation": worker.generation,
                }:
                    raise ValueError(f"Stale or mismatched prefill worker {worker.rank}")

    def shutdown(self) -> None:
        self._closed.set()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._cache = None
        self._pending = None
