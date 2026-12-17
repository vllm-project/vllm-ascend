# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Wire protocol between an Ascend Prefill node and an upstream-vLLM GPU Decode node.

Redeclared rather than imported because importing upstream's Mooncake connector
pulls in its transfer-engine registry, and because msgspec ignores unknown
fields, so a peer that adds fields keeps working here.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import msgspec
from vllm.logger import logger
from zmq.constants import SocketOption, SocketType
from zmq.error import Again, ZMQError

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import zmq_ctx

# Socket wait slice, short enough to flush queued replies and observe shutdown.
_LISTENER_TIMEOUT_MS = 100
# A ROUTER message is the peer identity frame plus the payload frame.
_ROUTER_FRAME_COUNT = 2


class MooncakeXferResponseStatus(IntEnum):
    """Reply status used by upstream's Mooncake KV transfer protocol."""

    FINISH = 0
    CONTINUE = 1
    ERROR = 2
    # Decode referenced a cached layout this Prefill node does not hold.
    LAYOUT_MISS = 3


class MooncakeXferMetadata(msgspec.Struct, omit_defaults=True):  # type: ignore[call-arg]
    """Layout pushed by upstream Decode before a pull.

    Required fields match upstream exactly; the optional ones let this side
    reject combinations it cannot serve instead of writing to the wrong address.
    Redeclared rather than imported because importing upstream's Mooncake
    connector pulls in its transfer-engine registry, and because msgspec ignores
    unknown fields, so a peer that adds fields keeps working here.
    """

    remote_hostname: str
    remote_port: int
    remote_tp_size: int
    remote_tp_rank: int
    req_blocks: dict[str, tuple[str, list[list[int]]]]
    kv_caches_base_addr: list[int]
    block_lens: list[int]
    kv_block_lens: list[int]
    registered_layer_names: list[str] = msgspec.field(default_factory=list)
    registered_layer_indices: list[int] = msgspec.field(default_factory=list)
    registered_group_indices: list[int] = msgspec.field(default_factory=list)
    remote_pp_size: int = 1
    # Decode only omits the layout after Prefill echoes its layout id; this
    # side never does, so Decode keeps sending the layout on every pull.
    layout_id: int = 0
    requires_draft_context_kv: bool = False


class MooncakeXferResponse(msgspec.Struct, omit_defaults=True):  # type: ignore[call-arg]
    """Reply sent back to upstream Decode."""

    status: MooncakeXferResponseStatus
    ok_reqs: list[str] | None = None
    err_reqs: list[str] | None = None
    err_msg: str | None = None
    layout_id: int = 0


def unsupported_reason(metadata: MooncakeXferMetadata) -> str | None:
    if metadata.remote_pp_size != 1:
        return f"Decode-side pipeline parallelism {metadata.remote_pp_size} is not supported; only PP=1 is."
    if metadata.requires_draft_context_kv:
        return "Decode side requested draft-context KV, which this connector does not support."
    if metadata.layout_id and not metadata.kv_caches_base_addr:
        return (
            f"Decode side referenced cached layout {metadata.layout_id:#x} without sending it; "
            "this connector does not cache decode-side layouts."
        )
    return None


@dataclass
class TransferRound:
    """The requests carried by one Decode metadata message.

    Upstream reads exactly one reply per message and takes every completed id
    from that reply, so one message is the unit of completion, not one request.
    """

    identity: bytes | None = None
    d_request_ids: list[str] = field(default_factory=list)
    pending_transfer_ids: set[str] = field(default_factory=set)
    failed_transfer_ids: set[str] = field(default_factory=set)


class MooncakeHeterogeneousXferAdapter:
    """Prefill-side endpoint for one TP rank.

    A single ROUTER socket is owned by :meth:`start`, because a zmq socket may
    only be used from the thread that created it; completions computed on the
    worker thread are therefore posted through a queue that the listener drains.
    """

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._rounds: dict[str, TransferRound] = {}
        self._layouts: dict[str, dict[str, Any]] = {}
        # Transfers the worker gave up on because Decode never described them in
        # time. Late metadata must not open a round nobody will complete.
        self._abandoned: set[str] = set()
        self._replies: queue.Queue[tuple[bytes, MooncakeXferResponse]] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._decoder = msgspec.msgpack.Decoder(MooncakeXferMetadata)
        self._encoder = msgspec.msgpack.Encoder()
        self._socket: Any = None

    @property
    def address(self) -> str:
        return f"tcp://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name=f"MooncakeHeteroAdapter-{self.port}", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10):
            raise TimeoutError(f"Timed out starting the heterogeneous transfer adapter on {self.address}")
        if self._error is not None:
            raise RuntimeError(f"Heterogeneous transfer adapter failed to start: {self._error}") from self._error

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        try:
            with zmq_ctx(SocketType.ROUTER, self.address) as sock:
                sock.setsockopt(SocketOption.RCVTIMEO, _LISTENER_TIMEOUT_MS)
                self._socket = sock
                self._ready.set()
                while not self._stop.is_set():
                    self._flush(sock)
                    try:
                        frames = sock.recv_multipart()
                    except Again:
                        continue
                    self._handle(sock, frames)
        except BaseException as error:  # noqa: BLE001 - reported to the starter
            self._error = error
            logger.exception("Heterogeneous transfer adapter failed")
        finally:
            self._ready.set()

    def _flush(self, sock: Any) -> None:
        while True:
            try:
                identity, response = self._replies.get_nowait()
            except queue.Empty:
                return
            # Reuse the guarded send path: an escaping ZMQError would kill the
            # listener thread and take the whole adapter down with it.
            self._reply_now(sock, identity, response)

    def _handle(self, sock: Any, frames: list[bytes]) -> None:
        if len(frames) != _ROUTER_FRAME_COUNT:
            logger.error("Heterogeneous adapter received %d frames, expected %d", len(frames), _ROUTER_FRAME_COUNT)
            return
        identity, payload = frames
        try:
            metadata = self._decoder.decode(payload)
        except msgspec.DecodeError as error:
            self._reply_now(
                sock, identity, MooncakeXferResponse(status=MooncakeXferResponseStatus.ERROR, err_msg=str(error))
            )
            return
        reason = unsupported_reason(metadata)
        if reason is not None:
            status = (
                MooncakeXferResponseStatus.LAYOUT_MISS
                if metadata.layout_id and not metadata.kv_caches_base_addr
                else MooncakeXferResponseStatus.ERROR
            )
            logger.error("Rejecting decode metadata from %s: %s", metadata.remote_hostname, reason)
            self._reply_now(sock, identity, MooncakeXferResponse(status=status, err_msg=reason))
            return
        abandoned = [tid for tid, _ in metadata.req_blocks.values() if tid in self._abandoned]
        if abandoned:
            self._discard_abandoned(abandoned)
            logger.error(
                "Decode metadata for transfer(s) %s arrived after the prefill-side timeout; replying ERROR",
                abandoned,
            )
            self._reply_now(
                sock,
                identity,
                MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_reqs=list(metadata.req_blocks),
                    err_msg=(
                        "Prefill gave up waiting for this transfer's metadata and already released its blocks; "
                        "drop the request and retry it."
                    ),
                ),
            )
            return
        try:
            self.on_metadata(metadata, identity)
        except (KeyError, ValueError, TypeError) as error:
            logger.error("Failed to process decode metadata: %s", error)
            self._reply_now(
                sock, identity, MooncakeXferResponse(status=MooncakeXferResponseStatus.ERROR, err_msg=str(error))
            )
            return
        # No ok_reqs: the transfer has not run yet. See the module docstring.
        self._reply_now(sock, identity, MooncakeXferResponse(status=MooncakeXferResponseStatus.CONTINUE))

    def _reply_now(self, sock: Any, identity: bytes, response: MooncakeXferResponse) -> None:
        try:
            sock.send_multipart((identity, self._encoder.encode(response)))
        except ZMQError as error:
            logger.error("Failed to send heterogeneous reply: %s", error)

    def on_metadata(self, metadata: MooncakeXferMetadata, identity: bytes | None = None) -> TransferRound:
        """Record Decode metadata; the worker reads it back by transfer id."""
        with self._lock:
            layout = self.to_agent_metadata(metadata)
            layout["remote_hostname"] = metadata.remote_hostname
            # Keep decode-side block ids: Prefill and Decode allocate independently.
            layout["req_blocks"] = dict(metadata.req_blocks)
            new_round = TransferRound(identity=identity)
            for d_request_id, (transfer_id, _block_groups) in metadata.req_blocks.items():
                existing = self._rounds.get(transfer_id)
                # A retry re-references a live transfer: keep its original round
                # so one reply still covers exactly one Decode message.
                current = existing if existing is not None else new_round
                if transfer_id not in current.pending_transfer_ids:
                    current.pending_transfer_ids.add(transfer_id)
                if d_request_id not in current.d_request_ids:
                    current.d_request_ids.append(d_request_id)
                if identity is not None:
                    current.identity = identity
                self._rounds[transfer_id] = current
                self._layouts.setdefault(transfer_id, layout)
            return new_round

    def abandon_transfer(self, transfer_id: str) -> None:
        """Record that the worker will never complete ``transfer_id``.

        The worker gives up when Decode has not described the transfer within its
        timeout. Metadata arriving afterwards would open a round nobody completes,
        so Decode would wait for its own timeout while the round and its layout
        stayed registered forever.
        """
        with self._lock:
            self._abandoned.add(transfer_id)
            self._drop_tracking_locked(transfer_id)
        logger.debug("Abandoned heterogeneous transfer %s", transfer_id)

    def _discard_abandoned(self, abandoned: list[str]) -> None:
        """Forget abandoned transfers so their late metadata cannot leak state."""
        with self._lock:
            for transfer_id in abandoned:
                self._abandoned.discard(transfer_id)
                self._drop_tracking_locked(transfer_id)

    def _drop_tracking_locked(self, transfer_id: str) -> None:
        """Drop one transfer's layout and round; the caller holds the lock."""
        self._layouts.pop(transfer_id, None)
        transfer_round = self._rounds.pop(transfer_id, None)
        if transfer_round is not None:
            transfer_round.pending_transfer_ids.discard(transfer_id)

    def get_remote_metadata(self, transfer_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._layouts.get(transfer_id)

    def wait_for_metadata(self, transfer_id: str, timeout_s: float, poll_interval_s: float) -> dict[str, Any] | None:
        """Block until Decode described ``transfer_id``, or give up.

        Decode pushes metadata from its own stream, so the first request of a
        batch usually needs a short wait. ``None`` means Decode never described
        it and the worker must fail the request so Prefill blocks are released.
        """
        deadline = time.monotonic() + timeout_s
        while True:
            layout = self.get_remote_metadata(transfer_id)
            if layout is not None:
                return layout
            if time.monotonic() >= deadline:
                return None
            time.sleep(poll_interval_s)

    @staticmethod
    def to_agent_metadata(metadata: MooncakeXferMetadata) -> dict[str, Any]:
        """Flatten Decode metadata into the layout the worker transfers to.

        Decode keeps one fused 4-D tensor per layer with k and v interleaved in
        the last dimension, so its single region per layer is reported
        unexpanded and ``kv_block_len`` carries the size of one k or v half.
        """
        layer_metadata: dict[str, dict[str, Any]] = {}
        for index, layer_name in enumerate(metadata.registered_layer_names):
            block_len = metadata.block_lens[index] if index < len(metadata.block_lens) else 0
            layer_metadata[layer_name] = {
                "kv_caches_base_addr": [
                    metadata.kv_caches_base_addr[index] if index < len(metadata.kv_caches_base_addr) else 0
                ],
                "block_len": [block_len],
                "kv_block_len": (
                    metadata.kv_block_lens[index] if index < len(metadata.kv_block_lens) else block_len // 2
                ),
            }
        return {"te_rpc_port": metadata.remote_port, "layer_metadata": layer_metadata}

    def mark_transfer_done(self, transfer_id: str, ok: bool) -> MooncakeXferResponse | None:
        """Report one pushed request; returns the reply once its round is done."""
        with self._lock:
            transfer_round = self._rounds.pop(transfer_id, None)
            if transfer_round is None:
                logger.warning("mark_transfer_done: unknown transfer %s", transfer_id)
                return None
            self._layouts.pop(transfer_id, None)
            transfer_round.pending_transfer_ids.discard(transfer_id)
            if not ok:
                transfer_round.failed_transfer_ids.add(transfer_id)
            if transfer_round.pending_transfer_ids:
                return None
            if transfer_round.failed_transfer_ids:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.ERROR,
                    err_reqs=list(transfer_round.d_request_ids),
                    err_msg="Some heterogeneous KV transfer requests failed.",
                )
            else:
                response = MooncakeXferResponse(
                    status=MooncakeXferResponseStatus.FINISH, ok_reqs=list(transfer_round.d_request_ids)
                )
            identity = transfer_round.identity
        logger.debug("Heterogeneous transfer round complete: status=%s", response.status)
        if identity is None:
            # Unit tests drive the adapter without a listener.
            return response
        self._replies.put((identity, response))
        return response
