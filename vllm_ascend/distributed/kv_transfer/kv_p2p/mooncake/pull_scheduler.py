# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Scheduler-side logic for Mooncake pull transfers."""

import logging
import queue
import threading
import time
from collections import OrderedDict, defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import zmq
from cachetools import TTLCache
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
)
from vllm.exceptions import VLLMValidationError
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from vllm_ascend.core.kv_cache_interface import (
    get_group_prefix_replay_tokens,
    is_bounded_replay_rebuild_group,
    is_mamba_kv_group,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import (
    GET_META_MSG,
    MooncakeBaseConnectorScheduler,
    MooncakeMetadataThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.heartbeat import (
    DEFAULT_KV_LEASE_DURATION,
    HEARTBEAT_MSG,
    MooncakeHeartbeatThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    clear_partial_kv_handoff_params,
    is_partial_kv_handoff_params,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    ensure_zmq_recv,
    ensure_zmq_send,
    zmq_ctx,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


DONE_RECVING_MSG = b"done_recving_msg"
ACK_MSG = b"ACK"
PRODUCER_LEASE_CACHE_TTL_SECONDS = 600
PRODUCER_LEASE_CACHE_MAX_SIZE = 1024

# Cadence of the DEBUG-only "Mooncake delayed-free status" sample. 10s keeps
# the diagnostic cheap while still showing a pending-release backlog on the
# scale of a heartbeat interval (kv_lease_duration // 6 = 20s by default).
DELAYED_FREE_STATUS_INTERVAL_SECONDS = 10.0


class MooncakeSchedulerSendingThread(MooncakeMetadataThread):
    """Serve worker metadata and collect D-side completion messages."""

    def __init__(
        self,
        host: str,
        port: int,
        engine_id: str,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
        tp_size: int,
        pp_size: int,
        pcp_size: int,
        dcp_size: int,
        use_kv_pp: bool,
        ready_event: threading.Event,
        kv_lease_duration: int = DEFAULT_KV_LEASE_DURATION,
    ) -> None:
        super().__init__(host, port, engine_id, metadata, tp_size, pp_size, pcp_size, dcp_size, use_kv_pp, ready_event)
        self.delayed_free_requests: OrderedDict[str, float] = OrderedDict()
        self.renewed_requests: OrderedDict[str, float] = OrderedDict()
        self.kv_lease_duration = kv_lease_duration
        self.lease_extension = kv_lease_duration * 2 // 3
        self.finished_requests: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.state_lock = threading.Lock()
        # Deadline of the next pending-release sample. 0.0 makes the first
        # DEBUG evaluation report immediately; the reporter only reads this
        # field from the sending thread, so it needs no lock.
        self._next_status_report_at = 0.0

    def add_delayed_request(self, request_id: str) -> None:
        with self.state_lock:
            if request_id not in self.delayed_free_requests and request_id not in self.renewed_requests:
                self.delayed_free_requests[request_id] = time.monotonic() + self.kv_lease_duration

    def _handle_heartbeat(self, request_ids: Sequence[str]) -> None:
        extended = unchanged = unknown = 0
        expired: list[tuple[str, float]] = []
        with self.state_lock:
            now = time.monotonic()
            for request_id in request_ids:
                expiry = self.delayed_free_requests.get(request_id)
                if expiry is None:
                    expiry = self.renewed_requests.get(request_id)
                if expiry is None:
                    unknown += 1
                    continue
                if now >= expiry:
                    self._mark_finished_locked(request_id)
                    expired.append((request_id, now - expiry))
                elif now + self.lease_extension > expiry:
                    self.delayed_free_requests.pop(request_id, None)
                    self.renewed_requests[request_id] = now + self.lease_extension
                    self.renewed_requests.move_to_end(request_id)
                    extended += 1
                else:
                    unchanged += 1
        logger.debug(
            "MooncakeHeartbeat event=process engine_id=%s received=%d extended=%d unchanged=%d expired=%d unknown=%d",
            self.engine_id,
            len(request_ids),
            extended,
            unchanged,
            len(expired),
            unknown,
        )
        for request_id, expired_by in expired:
            self._log_lease_finish(request_id, expired_by)

    def get_and_clear_finished_requests(self) -> set[str]:
        finished: set[str] = set()
        with self.state_lock:
            expired = self._retrieve_expired_requests_locked()
        for request_id, expired_by in expired:
            self._log_lease_finish(request_id, expired_by)
        while True:
            try:
                finished.add(self.finished_requests.get_nowait())
            except queue.Empty:
                return finished

    def shutdown(self) -> None:
        self.stop_event.set()
        if self.ident is not None:
            self.join()
        with self.state_lock:
            self.delayed_free_requests.clear()
            self.renewed_requests.clear()
        while not self.finished_requests.empty():
            self.finished_requests.get_nowait()

    def run(self) -> None:
        path = make_zmq_path("tcp", self.host, self.port)
        try:
            logger.info("Mooncake scheduler sending thread listening on %s", path)
            with zmq_ctx(zmq.ROUTER, path) as sock:  # type: ignore[attr-defined]
                sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
                sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
                self.ready_event.set()
                self._run_busy_loop(sock)
        except Exception:
            self.ready_event.set()
            logger.exception("Mooncake scheduler sending thread failed on %s", path)

    def _run_busy_loop(self, sock: Any) -> None:
        decoder: msgspec.msgpack.Decoder[tuple] = msgspec.msgpack.Decoder(type=tuple)
        while not self.stop_event.is_set():
            if logger.isEnabledFor(logging.DEBUG):
                self._report_delayed_free_status()
            try:
                frames = sock.recv_multipart()
            except zmq.Again:  # type: ignore[attr-defined]
                continue

            identity = frames[0]
            payload = [frame for frame in frames[1:] if frame]
            if len(payload) != 1:
                logger.warning("Invalid Mooncake scheduler control frames: %s", frames)
                continue

            try:
                msg = decoder.decode(payload[0])
                if msg and msg[0] == GET_META_MSG:
                    sock.send_multipart((identity, b"", self.encoded_metadata))
                elif msg[0] == DONE_RECVING_MSG and len(msg) == 2:
                    self._handle_finished_request(str(msg[1]))
                    sock.send_multipart((identity, b"", ACK_MSG))
                elif msg[0] == HEARTBEAT_MSG and len(msg) == 2:
                    if not isinstance(msg[1], (list, tuple)) or not all(isinstance(req_id, str) for req_id in msg[1]):
                        raise ValueError("Invalid Mooncake heartbeat request IDs")
                    self._handle_heartbeat(msg[1])
                    sock.send_multipart((identity, b"", ACK_MSG))
                else:
                    logger.warning("Unexpected Mooncake scheduler control message: %s", msg)
            except Exception:
                logger.exception("Failed to handle Mooncake scheduler control message")

    def _handle_finished_request(self, request_id: str) -> None:
        with self.state_lock:
            finished = self._mark_finished_locked(request_id)
        if finished:
            self._log_lease_finish(request_id)
        else:
            logger.warning(
                "Received Mooncake DONE for request %s with no pending delayed free; ignoring completion",
                request_id,
            )

    def _mark_finished_locked(self, request_id: str) -> bool:
        # request_finished registers the request before exposing its transfer
        # parameters to D. Unknown IDs are therefore stale or duplicate DONEs;
        # the control loop still ACKs them so D can stop retrying.
        if request_id not in self.delayed_free_requests and request_id not in self.renewed_requests:
            return False
        self.delayed_free_requests.pop(request_id, None)
        self.renewed_requests.pop(request_id, None)
        self.finished_requests.put(request_id)
        return True

    def _log_lease_finish(self, request_id: str, expired_by: float | None = None) -> None:
        # Call only after releasing state_lock; logging must not hold up lease updates.
        if expired_by is None:
            logger.debug(
                "MooncakeHeartbeat event=lease_finish engine_id=%s request_id=%s reason=done action=queued_for_release",
                self.engine_id,
                request_id,
            )
        else:
            logger.warning(
                "Force freed expired Mooncake request %s after KV lease expired; "
                "coordinator retries may also leave KV from an earlier attempt pending cleanup until lease expiry; "
                "MooncakeHeartbeat event=lease_finish engine_id=%s request_id=%s "
                "reason=expired expired_by_s=%.3f action=queued_for_release",
                request_id,
                self.engine_id,
                request_id,
                expired_by,
            )

    def _retrieve_expired_requests_locked(self) -> list[tuple[str, float]]:
        now = time.monotonic()
        expired: list[tuple[str, float]] = []
        # Each queue has one fixed duration. Renewals only move to the tail
        # when the deadline increases, keeping both queues expiry-ordered.
        for requests in (self.delayed_free_requests, self.renewed_requests):
            while requests:
                request_id, expiry = next(iter(requests.items()))
                if now < expiry:
                    break
                self._mark_finished_locked(request_id)
                expired.append((request_id, now - expiry))
        return expired

    def _report_delayed_free_status(self) -> None:
        """Sample the pending-release queue; a depth alone does not prove a stall.

        The producer control thread can receive a DONE and queue a request for
        release while the scheduler drain path is idle (engine on 0-token
        steps / the connector gate closed). This sample makes that pending
        backlog visible in DEBUG logs at a bounded cadence.

        Deliberately minimal: it does not take `state_lock`, does not track a
        cross-thread drain flag, does not scan leases, does not consume the
        queue and does not release blocks. A repeated count, or the same count
        under ongoing traffic, is therefore not proof of a stalled drain,
        and the absence of a line is not proof of health - it only means no
        nonzero queue was sampled while logging was enabled.
        """
        try:
            now = time.monotonic()
            if now < self._next_status_report_at:
                return
            self._next_status_report_at = now + DELAYED_FREE_STATUS_INTERVAL_SECONDS
            pending = self.finished_requests.qsize()
            if pending:
                logger.debug(
                    "Mooncake delayed-free status: engine_id=%s pending_release=%d",
                    self.engine_id,
                    pending,
                )
        except Exception:
            # Observation must not interrupt DONE or heartbeat handling.
            logger.exception("Mooncake delayed-free status report failed")


class MooncakeSchedulerRecvingThread(threading.Thread):
    """Send scheduler-level completion messages from D to P."""

    def __init__(self, ready_event: threading.Event) -> None:
        super().__init__(daemon=True, name="MooncakeSchedulerRecvingThread")
        self.ready_event = ready_event
        self.stop_event = threading.Event()
        self.request_queue: queue.Queue[tuple[str, int, str] | None] = queue.Queue()
        self.encoder = msgspec.msgpack.Encoder()
        self.remote_sockets: dict[str, deque[Any]] = defaultdict(deque)
        self.remote_sockets_lock = threading.Lock()
        self.zmq_context: Any | None = None

    def add_request(self, remote_host: str, remote_port: int, request_id: str) -> None:
        self.request_queue.put((remote_host, remote_port, request_id))

    def shutdown(self) -> None:
        if not self.stop_event.is_set():
            self.stop_event.set()
            self.request_queue.put(None)
        if self.ident is not None:
            self.join()
        # Also handle shutdown before start and a sentinel enqueued while the
        # thread was already completing its final cleanup.
        self._clear_pending_requests()

    def _clear_pending_requests(self) -> None:
        while True:
            try:
                self.request_queue.get_nowait()
            except queue.Empty:
                break
            self.request_queue.task_done()

    def run(self) -> None:
        self.ready_event.set()
        try:
            while not self.stop_event.is_set():
                request = self.request_queue.get()
                try:
                    if request is None or self.stop_event.is_set():
                        break
                    self._send_done_recving(*request)
                except Exception:
                    # The socket helpers already retry. Let P's delayed-free
                    # timeout reclaim blocks if this notification cannot arrive.
                    logger.exception(
                        "Failed to send Mooncake scheduler completion for request %s; "
                        "producer cleanup will rely on its delayed-free timeout",
                        request[2] if request is not None else None,
                    )
                finally:
                    self.request_queue.task_done()
        finally:
            self.stop_event.set()
            # Close sockets in their owning thread, after the last send ends.
            with self.remote_sockets_lock:
                for sockets in self.remote_sockets.values():
                    for sock in sockets:
                        sock.close(linger=0)
                self.remote_sockets.clear()
                if self.zmq_context is not None:
                    self.zmq_context.destroy(linger=0)
                    self.zmq_context = None
            self._clear_pending_requests()

    def _send_done_recving(self, remote_host: str, remote_port: int, request_id: str) -> None:
        path = make_zmq_path("tcp", remote_host, remote_port)
        sock = self._get_remote_socket(path)
        try:
            ensure_zmq_send(
                sock,
                self.encoder.encode((DONE_RECVING_MSG, request_id)),
                path,
            )
            response = ensure_zmq_recv(sock, path)
            if response != ACK_MSG:
                raise RuntimeError(f"Unexpected Mooncake scheduler completion response: {response!r}")
        except Exception:
            sock.close(linger=0)
            raise
        self._return_remote_socket(path, sock)

    def _get_remote_socket(self, path: str) -> Any:
        """Borrow a persistent REQ socket for one producer scheduler."""
        with self.remote_sockets_lock:
            sockets = self.remote_sockets[path]
            if sockets:
                return sockets.popleft()

            if self.zmq_context is None:
                self.zmq_context = zmq.Context()  # type: ignore[attr-defined]
            sock = make_zmq_socket(
                ctx=self.zmq_context,
                path=path,
                socket_type=zmq.REQ,  # type: ignore[attr-defined]
                bind=False,
            )
            sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
            sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
            return sock

    def _return_remote_socket(self, path: str, sock: Any) -> None:
        """Return a healthy REQ socket to its endpoint pool."""
        with self.remote_sockets_lock:
            self.remote_sockets[path].append(sock)


class MooncakePullConnectorScheduler(MooncakeBaseConnectorScheduler):
    """Scheduler-side Mooncake pull connector implementation."""

    supports_kv_both: bool = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Requests waiting for the worker to start a READ transfer.
        self._reqs_need_recv: dict[str, tuple[Request, BlockIds, BlockIds, int]] = {}
        # Producer requests whose blocks must remain allocated until read.
        self._reqs_need_send: dict[str, float] = {}
        self._reqs_in_batch: set[str] = set()
        # D request -> (P scheduler host, port, P request id).
        self._reqs_recv_info: dict[str, tuple[str, int, str]] = {}
        # Successful validations expire and have a bounded endpoint count.
        # Only the scheduler thread accesses this cache.
        self._validated_producer_leases: TTLCache[tuple[str, int], tuple[str, int]] = TTLCache(
            maxsize=PRODUCER_LEASE_CACHE_MAX_SIZE,
            ttl=PRODUCER_LEASE_CACHE_TTL_SECONDS,
            timer=time.monotonic,
        )
        self._sending_thread: MooncakeSchedulerSendingThread | None = None
        self._recving_thread: MooncakeSchedulerRecvingThread | None = None
        self._heartbeat_thread: MooncakeHeartbeatThread | None = None
        self._kv_lease_duration = self.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", DEFAULT_KV_LEASE_DURATION
        )
        if type(self._kv_lease_duration) is not int or self._kv_lease_duration < 6:
            raise ValueError("Mooncake kv_lease_duration must be an integer of at least 6 seconds")

        logger.debug(
            "MooncakeHeartbeat event=config engine_id=%s kv_role=%s "
            "initial_lease_s=%d renewal_window_s=%d heartbeat_interval_s=%d",
            self.engine_id,
            self.kv_transfer_config.kv_role,
            self._kv_lease_duration,
            self._kv_lease_duration * 2 // 3,
            self._kv_lease_duration // 6,
        )

        if self.kv_transfer_config.is_kv_consumer:
            recving_ready_event = threading.Event()
            self._recving_thread = MooncakeSchedulerRecvingThread(recving_ready_event)
            self._recving_thread.start()
            recving_ready_event.wait()
            self._heartbeat_thread = MooncakeHeartbeatThread(self._kv_lease_duration // 6)
            self._heartbeat_thread.start()

    def _is_strict_partial_handoff(self) -> bool:
        return self._partial_kv_handoff is not None and self._partial_kv_handoff.strict_outbound

    def _is_kv_both_refiner(self) -> bool:
        kv_transfer_config = getattr(self, "kv_transfer_config", None)
        return bool(
            kv_transfer_config is not None and kv_transfer_config.is_kv_consumer and kv_transfer_config.is_kv_producer
        )

    def _has_bounded_prefix_replay_groups(self) -> bool:
        """Return whether rebuild groups declare a positive replay window with no Mamba groups."""
        descriptor = self._partial_kv_handoff
        if descriptor is None or not self.kv_cache_groups:
            return False
        if any(is_mamba_kv_group(group) for group in self.kv_cache_groups):
            return False
        if any(
            gid >= len(self.kv_cache_groups) or not is_bounded_replay_rebuild_group(self.kv_cache_groups[gid])
            for gid in descriptor.rebuild_group_ids
        ):
            return False
        return any(
            get_group_prefix_replay_tokens(self.kv_cache_groups[gid]) > 0 for gid in descriptor.rebuild_group_ids
        )

    def _can_accept_inbound_partial_handoff(self) -> bool:
        if self._partial_kv_handoff is None or not self._has_bounded_prefix_replay_groups():
            return False
        if self._is_strict_partial_handoff():
            return True
        return self._is_kv_both_refiner() and bool(getattr(self.vllm_config.cache_config, "swa_bounded_replay", False))

    @staticmethod
    def _has_remote_blocks(params: Mapping[str, Any] | None) -> bool:
        if params is None:
            return False
        blocks = params.get("remote_block_ids")
        return isinstance(blocks, Sequence) and not isinstance(blocks, (str, bytes)) and any(blocks)

    @staticmethod
    def _has_required_remote_routing(params: Mapping[str, Any]) -> bool:
        """Return whether all remote routing fields required to pull blocks are valid."""
        remote_engine_id = params.get("remote_engine_id")
        remote_host = params.get("remote_host")
        remote_port = params.get("remote_port")
        remote_request_id = params.get("remote_request_id")
        return (
            isinstance(remote_engine_id, str)
            and bool(remote_engine_id)
            and isinstance(remote_host, str)
            and bool(remote_host)
            and isinstance(remote_request_id, str)
            and bool(remote_request_id)
            and type(remote_port) is int
            and remote_port > 0
        )

    def _release_remote_request(self, params: dict[str, Any]) -> None:
        """Immediately release producer KV lease for a rejected inbound transfer."""
        remote_host = params.get("remote_host")
        remote_port = params.get("remote_port")
        remote_request_id = params.get("remote_request_id")
        if (
            self._recving_thread is not None
            and params.get("do_virtual") is not True
            and self._has_remote_blocks(params)
            and isinstance(remote_host, str)
            and bool(remote_host)
            and type(remote_port) is int
            and remote_port > 0
            and isinstance(remote_request_id, str)
            and bool(remote_request_id)
        ):
            self._recving_thread.add_request(remote_host, remote_port, remote_request_id)
        params["do_remote_prefill"] = False

    @staticmethod
    def _validate_transfer_mode_flags(params: Mapping[str, Any]) -> str | None:
        """Require boolean values for any supplied Mooncake transfer-mode control flags."""
        for flag in ("do_remote_prefill", "do_remote_decode", "do_virtual"):
            if flag in params and not isinstance(params[flag], bool):
                return f"Mooncake kv_transfer_params.{flag} must be a boolean, got {params[flag]!r}."
        return None

    def _validate_virtual_kv_params(self, prompt_len: int, params: Mapping[str, Any]) -> str | None:
        """Validate minimum required fields for genuine virtual receives."""
        remote_block_ids = params.get("remote_block_ids")
        if not isinstance(remote_block_ids, Sequence) or isinstance(remote_block_ids, (str, bytes)):
            return (
                "Mooncake virtual remote prefill requires sequence remote_block_ids, "
                f"got {type(remote_block_ids).__name__}."
            )
        need_truncate = bool(getattr(self, "need_truncate", False))
        expected_tokens = prompt_len - 1 if need_truncate and prompt_len > 1 else prompt_len
        if expected_tokens > 0 and not self._has_remote_blocks(params):
            return "Mooncake virtual remote prefill requires non-empty remote_block_ids."
        for field in ("remote_engine_id", "remote_host", "remote_request_id"):
            if not isinstance(params.get(field), str):
                return f"Mooncake virtual remote prefill requires string {field}."
        remote_port = params.get("remote_port")
        if type(remote_port) is not int or remote_port < 0:
            return f"Mooncake virtual remote prefill requires non-negative integer remote_port, got {remote_port!r}."
        remote_num_prompt_tokens = params.get("remote_num_prompt_tokens")
        if type(remote_num_prompt_tokens) is not int or remote_num_prompt_tokens < 0:
            return (
                "Mooncake virtual remote prefill requires non-negative integer remote_num_prompt_tokens, "
                f"got {remote_num_prompt_tokens!r}."
            )
        return None

    def _validate_remote_lease_duration_error(self, remote_duration: Any, host: str, port: int) -> str | None:
        """Return an error description if producer lease configuration is invalid or mismatched."""
        if type(remote_duration) is not int or remote_duration < 6:
            return (
                "Mooncake producer must provide remote_kv_lease_duration as an integer of at least 6 seconds; "
                f"got {remote_duration!r} from {host}:{port}. "
                "Upgrade P before D and preserve kv_transfer_params through the proxy."
            )
        if remote_duration != self._kv_lease_duration:
            return (
                "Mooncake kv_lease_duration mismatch: "
                f"P ({host}:{port})={remote_duration}s, "
                f"D={self._kv_lease_duration}s. Configure the same kv_lease_duration on P and D."
            )
        return None

    def _validate_full_kv_params(
        self, prompt_len: int, params: Mapping[str, Any], *, require_full_metadata: bool
    ) -> str | None:
        """Validate non-partial full-KV handoff metadata and global-block coverage."""
        if self._is_strict_partial_handoff():
            return "Strict partial-KV consumer requires partial-KV handoff parameters."
        if not require_full_metadata and "remote_block_ids" not in params:
            return None

        remote_block_ids = params.get("remote_block_ids")
        if not isinstance(remote_block_ids, Sequence) or isinstance(remote_block_ids, (str, bytes)):
            return f"Mooncake remote prefill requires sequence remote_block_ids, got {type(remote_block_ids).__name__}."

        need_truncate = bool(getattr(self, "need_truncate", False))
        expected_tokens = prompt_len - 1 if need_truncate and prompt_len > 1 else prompt_len
        required_tokens = (
            expected_tokens if need_truncate else (max(prompt_len - 1, 0) if prompt_len > 1 else prompt_len)
        )
        if not self._has_remote_blocks(params):
            if expected_tokens > 0:
                return "Mooncake remote prefill requires non-empty remote_block_ids when external tokens are expected."
            return None

        if not self._has_required_remote_routing(params):
            return (
                "Mooncake remote prefill with remote_block_ids requires valid "
                "remote_engine_id, remote_host, remote_port, and remote_request_id."
            )

        remote_num_prompt_tokens = params.get("remote_num_prompt_tokens")
        if type(remote_num_prompt_tokens) is not int or remote_num_prompt_tokens <= 0:
            return (
                "Mooncake remote prefill requires positive integer remote_num_prompt_tokens, "
                f"got {remote_num_prompt_tokens!r}."
            )
        if remote_num_prompt_tokens < required_tokens:
            return (
                f"Mooncake remote prefill remote_num_prompt_tokens ({remote_num_prompt_tokens}) "
                f"is shorter than required prompt tokens ({required_tokens})."
            )

        # Validate group-numbering-independent structure on the scheduler; producer
        # group ordering, page geometry, and group-specific cardinality/coverage
        # (global blocks, live SWA windows, circular state, Mamba) are enforced on
        # the worker after negotiating remote_metadata.
        for group_idx, group_blocks in enumerate(remote_block_ids):
            if not isinstance(group_blocks, Sequence) or isinstance(group_blocks, (str, bytes)):
                return (
                    f"Mooncake remote prefill remote_block_ids[{group_idx}] must be a sequence, "
                    f"got {type(group_blocks).__name__}."
                )
            for block_idx, block_id in enumerate(group_blocks):
                if type(block_id) is not int or block_id < 0:
                    return (
                        f"Mooncake remote prefill remote_block_ids[{group_idx}][{block_idx}] "
                        f"must be a non-negative integer, got {block_id!r}."
                    )
        return None

    def _validate_partial_kv_params(self, prompt_len: int, params: Mapping[str, Any]) -> str | None:
        """Validate partial-KV handoff prompt alignment, routing, and disjoint group tables."""
        if not self._can_accept_inbound_partial_handoff():
            return (
                "Mooncake consumer is not configured to accept partial-KV handoff requests "
                "(requires kv_both with bounded prefix replay or strict partial-KV consumer mode)."
            )

        descriptor = self._partial_kv_handoff
        assert descriptor is not None
        expected_prompt_len = prompt_len + (1 if params.get("_p_side_truncated") else 0)
        remote_num_prompt_tokens = params.get("remote_num_prompt_tokens")
        if type(remote_num_prompt_tokens) is not int or remote_num_prompt_tokens != expected_prompt_len:
            return (
                "Mooncake partial-KV handoff remote_num_prompt_tokens mismatch: "
                f"expected {expected_prompt_len}, got {remote_num_prompt_tokens!r}."
            )

        remote_num_cached_tokens = params.get("remote_num_cached_tokens")
        if (
            type(remote_num_cached_tokens) is not int
            or remote_num_cached_tokens < 0
            or remote_num_cached_tokens > remote_num_prompt_tokens
            or remote_num_cached_tokens % descriptor.block_size != 0
        ):
            return (
                "Mooncake partial-KV handoff remote_num_cached_tokens must be a block-aligned integer in "
                f"[0, {remote_num_prompt_tokens}] (block_size={descriptor.block_size}), "
                f"got {remote_num_cached_tokens!r}."
            )

        remote_block_ids = params.get("remote_block_ids")
        if not isinstance(remote_block_ids, Sequence) or isinstance(remote_block_ids, (str, bytes)):
            return (
                "Mooncake partial-KV handoff requires sequence remote_block_ids, "
                f"got {type(remote_block_ids).__name__}."
            )

        if remote_num_cached_tokens > 0:
            if not self._has_required_remote_routing(params):
                return (
                    "Mooncake partial-KV handoff requires valid remote_engine_id, "
                    "remote_host, remote_port, and remote_request_id."
                )
            for gid in descriptor.transferable_group_ids:
                required_blocks = cdiv(remote_num_cached_tokens, self.group_block_size[gid])
                if (
                    gid >= len(remote_block_ids)
                    or not isinstance(remote_block_ids[gid], Sequence)
                    or isinstance(remote_block_ids[gid], (str, bytes))
                    or len(remote_block_ids[gid]) < required_blocks
                ):
                    return (
                        f"Mooncake partial-KV handoff missing transferable group {gid} blocks "
                        f"(need >= {required_blocks} for {remote_num_cached_tokens} cached tokens)."
                    )
                for block_idx, block_id in enumerate(remote_block_ids[gid][:required_blocks]):
                    if type(block_id) is not int or block_id <= 0:
                        return (
                            f"Mooncake partial-KV handoff remote_block_ids[{gid}][{block_idx}] "
                            f"must be a positive integer, got {block_id!r}."
                        )
            for gid in descriptor.rebuild_group_ids:
                if gid < len(remote_block_ids) and remote_block_ids[gid]:
                    return (
                        f"Mooncake partial-KV handoff unexpectedly populated rebuild group {gid}; "
                        "transferable and rebuild groups must stay disjoint."
                    )
        return None

    def _validate_inbound_kv_params(
        self,
        prompt_len: int,
        params: Mapping[str, Any],
        *,
        validate_lease: bool = True,
        require_full_metadata: bool = False,
    ) -> str | None:
        """Validate inbound remote-prefill parameters without raising.

        Returns an error description when the transfer parameters are invalid or
        unsupported, or ``None`` when valid.
        """
        flag_error = self._validate_transfer_mode_flags(params)
        if flag_error is not None:
            return flag_error
        if params.get("do_virtual") is True:
            return self._validate_virtual_kv_params(prompt_len, params)
        if is_partial_kv_handoff_params(params):
            error = self._validate_partial_kv_params(prompt_len, params)
        else:
            error = self._validate_full_kv_params(prompt_len, params, require_full_metadata=require_full_metadata)
        if error is not None:
            return error
        if (
            validate_lease
            and getattr(self, "_heartbeat_thread", None) is not None
            and self._has_remote_blocks(params)
            and self._has_required_remote_routing(params)
        ):
            return self._validate_remote_lease_duration_error(
                params.get("remote_kv_lease_duration"),
                params["remote_host"],
                params["remote_port"],
            )
        return None

    def validate_inbound_request(self, request: Any) -> None:
        """Validate inbound transfer params during EngineCore request preprocessing.

        Raises ``VLLMValidationError`` so ``EngineCoreProc`` rejects malformed
        requests cleanly (HTTP 400) while releasing producer leases.
        """
        sampling_params = getattr(request, "sampling_params", None)
        extra_args = getattr(sampling_params, "extra_args", None) if sampling_params is not None else None
        params = (
            extra_args.get("kv_transfer_params")
            if isinstance(extra_args, Mapping)
            else getattr(request, "kv_transfer_params", None)
        )
        if not isinstance(params, Mapping):
            return
        flag_error = self._validate_transfer_mode_flags(params)
        if flag_error is not None:
            if isinstance(params, dict):
                self._release_remote_request(params)
            raise VLLMValidationError(flag_error, parameter="kv_transfer_params")
        kv_transfer_config = getattr(self, "kv_transfer_config", None)
        if (
            params.get("do_remote_decode") is True
            and kv_transfer_config is not None
            and not kv_transfer_config.is_kv_producer
        ):
            if isinstance(params, dict):
                if params.get("do_remote_prefill") is True:
                    self._release_remote_request(params)
                params["do_remote_decode"] = False
            raise VLLMValidationError(
                "Mooncake kv_transfer_params.do_remote_decode=True is not supported on a kv_consumer-only node.",
                parameter="kv_transfer_params",
            )
        if (
            params.get("do_remote_prefill") is True
            and kv_transfer_config is not None
            and not kv_transfer_config.is_kv_consumer
        ):
            if isinstance(params, dict):
                params["do_remote_prefill"] = False
            raise VLLMValidationError(
                "Mooncake kv_transfer_params.do_remote_prefill=True is not supported on a kv_producer-only node.",
                parameter="kv_transfer_params",
            )
        if params.get("do_remote_prefill") is not True:
            return
        prompt_token_ids = getattr(request, "prompt_token_ids", None)
        prompt_len = (
            len(prompt_token_ids)
            if prompt_token_ids is not None
            else int(getattr(request, "num_prompt_tokens", 0) or 0)
        )
        if params.get("do_virtual") is True:
            virtual_error = self._validate_virtual_kv_params(prompt_len, params)
            if virtual_error is not None:
                if isinstance(params, dict):
                    params["do_remote_prefill"] = False
                raise VLLMValidationError(virtual_error, parameter="kv_transfer_params")
            return
        error = self._validate_inbound_kv_params(
            prompt_len,
            params,
            validate_lease=True,
            require_full_metadata=True,
        )
        if error is not None:
            if isinstance(params, dict):
                self._release_remote_request(params)
            raise VLLMValidationError(error, parameter="kv_transfer_params")

    def on_new_request(self, request: "Request") -> None:
        """Track remote KV leases from scheduler admission until receive completion."""
        params = request.kv_transfer_params
        if params is not None:
            flag_error = self._validate_transfer_mode_flags(params)
            if flag_error is not None:
                logger.warning(
                    "Rejecting inbound Mooncake request %s with malformed transfer flags: %s",
                    request.request_id,
                    flag_error,
                )
                self._release_remote_request(params)
                return

        is_virtual = bool(params is not None and params.get("do_virtual") is True)
        is_inbound_nonvirtual = bool(params is not None and params.get("do_remote_prefill") is True and not is_virtual)
        is_partial_inbound = is_inbound_nonvirtual and is_partial_kv_handoff_params(params)

        if params is not None and params.get("do_remote_prefill") is True and is_virtual:
            virtual_error = self._validate_virtual_kv_params(request.num_prompt_tokens, params)
            if virtual_error is not None:
                logger.warning(
                    "Rejecting malformed virtual Mooncake remote prefill for request %s: %s",
                    request.request_id,
                    virtual_error,
                )
                params["do_remote_prefill"] = False
                return

        if is_inbound_nonvirtual:
            assert params is not None
            # EngineCore preprocessing (both direct and MultiConnector-composed)
            # validates full and partial leases via validate_inbound_request().
            # Direct scheduler callers retain the existing fail-fast ValueError
            # contract for non-partial lease checks below, while partial handoffs
            # fall back cleanly here.
            error = self._validate_inbound_kv_params(
                request.num_prompt_tokens,
                params,
                validate_lease=is_partial_inbound,
            )
            if error is not None:
                logger.warning(
                    "Rejecting inbound Mooncake remote prefill for request %s; "
                    "releasing producer lease and falling back to local prefill: %s",
                    request.request_id,
                    error,
                )
                self._release_remote_request(params)
                return
            if (
                is_partial_inbound
                and self._is_kv_both_refiner()
                and not params.get("do_remote_decode")
                and getattr(request, "max_tokens", None) == 1
            ):
                # A 1-token kv_both refiner step receiving a valid partial-KV
                # handoff from P1 (which emits do_remote_decode=False) promotes
                # outbound handoff so proxies can forward P1's payload unchanged,
                # while multi-token terminal RD requests decode locally.
                params["do_remote_decode"] = True

        if self._is_strict_partial_handoff() and params is not None and params.get("do_remote_decode"):
            # Strict partial-KV producers run zero-output global-KV prefill across the full prompt
            # without dropping the final prompt token for D-side decode replay.
            params["cache_only"] = True
        else:
            super().on_new_request(request)

        if (
            self._heartbeat_thread is not None
            and is_inbound_nonvirtual
            and params is not None
            and self._has_remote_blocks(params)
            and self._has_required_remote_routing(params)
        ):
            endpoint = (params["remote_host"], params["remote_port"])
            remote_duration = params.get("remote_kv_lease_duration")
            producer_config = (params["remote_engine_id"], remote_duration)
            # Reuse successful validation while this P's instance and lease
            # configuration stay unchanged. Checking the advertised duration
            # also covers restarts that reuse an explicitly configured engine ID.
            if type(remote_duration) is not int or self._validated_producer_leases.get(endpoint) != producer_config:
                self._validate_remote_lease_duration(remote_duration, *endpoint)
                self._validated_producer_leases[endpoint] = producer_config
            self._heartbeat_thread.add_request(
                request.request_id, params["remote_host"], params["remote_port"], params["remote_request_id"]
            )

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int | None, bool]:
        """Return remote prompt tokens, aligning partial-KV hits to transferable blocks."""
        params = request.kv_transfer_params
        if params is None or params.get("do_remote_prefill") is not True:
            return 0, False

        error = self._validate_inbound_kv_params(
            request.num_prompt_tokens,
            params,
            validate_lease=True,
        )
        if error is not None:
            logger.warning(
                "Skipping inbound Mooncake remote prefill for request %s; "
                "releasing producer lease and recomputing locally: %s",
                request.request_id,
                error,
            )
            self._release_remote_request(params)
            return 0, False

        if is_partial_kv_handoff_params(params):
            descriptor = self._partial_kv_handoff
            if descriptor is None or not self._can_accept_inbound_partial_handoff():
                self._release_remote_request(params)
                return 0, False
            remote_cached = params.get("remote_num_cached_tokens")
            if type(remote_cached) is not int or remote_cached < 0:
                self._release_remote_request(params)
                return 0, False
            available = descriptor.align_tokens(min(remote_cached, request.num_prompt_tokens))
            params["num_computed_tokens"] = num_computed_tokens
            count = max(available - num_computed_tokens, 0)
            if count > 0:
                return count, True
            return 0, False

        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def _validate_remote_lease_duration(self, remote_duration: Any, host: str, port: int) -> None:
        """Validate a new producer configuration before any heartbeat or READ."""
        error = self._validate_remote_lease_duration_error(remote_duration, host, port)
        if error is not None:
            raise ValueError(error)

    def shutdown(self) -> None:
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.shutdown()
        if self._sending_thread is not None:
            self._sending_thread.shutdown()
        if self._recving_thread is not None:
            self._recving_thread.shutdown()
        self._reqs_need_recv.clear()
        self._reqs_need_send.clear()
        self._reqs_in_batch.clear()
        self._reqs_recv_info.clear()
        self._validated_producer_leases.clear()

    def set_xfer_handshake_metadata_from_workers(
        self,
        metadata: Mapping[int | tuple[int, ...], KVConnectorHandshakeMetadata],
    ) -> None:
        if not self.kv_transfer_config.is_kv_producer or not metadata:
            return
        if self._sending_thread is not None:
            self._sending_thread.update_metadata(metadata)
            return

        ready_event = threading.Event()
        self._sending_thread = MooncakeSchedulerSendingThread(
            self.side_channel_host,
            self.side_channel_port,
            self.engine_id,
            metadata,
            self.tp_size,
            self.pp_size,
            self.pcp_size,
            self.dcp_size,
            self.ascend_config.kvpp_config.size > 1,
            ready_event,
            kv_lease_duration=self._kv_lease_duration,
        )
        self._sending_thread.start()
        if not ready_event.wait(timeout=10):
            raise RuntimeError("Timed out starting Mooncake scheduler sending thread")
        if not self._sending_thread.is_alive():
            raise RuntimeError("Mooncake scheduler sending thread failed to start")

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        self._log_mamba_request_allocation(request.request_id, blocks)
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if params is not None and (params.get("do_remote_prefill", False) or params.get("do_remote_decode", False)):
            self._reqs_in_batch.add(request.request_id)

        if params is None or not params.get("do_remote_prefill"):
            return

        if self._has_remote_blocks(params):
            is_virtual = params.get("do_virtual") is True
            required_fields = ("remote_engine_id", "remote_host", "remote_port", "remote_request_id")
            has_routing = (
                all(field in params for field in required_fields)
                if is_virtual
                else self._has_required_remote_routing(params)
            )
            if has_routing:
                remote = (
                    params["remote_host"],
                    params["remote_port"],
                    params["remote_request_id"],
                )
                if num_external_tokens > 0:
                    self._reqs_need_recv[request.request_id] = (
                        request,
                        blocks.get_unhashed_block_ids_all_groups(),
                        blocks.get_block_ids(),
                        num_external_tokens,
                    )
                    if not is_virtual:
                        self._reqs_recv_info[request.request_id] = remote
                elif not is_virtual:
                    if self._recving_thread is None:
                        raise RuntimeError("Producer Mooncake scheduler cannot acknowledge a receive request")
                    self._recving_thread.add_request(*remote)
                    if self._heartbeat_thread is not None:
                        self._heartbeat_thread.remove_request(request.request_id)
            else:
                logger.warning("Got invalid KVTransferParams. params=%s.", params)
        else:
            assert num_external_tokens == 0

        # Only trigger one transfer for a request.
        params["do_remote_prefill"] = False

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        for (
            req_id,
            (req, block_ids, full_block_ids, num_external_tokens),
        ) in self._reqs_need_recv.items():
            assert req.kv_transfer_params is not None
            meta.add_new_req(
                request_id=req_id,
                local_block_ids=block_ids,
                local_full_block_ids=full_block_ids,
                local_num_prompt_tokens=req.num_prompt_tokens,
                num_external_tokens=num_external_tokens,
                kv_transfer_params=req.kv_transfer_params,
            )

        self._reqs_need_recv.clear()
        meta.reqs_in_batch = self._reqs_in_batch
        self._reqs_in_batch = set()
        return meta

    def _get_partial_transfer_block_ids(self, block_ids: BlockIds, cached_tokens: int) -> BlockIds:
        """Return transferable-group-only block IDs clipped to ``cached_tokens``."""
        descriptor = self._partial_kv_handoff
        assert descriptor is not None
        assert len(block_ids) == len(self.group_block_size), "Number of KV cache groups must match"
        transferable = frozenset(descriptor.transferable_group_ids)
        partial_blocks: list[list[int]] = []
        for group_id, (blocks, block_size) in enumerate(zip(block_ids, self.group_block_size)):
            if group_id not in transferable or cached_tokens <= 0:
                partial_blocks.append([])
                continue
            num_blocks = cached_tokens // block_size
            partial_blocks.append(list(blocks[: min(len(blocks), num_blocks)]))
        return tuple(partial_blocks)

    def _pin_producer_blocks(self, request_id: str, computed_block_ids: BlockIds) -> bool:
        """Delay-free producer blocks and register the request with the sending thread."""
        num_computed_blocks = sum(len(group_block_ids) for group_block_ids in computed_block_ids)
        if num_computed_blocks <= 0:
            return False
        logger.info("Delaying free of %d blocks for request %s", num_computed_blocks, request_id)
        self._reqs_need_send[request_id] = time.monotonic()
        if self._sending_thread is None:
            raise RuntimeError("Mooncake scheduler metadata has not been initialized")
        self._sending_thread.add_delayed_request(request_id)
        return True

    def _finish_strict_partial_producer(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Expose transferable global KV blocks for a 0-output global-KV prefill producer."""
        prompt_len = len(request.prompt_token_ids or ())
        if (
            request.status != RequestStatus.FINISHED_STOPPED
            or request.output_token_ids
            or request.num_computed_tokens < prompt_len
        ):
            return False, None

        descriptor = self._partial_kv_handoff
        assert descriptor is not None
        cached_tokens = descriptor.align_tokens(prompt_len)
        computed_block_ids = self._get_partial_transfer_block_ids(block_ids, cached_tokens)
        delay_free_blocks = self._pin_producer_blocks(request.request_id, computed_block_ids)
        return delay_free_blocks, {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "cache_only": True,
            "remote_block_ids": computed_block_ids,
            "remote_num_prompt_tokens": prompt_len,
            "remote_num_cached_tokens": cached_tokens,
            "remote_engine_id": self.engine_id,
            "remote_request_id": request.request_id,
            "remote_host": self.side_channel_host,
            "remote_port": self.side_channel_port,
            "remote_kv_lease_duration": self._kv_lease_duration,
        }

    def request_finished(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Release unstarted consumer transfers or expose completed producer blocks."""
        params = request.kv_transfer_params
        if params is not None and params.get("do_virtual") is True and self.kv_transfer_config.is_kv_consumer:
            # Health probes never own remote KV blocks or a producer lease.
            self._reqs_need_recv.pop(request.request_id, None)
            self._reqs_recv_info.pop(request.request_id, None)
            self._reqs_in_batch.discard(request.request_id)
            params["do_remote_prefill"] = False
            return False, None
        # Keep renewing in-flight READs even after client cancellation. Their
        # workers must finish before P can release the source blocks.
        if self._heartbeat_thread is not None and request.request_id not in self._reqs_recv_info:
            # The unallocated remote-prefill path below owns the DONE notification.
            self._heartbeat_thread.remove_request(request.request_id)
        logger.debug(
            "MooncakeConnector request_finished: request_status=%s, kv_transfer_params=%s",
            request.status,
            params,
        )

        if params is not None and params.get("do_remote_prefill"):
            # Allocation clears this flag before starting a READ. A rejected
            # or cancelled request that still has it never started receiving,
            # so notify P directly instead of leaving its blocks pinned.
            if self._has_remote_blocks(params):
                required_remote_fields = ("remote_host", "remote_port", "remote_request_id")
                if all(field in params for field in required_remote_fields):
                    if self._recving_thread is None:
                        raise RuntimeError("Producer Mooncake scheduler cannot acknowledge a receive request")
                    self._recving_thread.add_request(
                        params["remote_host"], params["remote_port"], params["remote_request_id"]
                    )
                else:
                    logger.warning("Got invalid KVTransferParams. params=%s.", params)
            # Make repeated finish callbacks harmless, including zero-block
            # requests. Transfers already handed to workers use their normal
            # aggregated receive-completion notification instead.
            params["do_remote_prefill"] = False
            return False, None

        kv_transfer_config = getattr(self, "kv_transfer_config", None)
        if (
            params is None
            or not params.get("do_remote_decode")
            or (kv_transfer_config is not None and not kv_transfer_config.is_kv_producer)
        ):
            return False, None

        if self._is_strict_partial_handoff():
            return self._finish_strict_partial_producer(request, block_ids)

        # On a kv_both refiner handling a 1-token intermediate prefill step from P1,
        # upstream check_stop() checks EOS/stop tokens before max_tokens=1 and sets
        # FINISHED_STOPPED; still publish the full-KV handoff for D to complete decoding.
        allow_refiner_stopped = (
            self._is_kv_both_refiner()
            and is_partial_kv_handoff_params(params)
            and request.status == RequestStatus.FINISHED_STOPPED
            and len(request.output_token_ids) == 1
            and getattr(request, "max_tokens", None) == 1
        )
        if (
            (request.status != RequestStatus.FINISHED_LENGTH_CAPPED and not allow_refiner_stopped)
            or not request.output_token_ids
            or request.request_id in self._reqs_recv_info
        ):
            return False, None

        prompt_token_ids = request.prompt_token_ids or []
        prompt_len = len(prompt_token_ids)
        computed_block_ids = self._get_transfer_block_ids(block_ids, prompt_len)
        delay_free_blocks = self._pin_producer_blocks(request.request_id, computed_block_ids)

        handoff: dict[str, Any] = {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_block_ids": computed_block_ids,
            "remote_num_prompt_tokens": prompt_len,
            "remote_engine_id": self.engine_id,
            "remote_request_id": request.request_id,
            "remote_host": self.side_channel_host,
            "remote_port": self.side_channel_port,
            "remote_kv_lease_duration": self._kv_lease_duration,
            "last_token_id": request.output_token_ids[-1],
        }
        if self._is_kv_both_refiner() or is_partial_kv_handoff_params(params):
            clear_partial_kv_handoff_params(handoff, params)
        return delay_free_blocks, handoff

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> None:
        # D side: this output has already aggregated completion from all
        # workers. Send one scheduler-to-scheduler ACK for the request.
        for req_id in connector_output.finished_recving or ():
            if self._heartbeat_thread is not None:
                self._heartbeat_thread.remove_request(req_id)
            remote = self._reqs_recv_info.pop(req_id, None)
            if remote is not None:
                if self._recving_thread is None:
                    raise RuntimeError("Producer Mooncake scheduler received a receive-completion event")
                self._recving_thread.add_request(*remote)
                if req_id in connector_output.failed_recving:
                    logger.error(
                        "Mooncake D receive failed after worker aggregation: request_id=%s, "
                        "remote_request_id=%s, producer=%s:%s, failure_policy=%s; producer release notification queued",
                        req_id,
                        remote[2],
                        remote[0],
                        remote[1],
                        self.kv_transfer_config.kv_load_failure_policy,
                    )

        # P side: feed scheduler-received ACKs into vLLM's standard delayed
        # free path. Scheduler._update_from_kv_xfer_finished reads this same
        # KVConnectorOutput immediately after this hook returns.
        finished_sending = (
            self._sending_thread.get_and_clear_finished_requests() if self._sending_thread is not None else set()
        )
        if finished_sending:
            for req_id in finished_sending:
                self._reqs_need_send.pop(req_id, None)
            if connector_output.finished_sending is None:
                connector_output.finished_sending = finished_sending
            else:
                connector_output.finished_sending.update(finished_sending)


__all__ = [
    "MooncakePullConnectorScheduler",
    "MooncakeSchedulerRecvingThread",
    "MooncakeSchedulerSendingThread",
]
