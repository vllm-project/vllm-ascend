# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Layerwise Push: proxy-provided destinations, P WRITE pool and D DONE listener."""

import queue
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass, field
from functools import cached_property, partial
from typing import Any

import msgspec
import numpy as np
import numpy.typing as npt
import torch
from cachetools import LRUCache
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import make_zmq_path, make_zmq_socket
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec, MLAAttentionSpec
from zmq.constants import SocketOption, SocketType
from zmq.error import Again, ZMQError
from zmq.sugar.context import Context

from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakeTransferMetadataGroups,
    PushSendReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    REMOTE_ENGINE_CACHE_MAX_SIZE,
    SizedDict,
    align_swa_blocks,
    coalesce_adjacent_page_components,
    ensure_zmq_recv,
    ensure_zmq_send,
    get_spec_dcp_rank,
    get_spec_dcp_size,
    worker_rank_to_dcp_rank,
    zmq_ctx,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    _resolve_batch_arrays_fn,
    batch_transfer_sync_write,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    as_uint64_transfer_array,
    validate_uint64_transfer_columns,
)

# Rank tuples are (PP, PCP, TP), matching scheduler handshake keys.
WorkerRank = tuple[int, int, int]
TransferPartition = tuple[int, int, int]

_DONE_MAX_WORKERS = 4
_DONE_EXECUTOR_IDLE_TIMEOUT = 60.0


@dataclass
class _ReceiveState:
    request_id: str
    start_time: float
    expected_ranks: set[WorkerRank] = field(default_factory=set)
    finished_ranks: set[WorkerRank] = field(default_factory=set)
    failed: bool = False
    retained_window_start: int | None = None


class MooncakeDecodeListenerThread(threading.Thread):
    """Listen for P worker DONE messages on D; acknowledge and queue results."""

    def __init__(self, worker: "MooncakePushConnectorWorker") -> None:
        super().__init__(daemon=True, name="MooncakeDecodeListenerThread")
        self.stop_event = worker._stop_event
        self.ready_event = threading.Event()
        self.error: Exception | None = None
        self.engine_id = worker.engine_id
        self.rank = [worker.pp_rank, worker.pcp_rank, worker.tp_rank]
        self.address = make_zmq_path("tcp", worker.side_channel_host, worker.handshake_port)
        self.result_queue = worker._result_queue

    def start(self) -> None:
        super().start()
        if not self.ready_event.wait(timeout=10):
            self.shutdown()
            raise TimeoutError(f"Timed out starting {self.name}")
        if self.error is not None:
            self.shutdown()
            raise RuntimeError(f"{self.name} failed to start") from self.error

    def shutdown(self) -> None:
        self.stop_event.set()
        if self.ident is not None:
            self.join()

    def run(self) -> None:
        try:
            with zmq_ctx(SocketType.ROUTER, self.address) as sock:
                sock.setsockopt(SocketOption.RCVTIMEO, 100)
                sock.setsockopt(SocketOption.SNDTIMEO, 1000)
                self.address = sock.getsockopt(SocketOption.LAST_ENDPOINT).decode()
                self.ready_event.set()
                while not self.stop_event.is_set():
                    try:
                        frames = sock.recv_multipart()
                    except Again:
                        continue
                    if self.stop_event.is_set():
                        return
                    self._handle_done_message(sock, frames)
        except Exception as exc:
            self.error = exc
            logger.exception("%s failed", self.name)
        finally:
            self.ready_event.set()

    def _handle_done_message(self, sock: Any, frames: list[bytes]) -> None:
        identity, *payload = frames
        # Support REQ (empty delimiter) and DEALER callbacks.
        delimiter = [b""] if payload and payload[0] == b"" else []
        if delimiter:
            payload = payload[1:]
        completions: list[dict[str, Any]] = []
        try:
            if len(payload) != 1:
                raise ValueError("Expected one completion payload")
            completions, reply = self._decode_completions(payload[0])
        except Exception as exc:
            # Isolate malformed network messages, including decoder errors
            # such as RecursionError, from the shared listener's lifetime.
            logger.warning("Failed to parse Mooncake DONE message: %s", exc)
            reply = {"kind": "error", "error": str(exc)}
        try:
            sock.send_multipart([identity, *delimiter, msgspec.msgpack.encode(reply)])
        except ZMQError:
            logger.exception("Failed to acknowledge Push completion")
            for completion in completions:
                # Preserve request failure while waiting for the other sources.
                completion["status"] = "error"
        if len(completions) == 1:
            completion = completions[0]
            self.result_queue.put(("done", completion["request_id"], completion))
        elif completions:
            self.result_queue.put(("done_batch", "", completions))

    def _decode_completions(self, payload: bytes) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        message = msgspec.msgpack.decode(payload)
        if not isinstance(message, dict) or message.get("kind") not in ("done", "done_batch"):
            raise ValueError("Expected DONE or DONE_BATCH")
        if message.get("consumer_engine_id") != self.engine_id or message.get("consumer_rank") != self.rank:
            raise ValueError("DONE belongs to another consumer")
        rank = message.get("producer_rank")
        if not isinstance(rank, list) or len(rank) != 3 or any(type(v) is not int or v < 0 for v in rank):
            raise ValueError("Invalid producer rank")
        sizes = message.get("producer_sizes")
        if (
            not isinstance(sizes, list)
            or len(sizes) != 3
            or any(type(size) is not int or size <= 0 for size in sizes)
            or any(value >= size for value, size in zip(rank, sizes))
        ):
            raise ValueError("Invalid producer topology")
        if not isinstance(message.get("producer_engine_id"), str) or not message["producer_engine_id"]:
            raise ValueError("Missing completion identity: producer_engine_id")
        batched = message["kind"] == "done_batch"
        entries = message.pop("requests", None) if batched else [message]
        if not isinstance(entries, list) or not entries:
            raise ValueError("DONE requires at least one completion")
        completions = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("request_id"), str) or not entry["request_id"]:
                raise ValueError("Missing completion identity: request_id")
            if entry.get("status") not in ("ok", "error"):
                raise ValueError("DONE requires a transfer status")
            # Only request fields may vary; the validated source/target is shared.
            completion = dict(message, request_id=entry["request_id"], status=entry["status"])
            if "retained_window_start" in entry:
                completion["retained_window_start"] = entry["retained_window_start"]
            if "error" in entry:
                completion["error"] = entry["error"]
            completions.append(completion)
        if batched:
            return completions, {"kind": "done_batch_ack", "request_ids": [c["request_id"] for c in completions]}
        return completions, {"kind": "done_ack", "request_id": completions[0]["request_id"]}


@dataclass(frozen=True)
class LayerTransferRequest:
    """Block IDs and token progress for one layer/destination WRITE."""

    request_id: str
    local_block_ids: np.ndarray
    remote_block_ids: np.ndarray
    start_token: int
    end_token: int
    byte_range_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def get_byte_ranges(
        self, local_stride: int, remote_stride: int, length: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reuse relative byte offsets and lengths across layers with matching strides."""
        key = (local_stride, remote_stride, length)
        cached = self.byte_range_cache.get(key)
        if cached is not None:
            return cached
        local_ids, remote_ids = self.local_block_ids, self.remote_block_ids
        counts = None
        # Coalesce only full, unpadded blocks contiguous on both peers.
        if local_ids.size > 1 and local_stride == remote_stride == length:
            breaks = np.flatnonzero((np.diff(local_ids) != 1) | (np.diff(remote_ids) != 1)) + 1
            starts = np.concatenate(([0], breaks))
            counts = np.diff(np.concatenate((starts, [local_ids.size])))
            local_ids, remote_ids = local_ids[starts], remote_ids[starts]
        ranges = (
            local_ids * np.uint64(local_stride),
            remote_ids * np.uint64(remote_stride),
            np.full(local_ids.size, length, dtype=np.uint64) if counts is None else counts.astype(np.uint64) * length,
        )
        for array in ranges:
            array.flags.writeable = False
        # Concurrent senders may compute the same entry; publish only complete,
        # read-only arrays and reuse the first result without locking computation.
        return self.byte_range_cache.setdefault(key, ranges)


@dataclass(frozen=True)
class LayerTransferBatch:
    """One layer/destination WRITE batch; snapshots outlive the model step."""

    layer_name: str
    remote_rank: WorkerRank
    remote_metadata: MooncakeTransferMetadataGroups
    requests: tuple[LayerTransferRequest, ...]
    event: Any
    partition: TransferPartition


@dataclass
class RemoteReqInfo:
    transfer_params: dict[str, Any]
    metadata_future: Future | None  # Aborts before dispatch need only DONE routing.
    required_layers: Mapping[str, TransferPartition] | None = None
    sent_tokens: dict[str, int] = field(default_factory=dict)
    pending_layers: set[str] = field(default_factory=set)
    completion: Future | None = None
    # Latest mapping per (local spec, remote group, P/D scales, effective D DCP size).
    # Local spec indices are unique across groups; this destination fixes the peer/rank.
    block_mapping_cache: dict[tuple[int, int, int, int, int], LayerTransferRequest] = field(default_factory=dict)


@dataclass
class SendReqInfo:
    local_request_id: str
    metadata: PushSendReqMeta | None = None
    start_time: float = field(default_factory=time.monotonic)
    # Available end token and device fence for each persistent cache layer.
    available_layers: dict[str, tuple[int, Any]] = field(default_factory=dict)
    # Ordered worklist: new readiness, delayed metadata, or an earlier WRITE.
    layers_to_send: dict[str, None] = field(default_factory=dict)
    destinations: dict[WorkerRank, RemoteReqInfo] = field(default_factory=dict)
    expected_ranks: set[WorkerRank] | None = None
    consumer_engine_id: str | None = None
    inference_finished: bool = False
    report_finished_sending: bool = True
    error: str | None = None
    done_executor_address: str | None = None


@dataclass
class _DoneExecutor:
    executor: ThreadPoolExecutor
    idle_since: float | None = None


class MooncakePushConnectorWorker(MooncakeBaseConnectorWorker):
    """Coordinate P layer batches and D completion accounting."""

    delay_free = True
    is_push_worker = True

    def __init__(self, vllm_config, engine_id, kv_cache_config) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._stop_event = threading.Event()
        self._result_queue: queue.SimpleQueue = queue.SimpleQueue()
        self._reqs_recv_state: dict[str, _ReceiveState] = {}
        self._finished_requests: SizedDict = SizedDict(max_size=16000)
        self._decode_listener_thread: MooncakeDecodeListenerThread | None = None
        self._pending_completions: SizedDict = SizedDict(max_size=16000)
        self._reqs_send_state: dict[str, SendReqInfo] = {}
        self._prefilling_request_ids: tuple[str, ...] = ()
        self._pending_sends: list[tuple[LayerTransferBatch, Future]] = []
        self._sending_futures: dict[str, list[Future]] = {}
        # Rotating cache entry name -> stage-local layer index.
        self._shared_layer_indices: dict[str, int] = {}
        layout = get_layerwise_reuse_layout(kv_cache_config) if self.kv_transfer_config.is_kv_producer else None
        if layout is not None:
            stage_indices = {layer: index for index, layer in enumerate(layout.layers)}
            self._shared_layer_indices = {
                name: stage_indices[layout.cache_layer_indices[name]] for name in layout.reused_cache_names
            }
        self._remote_metadata: LRUCache[tuple[str, str], Future] = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
        self._transfer_partition_cache: LRUCache[
            str, tuple[MooncakeTransferMetadataGroups, dict[WorkerRank, dict[str, TransferPartition]]]
        ] = LRUCache(maxsize=self._remote_metadata.maxsize)
        self._sender_executor: ThreadPoolExecutor | None = None
        self._done_lock = threading.Lock()
        self._done_executors: dict[str, _DoneExecutor] = {}
        self._pending_done_completions: set[Future[bool]] = set()
        self._zmq_context: Context | None = None

    @property
    def supports_layerwise_buffer_reuse(self) -> bool:
        return bool(self._shared_layer_indices)

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor | list[torch.Tensor]"]) -> None:
        super().register_kv_caches(kv_caches)
        self._transfer_partition_cache.clear()
        self.__dict__.pop("_supports_write_arrays", None)
        if self.kv_transfer_config.is_kv_producer:
            self._device = torch.npu.current_device()
            self._layer_indices = {name: i for i, name in enumerate(self.transfer_metadata.layer_names)}
            model_type = self.vllm_config.model_config.hf_text_config.model_type
            num_attn_module = 2 if model_type in ("longcat_flash", "longcat_flash_ngram") else 1
            self._layer_index_by_name: dict[str, tuple[str, int]] = {}
            for name in self._layer_indices:
                layer_index = extract_layer_index(name, num_attn_module)
                parts = name.split(".")
                namespace = ".".join(parts[: next(i for i, part in enumerate(parts) if part.isdecimal())])
                # Target and draft layers can reuse layer numbers, but not KV readiness.
                self._layer_index_by_name[name] = (namespace, layer_index)
            self._layer_names_by_index: dict[tuple[str, int], list[str]] = {}
            for name, layer_index in self._layer_index_by_name.items():
                self._layer_names_by_index.setdefault(layer_index, []).append(name)
            self._register_composite_layer_aliases()
            # Layer numbers do not establish execution order across models.
            # Multiple namespaces finalize at wait_for_save after draft execution.
            namespaces = {namespace for namespace, _ in self._layer_names_by_index}
            self._last_layer_index = max(self._layer_names_by_index) if len(namespaces) == 1 else None
            # Shared Mamba address calculation uses the same registered descriptors as Pull.
            for name in ("layer_names", "kv_caches_base_addr", "block_shapes", "block_strides", "block_lens"):
                setattr(self, name, getattr(self.transfer_metadata, name))
            self._zmq_context = Context()
            self._sender_executor = ThreadPoolExecutor(
                max_workers=self._get_transfer_max_workers(self.vllm_config, default=64),
                initializer=torch.npu.set_device,
                initargs=(self._device,),
                thread_name_prefix="MooncakePushSending",
            )
            return
        self._decode_listener_thread = MooncakeDecodeListenerThread(self)
        try:
            self._decode_listener_thread.start()
        except Exception:
            self.shutdown()
            raise

    def _register_composite_layer_aliases(self) -> None:
        """Map model-ready boundaries to this worker's registered cache owners."""
        context = self.vllm_config.compilation_config.static_forward_context
        for alias, layer in context.items():
            cache_names = getattr(layer, "kv_transfer_cache_names", None)
            if cache_names is not None:
                self._layer_index_by_name[alias] = self._layer_index_by_name[cache_names[0]]

    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        if self.kv_transfer_config.is_kv_producer:
            prefix_event = None
            for local_request_id, request in metadata.push_send_requests.items():
                state = self._reqs_send_state.get(request.request_id)
                if state is None:
                    state = self._reqs_send_state[request.request_id] = SendReqInfo(local_request_id)
                elif state.metadata is not None and state.metadata.num_prompt_tokens != request.num_prompt_tokens:
                    # The final-chunk decision for already available KV may have changed.
                    state.layers_to_send.update(dict.fromkeys(state.available_layers))
                state.metadata = request
                for destination in state.destinations.values():
                    destination.block_mapping_cache.clear()
                if not state.destinations:
                    self._prepare_destinations(state, request)
                # External hits and offloaded prefixes become ready during forward.
                if (
                    not self._shared_layer_indices
                    and not request.num_external_tokens
                    and not state.available_layers
                    and request.num_computed_tokens
                ):
                    # Local prefixes are already ready before this step; share
                    # their fence so requests can join the same layer batch.
                    if prefix_event is None:
                        prefix_event = torch.npu.Event()
                        prefix_event.record()
                    state.available_layers = {
                        name: (request.num_computed_tokens, prefix_event) for name in self._layer_indices
                    }
                    state.layers_to_send.update(dict.fromkeys(state.available_layers))
            for state in self._reqs_send_state.values():
                if state.local_request_id in metadata.requests_to_send:
                    state.inference_finished = True
                    state.report_finished_sending = self.delay_free
            for local_request_id, params in metadata.push_aborted_requests.items():
                request_id = params["remote_request_id"]
                state = self._reqs_send_state.get(request_id)
                if state is None:
                    state = self._reqs_send_state[request_id] = SendReqInfo(local_request_id)
                state.inference_finished = True
                state.report_finished_sending = self.delay_free or local_request_id in metadata.requests_to_send
                state.error = "P request aborted"
                if not state.destinations:
                    # No WRITE was dispatched: notify D without querying cache
                    # metadata. Existing states retain their WRITE dependencies.
                    for pp, pcp, tp, address in params["remote_worker_addresses"]:
                        rank = (pp, pcp, tp)
                        state.destinations[rank] = RemoteReqInfo(
                            dict(
                                request_id=request_id,
                                producer_engine_id=self.engine_id,
                                producer_rank=[self.pp_rank, self.pcp_rank, self.tp_rank],
                                consumer_engine_id=params["remote_engine_id"],
                                consumer_rank=list(rank),
                                completion_address=address,
                                num_computed_tokens=0,
                                num_external_tokens=0,
                            ),
                            metadata_future=None,
                        )
            self._prefilling_request_ids = tuple(req.request_id for req in metadata.push_send_requests.values())
            self._process_sending_requests()

        else:
            for request_id, recv_request in metadata.push_requests.items():
                if (
                    recv_request.request_id in self._finished_requests
                    or recv_request.request_id in self._reqs_recv_state
                ):
                    continue
                self._reqs_recv_state[recv_request.request_id] = _ReceiveState(
                    request_id,
                    time.monotonic(),
                    retained_window_start=recv_request.retained_window_start,
                )
                if recv_request.do_virtual:
                    self._pending_completions.pop(recv_request.request_id, None)
                    self._result_queue.put(("virtual", recv_request.request_id, None))
                    continue
                for completion in self._pending_completions.pop(recv_request.request_id, {}).values():
                    self._result_queue.put(("done", recv_request.request_id, completion))
            for request_id, not_dispatched in metadata.push_failed_requests.items():
                recv_state = self._reqs_recv_state.get(request_id)
                if recv_state is None:
                    # Already finished, or no external KV was needed.
                    continue
                recv_state.failed = True
                if not_dispatched:
                    self._result_queue.put(("failed", request_id, None))
                # Otherwise wait for all P ranks or the receive timeout.
                # Mark failure before consuming queued DONEs.

    def _get_remote_metadata(self, params: dict[str, Any]) -> MooncakeTransferMetadataGroups:
        path = params["scheduler_address"]
        sock = make_zmq_socket(self._zmq_context, path, SocketType.REQ, bind=False)
        try:
            timeout = max(1, int(envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT * 1000))
            sock.setsockopt(SocketOption.SNDTIMEO, timeout)
            sock.setsockopt(SocketOption.RCVTIMEO, timeout)
            ensure_zmq_send(sock, msgspec.msgpack.encode((b"get_meta_msg", params["consumer_engine_id"])), path)
            metadata: MooncakeTransferMetadataGroups = msgspec.msgpack.decode(
                ensure_zmq_recv(sock, path), type=MooncakeTransferMetadataGroups
            )
        finally:
            sock.close(linger=0)
        if metadata.engine_id != params["consumer_engine_id"]:
            raise ValueError("Push requires matching D engine metadata")
        if metadata.use_kv_pp:
            raise ValueError("Push requires KVPP to be disabled on the decode node")
        return metadata

    def _send_done(self, params: dict[str, Any], error: str | None) -> bool:
        return self._send_done_batch([(params, error)])

    def _send_done_batch(self, completions: list[tuple[dict[str, Any], str | None]]) -> bool:
        """A failed callback never retries the request or retains P source blocks."""
        params = completions[0][0]
        path = params["completion_address"]
        sock = None
        try:
            sock = make_zmq_socket(self._zmq_context, path, SocketType.REQ, bind=False)
            timeout = max(1, int(envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT * 1000))
            sock.setsockopt(SocketOption.SNDTIMEO, timeout)
            sock.setsockopt(SocketOption.RCVTIMEO, timeout)
            message = {
                key: params[key]
                for key in (
                    "producer_engine_id",
                    "producer_rank",
                    "consumer_engine_id",
                    "consumer_rank",
                )
            }
            entries = []
            for request, error in completions:
                entry = dict(request_id=request["request_id"], status="error" if error else "ok")
                if error:
                    entry["error"] = error
                if request.get("retained_window_start") is not None:
                    entry["retained_window_start"] = request["retained_window_start"]
                entries.append(entry)
            message["producer_sizes"] = [self.pp_size, self.pcp_size, self.tp_size]
            expected_reply: dict[str, Any]
            if len(entries) == 1:
                message.update(kind="done", **entries[0])
                expected_reply = {"kind": "done_ack", "request_id": entries[0]["request_id"]}
            else:
                message.update(kind="done_batch", requests=entries)
                expected_reply = {"kind": "done_batch_ack", "request_ids": [entry["request_id"] for entry in entries]}
            ensure_zmq_send(sock, msgspec.msgpack.encode(message), path)
            reply = msgspec.msgpack.decode(ensure_zmq_recv(sock, path))
            if reply != expected_reply:
                raise ValueError("Invalid DONE ACK")
            return True
        except Exception:
            # D may have died. Its receive timeout handles a missing DONE.
            logger.exception("Failed to notify Push completion at %s for %d requests", path, len(completions))
            return False
        finally:
            if sock is not None:
                sock.close(linger=0)

    def _prepare_destinations(self, state: SendReqInfo, request: PushSendReqMeta) -> None:
        path = make_zmq_path("tcp", request.remote_host, request.remote_port)
        params = dict(
            request_id=request.request_id,
            producer_engine_id=self.engine_id,
            producer_rank=[self.pp_rank, self.pcp_rank, self.tp_rank],
            consumer_engine_id=request.remote_engine_id,
            scheduler_address=path,
            block_ids=request.remote_block_ids,
            num_computed_tokens=request.remote_num_computed_tokens,
            num_external_tokens=request.remote_num_external_tokens,
            retained_window_start=request.retained_window_start,
            retained_window_groups=request.retained_window_groups,
        )
        key = (request.remote_engine_id, path)
        future = self._remote_metadata.get(key)
        if future is not None and future.done() and (future.cancelled() or future.exception() is not None):
            # Retry discovery for new requests after a transient D failure.
            future = None
        if future is None:
            assert self._sender_executor is not None
            future = self._sender_executor.submit(self._get_remote_metadata, params)
            self._remote_metadata[key] = future
        state.consumer_engine_id = request.remote_engine_id
        for pp, pcp, tp, address in request.remote_worker_addresses:
            rank = (pp, pcp, tp)
            target = dict(params, consumer_rank=list(rank), completion_address=address)
            state.destinations[rank] = RemoteReqInfo(target, future)
        if not state.destinations:
            raise ValueError("Missing D worker completion endpoints")

    def _get_layer_group(self, local_index: int) -> KVCacheGroup:
        return self.kv_cache_config.kv_cache_groups[self.transfer_metadata.group_indices[local_index]]

    def _get_layer_dcp_sizes(
        self, layer_name: str, remote: MooncakeTransferMetadataGroups, rank: WorkerRank
    ) -> tuple[int, int]:
        """Resolve each peer's sequence sharding independently for this cache."""
        spec = self.kv_cache_specs[self.layer_name_to_spec_index[layer_name]]
        pp = remote.metadata_by_pp_rank[rank[0]]
        index = pp.layer_name_to_index[layer_name]
        group = self._get_layer_group(self._layer_indices[layer_name])
        is_circular = issubclass(group.manager_cls, CircularBufferManager)
        return get_spec_dcp_size(spec, self.dcp_size, is_circular=is_circular), pp.layer_dcp_sizes[index]

    def _get_transfer_partitions(
        self, remote: MooncakeTransferMetadataGroups, rank: WorkerRank
    ) -> Mapping[str, TransferPartition]:
        """Build each rank's owned layers once per engine snapshot on the runner thread."""
        cached = self._transfer_partition_cache.get(remote.engine_id)
        if cached is None or cached[0] is not remote:
            # Replace the entire entry so in-flight requests keep their old maps.
            cached = (remote, {})
            self._transfer_partition_cache[remote.engine_id] = cached
        by_rank = cached[1]
        if rank not in by_rank:
            by_rank[rank] = {
                name: partition
                for name in self._layer_indices
                if (partition := self._compute_transfer_partition(name, remote, rank)) is not None
            }
        return by_rank[rank]

    def _compute_transfer_partition(
        self, layer_name: str, remote: MooncakeTransferMetadataGroups, rank: WorkerRank
    ) -> TransferPartition | None:
        """Return source/destination head offsets and count, or None for a non-owner."""
        local_index = self._layer_indices[layer_name]
        pp = remote.metadata_by_pp_rank[rank[0]]
        remote_index = pp.layer_name_to_index.get(layer_name)
        if remote_index is None:
            return None
        worker = pp.metadata_by_pcp_rank[rank[1]].metadata_by_tp_rank[rank[2]]
        if remote_index not in worker.layer_indices:
            return None
        local_dcp_size, remote_dcp_size = self._get_layer_dcp_sizes(layer_name, remote, rank)
        spec = self.kv_cache_specs[self.layer_name_to_spec_index[layer_name]]
        local_rank = self.tp_rank
        remote_rank = rank[2]
        local_size, remote_size = self.tp_size, remote.tp_size
        if isinstance(spec, MambaSpec):
            if getattr(spec, "tp_replicated", False):
                owner = (rank[2] * remote.pcp_size + rank[1]) % (self.tp_size * self.pcp_size)
                return (0, 0, 1) if self.tp_rank * self.pcp_size + self.pcp_rank == owner else None
            local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
            remote_rank = rank[2] * remote.pcp_size + rank[1]
            local_size *= self.pcp_size
            remote_size *= remote.pcp_size
            larger, smaller = max(local_size, remote_size), min(local_size, remote_size)
            if larger % smaller:
                raise ValueError("Mamba P/D PCP*TP sizes must have an integer ratio")
            ratio = larger // smaller
            matched = (
                local_rank // ratio == remote_rank if local_size >= remote_size else remote_rank // ratio == local_rank
            )
            return (0, 0, 1) if matched else None
        manager = self._get_layer_group(local_index).manager_cls
        if isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) or issubclass(manager, CircularBufferManager):
            # Registration exposes each KVPP target layer only on its persistent owner.
            # That owner supplies the full page to every destination holding the layer.
            if layer_name in self.kvpp_layer_owners:
                return (0, 0, 1)
            # Choose one complete P DCP group per D worker. Every source shard
            # in that group may contribute; other groups are redundant copies.
            replicas = self.tp_size * self.pcp_size // local_dcp_size
            owner = (rank[2] * remote.pcp_size + rank[1]) % replicas
            local_group = (self.tp_rank * self.pcp_size + self.pcp_rank) // local_dcp_size
            return (0, 0, 1) if local_group == owner else None
        if not isinstance(spec, AttentionSpec) or not issubclass(manager, (FullAttentionManager, SlidingWindowManager)):
            raise ValueError(f"Unsupported Push cache spec: {type(spec).__name__} with {manager.__name__}")
        # Sliding-window suffix alignment does not intersect DCP stripes.
        if issubclass(manager, SlidingWindowManager) and (local_dcp_size > 1 or remote_dcp_size > 1):
            raise ValueError("Push DCP does not support sliding-window attention")
        # TP partitions heads. Within a fixed TP rank, PCP peers are either
        # replicas or the sequence shards of one complete DCP group.
        if local_dcp_size not in (1, self.pcp_size) or remote_dcp_size not in (1, remote.pcp_size):
            raise ValueError("GQA Push requires DCP to span exactly the PCP axis on each sharded peer")
        if local_dcp_size > 1 and self.dcp_rank != self.pcp_rank:
            raise ValueError("GQA Push requires matching DCP and PCP rank order")
        # Select one source replica group. map_push_blocks intersects its
        # sequence stripes with the destination after TP head selection.
        local_groups = self.pcp_size // local_dcp_size
        if self.pcp_rank // local_dcp_size != (rank[1] // remote_dcp_size) % local_groups:
            return None
        self._validate_nhd_tp(layer_name, pp, remote_size)
        local_heads = self.transfer_metadata.block_shapes[local_index][0][layer_name in getattr(self, "nhd_layers", ())]
        remote_heads = pp.block_shapes[remote_index][0][layer_name in getattr(pp, "nhd_layers", ())]
        totals = {heads * size for heads, size in ((local_heads, local_size), (remote_heads, remote_size)) if heads > 1}
        if len(totals) > 1:
            raise ValueError("Inconsistent P/D attention head counts")
        total_heads = next(iter(totals), min(local_size, remote_size))
        if max(total_heads, local_size) % min(total_heads, local_size) or max(total_heads, remote_size) % min(
            total_heads, remote_size
        ):
            raise ValueError("Unsupported attention head partition")
        # Where TP exceeds KV heads, choose only one P replica for each head.
        replicas = max(1, local_size // total_heads)
        if local_rank % replicas != remote_rank % replicas:
            return None
        local_start = local_rank // replicas * local_heads
        remote_start = remote_rank // max(1, remote_size // total_heads) * remote_heads
        start, end = max(local_start, remote_start), min(local_start + local_heads, remote_start + remote_heads)
        return (start - local_start, start - remote_start, end - start) if start < end else None

    def map_push_blocks(
        self,
        local_blocks: tuple[int, ...],
        remote_blocks: tuple[int, ...],
        first: int,
        last: int,
        local_scale: int,
        remote_scale: int,
        local_dcp: tuple[int, int, int],
        remote_dcp: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map a kernel-block interval; DCP interleaves are in kernel blocks.

        The caller aligns the tables, checks kernel-block/interleave alignment,
        and rounds the ready token range.
        """
        if local_dcp[0] == remote_dcp[0] == local_scale == remote_scale == 1:
            # Slice before converting: a short tail must not copy a long prefix.
            if first < 0 or last > min(len(local_blocks), len(remote_blocks)):
                raise ValueError("Push block tables do not cover the ready token range")
            local = np.asarray(local_blocks[first:last], dtype=np.uint64)
            remote = np.asarray(remote_blocks[first:last], dtype=np.uint64)
            local_inner = remote_inner = 0
        else:
            index: npt.NDArray[np.int64] = np.arange(first, last, dtype=np.int64)
            indices = []
            owned: npt.NDArray[np.bool_] = np.ones(index.size, dtype=bool)
            for size, rank, interleave in (local_dcp, remote_dcp):
                if size == 1:
                    indices.append(index)
                else:
                    stripe, offset = np.divmod(index, interleave)
                    owned &= stripe % size == rank
                    indices.append(stripe // size * interleave + offset)
            selected = []
            for kernel_index, blocks, scale in zip(
                indices,
                (local_blocks, remote_blocks),
                (local_scale, remote_scale),
                strict=True,
            ):
                page, inner = np.divmod(kernel_index[owned], scale)
                if page.size:
                    lo, hi = int(page[0]), int(page[-1])
                    if lo < 0 or hi >= len(blocks):
                        raise ValueError("Push block tables do not cover the ready token range")
                    table = np.asarray(blocks[lo : hi + 1], dtype=np.uint64)
                    selected.append((table[page - lo], inner.astype(np.uint64)))
                else:
                    selected.append((np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64)))
            (local, local_inner), (remote, remote_inner) = selected
        if np.any(local == 0) or np.any(remote == 0):
            raise ValueError("Required Push block is not resident")
        if local_scale != 1:
            local = local * np.uint64(local_scale) + local_inner
        if remote_scale != 1:
            remote = remote * np.uint64(remote_scale) + remote_inner
        local.flags.writeable = remote.flags.writeable = False
        return local, remote

    def _build_layer_transfer_request(
        self,
        request_id: str,
        state: SendReqInfo,
        destination: RemoteReqInfo,
        layer_name: str,
        remote: MooncakeTransferMetadataGroups | None = None,
    ) -> tuple[LayerTransferRequest, Any] | None:
        meta = state.metadata
        assert meta is not None
        params = destination.transfer_params
        available, event = state.available_layers[layer_name]
        end = min(available, params["num_computed_tokens"] + params["num_external_tokens"])
        start = destination.sent_tokens.get(layer_name, params["num_computed_tokens"])
        if start >= end:
            return None
        if remote is None:
            assert destination.metadata_future is not None
            remote = destination.metadata_future.result()
        pp = remote.metadata_by_pp_rank[params["consumer_rank"][0]]
        local_index = self._layer_indices[layer_name]
        remote_index = pp.layer_name_to_index[layer_name]
        spec_index = self.layer_name_to_spec_index[layer_name]
        spec = self.kv_cache_specs[spec_index]
        local_group = self.transfer_metadata.group_indices[local_index]
        group = self.kv_cache_config.kv_cache_groups[local_group]
        manager = group.manager_cls
        final = available >= meta.num_prompt_tokens
        is_window = issubclass(manager, SlidingWindowManager)
        remote_group = pp.group_indices[remote_index]
        stream_window = (
            is_window
            and params.get("retained_window_start") is not None
            and remote_group in params.get("retained_window_groups", ())
        )
        final_only = issubclass(manager, (MambaManager, CircularBufferManager)) or (is_window and not stream_window)
        if final_only and not final:
            return None
        local_blocks = meta.local_block_ids[local_group]
        remote_blocks = params["block_ids"][remote_group]
        cache_key = None
        local_ids: npt.NDArray[np.uint64]
        remote_ids: npt.NDArray[np.uint64]
        if issubclass(manager, MambaManager):
            local_ids = np.asarray([local_blocks[-1]], dtype=np.uint64)
            remote_ids = np.asarray([remote_blocks[-1]], dtype=np.uint64)
            if not local_ids[0] or not remote_ids[0]:
                raise ValueError("Required Mamba state block is not resident")
        elif issubclass(manager, CircularBufferManager):
            if len(local_blocks) != 1 or len(remote_blocks) != 1:
                raise ValueError("Circular Push requires one state block per request")
            local_scale = self.transfer_metadata.block_size_scales[local_index][0]
            remote_scale = pp.block_size_scales[remote_index][0]
            if local_scale != remote_scale:
                raise ValueError("Circular Push requires equal P/D physical block counts")
            offsets: npt.NDArray[np.uint64] = np.arange(local_scale, dtype=np.uint64)
            local_ids = np.uint64(local_blocks[0] * local_scale) + offsets
            remote_ids = np.uint64(remote_blocks[0] * remote_scale) + offsets
        elif is_window:
            page_size = self.transfer_metadata.layer_block_sizes[local_index]
            remote_page_size = pp.layer_block_sizes[remote_index]
            local_scale = self.transfer_metadata.block_size_scales[local_index][0]
            remote_scale = pp.block_size_scales[remote_index][0]
            if stream_window:
                block_size, remainder = divmod(page_size, local_scale)
                if remainder or remote_page_size != block_size * remote_scale:
                    raise ValueError("Push requires equal P/D kernel block sizes")
                # A checkpoint needs only attended history, not the extra pages retained for Push.
                history = group.manager_config.params.sliding_window - 1
                earliest = max(0, params["retained_window_start"] - history)
                start = max(start, earliest // block_size * block_size)
                if not final:
                    end = end // block_size * block_size
                if end <= start:
                    return None
            if page_size == remote_page_size and local_scale != remote_scale:
                raise ValueError("Push requires equal P/D kernel block sizes")
            cache_key = (spec_index, remote_group, local_scale, remote_scale, 1)
            cached = destination.block_mapping_cache.get(cache_key)
            if cached is not None and cached.start_token == start and cached.end_token == end:
                return cached, event
            # Align suffixes, skipping D's null prefix and locally computed pages.
            local_origin = max(0, cdiv(meta.num_prompt_tokens, page_size) - len(local_blocks))
            remote_end = params["num_computed_tokens"] + params["num_external_tokens"]
            remote_origin = max(0, cdiv(remote_end, remote_page_size) - len(remote_blocks))
            retained_start = max(start, remote_end - group.sliding_window_reach)
            if stream_window:
                # The retained tables use absolute page indices, even for an
                # intermediate chunk. D marks unrequested pages with zero.
                positions: npt.NDArray[np.uint64] = np.arange(
                    start // block_size, cdiv(end, block_size), dtype=np.uint64
                )
                remote_ids = np.asarray(remote_blocks, dtype=np.uint64)[positions // remote_scale]
                selected = remote_ids != 0
                positions = positions[selected]
                remote_ids = remote_ids[selected] * remote_scale + positions % remote_scale
                if len(positions) and positions[-1] // local_scale >= len(local_blocks):
                    raise ValueError("Required Push Window source is not resident")
                local_ids = np.asarray(local_blocks, dtype=np.uint64)[positions // local_scale]
                if np.any(local_ids == 0):
                    raise ValueError("Required Push Window source is not resident")
                local_ids = local_ids * local_scale + positions % local_scale
            elif page_size == remote_page_size:
                first = max(local_origin, remote_origin, retained_start // page_size)
                count = min(len(local_blocks) + local_origin, len(remote_blocks) + remote_origin) - first
                local_ids = np.asarray(
                    local_blocks[first - local_origin : first - local_origin + count], dtype=np.uint64
                )
                remote_ids = np.asarray(
                    remote_blocks[first - remote_origin : first - remote_origin + count], dtype=np.uint64
                )
                if local_scale > 1:
                    offsets = np.arange(local_scale, dtype=np.uint64)
                    local_ids = (local_ids[:, None] * np.uint64(local_scale) + offsets).reshape(-1)
                    remote_ids = (remote_ids[:, None] * np.uint64(remote_scale) + offsets).reshape(-1)
            else:
                local_ids, remote_ids = align_swa_blocks(
                    local_blocks,
                    remote_blocks,
                    local_origin,
                    remote_origin,
                    page_size,
                    remote_page_size,
                    local_scale,
                    remote_scale,
                    retained_start,
                    end,
                )
        else:
            local_scale = self.transfer_metadata.block_size_scales[local_index][0]
            remote_scale = pp.block_size_scales[remote_index][0]
            block_size = self.transfer_metadata.layer_block_sizes[local_index] // local_scale
            if block_size != pp.layer_block_sizes[remote_index] // remote_scale:
                raise ValueError("Push requires equal P/D kernel block sizes")
            local_dcp_size, remote_dcp_size = self._get_layer_dcp_sizes(
                layer_name, remote, tuple(params["consumer_rank"])
            )
            local_dcp_rank = get_spec_dcp_rank(spec, self.dcp_rank, self.tp_rank) if local_dcp_size > 1 else 0
            _, remote_pcp_rank, remote_tp_rank = params["consumer_rank"]
            remote_worker_rank = remote_tp_rank * remote.pcp_size + remote_pcp_rank
            remote_dcp_rank = worker_rank_to_dcp_rank(remote_worker_rank, remote.pcp_size, remote_dcp_size)
            local_interleave = self.transfer_metadata.cp_kv_cache_interleave_size
            remote_interleave = pp.cp_kv_cache_interleave_size
            for side, size, interleave, page_size in (
                ("P", local_dcp_size, local_interleave, self.transfer_metadata.layer_block_sizes[local_index]),
                ("D", remote_dcp_size, remote_interleave, pp.layer_block_sizes[remote_index]),
            ):
                if size > 1 and (interleave <= 0 or interleave % block_size or page_size % interleave):
                    raise ValueError(f"Push DCP interleave must align to kernel blocks and divide the {side} page size")
            if not final:
                end = end // block_size * block_size
            if end <= start:
                return None
            # Local spec indices are scoped to a group. D's effective sharding
            # can differ between layers with the same local layout.
            cache_key = (spec_index, remote_group, local_scale, remote_scale, remote_dcp_size)
            cached = destination.block_mapping_cache.get(cache_key)
            if cached is not None and cached.start_token == start and cached.end_token == end:
                return cached, event
            first, last = start // block_size, (end + block_size - 1) // block_size
            local_dcp = (local_dcp_size, local_dcp_rank, local_interleave // block_size)
            remote_dcp = (remote_dcp_size, remote_dcp_rank, remote_interleave // block_size)
            local_ids, remote_ids = self.map_push_blocks(
                local_blocks,
                remote_blocks,
                first,
                last,
                local_scale,
                remote_scale,
                local_dcp,
                remote_dcp,
            )
        # An empty DCP stripe still advances this destination's processed range.
        # Keep its event/future so completion follows the same WRITE ordering.
        local_ids.flags.writeable = remote_ids.flags.writeable = False
        request = LayerTransferRequest(request_id, local_ids, remote_ids, start, end)
        if cache_key is not None:
            # Replace, never mutate: in-flight batches retain the old snapshot.
            destination.block_mapping_cache[cache_key] = request
        return request, event

    @cached_property
    def _supports_write_arrays(self) -> bool:
        """The registered engine is fixed; probe its optional array API once."""
        return _resolve_batch_arrays_fn(self.engine, "batch_transfer_sync_write_arrays") is not None

    def _build_attention_transfer_arrays(
        self,
        batch: LayerTransferBatch,
        local_index: int,
        remote_index: int,
        pp: Any,
        worker: Any,
        spec: Any,
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint64], npt.NDArray[np.uint64]]:
        ranges = []
        num_ranges = 0
        local_offset, remote_offset, heads = batch.partition
        manager = self._get_layer_group(local_index).manager_cls
        whole = isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) or issubclass(manager, CircularBufferManager)
        local = self.transfer_metadata
        local_nhd = batch.layer_name in getattr(self, "nhd_layers", ())
        remote_nhd = batch.layer_name in getattr(pp, "nhd_layers", ())
        if local_nhd or remote_nhd:
            if local_nhd != remote_nhd:
                raise ValueError("Ordinary Mooncake NHD transfer requires matching P/D layouts")
            whole = True
            local_offset = remote_offset = 0
            heads = 1
        for req in batch.requests:
            if len(req.local_block_ids) != len(req.remote_block_ids):
                raise ValueError("P/D block counts differ")
        local_addrs = local.kv_caches_base_addr[local_index]
        remote_addrs = worker.kv_caches_base_addr[remote_index]
        can_coalesce = (
            not whole
            and len(local_addrs) > 1
            and len(local_addrs) == len(remote_addrs)
            and local_offset == 0
            and remote_offset == 0
            and all(
                heads == local_shape[0] == remote_shape[0]
                for local_shape, remote_shape in zip(
                    local.block_shapes[local_index],
                    pp.block_shapes[remote_index],
                    strict=True,
                )
            )
        )
        component_spans: list[tuple[int, int, int, int, int]] | None = [] if can_coalesce else None
        for cache_index, (local_addr, remote_addr) in enumerate(zip(local_addrs, remote_addrs, strict=True)):
            local_len = local.block_lens[local_index][cache_index]
            remote_len = pp.block_lens[remote_index][cache_index]
            if not whole:
                local_len //= local.block_shapes[local_index][cache_index][0]
                remote_len //= pp.block_shapes[remote_index][cache_index][0]
            if local_len != remote_len:
                raise ValueError("P/D cache slice lengths differ")
            src_addr = local_addr + local_offset * local_len
            dst_addr = remote_addr + remote_offset * remote_len
            local_stride = local.block_strides[local_index][cache_index]
            remote_stride = pp.block_strides[remote_index][cache_index]
            length = local_len * heads
            if component_spans is not None:
                component_spans.append((src_addr, dst_addr, local_stride, remote_stride, length))
                continue
            src_base = np.uint64(src_addr)
            dst_base = np.uint64(dst_addr)
            for req in batch.requests:
                if req.local_block_ids.size:
                    local_offsets, remote_offsets, lengths = req.get_byte_ranges(local_stride, remote_stride, length)
                    ranges.append((src_base, dst_base, local_offsets, remote_offsets, lengths))
                    num_ranges += lengths.size
        if component_spans is not None:
            for src_addr, dst_addr, local_stride, remote_stride, length in coalesce_adjacent_page_components(
                component_spans
            ):
                src_base = np.uint64(src_addr)
                dst_base = np.uint64(dst_addr)
                for req in batch.requests:
                    if req.local_block_ids.size:
                        local_offsets, remote_offsets, lengths = req.get_byte_ranges(
                            local_stride, remote_stride, length
                        )
                        ranges.append((src_base, dst_base, local_offsets, remote_offsets, lengths))
                        num_ranges += lengths.size
        if len(ranges) == 1:
            src_base, dst_base, local_offsets, remote_offsets, lengths = ranges[0]
            return local_offsets + src_base, remote_offsets + dst_base, lengths
        # Write into the final batch arrays instead of allocating per-request
        # addresses and then copying them again during concatenation.
        src: npt.NDArray[np.uint64]
        dst: npt.NDArray[np.uint64]
        src, dst, lengths = (np.empty(num_ranges, dtype=np.uint64) for _ in range(3))
        start = 0
        for src_base, dst_base, local_offsets, remote_offsets, sizes in ranges:
            end = start + sizes.size
            np.add(local_offsets, src_base, out=src[start:end])
            np.add(remote_offsets, dst_base, out=dst[start:end])
            lengths[start:end] = sizes
            start = end
        return src, dst, lengths

    def _execute_layer_transfer(self, batch: LayerTransferBatch) -> str | None:
        # Backend contract: synchronous WRITE returns only after host/device
        # accesses finish, including on failure. The connector waits for this
        # return before notifying D or allowing source blocks to be reused.
        try:
            local_index = self._layer_indices[batch.layer_name]
            remote = batch.remote_metadata
            pp = remote.metadata_by_pp_rank[batch.remote_rank[0]]
            remote_index = pp.layer_name_to_index[batch.layer_name]
            worker = pp.metadata_by_pcp_rank[batch.remote_rank[1]].metadata_by_tp_rank[batch.remote_rank[2]]
            spec = self.kv_cache_specs[self.layer_name_to_spec_index[batch.layer_name]]
            executor = self.transform_executor
            if self.transfer_metadata.kv_transforms.get(batch.layer_name) != pp.kv_transforms.get(batch.layer_name):
                return f"Mooncake kv_transform mismatch for {batch.layer_name}"
            if executor is not None and batch.layer_name in executor.layers:
                batch.event.synchronize()
                session = f"{worker.local_ip}:{worker.te_rpc_port}"
                write = partial(batch_transfer_sync_write, self.engine, session)
                for req in batch.requests:
                    ret = executor.transfer(
                        batch.layer_name,
                        req.local_block_ids,
                        req.remote_block_ids,
                        pp,
                        remote_index,
                        worker.kv_caches_base_addr[remote_index],
                        write,
                    )
                    if ret < 0:
                        return f"Mooncake transform WRITE failed: session={session}, ret={ret}"
                return None
            if isinstance(spec, MambaSpec):
                src_list: list[int] = []
                dst_list: list[int] = []
                length_list: list[int] = []
                self._append_mamba_transfer_addresses(
                    spec,
                    batch.remote_rank[1],
                    batch.remote_rank[2],
                    remote.tp_size,
                    {
                        (local_index, remote_index): [
                            (req.request_id, req.local_block_ids.tolist(), req.remote_block_ids.tolist())
                            for req in batch.requests
                        ]
                    },
                    pp,
                    src_list,
                    dst_list,
                    length_list,
                )
                src = as_uint64_transfer_array(src_list)
                dst = as_uint64_transfer_array(dst_list)
                lengths = as_uint64_transfer_array(length_list)
            else:
                src, dst, lengths = self._build_attention_transfer_arrays(
                    batch, local_index, remote_index, pp, worker, spec
                )
            batch.event.synchronize()
            if src.size:
                session = f"{worker.local_ip}:{worker.te_rpc_port}"
                if self._supports_write_arrays:
                    validate_uint64_transfer_columns(src, dst, lengths)
                    ret = self.engine.batch_transfer_sync_write_arrays(session, src, dst, lengths)
                else:
                    ret = batch_transfer_sync_write(self.engine, session, src, dst, lengths)
                if ret < 0:
                    return f"Mooncake WRITE failed: session={session}, ret={ret}"
        except Exception as exc:
            return str(exc) or type(exc).__name__
        return None

    def _process_sending_requests(
        self,
        *,
        finish_step: bool = False,
        layer_hook: bool = False,
        force: bool = False,
        wait_for_metadata: bool = False,
    ) -> None:
        """Collect WRITE results and submit ready layers; never send DONE here."""
        pending = []
        for batch, future in self._pending_sends:
            if not future.done():
                pending.append((batch, future))
                continue
            try:
                error = future.result()
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            if error:
                logger.error(
                    "Push transfer failed: layer=%s, rank=%s, error=%s", batch.layer_name, batch.remote_rank, error
                )
            for req in batch.requests:
                state = self._reqs_send_state[req.request_id]
                destination = state.destinations[batch.remote_rank]
                destination.pending_layers.remove(batch.layer_name)
                if error:
                    state.error = error
                else:
                    destination.sent_tokens[batch.layer_name] = req.end_token
        self._pending_sends = pending
        self._sending_futures = {
            engine_id: unfinished
            for engine_id, futures in self._sending_futures.items()
            if (unfinished := [future for future in futures if not future.done()])
        }
        batches: dict[
            tuple[str, WorkerRank, str, int, int],
            tuple[MooncakeTransferMetadataGroups, Any, TransferPartition, list[LayerTransferRequest]],
        ] = {}
        # A free engine flushes every ready layer accumulated while it was busy.
        # The last layer and the step boundary bypass this submission gate.
        request_ids = self._prefilling_request_ids if layer_hook else self._reqs_send_state
        now = time.monotonic() if finish_step else 0
        for request_id in request_ids:
            state = self._reqs_send_state[request_id]
            # Metadata discovery may have crossed the request's deadline.
            if (
                finish_step
                and state.error is None
                and now - state.start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
            ):
                state.error = "Push transfer timed out"
            if state.error or state.metadata is None:
                continue
            assert state.consumer_engine_id is not None
            if not (finish_step or force) and state.consumer_engine_id in self._sending_futures:
                continue
            deferred_layers: set[str] = set()
            for rank, destination in state.destinations.items():
                if state.error or destination.completion is not None:
                    continue
                if not state.layers_to_send and destination.required_layers is not None:
                    continue
                assert destination.metadata_future is not None
                # Shared sources wait for discovery while their slot is valid.
                if not wait_for_metadata and not destination.metadata_future.done():
                    deferred_layers.update(state.layers_to_send)
                    continue
                try:
                    remote = destination.metadata_future.result()
                    if state.expected_ranks is None:
                        expected = {
                            (pp, pcp, tp)
                            for pp in range(remote.pp_size)
                            for pcp in range(remote.pcp_size)
                            for tp in range(remote.tp_size)
                        }
                        if set(state.destinations) != expected:
                            raise ValueError("D worker endpoints do not match its topology")
                        state.expected_ranks = expected
                    if destination.required_layers is None:
                        destination.required_layers = self._get_transfer_partitions(remote, rank)
                    for layer_name in state.layers_to_send:
                        partition = destination.required_layers.get(layer_name)
                        if partition is None:
                            continue
                        if layer_name in destination.pending_layers:
                            deferred_layers.add(layer_name)
                            continue
                        task = self._build_layer_transfer_request(request_id, state, destination, layer_name, remote)
                        if task is not None:
                            request, event = task
                            key = (state.consumer_engine_id, rank, layer_name, id(event), id(remote))
                            entry = batches.get(key)
                            if entry is None:
                                entry = batches[key] = (remote, event, partition, [])
                            entry[3].append(request)
                            destination.pending_layers.add(layer_name)
                except Exception as exc:
                    state.error = str(exc) or type(exc).__name__
                    logger.exception("Failed to prepare Push transfer %s", request_id)
            # Retain only work blocked by discovery or an earlier WRITE. A
            # later readiness update requeues the layer with its new endpoint.
            if deferred_layers:
                state.layers_to_send = {name: None for name in state.layers_to_send if name in deferred_layers}
            else:
                state.layers_to_send.clear()
        for (engine_id, rank, layer_name, _, _), (remote, event, partition, requests) in batches.items():
            # A later layer/destination may have failed while building this pass.
            active = []
            for req in requests:
                state = self._reqs_send_state[req.request_id]
                if state.error is None:
                    active.append(req)
                else:
                    state.destinations[rank].pending_layers.remove(layer_name)
            if active:
                batch = LayerTransferBatch(layer_name, rank, remote, tuple(active), event, partition)
                assert self._sender_executor is not None
                future = self._sender_executor.submit(self._execute_layer_transfer, batch)
                self._pending_sends.append((batch, future))
                self._sending_futures.setdefault(engine_id, []).append(future)

    @staticmethod
    def _collect_transfer_error(transfers: tuple[Future[Any], ...]) -> str | None:
        error: str | None = None
        for future in transfers:
            try:
                transfer_error = future.result()
            except CancelledError:
                transfer_error = "Push transfer cancelled"
            except Exception as exc:
                transfer_error = str(exc) or type(exc).__name__
            error = error or transfer_error
        return error

    def _dispatch_done(self, completions: list[tuple[dict[str, Any], str | None]]) -> bool:
        if len(completions) == 1:
            return self._send_done(*completions[0])
        return self._send_done_batch(completions)

    def _submit_done_after_transfers(
        self,
        pool: _DoneExecutor,
        completions: list[tuple[dict[str, Any], str | None]],
        transfers: tuple[Future[Any], ...],
    ) -> Future[bool]:
        """Submit DONE only after WRITE dependencies finish so waiters do not hold a pool slot."""
        unique_transfers = tuple(dict.fromkeys(transfers))
        pending = {future for future in unique_transfers if not future.done()}
        if not pending:
            transfer_error = self._collect_transfer_error(unique_transfers)
            resolved = [(params, request_error or transfer_error) for params, request_error in completions]
            with self._done_lock:
                if not self._stop_event.is_set():
                    pool.idle_since = None
                    try:
                        return pool.executor.submit(self._dispatch_done, resolved)
                    except RuntimeError as exc:
                        logger.warning("Failed to submit Push DONE notification: %s", exc)
            cancelled: Future[bool] = Future()
            cancelled.cancel()
            return cancelled

        # Resolve only after DONE finishes; never run network I/O on a WRITE callback thread.
        completion: Future[bool] = Future()
        with self._done_lock:
            if self._stop_event.is_set():
                completion.cancel()
                return completion
            self._pending_done_completions.add(completion)
        callback_lock = threading.Lock()
        registering = True
        submitted = False

        def maybe_submit() -> None:
            nonlocal submitted
            with callback_lock:
                if registering or pending or submitted:
                    return
                submitted = True

            transfer_error = self._collect_transfer_error(unique_transfers)
            resolved = [(params, request_error or transfer_error) for params, request_error in completions]

            def run_done() -> None:
                if not completion.set_running_or_notify_cancel():
                    return
                try:
                    result = self._dispatch_done(resolved)
                except BaseException as exc:
                    completion.set_exception(exc)
                else:
                    completion.set_result(result)

            def on_inner_done(inner: Future[None]) -> None:
                if inner.cancelled():
                    completion.cancel()
                elif not completion.done():
                    exc = inner.exception()
                    if exc is not None:
                        completion.set_exception(exc)

            with self._done_lock:
                self._pending_done_completions.discard(completion)
                if self._stop_event.is_set() or completion.done():
                    completion.cancel()
                    return
                pool.idle_since = None
                try:
                    inner_future = pool.executor.submit(run_done)
                except RuntimeError as exc:
                    logger.warning("Failed to submit Push DONE notification: %s", exc)
                    completion.cancel()
                    return
            inner_future.add_done_callback(on_inner_done)

        def on_write_done(future: Future[Any]) -> None:
            with callback_lock:
                pending.discard(future)
            maybe_submit()

        # Hold submission until every callback is registered because done futures run callbacks inline.
        for future in tuple(pending):
            future.add_done_callback(on_write_done)
        with callback_lock:
            registering = False
        maybe_submit()
        return completion

    def _send_completions(self) -> None:
        """Queue DONE after a request's complete set of submitted WRITEs."""
        transfers_by_request: dict[str, list[Future]] = {}
        pending_by_request: dict[str, dict[WorkerRank, dict[str, int]]] = {}
        for batch, future in self._pending_sends:
            for request in batch.requests:
                transfers_by_request.setdefault(request.request_id, []).append(future)
                pending_tokens = pending_by_request.setdefault(request.request_id, {})
                pending_tokens.setdefault(batch.remote_rank, {})[batch.layer_name] = request.end_token
        batches: dict[tuple[str, str, str, WorkerRank, tuple[Future, ...]], list[tuple[RemoteReqInfo, str | None]]] = {}
        for request_id, state in self._reqs_send_state.items():
            transfers = tuple(transfers_by_request.get(request_id, ()))
            pending_tokens = pending_by_request.get(request_id, {})
            for rank, destination in state.destinations.items():
                if destination.completion is not None:
                    continue
                pending = pending_tokens.get(rank, {})
                end = (
                    destination.transfer_params["num_computed_tokens"]
                    + destination.transfer_params["num_external_tokens"]
                )
                complete = destination.required_layers is not None and all(
                    max(destination.sent_tokens.get(layer, -1), pending.get(layer, -1)) >= end
                    for layer in destination.required_layers
                )
                if state.error or complete:
                    if state.done_executor_address is None:
                        # All requests to this decoder share its first worker address.
                        state.done_executor_address = state.destinations[min(state.destinations)].transfer_params[
                            "completion_address"
                        ]
                    params = destination.transfer_params
                    # Identical dependencies avoid holding a ready request behind
                    # another request's WRITEs. Completed WRITEs need no waiting.
                    key = (
                        state.done_executor_address,
                        params["completion_address"],
                        params["consumer_engine_id"],
                        rank,
                        transfers,
                    )
                    batches.setdefault(key, []).append((destination, state.error))
        for (address, _, _, _, transfers), destinations in batches.items():
            with self._done_lock:
                if self._stop_event.is_set():
                    return
                pool = self._done_executors.get(address)
                if pool is None:
                    pool = _DoneExecutor(
                        ThreadPoolExecutor(max_workers=_DONE_MAX_WORKERS, thread_name_prefix="MooncakePushDone")
                    )
                    self._done_executors[address] = pool
                pool.idle_since = None
            future = self._submit_done_after_transfers(
                pool,
                [(destination.transfer_params, error) for destination, error in destinations],
                transfers,
            )
            for destination, _ in destinations:
                destination.completion = future

    def _retire_idle_done_executors(self, active_addresses: set[str]) -> None:
        now = time.monotonic()
        expired: list[_DoneExecutor] = []
        with self._done_lock:
            for address, pool in list(self._done_executors.items()):
                if address in active_addresses:
                    continue
                if pool.idle_since is None:
                    pool.idle_since = now
                elif now - pool.idle_since >= _DONE_EXECUTOR_IDLE_TIMEOUT:
                    expired.append(self._done_executors.pop(address))
        for pool in expired:
            pool.executor.shutdown(wait=False)

    def _submit_shared_layer_writes(self, shared_names: list[str]) -> None:
        # Wait for D metadata and submit WRITEs while this layer still owns the slot.
        self._process_sending_requests(layer_hook=True, force=True, wait_for_metadata=True)
        # Remove shared entries so later hooks cannot send from a reused slot.
        for request_id in self._prefilling_request_ids:
            state = self._reqs_send_state[request_id]
            for name in shared_names:
                state.available_layers.pop(name, None)
                state.layers_to_send.pop(name, None)

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        # The source layer submits its WRITEs before the store's save completion.
        # Push removes them from the pending list only after they finish.
        wait_futures(
            future
            for batch, future in self._pending_sends
            if self._shared_layer_indices.get(batch.layer_name) == layer_idx
        )

    def save_kv_layer(self, layer_name: str) -> None:
        if not self.kv_transfer_config.is_kv_producer or not self._prefilling_request_ids:
            return
        layer_index = self._layer_index_by_name.get(layer_name)
        if layer_index is None:
            return
        # Share one fence across the physical layer's caches and requests.
        layer_names = self._layer_names_by_index[layer_index]
        shared_names = [name for name in layer_names if name in self._shared_layer_indices]
        event = None
        for request_id in self._prefilling_request_ids:
            state = self._reqs_send_state[request_id]
            if state.error:
                continue
            assert state.metadata is not None
            end = state.metadata.num_computed_tokens + state.metadata.num_scheduled_tokens
            for cache_name in layer_names:
                if state.available_layers.get(cache_name, (-1, None))[0] < end:
                    if event is None:
                        event = torch.npu.Event()
                        event.record()
                    state.available_layers[cache_name] = end, event
                    state.layers_to_send[cache_name] = None
        last_layer = layer_index == self._last_layer_index
        if shared_names and event is not None:
            self._submit_shared_layer_writes(shared_names)
        elif last_layer or event is not None:
            self._process_sending_requests(layer_hook=True, force=last_layer)
        if last_layer:
            self._send_completions()

    def wait_for_save(self) -> None:
        if not self.kv_transfer_config.is_kv_producer or not self._reqs_send_state:
            return
        # Includes cancelled requests and connector-only steps. Check deadlines
        # at the step boundary instead of on every layer hook.
        now = time.monotonic()
        for state in self._reqs_send_state.values():
            if state.error is None and now - state.start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:
                state.error = "Push transfer timed out"
        # End-of-forward fallback for Mamba/auxiliary caches without named hooks.
        event = None
        for request_id in self._prefilling_request_ids:
            state = self._reqs_send_state[request_id]
            if state.error:
                continue
            assert state.metadata is not None
            end = state.metadata.num_computed_tokens + state.metadata.num_scheduled_tokens
            for layer_name in self._layer_indices:
                if layer_name in self._shared_layer_indices:
                    continue
                if state.available_layers.get(layer_name, (-1, None))[0] < end:
                    if event is None:
                        event = torch.npu.Event()
                        event.record()
                    state.available_layers[layer_name] = end, event
                    state.layers_to_send[layer_name] = None
        # Resolve destination metadata so ready WRITEs can be submitted this step.
        wait_futures(
            {
                dest.metadata_future
                for state in self._reqs_send_state.values()
                if state.error is None
                for dest in state.destinations.values()
                if dest.completion is None and dest.metadata_future is not None
            }
        )
        self._process_sending_requests(finish_step=True)
        if not self.delay_free:
            # Collect completed WRITEs and drain any tail they unblocked.
            while self._pending_sends:
                wait_futures(future for _, future in self._pending_sends)
                self._process_sending_requests(finish_step=True)
        self._send_completions()
        self._prefilling_request_ids = ()

    def maybe_raise_thread_error(self) -> None:
        thread = self._decode_listener_thread
        if thread is not None and thread.error is not None:
            raise RuntimeError("Push completion listener failed") from thread.error

    def _drain_completion_events(self) -> Iterator[tuple[str, str, dict[str, Any]]]:
        while True:
            try:
                kind, request_id, payload = self._result_queue.get_nowait()
            except queue.Empty:
                return
            if kind == "done_batch":
                for completion in payload:
                    yield "done", completion["request_id"], completion
            else:
                yield kind, request_id, payload

    def get_transfer_results(self) -> KVConnectorTransferResults:
        self.maybe_raise_thread_error()
        results = KVConnectorTransferResults()
        if self.kv_transfer_config.is_kv_producer:
            active_addresses: set[str] = set()
            for request_id, send_state in list(self._reqs_send_state.items()):
                if send_state.inference_finished and all(
                    not dest.pending_layers and dest.completion is not None and dest.completion.done()
                    for dest in send_state.destinations.values()
                ):
                    if send_state.report_finished_sending:
                        results.finished_sending.add(send_state.local_request_id)
                    del self._reqs_send_state[request_id]
                elif send_state.done_executor_address is not None:
                    active_addresses.add(send_state.done_executor_address)
            if self._done_executors:
                self._retire_idle_done_executors(active_addresses)
        else:
            for kind, request_id, payload in self._drain_completion_events():
                if request_id in self._finished_requests:
                    continue
                state = self._reqs_recv_state.get(request_id)
                if state is None:
                    # Proxy may dispatch P before D's allocation metadata reaches
                    # this worker. Preserve early DONE, deduplicated by source.
                    pending = self._pending_completions.setdefault(request_id, {})
                    source_key = (
                        payload["producer_engine_id"],
                        tuple(payload["producer_sizes"]),
                        tuple(payload["producer_rank"]),
                        payload["status"],
                    )
                    pending[source_key] = payload
                    continue
                if kind in ("failed", "virtual"):
                    results.finished_recving.add(state.request_id)
                    if kind == "failed":
                        results.failed_recving.add(state.request_id)
                    self._finished_requests[request_id] = True
                    del self._reqs_recv_state[request_id]
                    continue
                if not state.expected_ranks:
                    sizes = payload["producer_sizes"]
                    state.expected_ranks = {
                        (pp, pcp, tp) for pp in range(sizes[0]) for pcp in range(sizes[1]) for tp in range(sizes[2])
                    }
                source = tuple(payload["producer_rank"])
                state.failed |= payload["status"] == "error"
                if state.retained_window_start is not None and (
                    payload.get("retained_window_start") != state.retained_window_start
                ):
                    state.failed = True
                if source in state.finished_ranks:
                    continue
                state.finished_ranks.add(source)
                if state.finished_ranks == state.expected_ranks:
                    results.finished_recving.add(state.request_id)
                    if state.failed:
                        results.failed_recving.add(state.request_id)
                    self._finished_requests[request_id] = True
                    del self._reqs_recv_state[request_id]
            for request_id, state in list(self._reqs_recv_state.items()):
                if time.monotonic() - state.start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:
                    logger.error("Missing terminal Push completion for request %s", state.request_id)
                    results.finished_recving.add(state.request_id)
                    results.failed_recving.add(state.request_id)
                    self._finished_requests[request_id] = True
                    del self._reqs_recv_state[request_id]
        return results

    def get_block_ids_with_load_errors(self) -> set[int]:
        # Request results and control errors are handled by get_transfer_results.
        return set()

    def shutdown(self) -> None:
        self._stop_event.set()
        for thread in (self._decode_listener_thread,):
            if thread is not None:
                thread.shutdown()
        if self._sender_executor is not None:
            self._sender_executor.shutdown(wait=True)
            self._sender_executor = None
        with self._done_lock:
            pools = list(self._done_executors.values())
            self._done_executors.clear()
            pending_completions = list(self._pending_done_completions)
            self._pending_done_completions.clear()
        for completion in pending_completions:
            completion.cancel()
        for pool in pools:
            pool.executor.shutdown(wait=True, cancel_futures=True)
        if self._zmq_context is not None:
            self._zmq_context.destroy(linger=0)
            self._zmq_context = None
