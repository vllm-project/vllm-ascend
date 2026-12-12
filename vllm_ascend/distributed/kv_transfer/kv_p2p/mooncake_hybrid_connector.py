# SPDX-License-Identifier: Apache-2.0
import contextlib
import hashlib
import math
import os
import queue
import random
import struct
import threading
import time
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

import msgspec
import numpy as np
import numpy.typing as npt
import torch
import torch_npu
import zmq
from mooncake.engine import TransferEngine  # type: ignore
from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorHandshakeMetadata,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.distributed.utils import get_pp_indices
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip, make_zmq_path, make_zmq_socket
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.request import RequestStatus

from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
from vllm_ascend.core.kv_cache_interface import is_circular_kv_cache_spec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    as_kv_cache_tensors,
    collect_configured_register_regions,
    split_if_not_byte_contiguous,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_heterogeneous import (
    DSA_CANONICAL_KV_DIM,
    HETEROGENEOUS_STAGING_BATCH_BLOCKS,
    HETEROGENEOUS_STAGING_BUFFER_COUNT,
    HeterogeneousKVCacheTransfer,
    HeterogeneousPeerMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layout import (
    DEEPSEEK_V4_FLASH_FP8_PACKED,
    DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
    LAYOUT_METADATA_VERSION,
    KVCacheConverter,
    KVTransferRoute,
    build_layout_kind,
    resolve_metadata_route,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    RegisterRegions,
    get_transfer_timeout_value,
    inject_qos,
    truncate_block_hashes_fallback,
    validate_register_region_count,
)
from vllm_ascend.utils import enable_custom_op, get_kv_cache_tensor_layers, is_vl_model

# isort: off
if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionMetadata  # type: ignore
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.request import Request
# isort: on

GET_META_MSG = b"get_meta_msg"
GET_META_REPLY_MSG = b"get_meta_reply"
DONE_RECVING_MSG = b"done_recving_msg"


def _get_group_storage_block_size(kv_cache_spec: Any) -> int:
    """Return physical cache rows represented by one scheduler block."""
    component_specs = getattr(kv_cache_spec, "kv_cache_specs", None)
    if component_specs is not None:
        sizes = {_get_group_storage_block_size(spec) for spec in component_specs.values()}
        if len(sizes) != 1:
            raise ValueError("All specs in one KV cache group must use the same storage block size.")
        return sizes.pop()

    storage_size = getattr(kv_cache_spec, "num_states", None)
    if storage_size is None:
        storage_size = getattr(kv_cache_spec, "storage_block_size", kv_cache_spec.block_size)
    return int(storage_size)


# A busy peer can otherwise keep a global executor worker forever when the
# number of peers is larger than max_workers. Yield after a small FIFO batch so
# other peers already waiting in the global executor queue can make progress.
MAX_REQUESTS_PER_PEER_HANDLER = 5


class RemotePortInfo(TypedDict):
    num: int
    host: str


class KVCacheTensorLayout(msgspec.Struct, omit_defaults=True, dict=True):
    """Typed alias for a tensor view within a registered Mooncake page."""

    name: str
    region_index: int
    offset: int
    shape: list[int]
    stride: list[int]
    dtype: str
    group_ids: list[int]
    tensor_index: int = -1


def _tensor_layout_component(layout: KVCacheTensorLayout) -> tuple[str, str, tuple[int, ...], int]:
    """Return the direct-transfer component identity, excluding addresses."""
    return layout.name, layout.dtype, tuple(layout.group_ids), layout.tensor_index


class MooncakeAgentMetadata(msgspec.Struct, omit_defaults=True, dict=True):
    engine_id: str
    te_rpc_port: int
    block_size: int
    kv_caches_base_addr: list[int]
    num_blocks: int
    block_lens: list[int]
    ssm_sizes: tuple[int, int]
    block_strides: list[int]
    local_ip: str = ""
    # Optional fields preserve legacy homogeneous handshakes.
    metadata_version: int = 1
    layout_kind: str = ""
    heterogeneous_enabled: bool = False
    group_block_sizes: list[int] = msgspec.field(default_factory=list)
    tensor_layouts: list[KVCacheTensorLayout] = msgspec.field(default_factory=list)
    group_tensor_layouts: list[KVCacheTensorLayout] = msgspec.field(default_factory=list)


@dataclass(frozen=True)
class _SharedPage:
    placements: tuple[tuple[str, int], ...]
    block_stride: int


def _reconstruct_shared_pages(
    kv_cache_config: KVCacheConfig,
    kv_caches: dict[str, Any],
) -> list[_SharedPage]:
    """Rebuild shared physical pages from descriptors and runtime views.

    ``layer_stride == 0`` retains the legacy ``shared_by`` contract: all
    descriptor layers alias one standalone tensor. For nonzero layer strides,
    a layer's physical start is ``base + offset + index * layer_stride`` and
    component placements within the first block of a slot share one page.
    Runtime view addresses can differ from descriptor placements when the
    backend exposes an inner-page component.
    """
    pages_by_key: dict[tuple[str, int, int], list[tuple[str, int]]] = {}
    page_strides: dict[tuple[str, int, int], int] = {}
    strided_placements: list[tuple[str, int, int, int]] = []
    for descriptor_idx, descriptor in enumerate(kv_cache_config.kv_cache_tensors):
        descriptor_layers: list[tuple[str, int, tuple[torch.Tensor, ...]]] = []
        for layer_idx, layer_name in enumerate(get_kv_cache_tensor_layers(descriptor)):
            placement_start = descriptor.offset + layer_idx * descriptor.layer_stride
            descriptor_layers.append(
                (
                    layer_name,
                    placement_start,
                    as_kv_cache_tensors(kv_caches[layer_name]),
                )
            )

        if descriptor.layer_stride == 0:
            page_base = min(tensor.data_ptr() for _, _, layer_tensors in descriptor_layers for tensor in layer_tensors)
            page_key = ("shared_by", descriptor_idx, 0)
            pages_by_key[page_key] = [
                (
                    layer_name,
                    min(tensor.data_ptr() for tensor in layer_tensors) - page_base,
                )
                for layer_name, _, layer_tensors in descriptor_layers
            ]
            page_strides[page_key] = descriptor.block_stride
            continue

        descriptor_base = min(
            min(tensor.data_ptr() for tensor in layer_tensors) - placement_start
            for _, placement_start, layer_tensors in descriptor_layers
        )
        for layer_name, placement_start, layer_tensors in descriptor_layers:
            layer_start = descriptor_base + placement_start
            strided_placements.append(
                (layer_name, descriptor.block_stride, layer_start, min(t.data_ptr() for t in layer_tensors))
            )

    # Singleton descriptors can place K, indexer and scale at different offsets
    # in one slot. Recover the slot's first-block base before registering full
    # pages; an inner component must not become an independent page transfer.
    page_bases: dict[tuple[int, int], int] = {}
    last_base_by_stride: dict[int, int] = {}
    for stride, start in sorted({(stride, start) for _, stride, start, _ in strided_placements}):
        base = last_base_by_stride.get(stride)
        if base is None or start >= base + stride:
            base = start
            last_base_by_stride[stride] = base
        page_bases[stride, start] = base

    for layer_name, stride, start, pointer in strided_placements:
        base = page_bases[stride, start]
        page_key = ("strided", stride, base)
        pages_by_key.setdefault(page_key, []).append((layer_name, pointer - base))
        page_strides[page_key] = stride

    return [
        _SharedPage(
            placements=tuple(placements),
            block_stride=page_strides[page_key],
        )
        for page_key, placements in pages_by_key.items()
    ]


@dataclass
class ReqMeta:
    local_block_ids: BlockIds
    num_external_tokens: int
    remote_block_ids: BlockIds
    remote_host: str
    remote_port: int
    remote_engine_id: str
    remote_request_id: str
    remote_ptp_size: int | None
    remote_multi_nodes_meta_mapping: dict[str, dict[str, Any]]
    num_prompt_blocks: int
    remote_pcp_size: int = 1


@dataclass
class SizedDict(OrderedDict):
    def __init__(self, max_size=16000, *args, **kwargs):
        self.max_size = max_size
        super().__init__(*args, **kwargs)

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if len(self) > self.max_size:
            self.popitem(last=False)

    def __getitem__(self, key):
        try:
            return super().__getitem__(key)
        except KeyError:
            value: dict[int, list[int]] = {}
            self[key] = value
            return value


class KVCacheTaskTracker:
    def __init__(self):
        super().__init__()

        self.done_task_lock = threading.Lock()
        self.finished_requests: set[str] = set()
        # Only used in prefill node. Tracks requests whose kv blocks freeing is
        # intentionally delayed. Each entry is a tuple of (request_id,
        # timestamp). If a request remains in this queue for too long, it will
        # be force-freed.
        self.delayed_free_requests: OrderedDict[str, float] = OrderedDict()
        self.reqs_to_process: set[str] = set()

    def add_req_to_process(self, request_id: str):
        self.reqs_to_process.add(request_id)

    def add_not_transfer_request(self, request_id: str):
        with self.done_task_lock:
            self.finished_requests.add(request_id)
            self.reqs_to_process.discard(request_id)

    def update_done_task_count(self, request_id: str):
        with self.done_task_lock:
            if request_id in self.reqs_to_process:
                self.finished_requests.add(request_id)
                self.reqs_to_process.discard(request_id)
                self.delayed_free_requests.pop(request_id, None)
            else:
                logger.error(
                    "MooncakeConnector finish req not in reqs to process. "
                    "request_id=%s. "
                    "Possible cause: Request was already completed or not properly tracked. "
                    "Check: Verify request lifecycle and tracking logic.",
                    request_id,
                )

    def get_and_clear_finished_requests(self) -> set[str]:
        """
        Get and clear the requests that have been completed.
        Returns:
            A set of request IDs that have been completed.
        """
        with self.done_task_lock:
            finished_requests = self.finished_requests.copy()
            expired_requests = self._retrieve_expired_requests()
            finished_requests.update(expired_requests)
            self.finished_requests.clear()
        return finished_requests

    def add_delayed_request(self, request_id: str, delay_start_time: float):
        """Add a delayed free request."""
        with self.done_task_lock:
            if request_id in self.reqs_to_process:
                self.delayed_free_requests[request_id] = delay_start_time

    def _retrieve_expired_requests(self):
        """Retrieve all expired delayed requests."""
        expired_requests: set[str] = set()
        # Free delayed requests if they exceed the timeout
        current_time = time.time()
        while self.delayed_free_requests:
            request_id = next(iter(self.delayed_free_requests))
            delay_start_time = self.delayed_free_requests[request_id]
            if current_time - delay_start_time > envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:
                self.delayed_free_requests.popitem(last=False)
                self.reqs_to_process.discard(request_id)
                expired_requests.add(request_id)
                logger.info(
                    "Force freed expired request: %s. "
                    "Reason: Request exceeded timeout threshold (%s seconds). "
                    "Action: Resources have been forcibly released to prevent memory leak.",
                    request_id,
                    envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                )
            else:
                break
        return expired_requests


class KVCacheSendingThread(threading.Thread):
    def __init__(
        self,
        vllm_config: VllmConfig,
        tp_rank: int,
        prefill_tp_size: int,
        local_engine_id: str,
        side_channel_host: str,
        side_channel_port: int,
        metadata: MooncakeAgentMetadata,
        ready_event: threading.Event,
        kv_caches: dict[str, Any],
        pcp_rank: int,
    ):
        super().__init__(daemon=True, name="KVCacheSendingThread")
        self.tp_rank = tp_rank
        self.prefill_tp_size = prefill_tp_size
        self.pp_rank = get_pp_group().rank_in_group
        self.pcp_size = get_pcp_group().world_size
        self.pcp_rank = pcp_rank
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.tp_size = get_tensor_model_parallel_world_size()
        self.local_engine_id = local_engine_id
        self.side_channel_host = side_channel_host
        self.side_channel_port = side_channel_port
        self.metadata = metadata
        self.ready_event = ready_event
        self.kv_caches = kv_caches
        self.port_send_num: dict[str, int] = {}

        self.task_tracker = KVCacheTaskTracker()

    def get_and_clear_finished_requests(self) -> set[str]:
        """
        Get and clear the requests that have been completed.
        Returns:
            A set of request IDs that have been completed.
        """
        return self.task_tracker.get_and_clear_finished_requests()

    def add_not_transfer_request(self, request_id: str):
        self.task_tracker.add_not_transfer_request(request_id)

    def add_delayed_request(self, request_id: str, delay_start_time: float):
        return self.task_tracker.add_delayed_request(request_id, delay_start_time)

    def run(self):
        """Run the thread to handle KV cache transfer requests."""
        try:
            # Listen for new requests for metadata. NOTE(rob): we need each rank
            # to have a unique port. This hack to keeps us moving. We will
            # switch when moving to etcd or where we have a single ZMQ socket in
            # the scheduler.
            device_index = (self.pp_rank * self.pcp_size + self.pcp_rank) * self.tp_size + self.tp_rank
            handshake_port = self.side_channel_port + device_index
            path = make_zmq_path("tcp", self.side_channel_host, handshake_port)
            logger.info(
                "KVCacheSendingThread started listening on path: %s. Thread: tp_rank=%d, pp_rank=%d",
                path,
                self.tp_rank,
                self.pp_rank,
            )
            with zmq_ctx(zmq.ROUTER, path) as sock:  # type: ignore
                self.ready_event.set()
                self.run_busy_loop(sock)
        except Exception as e:
            logger.exception(
                "Mooncake KVCacheSendingThread encountered exception. "
                "Thread: tp_rank=%d, pp_rank=%d, listening_path=%s. "
                "Error: %s",
                self.tp_rank,
                self.pp_rank,
                path,
                e,
            )

    def run_busy_loop(self, sock: zmq.Socket):  # type: ignore
        encoder = msgspec.msgpack.Encoder()
        encoded_data = encoder.encode(self.metadata)
        size_in_bytes = len(encoded_data)
        logger.debug("Size of encoded MooncakeAgentMetadata: %s bytes", str(size_in_bytes))

        decoder: msgspec.msgpack.Decoder[tuple] = msgspec.msgpack.Decoder(type=tuple)
        while True:
            try:
                frames = sock.recv_multipart()
                if len(frames) < 2:
                    logger.error(
                        "Invalid message format in KVCacheSendingThread. "
                        "Expected: at least 2 frames (identity + payload). "
                        "Actual: %d frames. "
                        "Frames: %s. "
                        "Check: Verify message sender implementation.",
                        len(frames),
                        frames,
                    )
                    continue

                identity = frames[0]
                payload = [f for f in frames[1:] if f != b""]
                if len(payload) != 1:
                    logger.error(
                        "Invalid message format in KVCacheSendingThread. "
                        "Expected: exactly 1 payload frame. "
                        "Actual: %d payload frames. "
                        "Frames: %s. "
                        "Check: Verify message sender removes empty frames correctly.",
                        len(payload),
                        frames,
                    )
                    continue

                msg = decoder.decode(payload[0])
                if msg[0] == GET_META_MSG:
                    if len(msg) > 1 and isinstance(msg[1], dict) and msg[1].get("layout_kind"):
                        peer = msg[1]
                        route = resolve_metadata_route(
                            self.metadata.layout_kind,
                            peer["layout_kind"],
                            source_heterogeneous_enabled=self.metadata.heterogeneous_enabled,
                            target_heterogeneous_enabled=peer.get("heterogeneous_enabled", False),
                            source_metadata_version=self.metadata.metadata_version,
                            target_metadata_version=peer.get("metadata_version", 1),
                        )
                        response = encoder.encode(
                            (
                                GET_META_REPLY_MSG,
                                encoded_data,
                                route.mode,
                                route.converter_key or "",
                                route.reason,
                            )
                        )
                    else:
                        # Preserve the original response for legacy consumers.
                        response = encoded_data
                    sock.send_multipart((identity, b"", response))
                elif msg[0] == DONE_RECVING_MSG:
                    logger.debug("Got DONE_RECVING_MSG for request %s", msg[1])
                    request_id = msg[1]
                    remote_port_send_num = msg[2]
                    if remote_port_send_num:
                        if request_id not in self.port_send_num:
                            self.port_send_num[request_id] = 0
                        self.port_send_num[request_id] += 1
                        device_index = self.pp_rank * self.tp_size + self.tp_rank
                        handshake_port = self.side_channel_port + device_index
                        if self.port_send_num[request_id] >= remote_port_send_num[handshake_port]["num"]:
                            self.task_tracker.update_done_task_count(request_id)
                            del self.port_send_num[request_id]
                    else:
                        self.task_tracker.update_done_task_count(request_id)
                    # Acknowledge the request completion.
                    while True:
                        try:
                            # Send ACK to the sender.
                            sock.send_multipart((identity, b"", b"ACK"), flags=zmq.NOBLOCK)  # type: ignore
                            break
                        except zmq.Again:  # type: ignore
                            # If the socket is not ready, retry sending.
                            logger.debug("Socket not ready, retrying to send ACK for request %s", msg[1])
                            time.sleep(0.01)
                else:
                    logger.error(
                        "Connection listener received unexpected message type. "
                        "Expected: GET_META_MSG or DONE_RECVING_MSG. "
                        "Actual: %s. "
                        "Full message: %s. "
                        "Check: Verify message protocol implementation.",
                        msg[0] if msg else "empty",
                        msg,
                    )
            except Exception as e:
                logger.error(
                    "Connection listener encountered exception during message processing. "
                    "Exception type: %s. "
                    "Error: %s. "
                    "Context: Processing frames from socket. "
                    "Check: Review message handling logic and socket state.",
                    type(e).__name__,
                    e,
                )


class KVCacheRecvingThread(threading.Thread):
    def __init__(
        self,
        tp_rank: int,
        tp_size: int,
        _prefill_pp_size: int,
        engine: TransferEngine,
        local_engine_id: str,
        local_handshake_port: int,
        side_channel_port: int,
        local_kv_caches_base_addr: list[int],
        block_len_per_addr: list[int],
        block_stride_per_addr: list[int],
        addr_group_idx: list[list[int]],
        mamba_ssm_size: tuple[int, int],
        use_hybrid,
        has_mamba,
        hma_group_size,
        ready_event: threading.Event,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, Any],
        prefill_pp_layer_partition: str | None = None,
        heterogeneous_staging_buffer: torch.Tensor | list[torch.Tensor] | None = None,
        local_layout_kind: str = "",
        heterogeneous_enabled: bool = False,
        local_metadata_version: int = 1,
        local_group_tensor_layouts: list[KVCacheTensorLayout] | None = None,
    ):
        super().__init__(daemon=True, name="KVCacheRecvingThread")
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self._prefill_pp_size = _prefill_pp_size
        self.local_engine_id = local_engine_id
        self.local_handshake_port = local_handshake_port
        self.side_channel_port = side_channel_port
        self.engine = engine
        self.ready_event = ready_event

        self.kv_caches = kv_caches
        self.heterogeneous_staging_buffer = heterogeneous_staging_buffer
        self.local_layout_kind = local_layout_kind
        self.heterogeneous_enabled = heterogeneous_enabled
        self.local_metadata_version = local_metadata_version
        self.local_group_tensor_layouts = local_group_tensor_layouts or []
        self.kv_caches_base_addr: dict[str, dict[int, list[int]]] = SizedDict()
        self.kv_caches_base_addr[local_engine_id][local_handshake_port] = local_kv_caches_base_addr
        self.block_len_per_addr = block_len_per_addr
        self.block_stride_per_addr = block_stride_per_addr
        self.addr_group_idx = addr_group_idx
        self.hma_group_size = hma_group_size
        self.mamba_ssm_size = mamba_ssm_size
        self.remote_te_port: dict[str, dict[int, int]] = SizedDict()
        self.remote_block_lens: dict[str, dict[int, list[int]]] = SizedDict()
        self.remote_tensor_layouts: dict[str, dict[int, list[KVCacheTensorLayout]]] = SizedDict()
        self.remote_group_tensor_layouts: dict[str, dict[int, list[KVCacheTensorLayout]]] = SizedDict()
        self.remote_group_block_sizes: dict[str, dict[int, list[int]]] = SizedDict()
        self.remote_block_strides: dict[str, dict[int, list[int]]] = SizedDict()
        self.remote_transfer_routes: dict[str, dict[int, KVTransferRoute]] = SizedDict()
        self.remote_metadata_lock = threading.Lock()

        self.request_queue: queue.Queue[Any] = queue.Queue()
        first_kv_cache = next(iter(self.kv_caches.values()))
        first_tensor = first_kv_cache[0] if isinstance(first_kv_cache, (tuple, list)) else first_kv_cache
        # NPU device selection is thread-local. Executor workers do not inherit
        # the device selected by the model worker thread and would otherwise
        # use device 0 on their first NPU operation.
        kv_cache_device = first_tensor.device
        self.executor = ThreadPoolExecutor(
            max_workers=32,
            initializer=torch.npu.set_device,
            initargs=(kv_cache_device,),
        )
        self.peer_request_queues: defaultdict[tuple[str, int], deque[dict[str, Any]]] = defaultdict(deque)
        self.active_peer_request_handlers: set[tuple[str, int]] = set()
        self.peer_request_queues_lock = threading.Lock()
        self.request_task_counts: defaultdict[str, int] = defaultdict(int)
        self.finished_request_markers: set[str] = set()
        self.request_task_counts_lock = threading.Lock()
        self.failed_request_block_ids: defaultdict[str, set[int]] = defaultdict(set)
        self.invalid_block_ids: set[int] = set()
        self.invalid_block_ids_lock = threading.Lock()

        self.task_tracker = KVCacheTaskTracker()

        self.encoder = msgspec.msgpack.Encoder()
        self.decoder: msgspec.msgpack.Decoder[MooncakeAgentMetadata] = msgspec.msgpack.Decoder(MooncakeAgentMetadata)
        self.remote_sockets_lock = threading.Lock()
        self.remote_sockets: dict[  # type: ignore
            str, deque[zmq.Socket]
        ] = defaultdict(  # type: ignore
            deque
        )
        self.timeout = 1.0  # seconds

        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.model_config = self.vllm_config.model_config
        self.use_mla = self.model_config.is_deepseek_mla
        self.use_compress = hasattr(self.vllm_config.model_config.hf_config, "compress_ratios")
        self.use_hybrid = use_hybrid
        self.has_mamba = has_mamba
        self.kv_cache_specs = [g.kv_cache_spec for g in kv_cache_config.kv_cache_groups]
        self.group_block_sizes = [
            _get_group_storage_block_size(group.kv_cache_spec) for group in kv_cache_config.kv_cache_groups
        ]
        self.heterogeneous_transfer = (
            HeterogeneousKVCacheTransfer(engine, kv_caches, self.group_block_sizes, heterogeneous_staging_buffer)
            if heterogeneous_staging_buffer is not None
            else None
        )
        self.heterogeneous_transfers: dict[str, KVCacheConverter] = (
            {DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8: self.heterogeneous_transfer}
            if self.heterogeneous_transfer is not None
            else {}
        )
        self.block_size = self.vllm_config.cache_config.block_size
        self.num_layers = self.model_config.hf_text_config.num_hidden_layers
        self.pp_layer_indices = {
            rank: get_prefill_pp_indices(self.num_layers, rank, self._prefill_pp_size, prefill_pp_layer_partition)
            for rank in range(self._prefill_pp_size)
        }
        if not is_vl_model(vllm_config) and not self.use_compress:
            if self.use_mla:
                self.k_head_dim = self.model_config.hf_text_config.kv_lora_rank
                self.v_head_dim = self.model_config.hf_text_config.qk_rope_head_dim
                self.num_kv_heads = 1
            else:
                self.k_head_dim = self.model_config.hf_text_config.head_dim
                self.v_head_dim = self.model_config.hf_text_config.head_dim
                self.num_kv_heads = max(self.model_config.hf_text_config.num_key_value_heads // self.tp_size, 1)
        self.proc_not_transfer_request: dict[str, bool] = {}
        self.proc_not_transfer_request_lock = threading.Lock()

    def add_request(
        self,
        request_id: str,
        remote_request_id: str,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        remote_engine_id: str,
        remote_host: str,
        remote_handshake_port: int,
        offset: int,
        tp_num_need_pulls: int,
        remote_port_send_num: dict[int, RemotePortInfo] | None = None,
        all_task_done: bool = False,
    ):
        """Add a new request to the queue for processing."""
        if remote_port_send_num is None:
            remote_port_send_num = {}
        logger.debug("Adding request %s to the queue.", request_id)
        self.request_queue.put(
            {
                "request_id": request_id,
                "local_block_ids": local_block_ids,
                "remote_block_ids": remote_block_ids,
                "remote_engine_id": remote_engine_id,
                "remote_request_id": remote_request_id,
                "remote_host": remote_host,
                "remote_handshake_port": remote_handshake_port,
                "offset": offset,
                "tp_num_need_pulls": tp_num_need_pulls,
                "remote_port_send_num": remote_port_send_num,
                "all_task_done": all_task_done,
            }
        )

    def get_and_clear_finished_requests(self) -> set[str]:
        """
        Get and clear the requests that have been completed.
        Returns:
            A set of request IDs that have been completed.
        """
        return self.task_tracker.get_and_clear_finished_requests()

    def run(self):
        """Run the thread to handle KV cache transfer requests."""
        self.ready_event.set()
        while True:
            try:
                request_data = self.request_queue.get()
                if request_data is None:
                    logger.warning("Received a None request. ")
                    self.request_queue.task_done()
                    continue
                self._submit_request(request_data)
            except Exception as e:
                logger.error("Error in KVCacheTransferThread. error=%s. ", e)

    def _submit_request(self, request_data: dict[str, Any]) -> None:
        peer_key = (request_data["remote_host"], request_data["remote_handshake_port"])
        self._mark_request_task_submitted(request_data)
        should_start_worker = False
        with self.peer_request_queues_lock:
            self.peer_request_queues[peer_key].append(request_data)
            if peer_key not in self.active_peer_request_handlers:
                self.active_peer_request_handlers.add(peer_key)
                should_start_worker = True

        if should_start_worker:
            self.executor.submit(self._handle_peer_requests, peer_key)

    def _handle_peer_requests(self, peer_key: tuple[str, int]) -> None:
        requests_handled = 0
        while requests_handled < MAX_REQUESTS_PER_PEER_HANDLER:
            with self.peer_request_queues_lock:
                peer_queue = self.peer_request_queues.get(peer_key)
                if not peer_queue:
                    self.peer_request_queues.pop(peer_key, None)
                    self.active_peer_request_handlers.discard(peer_key)
                    return
                req_meta = peer_queue.popleft()

            requests_handled += 1
            try:
                self._handle_request(req_meta)
            except Exception:
                logger.exception(
                    "Error handling KV cache transfer request for peer %s:%d.",
                    peer_key[0],
                    peer_key[1],
                )

        should_resubmit = False
        with self.peer_request_queues_lock:
            peer_queue = self.peer_request_queues.get(peer_key)
            if peer_queue:
                should_resubmit = True
            else:
                self.peer_request_queues.pop(peer_key, None)
                self.active_peer_request_handlers.discard(peer_key)

        if should_resubmit:
            self.executor.submit(self._handle_peer_requests, peer_key)

    def _mark_request_task_submitted(self, req_meta: dict[str, Any]) -> None:
        request_id = req_meta["request_id"]
        with self.request_task_counts_lock:
            self.request_task_counts[request_id] += 1
            if req_meta["all_task_done"]:
                self.finished_request_markers.add(request_id)

    def _mark_request_task_done(self, request_id: str, all_task_done: bool) -> bool:
        with self.request_task_counts_lock:
            pending_count = self.request_task_counts.get(request_id)
            if pending_count is None:
                return all_task_done

            pending_count -= 1
            if pending_count > 0:
                self.request_task_counts[request_id] = pending_count
                return False

            self.request_task_counts.pop(request_id, None)
            has_finished_marker = request_id in self.finished_request_markers
            self.finished_request_markers.discard(request_id)
            return has_finished_marker

    def _handle_request(self, req_meta: dict[str, Any]):
        request_id = req_meta["request_id"]
        remote_request_id = req_meta["remote_request_id"]
        remote_host = req_meta["remote_host"]
        remote_handshake_port = req_meta["remote_handshake_port"]
        remote_port_send_num = req_meta["remote_port_send_num"]
        all_task_done = req_meta["all_task_done"]

        try:
            logger.debug("Starting to transfer KV cache for request %s.", remote_request_id)
            if not self.use_hybrid:
                self._transfer_kv_cache(req_meta)
            else:
                self._transfer_kv_cache_all_groups(req_meta)
            logger.debug("Finished transferring KV cache for request %s.", remote_request_id)
        except Exception:
            with self.request_task_counts_lock:
                self.failed_request_block_ids[request_id].update(
                    block_id for group_blocks in req_meta["local_block_ids"] for block_id in group_blocks
                )
            logger.exception("Failed to transfer KV cache for request %s.", remote_request_id)
        finally:
            self._send_done_signal_to_free_remote_port(remote_request_id, remote_host, remote_port_send_num)
            all_tasks_done = self._mark_request_task_done(request_id, all_task_done)
            if all_tasks_done:
                with self.request_task_counts_lock:
                    failed_blocks = self.failed_request_block_ids.pop(request_id, set())
                if failed_blocks:
                    with self.invalid_block_ids_lock:
                        self.invalid_block_ids.update(failed_blocks)
                if any(req_meta["local_block_ids"]):
                    self.task_tracker.update_done_task_count(request_id)
                with self.proc_not_transfer_request_lock:
                    self.proc_not_transfer_request.pop(remote_request_id, None)
            self.request_queue.task_done()
            # Always send the done signal to the remote host to ensure proper
            # resource cleanup. Failing to do so may cause a memory leak on the
            # remote host.
            self._send_done_recv_signal(remote_request_id, remote_host, remote_handshake_port, remote_port_send_num)

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear the local blocks whose remote KV transfer failed."""
        with self.invalid_block_ids_lock:
            invalid_block_ids = self.invalid_block_ids
            self.invalid_block_ids = set()
        return invalid_block_ids

    def _send_done_signal_to_free_remote_port(
        self, request_id: str, remote_host: str, remote_port_send_num: dict[int, RemotePortInfo]
    ):
        if self.side_channel_port != self.local_handshake_port or not remote_port_send_num:
            return
        with self.proc_not_transfer_request_lock:
            if request_id not in self.proc_not_transfer_request:
                self.proc_not_transfer_request[request_id] = True
            should_send = self.proc_not_transfer_request[request_id]
            if should_send:
                self.proc_not_transfer_request[request_id] = False
        if should_send:
            for remote_port in remote_port_send_num:
                if remote_port_send_num[remote_port]["num"] == 0:
                    remote_host_ = remote_port_send_num[remote_port]["host"]
                    self._send_done_recv_signal(request_id, remote_host_, remote_port, remote_port_send_num)

    def _transfer_kv_cache_all_groups(self, req_meta: dict[str, Any]):
        """Dispatch to conversion only when the registered layouts require it."""
        local_block_ids = req_meta["local_block_ids"]
        remote_engine_id = req_meta["remote_engine_id"]
        remote_host = req_meta["remote_host"]
        remote_handshake_port = req_meta["remote_handshake_port"]
        if sum(len(group_block_ids) for group_block_ids in local_block_ids) == 0:
            return

        with self.remote_metadata_lock:
            has_remote_metadata = (
                remote_engine_id in self.kv_caches_base_addr
                and remote_handshake_port in self.kv_caches_base_addr[remote_engine_id]
            )
        if not has_remote_metadata:
            self._get_remote_metadata(remote_host, remote_handshake_port)

        if self._needs_heterogeneous_conversion(remote_engine_id, remote_handshake_port):
            self._transfer_heterogeneous_groups(req_meta)
        else:
            self._transfer_homogeneous_groups(req_meta)

    def _transfer_homogeneous_groups(self, req_meta: dict[str, Any]):
        """Keep the established direct-DMA path for equal or legacy layouts."""
        remote_request_id = req_meta["remote_request_id"]
        remote_block_ids = req_meta["remote_block_ids"]
        local_block_ids = req_meta["local_block_ids"]
        remote_engine_id = req_meta["remote_engine_id"]
        remote_host = req_meta["remote_host"]
        remote_handshake_port = req_meta["remote_handshake_port"]
        # offset = req_meta["offset"]
        # tp_num_need_pulls = req_meta["tp_num_need_pulls"]

        # Full prefix cache hit: do not need to read remote blocks, just notify
        # P worker that we have the blocks we need.
        num_local_blocks = sum(len(group_block_ids) for group_block_ids in local_block_ids)
        if num_local_blocks == 0:
            return

        num_remote_blocks = sum(len(group_block_ids) for group_block_ids in remote_block_ids)  # noqa: F841
        # Check if we have the remote metadata cached.
        with self.remote_metadata_lock:
            has_remote_metadata = (
                remote_engine_id in self.kv_caches_base_addr
                and remote_handshake_port in self.kv_caches_base_addr[remote_engine_id]
            )
        if not has_remote_metadata:
            self._get_remote_metadata(remote_host, remote_handshake_port)
        with self.remote_metadata_lock:
            remote_kv_caches_base_addrs = self.kv_caches_base_addr[remote_engine_id][remote_handshake_port]
            local_kv_caches_base_addrs = self.kv_caches_base_addr[self.local_engine_id][self.local_handshake_port]
            remote_transfer_port = self.remote_te_port[remote_engine_id][remote_handshake_port]
        session_id = f"{remote_host}:{remote_transfer_port}"

        # With P-side PP the remote worker only owns its stage's
        # kv_cache_tensors. Offset the local (D) group-major flat addr list to
        # the remote stage's global group range before zipping, so stage-1
        # data lands in D's groups 8-15 instead of overwriting groups 0-7.
        local_addrs = local_kv_caches_base_addrs
        block_len_arr = self.block_len_per_addr
        block_stride_arr = self.block_stride_per_addr
        addr_group_arr = self.addr_group_idx
        if self._prefill_pp_size > 1:
            tp_num_need_pulls = req_meta["tp_num_need_pulls"]
            remote_pp_rank = req_meta["offset"] // tp_num_need_pulls
            num_groups = len(self.kv_cache_config.kv_cache_tensors)
            groups_per_stage = num_groups // self._prefill_pp_size
            addrs_per_group, rem = divmod(len(local_addrs), num_groups)
            if rem != 0:
                raise ValueError("non-uniform per-group address counts unsupported")
            if num_groups % self._prefill_pp_size != 0:
                raise ValueError("pp split not group-aligned")
            start = remote_pp_rank * groups_per_stage * addrs_per_group
            end = (remote_pp_rank + 1) * groups_per_stage * addrs_per_group
            local_addrs = local_addrs[start:end]
            block_len_arr = self.block_len_per_addr[start:end]
            block_stride_arr = self.block_stride_per_addr[start:end]
            if addr_group_arr:
                addr_group_arr = self.addr_group_idx[start:end]
            logger.debug(
                "Cross-PP pull alignment: remote_port=%d -> pp_rank=%d local_addrs[%d:%d]=%d remote=%d",
                remote_handshake_port,
                remote_pp_rank,
                start,
                end,
                len(local_addrs),
                len(remote_kv_caches_base_addrs),
            )

        req_start_time = time.perf_counter()
        src_list, dst_list, length_list = [], [], []
        for i in range(self.hma_group_size):
            if not remote_block_ids[i] or not local_block_ids[i]:
                continue
            cur_remote_block_ids = remote_block_ids[i]
            cur_local_block_ids = local_block_ids[i]
            if not isinstance(self.kv_cache_specs[i], MambaSpec) and len(cur_local_block_ids) < len(
                cur_remote_block_ids
            ):
                cur_remote_block_ids = cur_remote_block_ids[-len(cur_local_block_ids) :]
            grouped_remote_block_ids, grouped_local_block_ids = group_concurrent_contiguous(
                cur_remote_block_ids, cur_local_block_ids
            )
            for k, (src_layer_base_addr, dst_layer_base_addr) in enumerate(
                zip(local_addrs, remote_kv_caches_base_addrs)
            ):
                if addr_group_arr and i not in addr_group_arr[k]:
                    continue
                block_len = block_len_arr[k]
                block_stride = block_stride_arr[k]
                for remote_block_id, local_block_id in zip(grouped_remote_block_ids, grouped_local_block_ids):
                    src = src_layer_base_addr + local_block_id[0] * block_stride
                    dst = dst_layer_base_addr + remote_block_id[0] * block_stride
                    length = block_len * len(local_block_id)
                    src_list.append(src)
                    dst_list.append(dst)
                    length_list.append(length)

        ret = self.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)
        if ret < 0:
            logger.error(
                "Mooncake transfer failed for request. remote_request_id=%s, ret=%d. ",
                req_meta["remote_request_id"],
                ret,
            )
            raise RuntimeError(f"Mooncake transfer failed, ret: {ret}")

        req_end_time = time.perf_counter()
        req_transfer_elapsed = (req_end_time - req_start_time) * 1000
        logger.info(
            "KV cache transfer for request %s took %.2f ms. local_ip %s local_device_id %s remote_session_id %s",
            remote_request_id,
            req_transfer_elapsed,
            get_ip(),
            self.tp_rank,
            session_id,
        )

    def _needs_heterogeneous_conversion(self, engine_id: str, remote_port: int) -> bool:
        route = self.remote_transfer_routes.get(engine_id, {}).get(remote_port)
        if route is None:
            raise RuntimeError("KV transfer route was not resolved during the peer handshake.")
        if route.mode == "unsupported":
            raise RuntimeError(
                f"Unsupported KV layout pair {route.source_layout_kind!r} -> "
                f"{route.target_layout_kind!r}: {route.reason}."
            )
        if route.mode == "heterogeneous" and route.converter_key not in self.heterogeneous_transfers:
            raise RuntimeError(
                f"KV converter {route.converter_key!r} is selected, but it is not registered in this worker."
            )
        return route.mode == "heterogeneous"

    def _transfer_heterogeneous_groups(self, req_meta: dict[str, Any]) -> None:
        engine_id = req_meta["remote_engine_id"]
        remote_port = req_meta["remote_handshake_port"]
        route = self.remote_transfer_routes.get(engine_id, {}).get(remote_port)
        converter = self.heterogeneous_transfers.get(route.converter_key) if route is not None else None
        if converter is None:
            raise RuntimeError("Heterogeneous KV route has no registered converter instance.")
        with self.remote_metadata_lock:
            group_layouts = self.remote_group_tensor_layouts.get(engine_id, {}).get(remote_port, [])
            if not group_layouts:
                raise RuntimeError(
                    "Heterogeneous KV transfer requires per-group tensor metadata; "
                    f"the producer must advertise metadata_version >= {LAYOUT_METADATA_VERSION}."
                )
            peer = HeterogeneousPeerMetadata(
                base_addrs=self.kv_caches_base_addr[engine_id][remote_port],
                block_strides=self.remote_block_strides[engine_id][remote_port],
                tensor_layouts=group_layouts,
                group_block_sizes=self.remote_group_block_sizes[engine_id][remote_port],
                transfer_port=self.remote_te_port[engine_id][remote_port],
            )
        converter.transfer(req_meta, peer)

    def _validate_homogeneous_peer_layout(self, agent_meta: MooncakeAgentMetadata) -> None:
        """Reject equal-kind peers whose direct-DMA storage contract differs."""
        if agent_meta.block_lens and self.block_len_per_addr and agent_meta.block_lens != self.block_len_per_addr:
            raise RuntimeError(
                "Homogeneous KV route requires matching physical block lengths. "
                f"remote={agent_meta.block_lens}, local={self.block_len_per_addr}."
            )

        remote_strides = agent_meta.block_strides or agent_meta.block_lens
        if remote_strides and self.block_stride_per_addr and remote_strides != self.block_stride_per_addr:
            raise RuntimeError(
                "Homogeneous KV route requires matching physical block strides. "
                f"remote={remote_strides}, local={self.block_stride_per_addr}."
            )

        if agent_meta.group_block_sizes and agent_meta.group_block_sizes != self.group_block_sizes:
            raise RuntimeError(
                "Homogeneous KV route requires matching group block sizes. "
                f"remote={agent_meta.group_block_sizes}, local={self.group_block_sizes}."
            )

        if agent_meta.group_tensor_layouts and self.local_group_tensor_layouts:
            remote_components = Counter(_tensor_layout_component(layout) for layout in agent_meta.group_tensor_layouts)
            local_components = Counter(_tensor_layout_component(layout) for layout in self.local_group_tensor_layouts)
            if any(count > local_components[component] for component, count in remote_components.items()):
                raise RuntimeError("Homogeneous KV route has incompatible cache components between P and D.")

    def _transfer_kv_cache(self, req_meta: dict[str, Any]):
        """Handle a KV cache transfer request."""
        remote_request_id = req_meta["remote_request_id"]
        remote_block_ids = req_meta["remote_block_ids"][0]
        local_block_ids = req_meta["local_block_ids"][0]
        remote_engine_id = req_meta["remote_engine_id"]
        remote_host = req_meta["remote_host"]
        remote_handshake_port = req_meta["remote_handshake_port"]
        offset = req_meta["offset"]
        tp_num_need_pulls = req_meta["tp_num_need_pulls"]

        # Full prefix cache hit: do not need to read remote blocks, just notify
        # P worker that we have the blocks we need.
        num_local_blocks = len(local_block_ids)
        if num_local_blocks == 0:
            return

        num_remote_blocks = len(remote_block_ids)
        assert num_local_blocks <= num_remote_blocks
        if num_local_blocks < num_remote_blocks:
            remote_block_ids = remote_block_ids[-num_local_blocks:]

        # Check if we have the remote metadata cached.
        with self.remote_metadata_lock:
            has_remote_metadata = (
                remote_engine_id in self.kv_caches_base_addr
                and remote_handshake_port in self.kv_caches_base_addr[remote_engine_id]
            )
        if not has_remote_metadata:
            self._get_remote_metadata(remote_host, remote_handshake_port)

        if tp_num_need_pulls == 1:
            grouped_remote_block_ids, grouped_local_block_ids = group_concurrent_contiguous(
                remote_block_ids, local_block_ids
            )
        else:
            remote_block_ids = list(map(lambda x: [x], remote_block_ids))
            local_block_ids = list(map(lambda x: [x], local_block_ids))
            grouped_remote_block_ids, grouped_local_block_ids = remote_block_ids, local_block_ids
        num_transfer_groups = len(grouped_remote_block_ids)
        # tp_num_need_pulls: number of KV caches each Decode node needs to pull from each PP stage
        # Due to GQA, different KV heads are distributed across different ranks, so there are offsets
        # indicating which KV head to pull
        global_offset = offset  # Global offset of request across all ranks
        prefill_pp_rank = offset // tp_num_need_pulls  # PP rank where current request resides
        inner_offset = offset % tp_num_need_pulls  # Offset within each PP stage

        with self.remote_metadata_lock:
            remote_kv_caches_base_addrs = self.kv_caches_base_addr[remote_engine_id][remote_handshake_port]
            local_kv_caches_base_addrs_all = self.kv_caches_base_addr[self.local_engine_id][self.local_handshake_port]
            remote_transfer_port = self.remote_te_port[remote_engine_id][remote_handshake_port]
            remote_block_lens = self.remote_block_lens[remote_engine_id][remote_handshake_port]
            remote_block_strides = self.remote_block_strides[remote_engine_id][remote_handshake_port]
        first_layer_index, end_layer_index = self.pp_layer_indices[prefill_pp_rank]
        # support MTP layer kv transfer
        if self.vllm_config.speculative_config is not None:
            # all MTP layer use the same kv cache layer, so only need to transfer once
            if prefill_pp_rank == self._prefill_pp_size - 1:
                end_layer_index = end_layer_index + 1
        num_cache_per_layer = len(list(self.kv_caches.values())[0])  # Number of KV caches per layer
        local_kv_caches_base_addrs = local_kv_caches_base_addrs_all[
            first_layer_index * num_cache_per_layer : end_layer_index * num_cache_per_layer
        ]
        local_start = first_layer_index * num_cache_per_layer
        local_end = end_layer_index * num_cache_per_layer
        local_block_lens = self.block_len_per_addr[local_start:local_end]
        local_block_strides = self.block_stride_per_addr[local_start:local_end]
        if not (
            len(local_kv_caches_base_addrs)
            == len(remote_kv_caches_base_addrs)
            == len(local_block_lens)
            == len(local_block_strides)
            == len(remote_block_lens)
            == len(remote_block_strides)
        ):
            raise ValueError("Dense Mooncake P/D cache geometry is incomplete.")
        logger.debug("transfer kv cache first_layer_index:%s , end_layer_index:%s", first_layer_index, end_layer_index)
        num_blocks = len(local_block_ids)
        session_id = f"{remote_host}:{remote_transfer_port}"

        req_start_time = time.perf_counter()
        src_list, dst_list, length_list = [], [], []
        for k, (src_layer_base_addr, dst_layer_base_addr) in enumerate(
            zip(local_kv_caches_base_addrs, remote_kv_caches_base_addrs)
        ):
            block_len = local_block_lens[k]
            block_stride = local_block_strides[k]
            remote_block_stride = remote_block_strides[k]
            inner_block_len, remainder = divmod(block_len, tp_num_need_pulls)
            if (
                remainder
                or inner_block_len <= 0
                or remote_block_lens[k] != inner_block_len
                or block_stride < block_len
                or remote_block_stride < inner_block_len
            ):
                raise ValueError("Dense Mooncake P/D cache geometry is incompatible.")
            transfer_remote_ids, transfer_local_ids = split_if_not_byte_contiguous(
                grouped_remote_block_ids,
                grouped_local_block_ids,
                src_block_stride=remote_block_stride,
                dst_block_stride=block_stride,
                block_len=inner_block_len,
            )
            for remote_block_id, local_block_id in zip(transfer_remote_ids, transfer_local_ids):
                src = src_layer_base_addr + local_block_id[0] * block_stride + inner_offset * inner_block_len
                dst = dst_layer_base_addr + remote_block_id[0] * remote_block_stride
                length = inner_block_len * len(local_block_id)
                src_list.append(src)
                dst_list.append(dst)
                length_list.append(length)

        ret = self.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)
        if ret < 0:
            logger.error(
                "Mooncake transfer failed for request. remote_request_id=%s, ret=%d. ",
                req_meta["remote_request_id"],
                ret,
            )
            raise RuntimeError(f"Mooncake transfer failed, ret: {ret}")

        req_end_time = time.perf_counter()
        req_transfer_elapsed = (req_end_time - req_start_time) * 1000
        logger.info(
            "KV cache transfer for request %s took %.2f ms (%d groups,"
            " %d blocks). local_ip %s local_device_id %s remote_session_id %s",
            remote_request_id,
            req_transfer_elapsed,
            num_transfer_groups,
            num_blocks,
            get_ip(),
            self.tp_rank,
            session_id,
        )

        # Determine if the current position is the offset position at the end of
        # the KV transmission.
        is_kv_transfer_end = global_offset == tp_num_need_pulls * self._prefill_pp_size - 1
        need_cat_cache = tp_num_need_pulls > 1 and is_kv_transfer_end
        need_nz_cache = get_ascend_config().enable_kv_nz and is_kv_transfer_end
        use_fused_op = get_ascend_config().enable_transpose_kv_cache_by_block
        if need_nz_cache or need_cat_cache:
            # use fused op to reformat kv cache, we keep original implementation to provide ability to disable it.
            if use_fused_op and enable_custom_op():
                if need_cat_cache:
                    # the fused op only support cat GQA/MHA kv cache by head
                    self.reformat_kv_cache_with_fused_op(grouped_local_block_ids, tp_num_need_pulls)
                if need_nz_cache:
                    # maybe use fused op to reformat kv nz too in the future.
                    self.reformat_kv_cache(grouped_local_block_ids, tp_num_need_pulls, False, need_nz_cache)
            else:
                self.reformat_kv_cache(grouped_local_block_ids, tp_num_need_pulls, need_cat_cache, need_nz_cache)

    def reformat_kv_cache_with_fused_op(self, block_ids: list[list[int]], tp_num_need_pulls: int):
        # Get necessary parameters
        k_cache = list(self.kv_caches.values())[0][0]
        device = k_cache.device
        head_dim = self.model_config.hf_text_config.head_dim
        block_size = self.vllm_config.cache_config.block_size
        num_kv_head = max(self.model_config.hf_text_config.num_key_value_heads // self.tp_size, 1)
        layers = self.model_config.hf_text_config.num_hidden_layers
        flat_block_ids = [item for sublist in block_ids for item in sublist]
        block_ids_tensor = torch.tensor(flat_block_ids, dtype=torch.int64, device=device)

        k_caches = []
        v_caches = []
        for _, (k_cache_layer, v_cache_layer) in self.kv_caches.items():
            k_caches.append(k_cache_layer)
            v_caches.append(v_cache_layer)

        torch.ops._C_ascend.transpose_kv_cache_by_block(
            k_caches, v_caches, block_ids_tensor, block_size, num_kv_head, head_dim, tp_num_need_pulls, layers
        )

    def reformat_kv_cache(
        self,
        block_ids: list[list[int]],
        tp_num_need_pulls: int,
        need_cat_cache: bool = False,
        need_nz_cache: bool = False,
    ):
        # Get necessary parameters
        k_cache = list(self.kv_caches.values())[0][0]
        dtype = k_cache.dtype
        device = k_cache.device

        flat_block_ids = [item for sublist in block_ids for item in sublist]
        block_ids_tensor = torch.tensor(flat_block_ids, dtype=torch.int32, device=device)
        num_blocks = len(flat_block_ids)
        num_tokens = num_blocks * self.block_size

        # Create device tensors for copy operations
        block_table = block_ids_tensor.view(1, -1)
        block_len_tensor = torch.tensor([num_tokens], dtype=torch.int32, device=device)
        seq_start_tensor = torch.tensor([0], dtype=torch.int32, device=device)

        # Initialize buffers
        k_buffer = torch.empty((num_tokens, self.num_kv_heads, self.k_head_dim), dtype=dtype, device=device)
        v_buffer = torch.empty((num_tokens, self.num_kv_heads, self.v_head_dim), dtype=dtype, device=device)

        # Create slot mapping for reshape operations
        block_offsets = torch.arange(0, self.block_size, dtype=torch.int32, device=device)
        slot_mapping = (
            block_offsets.reshape((1, self.block_size)) + block_ids_tensor.reshape((num_blocks, 1)) * self.block_size
        ).flatten()

        # FIXME: Right now, if we skip synchronization at this point, the system
        # will crash in GQA scenarios. However, we still haven't identified the
        # root cause.
        torch.npu.synchronize()

        # Process each layer in the KV cache
        for _, (k_cache_layer, v_cache_layer) in self.kv_caches.items():
            # Load cache data into buffers
            torch_npu.npu_gather_pa_kv_cache(
                k_cache_layer,
                v_cache_layer,
                block_table,
                block_len_tensor,
                seq_offset=seq_start_tensor,
                key=k_buffer,
                value=v_buffer,
            )
            if need_cat_cache:
                self._cat_kv_cache(
                    k_cache_layer,
                    v_cache_layer,
                    k_buffer,
                    v_buffer,
                    tp_num_need_pulls,
                    num_blocks,
                    num_tokens,
                    slot_mapping,
                )
            if need_nz_cache:
                self._nz_kv_cache(k_cache_layer, v_cache_layer, k_buffer, v_buffer, slot_mapping)
        # Clean up buffers
        del k_buffer, v_buffer

    def _cat_kv_cache(
        self, k_cache_layer, v_cache_layer, k_buffer, v_buffer, tp_num_need_pulls, num_blocks, num_tokens, slot_mapping
    ):
        def _transpose_kv_cache_between_head(buffer: torch.Tensor) -> torch.Tensor:
            buffer = buffer.view(num_blocks, tp_num_need_pulls, self.block_size, -1)
            buffer.transpose_(1, 2)
            return buffer.contiguous().view(num_tokens, self.num_kv_heads, -1)

        # Transpose KV cache
        k_buffer = _transpose_kv_cache_between_head(k_buffer)
        v_buffer = _transpose_kv_cache_between_head(v_buffer)

        # Reshape and cache the processed buffers
        torch_npu.npu_scatter_pa_kv_cache(
            key=k_buffer,
            value=v_buffer,
            key_cache=k_cache_layer,
            value_cache=v_cache_layer,
            slot_mapping=slot_mapping,
            cache_mode="Norm",
        )

    def _nz_kv_cache(self, k_cache_layer, v_cache_layer, k_buffer, v_buffer, slot_mapping):
        nz_fmt_last_dim = 16
        k_cache_layer = k_cache_layer.view(
            -1, self.k_head_dim * self.num_kv_heads // nz_fmt_last_dim, self.block_size, nz_fmt_last_dim
        )
        v_cache_layer = v_cache_layer.view(
            -1, self.v_head_dim * self.num_kv_heads // nz_fmt_last_dim, self.block_size, nz_fmt_last_dim
        )
        torch_npu.npu_scatter_pa_kv_cache(k_buffer, v_buffer, k_cache_layer, v_cache_layer, slot_mapping)

    def _get_remote_metadata(self, remote_host: str, remote_handshake_port: int) -> None:
        """Get the metadata from the remote host."""
        sock: zmq.Socket | None = None  # type: ignore
        try:
            sock = self._get_remote_socket(remote_host, remote_handshake_port)
            ensure_zmq_send(
                sock,
                self.encoder.encode(
                    (
                        GET_META_MSG,
                        {
                            "layout_kind": self.local_layout_kind,
                            "heterogeneous_enabled": self.heterogeneous_enabled,
                            "metadata_version": self.local_metadata_version,
                        },
                    )
                ),
                f"{remote_host}:{remote_handshake_port}",
            )
            metadata_bytes = ensure_zmq_recv(sock, f"{remote_host}:{remote_handshake_port}")
            peer_route: tuple[str, str, str] | None = None
            response = msgspec.msgpack.decode(metadata_bytes)
            if isinstance(response, (list, tuple)) and len(response) == 5 and response[0] == GET_META_REPLY_MSG:
                metadata_bytes = response[1]
                peer_route = (response[2], response[3], response[4])
            agent_meta = self.decoder.decode(metadata_bytes)
            engine_id = agent_meta.engine_id
            assert engine_id != self.local_engine_id, (
                f"Conflict engine id {engine_id} with local engine id {self.local_engine_id}."
            )
            route = resolve_metadata_route(
                agent_meta.layout_kind,
                self.local_layout_kind,
                source_heterogeneous_enabled=agent_meta.heterogeneous_enabled,
                target_heterogeneous_enabled=self.heterogeneous_enabled,
                source_metadata_version=agent_meta.metadata_version,
                target_metadata_version=self.local_metadata_version,
            )
            if route.mode == "unsupported":
                raise RuntimeError(
                    f"Unsupported KV layout pair {route.source_layout_kind!r} -> "
                    f"{route.target_layout_kind!r}: {route.reason}."
                )
            if route.mode == "heterogeneous" and peer_route is None:
                raise RuntimeError(
                    "Heterogeneous KV conversion requires both peers to validate the source/target layout pair."
                )
            if peer_route is not None and peer_route[:2] != (route.mode, route.converter_key or ""):
                raise RuntimeError(
                    "P/D KV layout route disagreement: "
                    f"producer={peer_route[:2]}, consumer={(route.mode, route.converter_key or '')}."
                )
            if route.mode == "heterogeneous":
                if route.converter_key not in self.heterogeneous_transfers:
                    raise RuntimeError(f"KV converter {route.converter_key!r} is not registered in this worker.")
                if not agent_meta.group_tensor_layouts:
                    raise RuntimeError("Heterogeneous KV conversion requires producer per-group tensor metadata.")
            supported_conversion = route.mode == "heterogeneous"
            if route.mode == "homogeneous":
                self._validate_homogeneous_peer_layout(agent_meta)
            if agent_meta.block_lens and self.block_len_per_addr:
                if len(agent_meta.block_lens) != len(self.block_len_per_addr) and not supported_conversion:
                    raise RuntimeError(
                        "Incompatible Mooncake KV physical layouts: "
                        f"remote block_lens={agent_meta.block_lens}, local block_lens={self.block_len_per_addr}."
                    )
                if agent_meta.block_lens != self.block_len_per_addr and not supported_conversion:
                    raise RuntimeError(
                        "Incompatible Mooncake KV physical layouts require an explicit staging conversion. "
                        f"remote={agent_meta.block_lens}, local={self.block_len_per_addr}."
                    )
            with self.remote_metadata_lock:
                self.kv_caches_base_addr[engine_id][remote_handshake_port] = agent_meta.kv_caches_base_addr
                self.remote_te_port[engine_id][remote_handshake_port] = agent_meta.te_rpc_port
                self.remote_block_lens[engine_id][remote_handshake_port] = agent_meta.block_lens
                self.remote_tensor_layouts.setdefault(engine_id, {})[remote_handshake_port] = agent_meta.tensor_layouts
                self.remote_group_tensor_layouts.setdefault(engine_id, {})[remote_handshake_port] = (
                    agent_meta.group_tensor_layouts
                )
                self.remote_block_strides[engine_id][remote_handshake_port] = (
                    agent_meta.block_strides or agent_meta.block_lens
                )
                self.remote_group_block_sizes[engine_id][remote_handshake_port] = agent_meta.group_block_sizes or [
                    agent_meta.block_size
                ] * len(self.group_block_sizes)
                self.remote_transfer_routes.setdefault(engine_id, {})[remote_handshake_port] = route
        except Exception:
            if isinstance(sock, zmq.Socket):  # type: ignore
                sock.close()
                sock = None
            raise
        finally:
            if sock is not None:
                self._return_remote_socket(sock, remote_host, remote_handshake_port)
                logger.debug("Returned socket to pool for %s:%d", remote_host, remote_handshake_port)

    def _send_done_recv_signal(
        self,
        request_id: str,
        remote_host: str,
        remote_handshake_port: int,
        remote_port_send_num: dict[int, RemotePortInfo],
    ):
        logger.debug(
            "Sending done recving signal for request %s to %s:%d", request_id, remote_host, remote_handshake_port
        )
        sock: zmq.Socket | None = None  # type: ignore
        try:
            sock = self._get_remote_socket(remote_host, remote_handshake_port)
            data_bytes = self.encoder.encode((DONE_RECVING_MSG, request_id, remote_port_send_num))
            ensure_zmq_send(sock, data_bytes, f"{remote_host}:{remote_handshake_port}")
            resp = ensure_zmq_recv(sock, f"{remote_host}:{remote_handshake_port}")
            logger.debug("Received response for request %s: %s", request_id, resp.decode("utf-8"))
            if resp != b"ACK":
                logger.error(
                    "Failed to receive ACK for request. request_id=%s, source=%s:%d. ",
                    request_id,
                    remote_host,
                    remote_handshake_port,
                )
                raise RuntimeError(f"Failed to receive ACK, resp: {resp.decode('utf-8')}")
        except RuntimeError as e:
            if isinstance(sock, zmq.Socket):  # type: ignore
                sock.close()
                sock = None
                logger.warning("Unexpected error occurred in socket. error=%s. ", e)
        finally:
            if sock is not None:
                self._return_remote_socket(sock, remote_host, remote_handshake_port)
                logger.debug("Returned socket to pool for %s:%d", remote_host, remote_handshake_port)

    def _get_remote_socket(self, remote_host: str, remote_handshake_port: int) -> zmq.Socket:  # type: ignore
        """Get a socket to the remote host."""
        remote_path = make_zmq_path("tcp", remote_host, remote_handshake_port)
        with self.remote_sockets_lock:
            if self.remote_sockets[remote_path]:
                return self.remote_sockets[remote_path].popleft()

            ctx = zmq.Context()  # type: ignore
            sock = make_zmq_socket(
                ctx=ctx,
                path=remote_path,
                socket_type=zmq.REQ,  # type: ignore
                bind=False,
            )
            sock.setsockopt(
                zmq.SNDTIMEO,  # type: ignore
                int(self.timeout * 1000),
            )
            sock.setsockopt(
                zmq.RCVTIMEO,  # type: ignore
                int(self.timeout * 1000),
            )
            return sock

    def _return_remote_socket(
        self,
        sock: zmq.Socket,  # type: ignore
        remote_host: str,
        remote_handshake_port: int,
    ) -> None:
        """Return the remote socket to the pool."""
        remote_path = make_zmq_path("tcp", remote_host, remote_handshake_port)
        with self.remote_sockets_lock:
            self.remote_sockets[remote_path].append(sock)


class MooncakeConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        self.requests: dict[str, ReqMeta] = {}
        self.requests_to_send: dict[str, float] = {}
        self.reqs_in_batch: set[str] = set()

    def add_new_req(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        num_external_tokens: int,
        kv_transfer_params: dict[str, Any],
    ):
        self.requests[request_id] = ReqMeta(
            local_block_ids=local_block_ids,
            num_external_tokens=num_external_tokens,
            remote_block_ids=kv_transfer_params["remote_block_ids"],
            remote_engine_id=kv_transfer_params["remote_engine_id"],
            remote_request_id=kv_transfer_params["remote_request_id"],
            remote_host=kv_transfer_params["remote_host"],
            remote_port=kv_transfer_params["remote_port"],
            remote_ptp_size=kv_transfer_params.get("remote_ptp_size"),
            remote_multi_nodes_meta_mapping=kv_transfer_params.get("remote_multi_nodes_meta_mapping", {}),
            num_prompt_blocks=kv_transfer_params.get("num_prompt_blocks", 0),
            remote_pcp_size=kv_transfer_params.get("remote_pcp_size", 1),
        )


class MooncakeConnector(KVConnectorBase_V1, SupportsHMA):
    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        return True

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig | None = None):
        assert vllm_config.kv_transfer_config is not None
        # vLLM main's KVConnectorBase_V1.__init__ tracks `_kv_cache_config`
        # (and `_role`), which `get_loaded_kv_cache_group_ids` reads.
        super().__init__(vllm_config, role, kv_cache_config)
        self.engine_id = vllm_config.kv_transfer_config.engine_id
        self._connector_metadata = MooncakeConnectorMetadata()

        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler: MooncakeConnectorScheduler | None = MooncakeConnectorScheduler(
                vllm_config, str(self.engine_id), kv_cache_config
            )
            self.connector_worker: MooncakeConnectorWorker | None = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = MooncakeConnectorWorker(vllm_config, str(self.engine_id), kv_cache_config)

    def get_loaded_kv_cache_group_ids(self, request: "Request") -> tuple[int, ...]:
        # vLLM main's scheduler uses this for skip_zeroing_group_ids.
        # Mooncake restores the request's own transfer blocks.
        return self._kv_cache_config.transfer_group_ids

    def on_new_request(self, request: "Request") -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    ############################################################
    # Worker Side Methods
    ############################################################
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Get the finished recving and sending requests."""
        assert self.connector_worker is not None
        return self.connector_worker.get_finished()

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self.connector_worker is not None
        if self.connector_worker.kv_recv_thread is None:
            return set()
        return self.connector_worker.kv_recv_thread.get_block_ids_with_load_errors()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, MooncakeConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not do layerwise saving."""
        pass

    def save_kv_layer(
        self, layer_name: str, kv_layer: torch.Tensor, attn_metadata: "AttentionMetadata", **kwargs
    ) -> None:
        """MooncakeConnector does not save explicitly."""
        pass

    def wait_for_save(self):
        """MooncakeConnector does not save explicitly."""
        pass

    def get_handshake_metadata(self) -> KVConnectorHandshakeMetadata | None:
        """
        Get the KVConnector handshake metadata for this connector.
        This metadata is used for out-of-band connector handshake
        between P/D workers.

        Returns:
            KVConnectorHandshakeMetadata: the handshake metadata.
            None if no handshake metadata is available.
        """
        assert self.connector_worker is not None
        return self.connector_worker.xfer_handshake_metadata

    def set_xfer_handshake_metadata(self, metadata: dict[int, KVConnectorHandshakeMetadata]) -> None:
        """
        Set the KV connector handshake metadata for this connector.

        Args:
            metadata (dict): the handshake metadata to set.
        """
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata(metadata)

    def set_xfer_handshake_metadata_pp_aware(self, metadata) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.set_xfer_handshake_metadata_from_workers(metadata)


class MooncakeConnectorScheduler:
    """Implementation of Scheduler side methods"""

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        init_ascend_config(vllm_config)
        self.ascend_config = get_ascend_config()
        self.block_size = vllm_config.cache_config.block_size
        self.engine_id = engine_id
        self.local_ip = get_ip()
        logger.info("Initializing Mooncake Scheduler %s", engine_id)

        self.side_channel_host = get_ip()
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        assert self.dcp_size == 1, "Mooncake Hybrid Connector requires decode_context_parallel_size=1."
        self.max_device_id = (
            vllm_config.parallel_config.tensor_parallel_size
            * vllm_config.parallel_config.data_parallel_size
            * vllm_config.parallel_config.pipeline_parallel_size
        )

        # Handshake base port
        self.side_channel_port = (
            vllm_config.kv_transfer_config.kv_port
            + vllm_config.parallel_config.data_parallel_rank
            * vllm_config.parallel_config.tensor_parallel_size
            * vllm_config.parallel_config.pipeline_parallel_size
            * vllm_config.parallel_config.prefill_context_parallel_size
        )
        # Requests that need to start recv.
        # New requests are added by update_state_after_alloc in
        # the scheduler. Used to make metadata passed to Worker.
        self._reqs_need_recv: dict[str, tuple[Request, BlockIds, int]] = {}
        self._reqs_need_send: dict[str, float] = {}
        self._reqs_in_batch: set[str] = set()

        # master-slave meta information for cross-nodes
        self.multi_nodes_meta_mapping: dict[str, dict[str, Any]] = {}

        # hybrid model config
        self.use_hybrid = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(not isinstance(g.kv_cache_spec, FullAttentionSpec) for g in kv_cache_config.kv_cache_groups)
            and len(kv_cache_config.kv_cache_groups) > 1
        )
        self.use_compress = hasattr(self.vllm_config.model_config.hf_config, "compress_ratios")

        self.kv_cache_specs = []
        self.need_truncate = self.use_compress
        sw_sizes_tokens: list[tuple[int, int]] = []
        self.group_block_size = []
        for g in kv_cache_config.kv_cache_groups:
            if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs):
                group_spec_set = []
                for layer_name in g.layer_names:
                    layer_spec = g.kv_cache_spec.kv_cache_specs[layer_name]
                    if layer_spec not in group_spec_set:
                        group_spec_set.append(layer_spec)
                self.kv_cache_specs.append(group_spec_set)
                self.group_block_size.append(g.kv_cache_spec.block_size)
                if isinstance(group_spec_set[0], SlidingWindowSpec):
                    sw_sizes_tokens.append((group_spec_set[0].sliding_window, group_spec_set[0].block_size))
                else:
                    sw_sizes_tokens.append((0, layer_spec.block_size))
                if isinstance(layer_spec, MambaSpec):
                    self.need_truncate = True
            else:
                self.group_block_size.append(g.kv_cache_spec.block_size)
                if isinstance(g.kv_cache_spec, SlidingWindowSpec):
                    sw_sizes_tokens.append((g.kv_cache_spec.sliding_window, g.kv_cache_spec.block_size))
                else:
                    sw_sizes_tokens.append((0, g.kv_cache_spec.block_size))
                if isinstance(g.kv_cache_spec, MambaSpec):
                    self.need_truncate = True
                self.kv_cache_specs.append([g.kv_cache_spec])

        self.num_swa_blocks = [
            cdiv(n_tokens, block_size) + 1 if n_tokens else 0 for n_tokens, block_size in sw_sizes_tokens
        ]

    def get_sw_clipped_blocks(self, block_ids: BlockIds) -> BlockIds:
        """
        Clip the number of blocks to the sliding window size for each kv cache group
        that employs SWA.
        This is necessary because the KV Cache manager initially allocates blocks for
        the entire sequence length, and successively cleans up blocks that are outside
        the window prior to the `request_finished_all_groups` hook.
        """
        if len(block_ids) == 0 or not self.use_hybrid:
            # No blocks to clip eg Full prefix cache hit or not a hybrid model.
            return block_ids
        assert len(block_ids) == len(self.num_swa_blocks), "Number of KV cache groups must match"
        # For non-SWA groups, num_swa_blocks is 0 so we return all block_ids unchanged
        return tuple(
            [
                blocks[-self.num_swa_blocks[i] :] if self.num_swa_blocks[i] > 0 else blocks
                for i, blocks in enumerate(block_ids)
            ]
        )

    def _state_prefill_token_count(self, num_prompt_tokens: int) -> int:
        """D-side only. Returns N-1 for Mamba models since the decoder
        always recomputes the last token and must start from h(N-1)."""
        if self.need_truncate and num_prompt_tokens > 1:
            return num_prompt_tokens - 1
        return num_prompt_tokens

    def _truncate_request_for_prefill(self, request: "Request") -> None:
        """P-side only: drop the last prompt token so the prefiller computes
        h(N-1) instead of h(N). The decoder recomputes the last token to
        derive h(N) correctly.

        Guarded by ``_p_side_truncated`` to avoid repeated truncation if the
        request is preempted and rescheduled."""
        params = request.kv_transfer_params
        if (
            params is not None
            # Guard against repeated truncation after preemption/reschedule.
            and not params.get("_p_side_truncated")
            and request.num_prompt_tokens > 1
        ):
            if request.prompt_token_ids is not None:
                request.prompt_token_ids.pop()
            elif request.prompt_embeds is not None:
                request.prompt_embeds = request.prompt_embeds[:-1]
            else:
                return

            request._all_token_ids.pop()
            request.num_prompt_tokens -= 1
            request.max_tokens = 1
            hash_block_size = self.kv_cache_config.hash_block_size
            assert hash_block_size is not None
            lookahead = self.vllm_config.num_hash_lookahead_tokens
            truncate_hashes = getattr(request, "truncate_block_hashes", None)
            if callable(truncate_hashes):
                truncate_hashes(hash_block_size, lookahead)
            else:
                truncate_block_hashes_fallback(request, hash_block_size, lookahead)
            params["_p_side_truncated"] = True

    def _compute_transfer_block_ids(self, block_ids: BlockIds, prompt_len: int) -> BlockIds:
        transfer_block_ids = []
        kv_cache_specs = getattr(self, "kv_cache_specs", ())
        for i, blocks in enumerate(block_ids):
            if i < len(kv_cache_specs) and all(is_circular_kv_cache_spec(spec) for spec in kv_cache_specs[i]):
                transfer_block_ids.append(blocks)
                continue
            group_token_len = prompt_len
            group_block_len = math.ceil(group_token_len / self.group_block_size[i])
            if group_block_len > 0:
                transfer_block_ids.append(blocks[:group_block_len])
            else:
                transfer_block_ids.append([])
        return tuple(transfer_block_ids)

    def on_new_request(self, request: "Request") -> None:
        # The scheduler looks up local KV before asking connectors for hits.
        # Truncate first so both lookups use the same prompt length.
        params = request.kv_transfer_params
        if params is not None and params.get("do_remote_decode") and self.need_truncate:
            self._truncate_request_for_prefill(request)

    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        """
        For remote prefill, pull all prompt blocks from remote
        asynchronously relative to engine execution.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
        Returns:
            * the number of tokens that can be loaded from the
              external KV cache beyond what is already computed.
            * true if the external KV cache tokens will be loaded
              asynchronously (between scheduler steps).
        """

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector get_num_new_matched_tokens: num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if params is not None and params.get("do_remote_prefill"):
            # Remote prefill: get all prompt blocks from remote.
            token_ids = request.prompt_token_ids or []
            actual = self._state_prefill_token_count(len(token_ids))
            count = actual - num_computed_tokens
            if count > 0:
                return count, True

        # No remote prefill for this request.
        return 0, False

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector update_state_after_alloc: num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if params is not None and (params.get("do_remote_prefill", False) or params.get("do_remote_decode", False)):
            self._reqs_in_batch.add(request.request_id)
        if params is not None and params.get("do_remote_prefill"):
            if params.get("remote_block_ids"):
                if all(p in params for p in ("remote_engine_id", "remote_host", "remote_port", "remote_request_id")):
                    local_block_ids = blocks.get_unhashed_block_ids_all_groups() if num_external_tokens > 0 else []
                    # Get unhashed blocks to pull from remote.
                    self._reqs_need_recv[request.request_id] = (request, local_block_ids, num_external_tokens)
                else:
                    logger.warning("Got invalid KVTransferParams. params=%s. ", params)
            else:
                assert num_external_tokens == 0
            # Only trigger 1 KV transfer per request.
            params["do_remote_prefill"] = False

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        meta = MooncakeConnectorMetadata()

        # Loop through scheduled reqs and convert to ReqMeta.
        for req_id, (req, block_ids, num_external_tokens) in self._reqs_need_recv.items():
            assert req.kv_transfer_params is not None
            # For the case where there are no remote blocks to pull
            # (block_ids is empty), we don't need to schedule
            # an async read on the worker side.
            meta.add_new_req(
                request_id=req_id,
                local_block_ids=block_ids,
                num_external_tokens=num_external_tokens,
                kv_transfer_params=req.kv_transfer_params,
            )

        # Clear the list once workers start the transfers
        self._reqs_need_recv.clear()
        meta.requests_to_send = self._reqs_need_send
        self._reqs_need_send = {}
        meta.reqs_in_batch = self._reqs_in_batch
        self._reqs_in_batch = set()

        return meta

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: BlockIds,
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Once a request is finished, determine whether request blocks
        should be freed now or will be sent asynchronously and freed later.
        """

        params = request.kv_transfer_params
        logger.debug(
            "MooncakeConnector request_finished, request_status=%s, kv_transfer_params=%s", request.status, params
        )

        if (
            params is None
            or not params.get("do_remote_decode")
            or request.status != RequestStatus.FINISHED_LENGTH_CAPPED
        ):
            return False, None

        # P-side truncation can leave block ids allocated for the original
        # prompt length. Drop those unwritten blocks before SWA tail clipping.
        computed_block_ids = self._compute_transfer_block_ids(block_ids, request.num_prompt_tokens)
        computed_block_ids = self.get_sw_clipped_blocks(computed_block_ids)
        computed_block_lens = [len(block_id_list) for block_id_list in computed_block_ids]
        delay_free_blocks = sum(computed_block_lens) > 0
        if delay_free_blocks:
            logger.info("Delaying free of %d blocks for request %s", sum(computed_block_lens), request.request_id)
            self._reqs_need_send[request.request_id] = time.time()

        num_prompt_blocks = math.ceil(request.num_prompt_tokens / self.block_size)

        return delay_free_blocks, dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_block_ids=computed_block_ids,
            remote_engine_id=self.engine_id,
            remote_request_id=request.request_id,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            remote_ptp_size=self.tp_size,
            remote_pcp_size=self.pcp_size,
            last_token_id=request.output_token_ids[-1],
            remote_multi_nodes_meta_mapping=self.multi_nodes_meta_mapping,
            num_prompt_blocks=num_prompt_blocks,
        )

    def _port_offset_from_handshake_metadata(self, rank_metadata: KVConnectorHandshakeMetadata, metadata_key) -> int:
        handshake_port = getattr(rank_metadata, "handshake_port", 0)
        if handshake_port > 0:
            return handshake_port - self.vllm_config.kv_transfer_config.kv_port
        if isinstance(metadata_key, int):
            return metadata_key
        if len(metadata_key) == 2:
            pp_rank, tp_rank = metadata_key
            return pp_rank * self.tp_size + tp_rank
        pp_rank, pcp_rank, tp_rank = metadata_key
        return (pp_rank * 1 + pcp_rank) * self.tp_size + tp_rank

    def set_xfer_handshake_metadata_from_workers(
        self,
        metadata,
    ) -> None:
        """Store worker metadata keyed by handshake port offset
        ((pp_rank * pcp_size + pcp_rank) * tp_size + tp_rank), matching how
        the recv thread resolves peers in _get_remote_host_info_by_port."""
        for metadata_key, rank_metadata in metadata.items():
            offset = self._port_offset_from_handshake_metadata(rank_metadata, metadata_key)
            self.multi_nodes_meta_mapping[str(offset)] = {
                "host": rank_metadata.local_ip,
                "engine_id": rank_metadata.engine_id,
            }

    def set_xfer_handshake_metadata(self, metadata: dict[int, KVConnectorHandshakeMetadata]) -> None:
        """
        Set the KV connector handshake metadata for this connector.

        Args:
            metadata (dict): the handshake metadata to set.
        """
        for local_rank, rank_metadata in metadata.items():
            self.multi_nodes_meta_mapping[str(local_rank)] = {
                "host": rank_metadata.local_ip,
                "engine_id": rank_metadata.engine_id,
            }


class MooncakeConnectorWorker:
    """Implementation of Worker side methods"""

    def __init__(self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig):
        self._get_prefill_decode_size(vllm_config)
        os.environ["ASCEND_TRANSFER_TIMEOUT"] = str(get_transfer_timeout_value())
        if self._prefill_tp_size < self._decode_tp_size:
            raise ValueError(
                f"prefill_tp_size: {self._prefill_tp_size} must be greater than"
                f" or equal to the decode_tp_size: {self._decode_tp_size}"
            )

        # Metadata.
        self.vllm_config = vllm_config
        self.ascend_config = get_ascend_config()
        self.engine_id = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.tp_group = get_tp_group()
        self.pp_rank = get_pp_group().rank_in_group
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank_local
        self.dp_size = vllm_config.parallel_config.data_parallel_size_local
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        assert self.dcp_size == 1, "Mooncake Hybrid Connector requires decode_context_parallel_size=1."
        assert not (self.pp_size > 1 and self.pcp_size > 1), "pp and pcp cannot open in same time"
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.side_channel_host = get_ip()

        self.max_device_id = self.tp_size * self.dp_size * self.pp_size
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        connector_extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config or {}
        heterogeneous_enabled = connector_extra_config.get("enable_heterogeneous_kv_transfer", False)
        if type(heterogeneous_enabled) is not bool:
            raise ValueError("enable_heterogeneous_kv_transfer must be a JSON boolean.")
        self.heterogeneous_enabled = heterogeneous_enabled
        if self.kv_role == "kv_consumer" and self.pcp_size > 1:
            raise ValueError(
                "In P/D disaggregation, Mooncake supports PCP only on the prefill (kv_producer) engine. "
                "Set prefill_context_parallel_size=1 on the decode (kv_consumer) engine."
            )
        self.num_key_value_heads = self.vllm_config.model_config.hf_text_config.num_key_value_heads

        # kv cache config
        self.kv_cache_config = kv_cache_config
        self.group_block_sizes = [
            _get_group_storage_block_size(group.kv_cache_spec) for group in kv_cache_config.kv_cache_groups
        ]
        self.use_hybrid = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(not isinstance(g.kv_cache_spec, FullAttentionSpec) for g in kv_cache_config.kv_cache_groups)
            and len(kv_cache_config.kv_cache_groups) > 1
        )
        self.hma_group_size = len(kv_cache_config.kv_cache_groups)

        # Mamba metadata
        self._is_mamba_group = [isinstance(group.kv_cache_spec, MambaSpec) for group in kv_cache_config.kv_cache_groups]
        mamba_ssm_size = (0, 0)
        self.use_mamba = any(self._is_mamba_group)
        if self.use_mamba:
            assert self.use_hybrid
            assert self._prefill_tp_size == self._decode_tp_size, (
                "Mooncake connector does not support different TP size with Mamba."
            )
            self.layer_specs = {
                layer: group.kv_cache_spec for group in kv_cache_config.kv_cache_groups for layer in group.layer_names
            }
            mamba_spec = next(spec for spec in self.layer_specs.values() if isinstance(spec, MambaSpec))
            conv_nbytes, ssm_nbytes = (
                torch.tensor([], dtype=mamba_spec.dtypes[0]).element_size(),  # type: ignore[misc]
                torch.tensor([], dtype=mamba_spec.dtypes[1]).element_size(),  # type: ignore[misc]
            )
            conv_shape, ssm_shape = (
                torch.Size(mamba_spec.shapes[0]),
                torch.Size(mamba_spec.shapes[1]),
            )
            mamba_ssm_size = (
                conv_shape.numel() * conv_nbytes,
                ssm_shape.numel() * ssm_nbytes,
            )
        self._mamba_ssm_size = mamba_ssm_size
        self.use_compress = hasattr(self.vllm_config.model_config.hf_config, "compress_ratios")

        # Handshake base port
        self.side_channel_port = (
            vllm_config.kv_transfer_config.kv_port
            + vllm_config.parallel_config.data_parallel_rank
            * vllm_config.parallel_config.tensor_parallel_size
            * vllm_config.parallel_config.pipeline_parallel_size
            * vllm_config.parallel_config.prefill_context_parallel_size
        )
        device_index = (self.pp_rank * self.pcp_size + self.pcp_rank) * self.tp_size + self.tp_rank
        self.handshake_port = self.side_channel_port + device_index
        self.sockets: dict = {}
        inject_qos(vllm_config.kv_transfer_config.kv_connector_extra_config)
        self.engine = global_te.get_transfer_engine(self.side_channel_host, device_name=None)
        self.te_rpc_port = self.engine.get_rpc_port()

        # Background thread for sending or receiving KV caches.
        self.kv_send_thread: KVCacheSendingThread | None = None
        self.kv_recv_thread: KVCacheRecvingThread | None = None

        # Handshake metadata of this worker
        self.xfer_handshake_metadata: MooncakeAgentMetadata | None = None

        # kv_transfer variables
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        if self.vllm_config.model_config.is_deepseek_mla:
            self.tp_num_need_pulls = 1
        else:
            num_d_block_heads = max(1, self.num_key_value_heads // self.tp_size)
            num_p_block_heads = max(1, self.num_key_value_heads // self._prefill_tp_size)
            self.tp_num_need_pulls = num_d_block_heads // num_p_block_heads
        self.local_remote_block_port_mapping: dict[str, list[list[int]] | None] = {}
        self.remote_port_send_num: dict[str, dict[int, RemotePortInfo]] = {}

    def _get_prefill_decode_size(self, vllm_config: VllmConfig):
        # get prefill tp and dp size from extra config
        prefill_parallel_config: dict[str, Any] = vllm_config.kv_transfer_config.get_from_extra_config("prefill", {})

        assert "tp_size" in prefill_parallel_config
        self._prefill_tp_size = prefill_parallel_config["tp_size"]

        assert "dp_size" in prefill_parallel_config
        self._prefill_dp_size = prefill_parallel_config["dp_size"]
        # get prefill pp size from extra config
        self._prefill_pp_size = prefill_parallel_config.get("pp_size", 1)
        # get decode tp and dp size from extra config
        decode_parallel_config: dict[str, Any] = vllm_config.kv_transfer_config.get_from_extra_config("decode", {})
        assert "tp_size" in decode_parallel_config
        self._decode_tp_size = decode_parallel_config["tp_size"]
        assert "dp_size" in decode_parallel_config
        self._decode_dp_size = decode_parallel_config["dp_size"]
        # get prefill pp size from extra config
        self._decode_pp_size = decode_parallel_config.get("pp_size", 1)
        assert self._decode_pp_size == 1, "decode pp size must be 1"
        self._prefill_pp_layer_partition = prefill_parallel_config.get("pp_layer_partition")

    def _get_group_tensor_layouts(
        self,
        layer_names: list[str],
        layer_group_idx: dict[str, int],
        region_index: int,
        region_base_addr: int,
    ) -> list[KVCacheTensorLayout]:
        """Describe typed component views without changing registered pages."""
        layouts = []
        for layer_name in layer_names:
            cache_views = self.kv_caches[layer_name]
            if not isinstance(cache_views, (tuple, list)):
                cache_views = (cache_views,)
            for tensor_index, tensor in enumerate(cache_views):
                layouts.append(
                    KVCacheTensorLayout(
                        name=layer_name,
                        region_index=region_index,
                        offset=tensor.data_ptr() - region_base_addr,
                        shape=list(tensor.shape),
                        stride=list(tensor.stride()),
                        dtype=str(tensor.dtype),
                        group_ids=[layer_group_idx[layer_name]],
                        tensor_index=tensor_index,
                    )
                )
        return layouts

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data."""
        self.use_mla = self.vllm_config.model_config.is_deepseek_mla
        self.use_sparse = hasattr(self.vllm_config.model_config.hf_text_config, "index_topk")

        self.num_blocks = self.kv_cache_config.num_blocks
        logger.info("num_blocks: %s", self.num_blocks)
        self.kv_caches = kv_caches
        self.kv_caches_base_addr = []
        self.block_len_per_addr: list[int] = []
        self.block_stride_per_addr: list[int] = []
        self.addr_group_idx: list[list[int]] = []
        self.tensor_layouts: list[KVCacheTensorLayout] = []
        self.group_tensor_layouts: list[KVCacheTensorLayout] = []
        ptrs = []
        lengths = []
        if not self.use_hybrid:
            layer_group_idx = {
                layer_name: group_idx
                for group_idx, group in enumerate(self.kv_cache_config.kv_cache_groups)
                for layer_name in group.layer_names
            }
            for layer_name, kv_cache_tuple in kv_caches.items():
                if isinstance(kv_cache_tuple, (list, tuple)) is False:
                    kv_cache_tuple = [kv_cache_tuple]
                for tensor_index, single_kv_cache in enumerate(kv_cache_tuple):
                    tensor_num_blocks = single_kv_cache.shape[0]
                    block_size_scale = tensor_num_blocks // self.num_blocks
                    block_shape = single_kv_cache.shape[1:]
                    element_size = single_kv_cache.element_size()
                    physical_block_len = element_size * math.prod(block_shape)
                    physical_block_stride = single_kv_cache.stride(0) * element_size
                    if not single_kv_cache[0].is_contiguous() or (
                        block_size_scale > 1 and physical_block_stride != physical_block_len
                    ):
                        raise ValueError("Dense Mooncake requires contiguous data within each logical block.")
                    self.block_stride_per_addr.append(physical_block_stride * block_size_scale)
                    self.block_len_per_addr.append(
                        single_kv_cache.element_size() * math.prod(block_shape) * block_size_scale
                    )
                    self.kv_caches_base_addr.append(single_kv_cache.data_ptr())
                    layout = KVCacheTensorLayout(
                        name=layer_name,
                        region_index=len(self.tensor_layouts),
                        offset=0,
                        shape=list(single_kv_cache.shape),
                        stride=list(single_kv_cache.stride()),
                        dtype=str(single_kv_cache.dtype),
                        group_ids=[layer_group_idx[layer_name]],
                        tensor_index=tensor_index,
                    )
                    self.tensor_layouts.append(layout)
                    self.group_tensor_layouts.append(layout)
        elif self.use_mamba:
            for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:
                for layer_name in get_kv_cache_tensor_layers(kv_cache_tensor):
                    kv_cache_tuple = kv_caches[layer_name]
                    if isinstance(kv_cache_tuple, (list, tuple)) is False:
                        kv_cache_tuple = [kv_cache_tuple]
                    for single_kv_cache in kv_cache_tuple:
                        if single_kv_cache.data_ptr() in self.kv_caches_base_addr:
                            continue
                        tensor_num_blocks = single_kv_cache.shape[0]
                        block_size_scale = tensor_num_blocks // self.num_blocks
                        block_shape = single_kv_cache.shape[1:]
                        self.block_len_per_addr.append(
                            single_kv_cache.element_size() * math.prod(block_shape) * block_size_scale
                        )
                        self.kv_caches_base_addr.append(single_kv_cache.data_ptr())
            self.block_stride_per_addr.extend(self.block_len_per_addr)

            region_by_base_addr = {
                base_addr: region_idx for region_idx, base_addr in enumerate(self.kv_caches_base_addr)
            }
            for group_idx, group in enumerate(self.kv_cache_config.kv_cache_groups):
                for layer_name in group.layer_names:
                    cache_views = self.kv_caches[layer_name]
                    if not isinstance(cache_views, (list, tuple)):
                        cache_views = (cache_views,)
                    for tensor_index, tensor in enumerate(cache_views):
                        region_index = region_by_base_addr.get(tensor.data_ptr())
                        if region_index is None:
                            raise ValueError(f"Mamba KV tensor has no registered transfer region: {layer_name}.")
                        layout = KVCacheTensorLayout(
                            name=layer_name,
                            region_index=region_index,
                            offset=0,
                            shape=list(tensor.shape),
                            stride=list(tensor.stride()),
                            dtype=str(tensor.dtype),
                            group_ids=[group_idx],
                            tensor_index=tensor_index,
                        )
                        self.group_tensor_layouts.append(layout)
                        self.tensor_layouts.append(layout)
        elif self.use_compress:
            layer_group_idx = dict[str, int]()
            for i, group in enumerate(self.kv_cache_config.kv_cache_groups):
                for layer_name in group.layer_names:
                    layer_group_idx[layer_name] = i
            # Rebuild physical pages from the descriptor sharing relation and
            # runtime views. One entry is one complete padded page, so inner
            # views such as indexer K and scale must not become independent
            # full-page transfers.
            for region_index, shared_page in enumerate(_reconstruct_shared_pages(self.kv_cache_config, kv_caches)):
                page_base_addr: int | None = None
                page_groups: set[int] = set()
                shared_by = [layer_name for layer_name, _ in shared_page.placements]
                for layer_name, placement_offset in shared_page.placements:
                    page_groups.add(layer_group_idx[layer_name])
                    layer_tensors = as_kv_cache_tensors(kv_caches[layer_name])
                    if not layer_tensors:
                        raise ValueError(f"DeepSeek-V4 shared KV cache layer has no materialized tensor: {layer_name}.")

                    layer_page_base = min(tensor.data_ptr() for tensor in layer_tensors) - placement_offset
                    if page_base_addr is not None and layer_page_base != page_base_addr:
                        raise ValueError(
                            "DeepSeek-V4 layers with the same placement and block stride "
                            "do not resolve to the same page base: "
                            f"layers={shared_by}, layer={layer_name}, "
                            f"placement_offset={placement_offset}."
                        )
                    page_base_addr = layer_page_base
                assert page_base_addr is not None
                self.kv_caches_base_addr.append(page_base_addr)
                self.addr_group_idx.append(sorted(page_groups))
                self.block_stride_per_addr.append(shared_page.block_stride)
                self.block_len_per_addr.append(shared_page.block_stride)
                page_layouts = self._get_group_tensor_layouts(
                    shared_by,
                    layer_group_idx,
                    region_index,
                    page_base_addr,
                )
                self.group_tensor_layouts.extend(page_layouts)
                self.tensor_layouts.extend(page_layouts)
        else:
            raise TypeError("Mooncake connector does not support this type kv_cache now.")

        self.layout_kind = build_layout_kind(self.vllm_config, self.tensor_layouts)
        self.layout_metadata_version = LAYOUT_METADATA_VERSION if self.group_tensor_layouts else 1

        register_regions = (
            collect_configured_register_regions(self.kv_cache_config, kv_caches)
            if self.use_hybrid
            else RegisterRegions(ptrs=ptrs, lengths=lengths)
        )

        self.heterogeneous_staging_buffer = None
        has_fp8_layout = any(layout.dtype == "torch.float8_e4m3fn" for layout in self.tensor_layouts)
        if (
            self.kv_role == "kv_consumer"
            and self.heterogeneous_enabled
            and self.layout_kind == DEEPSEEK_V4_FLASH_FP8_PACKED
            and has_fp8_layout
            and self.use_compress
        ):
            first_cache = next(iter(kv_caches.values()))
            first_tensor = first_cache[0] if isinstance(first_cache, (tuple, list)) else first_cache
            max_group_block_size = max(self.group_block_sizes)
            canonical_bytes = (
                max_group_block_size
                * HETEROGENEOUS_STAGING_BATCH_BLOCKS
                * DSA_CANONICAL_KV_DIM
                * torch.bfloat16.itemsize
            )
            indexer_raw_bytes = (
                max_group_block_size * HETEROGENEOUS_STAGING_BATCH_BLOCKS * (128 + torch.float16.itemsize)
            )
            staging_size = canonical_bytes + indexer_raw_bytes
            staging_alignment = 2 * 1024 * 1024
            total_staging_size = staging_size * HETEROGENEOUS_STAGING_BUFFER_COUNT
            staging_storage = torch.empty(
                total_staging_size + staging_alignment,
                dtype=torch.uint8,
                device=first_tensor.device,
            )
            staging_offset = (-staging_storage.data_ptr()) % staging_alignment
            aligned_staging = staging_storage[staging_offset : staging_offset + total_staging_size]
            if aligned_staging.data_ptr() % staging_alignment != 0:
                raise RuntimeError(
                    f"Heterogeneous KV staging region is not aligned: "
                    f"addr=0x{aligned_staging.data_ptr():x}, alignment={staging_alignment}"
                )
            self._heterogeneous_staging_storage = staging_storage
            self.heterogeneous_staging_buffer = [
                aligned_staging[index * staging_size : (index + 1) * staging_size]
                for index in range(HETEROGENEOUS_STAGING_BUFFER_COUNT)
            ]
            register_regions.ptrs.append(aligned_staging.data_ptr())
            register_regions.lengths.append(aligned_staging.numel())

        validate_register_region_count(register_regions)
        ptrs = register_regions.ptrs
        lengths = register_regions.lengths

        global_te.register_buffer(ptrs, lengths)
        # After KV Caches registered, start the sending or receiving thread.
        metadata = MooncakeAgentMetadata(
            engine_id=self.engine_id,
            te_rpc_port=self.te_rpc_port,
            block_size=self.block_size,
            kv_caches_base_addr=self.kv_caches_base_addr,
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_addr,
            block_strides=self.block_stride_per_addr,
            ssm_sizes=self._mamba_ssm_size,
            group_block_sizes=self.group_block_sizes,
            tensor_layouts=self.tensor_layouts,
            group_tensor_layouts=self.group_tensor_layouts,
            metadata_version=self.layout_metadata_version,
            layout_kind=self.layout_kind,
            heterogeneous_enabled=self.heterogeneous_enabled,
            local_ip=get_ip(),
        )
        self.xfer_handshake_metadata = metadata

        ready_event = threading.Event()
        if self.kv_role == "kv_producer":
            self.kv_send_thread = KVCacheSendingThread(
                self.vllm_config,
                self.tp_rank,
                self._prefill_tp_size,
                self.engine_id,
                self.side_channel_host,
                self.side_channel_port,
                metadata,
                ready_event,
                self.kv_caches,
                self.pcp_rank,
            )
            self.kv_send_thread.start()
        else:
            self.kv_recv_thread = KVCacheRecvingThread(
                self.tp_rank,
                self.tp_size,
                self._prefill_pp_size,
                self.engine,
                self.engine_id,
                self.handshake_port,
                self.side_channel_port,
                self.kv_caches_base_addr,
                self.block_len_per_addr,
                self.block_stride_per_addr,
                self.addr_group_idx,
                self._mamba_ssm_size,
                self.use_hybrid,
                self.use_mamba,
                self.hma_group_size,
                ready_event,
                self.vllm_config,
                self.kv_cache_config,
                self.kv_caches,
                self._prefill_pp_layer_partition,
                self.heterogeneous_staging_buffer,
                self.layout_kind,
                self.heterogeneous_enabled,
                self.layout_metadata_version,
                self.group_tensor_layouts,
            )
            self.kv_recv_thread.start()

        start_wait_time = time.time()
        thread = self.kv_send_thread if self.kv_role == "kv_producer" else self.kv_recv_thread
        assert thread is not None
        while not ready_event.is_set():
            if not thread.is_alive():
                raise RuntimeError("KV Cache sending/receiving thread failed to start.")
            if time.time() - start_wait_time > 5 * 60:
                raise RuntimeError("Timeout waiting for KV Cache thread to be ready.")
            time.sleep(3)

    def get_finished(self) -> tuple[set[str], set[str]]:
        done_sending = (
            self.kv_send_thread.get_and_clear_finished_requests(  # type: ignore[union-attr]
            )
            if self.kv_role == "kv_producer"
            else set()
        )
        done_recving = (
            self.kv_recv_thread.get_and_clear_finished_requests(  # type: ignore[union-attr]
            )
            if self.kv_role == "kv_consumer"
            else set()
        )
        if self.tp_rank == 0:
            logger.debug(
                "Number of completed KV cache send requests: %d, receive requests: %d",
                len(done_sending),
                len(done_recving),
            )
        return done_sending, done_recving

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        """Start loading KV blocks from remote engine."""
        for req_id, meta in metadata.requests.items():
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                meta.remote_engine_id,
                len(meta.local_block_ids),
                len(meta.remote_block_ids),
            )

            prefill_tp_size = meta.remote_ptp_size if getattr(meta, "remote_ptp_size", None) else self._prefill_tp_size
            tp_num_need_pulls = self._get_tp_num_need_pulls(prefill_tp_size)
            remote_req_id = meta.remote_request_id
            # PCP selects a complete replica; TP offsets and group block IDs stay unchanged.
            pcp_offset = self._get_selected_pcp_rank(remote_req_id, meta.remote_pcp_size) * prefill_tp_size

            if self.use_mamba:
                assert self.kv_recv_thread is not None
                chosen_rank_list = self._get_remote_rank(remote_req_id, prefill_tp_size)
                remote_handshake_port_list = [[x + meta.remote_port + pcp_offset] for x in chosen_rank_list]
                # Iterate all remote peers like the non-mamba branch; the old
                # code only pulled from the first peer, so with P-side PP>1
                # the later stages never transferred their KV.
                # _get_remote_ranks_for_req yields exactly one
                # peer per PP stage for equal-TP GQA; derive per-stage pull
                # count from the list itself (upstream tp_num_need_pulls=tp
                # mismatches this array for mamba).
                num_stages = max(self._prefill_pp_size, 1)
                pulls_per_stage = max(1, len(remote_handshake_port_list) // num_stages)
                num_pulls = pulls_per_stage * num_stages
                if len(remote_handshake_port_list) < num_pulls:
                    raise ValueError(f"chosen ranks {chosen_rank_list} too few for {num_pulls} pulls")
                for i in range(num_pulls):
                    remote_host, remote_engine_id = self._get_remote_host_info_by_port(
                        meta.remote_port,
                        remote_handshake_port_list[i][0],
                        meta.remote_host,
                        meta.remote_engine_id,
                        meta.remote_multi_nodes_meta_mapping,
                    )
                    self.kv_recv_thread.add_request(
                        request_id=req_id,
                        remote_request_id=remote_req_id,
                        local_block_ids=meta.local_block_ids,
                        remote_block_ids=meta.remote_block_ids,
                        remote_engine_id=remote_engine_id,
                        remote_host=remote_host,
                        remote_handshake_port=remote_handshake_port_list[i][0],
                        offset=i,
                        tp_num_need_pulls=pulls_per_stage,
                        all_task_done=(i == num_pulls - 1),
                    )
            else:  # TODO: support prefill context parallel and pipeline parallel open at the same time
                chosen_rank_list = self._get_remote_rank(remote_req_id, prefill_tp_size)
                remote_handshake_port_list = [[x + meta.remote_port + pcp_offset] for x in chosen_rank_list]
                for i in range(tp_num_need_pulls * self._prefill_pp_size):
                    assert self.kv_recv_thread is not None
                    remote_host, remote_engine_id = self._get_remote_host_info_by_port(
                        meta.remote_port,
                        remote_handshake_port_list[i][0],
                        meta.remote_host,
                        meta.remote_engine_id,
                        meta.remote_multi_nodes_meta_mapping,
                    )
                    self.kv_recv_thread.add_request(
                        request_id=req_id,
                        remote_request_id=remote_req_id,
                        local_block_ids=meta.local_block_ids,
                        remote_block_ids=meta.remote_block_ids,
                        remote_engine_id=remote_engine_id,
                        remote_host=remote_host,
                        remote_handshake_port=remote_handshake_port_list[i][0],
                        offset=i,
                        tp_num_need_pulls=tp_num_need_pulls,
                        all_task_done=(i == tp_num_need_pulls * self._prefill_pp_size - 1),
                    )

        for req_id in metadata.reqs_in_batch:
            if self.kv_send_thread is not None:
                self.kv_send_thread.task_tracker.add_req_to_process(req_id)
            if self.kv_recv_thread is not None:
                self.kv_recv_thread.task_tracker.add_req_to_process(req_id)

        if self.kv_send_thread is not None:
            for req_id, delay_start_time in metadata.requests_to_send.items():
                # Only selected sources wait for DONE; unused PCP replicas finish locally.
                selected_pcp_rank = self._get_selected_pcp_rank(req_id, self.pcp_size)
                if self.pcp_rank == selected_pcp_rank and self.tp_rank in self._prefill_get_remote_rank(req_id):
                    self.kv_send_thread.add_delayed_request(req_id, delay_start_time)
                else:
                    self.kv_send_thread.add_not_transfer_request(req_id)

    @staticmethod
    def _get_selected_pcp_rank(req_id: str, pcp_size: int) -> int:
        if pcp_size == 1:
            return 0
        # Use the P request ID, independently of the TP routing seed.
        return random.Random(string_to_int64_hash(f"pcp:{req_id}")).randrange(pcp_size)

    def _get_tp_num_need_pulls(self, prefill_tp_size: int) -> int:
        if self.use_mamba:
            assert prefill_tp_size == self.tp_size, "Mooncake connector does not support different TP size with Mamba."
            return prefill_tp_size
        if prefill_tp_size is None:
            prefill_tp_size = self._prefill_tp_size

        if prefill_tp_size == self._prefill_tp_size:
            return self.tp_num_need_pulls

        if self.vllm_config.model_config.is_deepseek_mla:
            tp_num_need_pulls = 1
        else:
            num_d_block_heads = max(1, self.num_key_value_heads // self.tp_size)
            num_p_block_heads = max(1, self.num_key_value_heads // prefill_tp_size)
            tp_num_need_pulls = num_d_block_heads // num_p_block_heads
        return tp_num_need_pulls

    def _get_remote_host_info_by_port(
        self,
        base_port: int,
        remote_handshake_port: int,
        remote_host: str,
        remote_engine_id: str,
        remote_multi_nodes_meta_mapping: dict,
    ):
        rank = str(remote_handshake_port - base_port)
        if remote_multi_nodes_meta_mapping is None or remote_multi_nodes_meta_mapping.get(rank) is None:
            return remote_host, remote_engine_id
        info = remote_multi_nodes_meta_mapping[rank]
        return info.get("host", remote_host), info.get("engine_id", remote_engine_id)

    def _prefill_get_remote_rank(self, req_id: str) -> list[int]:
        return sum(self._get_remote_ranks_for_req(req_id), [])

    def _get_remote_rank(self, req_id: str, prefill_tp_size: int | None = None) -> list[int]:
        return self._get_remote_ranks_for_req(req_id, prefill_tp_size)[self.tp_rank]

    def _get_remote_tp_ranks(
        self, tp_ori_data: np.ndarray, rand_group_index: list[int], num_groups: int, prefill_tp_size: int
    ) -> list[list[int]]:
        tp_num_need_pulls = self._get_tp_num_need_pulls(prefill_tp_size)
        # random split prefill tp list
        tp_sampled_nums = []
        if (
            prefill_tp_size > self.num_key_value_heads
            or self.vllm_config.model_config.is_deepseek_mla
            or self.use_sparse
        ):
            tp_ori_data = tp_ori_data.reshape(-1, num_groups)
            chosen_group = tp_ori_data[:, [rand_group_index]]
            flattened = chosen_group.reshape(-1).tolist()
            tp_sampled_nums = [
                flattened[i : i + tp_num_need_pulls] for i in range(0, len(flattened), tp_num_need_pulls)
            ]
        # non-random split
        else:
            group_size = prefill_tp_size // self._decode_tp_size
            for i in range(self._decode_tp_size):
                slice = tp_ori_data[i * group_size : (i + 1) * group_size]
                tp_sampled_nums.append(slice.tolist())
        return tp_sampled_nums

    def _get_remote_ranks_for_req(self, req_id: str, prefill_tp_size: int | None = None) -> list[list[int]]:
        if prefill_tp_size is None:
            prefill_tp_size = self._prefill_tp_size

        # Divide the ports according to the TP within the PP
        sampled_nums = []
        if prefill_tp_size == self._decode_tp_size:
            sampled_nums = list(
                map(
                    lambda tp: [tp + pp * prefill_tp_size for pp in range(self._prefill_pp_size)],
                    range(prefill_tp_size),
                )
            )
            return sampled_nums
        # use deepseek mla, num_key_value_heads == 128, but consider as 1
        if self.vllm_config.model_config.is_deepseek_mla or self.use_sparse:
            num_kv_head = 1
        else:
            num_kv_head = self.num_key_value_heads
        ori_data = np.arange(prefill_tp_size * self._prefill_pp_size)
        seed = string_to_int64_hash(req_id)
        rand = random.Random(seed)
        # random split prefill tp list
        ori_data = ori_data.reshape(self._prefill_pp_size, -1)
        num_groups = max(
            1, len(ori_data[0]) // num_kv_head
        )  # The number of redundant copies for each KV head within the PP stage
        rand_group_index = rand.sample(
            range(num_groups), (max(self._decode_tp_size // num_kv_head, 1))
        )  # random choose a group
        all_results = [
            self._get_remote_tp_ranks(ori_data[pp_index], rand_group_index, num_groups, prefill_tp_size)
            for pp_index in range(self._prefill_pp_size)
        ]
        for group_index in range(len(all_results[0])):
            group = []
            for pp_index in range(self._prefill_pp_size):
                group.extend(all_results[pp_index][group_index])
            sampled_nums.append(group)
        return sampled_nums


@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Iterator[zmq.Socket]:  # type: ignore
    """Context manager for a ZMQ socket"""

    if socket_type not in (zmq.ROUTER, zmq.REQ, zmq.DEALER):  # type: ignore
        raise ValueError(f"Unexpected socket type: {socket_type}")

    ctx: zmq.Context | None = None  # type: ignore
    try:
        ctx = zmq.Context()  # type: ignore
        yield make_zmq_socket(ctx=ctx, path=addr, socket_type=socket_type, bind=socket_type == zmq.ROUTER)  # type: ignore
    finally:
        if ctx is not None:
            ctx.destroy(linger=0)


def group_concurrent_contiguous(
    src: list[int], dst: list[int]
) -> tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.int64]]]:
    """Vectorised NumPy implementation."""
    src_indices: npt.NDArray[np.int64] = np.array(src, dtype=np.int64)
    dst_indices: npt.NDArray[np.int64] = np.array(dst, dtype=np.int64)

    if src_indices.size == 0:
        return [], []

    brk = np.where((np.diff(src_indices) != 1) | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)

    src_groups = [g.tolist() for g in src_groups]
    dst_groups = [g.tolist() for g in dst_groups]

    return src_groups, dst_groups


def string_to_int64_hash(input_str):
    """
    Hash the string using SHA-256 and convert it into an int64 integer.
    """
    hashed_bytes = hashlib.sha256(input_str.encode("utf-8")).digest()
    trunked_bytes = hashed_bytes[:8]
    uint64_value = struct.unpack("<Q", trunked_bytes)[0]
    return uint64_value


def ensure_zmq_send(
    socket: zmq.Socket,  # type: ignore
    data: bytes,
    path: str,
    max_retries: int = 3,
):
    retries_left = max_retries
    while True:
        try:
            socket.send(data)
            return
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Send failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Send failed after all retries. error=%s. ", e)
                raise RuntimeError(f"Failed to send data to {path} after {max_retries} retries: {e}")


def ensure_zmq_recv(
    socket: zmq.Socket,  # type: ignore
    path: str,
    max_retries: int = 3,
) -> bytes:
    retries_left = max_retries
    while True:
        try:
            return socket.recv()
        except zmq.ZMQError as e:  # type: ignore
            retries_left -= 1
            if retries_left > 0:
                logger.warning("Receive failed. error=%s, attempts_left=%d. ", e, retries_left)
                time.sleep(0.1)
            else:
                logger.error("Receive failed after all retries. source=%s, error=%s. ", path, e)
                raise RuntimeError(f"Failed to receive data after {max_retries} retries: {e}")


# decode node should know pp_partition_layer in prefill node,
# it is configured in kv_transfer_config by partition_list_str,
# default using vllm layer split algorithm.
def get_prefill_pp_indices(
    num_hidden_layers: int, pp_rank: int, pp_size: int, partition_list_str: str | None = None
) -> tuple[int, int]:
    if partition_list_str is None:
        return get_pp_indices(num_hidden_layers, pp_rank, pp_size)
    else:
        try:
            partitions = [int(layer) for layer in partition_list_str.split(",")]
        except ValueError as err:
            raise ValueError("Invalid partition string: {}".format(partition_list_str)) from err
        if len(partitions) != pp_size:
            raise ValueError(f"{len(partitions)=} does not match {pp_size=}.")
        if sum(partitions) != num_hidden_layers:
            raise ValueError(f"{sum(partitions)=} does not match {num_hidden_layers=}.")
        start_layer = sum(partitions[:pp_rank])
        end_layer = start_layer + partitions[pp_rank]
        return (start_layer, end_layer)
