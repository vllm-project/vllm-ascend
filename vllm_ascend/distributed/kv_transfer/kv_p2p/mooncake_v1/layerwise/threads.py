# SPDX-License-Identifier: Apache-2.0
"""Data-plane threads of the layerwise mooncake V1 connector.

Builds stride-aware transfer descriptors and sends or receives layer completion
notifications. The engine-facing entry module re-exports these classes; patches
that rebind their dependencies must target this implementation module.
"""

import math
import queue
import threading
import time
from collections.abc import Callable

import msgspec
import numpy as np
import torch
import zmq
from mooncake.engine import TransferEngine  # type: ignore
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.utils.network_utils import get_ip, make_zmq_path
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.constants import (
    THREAD_STOP_POLL_SECONDS,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.endpoints import (
    layerwise_handshake_port,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.mamba import conv_state_slices
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    DONE_SENDING_MSG,
    FAILED_SENDING_MSG,
    GET_META_MSG,
    LayerMetadata,
    LayerwiseAgentMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport import SizedDict, zmq_ctx
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport import (
    group_concurrent_contiguous as group_contiguous_transfers,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    ReceiveRequestId,
    ReqMeta,
    SendTask,
    TransferMeta,
)
from vllm_ascend.utils import npu_stream_switch

MooncakeAgentMetadata = LayerwiseAgentMetadata
MAX_COMPLETED_GENERATION_IDS = 65536


def _destination_layout(
    block_ids: list[int], layer: LayerMetadata, tensor: int, planned_scale: int | None, size: int
) -> tuple[list[int], int]:
    """Return destination indices and byte stride for P-sized transfer units."""
    stride = (layer.block_stride or layer.block_len)[tensor]
    if planned_scale is None or planned_scale == layer.block_size_scale[tensor]:
        return block_ids, stride

    # Planning expands each logical D page into P-sized units. The D
    # physical block can be larger, and padding belongs only between
    # physical blocks. A virtual sub-block ID cannot index that stride.
    physical_scale = layer.block_size_scale[tensor]
    physical_size = layer.block_len[tensor]
    if physical_size * physical_scale != size * planned_scale:
        raise ValueError("Incompatible P and D layerwise KV page sizes")
    if stride == physical_size:
        return block_ids, size
    if planned_scale % physical_scale:
        raise ValueError("A layerwise transfer cannot span padded D kernel blocks")
    units = planned_scale // physical_scale
    offsets = [(block // units) * stride + (block % units) * size for block in block_ids]
    return offsets, 1


class _LayerwiseSendQueue(queue.Queue[SendTask]):
    def __init__(self, maxsize: int, stopped: threading.Event):
        super().__init__(maxsize)
        self._stopped = stopped

    def _put(self, item: SendTask) -> None:
        # Queue calls this under its mutex, after waiting for space. A put
        # either precedes the final drain or observes stop, even when that
        # drain was what woke the blocked producer.
        if self._stopped.is_set():
            raise RuntimeError("Mooncake send thread stopped before all saves finished")
        super()._put(item)


class KVCacheSendingLayerThread(threading.Thread):
    def __init__(
        self,
        engine: TransferEngine,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        kv_cache_specs: list[KVCacheSpec],
        attn_resharding_group_idx: set,
        total_layers: int,
        ready_event: threading.Event,
        tp_size: int,
        tp_rank: int,
        pd_head_ratio: int,
        num_head_replica: int,
        layer_metadata: dict[str, LayerMetadata],
        use_mla: bool,
        use_attn_mamba_hybrid: bool,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        enable_kv_quant: bool,
        enable_c8_quant: bool,
        resharding_stream: torch.npu.Stream,
        callback_func: Callable[..., None] = lambda x: None,
        reuse_completion_callback: Callable[[int, str | None], None] | None = None,
    ):
        super().__init__(daemon=True, name="KVCacheSendingLayerThread")
        self.engine = engine
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.kv_cache_specs = kv_cache_specs
        self.attn_resharding_group_idx = attn_resharding_group_idx
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.pd_head_ratio = pd_head_ratio
        self.num_head_replica = num_head_replica
        self.layer_metadata = layer_metadata
        self.total_layers = total_layers
        self.use_mla = use_mla
        self.use_attn_mamba_hybrid = use_attn_mamba_hybrid
        self.resharding_stream = resharding_stream
        self.current_layer = -1

        send_queue_size = 0
        if self.pd_head_ratio != 1:
            if self.use_attn_mamba_hybrid:
                send_queue_size = len(self.kv_cache_specs)
            else:
                send_queue_size = 1
        self._stop_event = threading.Event()
        self.send_queue: queue.Queue[SendTask] = _LayerwiseSendQueue(send_queue_size, self._stop_event)
        self.failed_reqs: set[str] = set()
        self.k_buffer = k_buffer
        self.v_buffer = v_buffer
        self.enable_kv_quant = enable_kv_quant
        self.enable_c8_quant = enable_c8_quant
        self.ready_event = ready_event
        self.callback_func = callback_func
        self.reuse_completion_callback = reuse_completion_callback
        # First fatal (unrecoverable) error raised by run(); read by the worker.
        self.fatal_error: BaseException | None = None

    def stop(self) -> None:
        """Signal the send loop to exit; idempotent."""
        self._stop_event.set()

    def raise_if_stopped(self) -> None:
        """Reject waits or blocked publications when the sender cannot progress."""
        if self.fatal_error is not None:
            raise RuntimeError(f"Mooncake transfer thread failed: {self.fatal_error}") from self.fatal_error
        if self._stop_event.is_set() or not self.is_alive():
            raise RuntimeError("Mooncake send thread stopped before all saves finished")

    def run(self):
        try:
            local_rank = get_world_group().local_rank
            device = torch.device(f"npu:{local_rank}")
            torch.npu.set_device(device)
            self.ready_event.set()
            while not self._stop_event.is_set():
                try:
                    send_task = self.send_queue.get(timeout=THREAD_STOP_POLL_SECONDS)
                except queue.Empty:
                    continue
                self._handle_request(send_task)
        except Exception as error:
            self.fatal_error = error
            logger.exception("Mooncake KVCacheSendingLayerThread terminated unexpectedly. error=%s. ", error)
            raise
        finally:
            self.stop()
            self._drop_queued_send_tasks()

    def _drop_queued_send_tasks(self) -> int:
        """Drop send tasks left when the loop stops; shutdown is terminal.

        Their completion is not reported to the peer, so the count is logged
        instead of silently discarding the queue.
        """
        dropped = 0
        while True:
            try:
                self.send_queue.get_nowait()
            except queue.Empty:
                break
            dropped += 1
            self.send_queue.task_done()
        if dropped:
            logger.warning(
                "Dropping %d queued Mooncake layerwise send task(s) at shutdown; their completion is not reported. ",
                dropped,
            )
        return dropped

    def retire_finished_requests(self, finished_req_ids: set[str]) -> None:
        # These IDs belong to prior, drained steps. A cancelled partial
        # prefill will never send a final chunk to clear its failure.
        self.failed_reqs.difference_update(finished_req_ids)

    def _handle_request(self, send_task: SendTask) -> None:
        try:
            self._transfer_and_notify(send_task)
        except BaseException as error:
            # The save barrier must see callback failures before task_done()
            # wakes it, even when this was the last outstanding task.
            self.fatal_error = error
            raise
        finally:
            self.send_queue.task_done()

    def _transfer_and_notify(self, send_task: SendTask) -> None:
        error: str | None = None
        try:
            error = self._transfer_kv_cache(send_task)
        except Exception as e:
            error = str(e)
            self.failed_reqs.update(send_task.send_request)
        finally:
            if error is not None:
                logger.error(
                    "Failed to transfer KV cache. layer_idx=%s, error=%s. Check transfer engine and memory state.",
                    send_task.layer_idx,
                    error,
                )
            self.failed_reqs.update(send_task.failed_requests)
            if send_task.layer_idx == (self.total_layers - 1):
                completion_requests = {
                    **send_task.completion_only,
                    **send_task.send_request,
                    **send_task.failed_requests,
                }
                if completion_requests:
                    primary_group_idx = self.layer_metadata[send_task.layer_name].tensor_group_idx[0]
                    for req_id, req_meta in completion_requests.items():
                        if not req_meta.chunk_finish:
                            continue
                        transfer_succeeded = req_id not in self.failed_reqs
                        completion_group_idx = getattr(req_meta, "completion_group_idx", None)
                        self.callback_func(
                            req_id,
                            req_meta,
                            primary_group_idx if completion_group_idx is None else completion_group_idx,
                            trans_flag=transfer_succeeded,
                        )
                        if not transfer_succeeded:
                            self.failed_reqs.discard(req_id)
            if self.reuse_completion_callback is not None:
                self.reuse_completion_callback(send_task.layer_idx, error)

    def get_transfer_meta(
        self,
        send_task: SendTask,
        req_id: str,
        req_meta: ReqMeta,
        layer_name: str,
        layer_group_idx: int,
    ):
        planning_error = getattr(req_meta, "planning_error", None)
        if planning_error is not None:
            raise RuntimeError(planning_error)
        spec = self.kv_cache_specs[layer_group_idx]
        if isinstance(spec, MambaSpec):
            return self._mamba_transfer_meta(req_meta, layer_name, layer_group_idx, spec)
        return self._attention_transfer_meta(send_task, req_meta, layer_name, layer_group_idx)

    def _mamba_transfer_meta(
        self, req_meta: ReqMeta, layer_name: str, layer_group_idx: int, layer_kv_cache_spec: MambaSpec
    ) -> tuple[list[int], list[int], list[int]]:
        if req_meta.remote_layer_metadata is None or req_meta.remote_tp_size is None:
            raise ValueError("Missing decoder metadata for Mamba transfer")
        remote_layer_metadata = req_meta.remote_layer_metadata[layer_name]
        local_layer_metadata = self.layer_metadata[layer_name]
        local_strides = local_layer_metadata.block_stride or local_layer_metadata.block_len
        remote_strides = remote_layer_metadata.block_stride or remote_layer_metadata.block_len
        state_blocks = req_meta.mamba_state_blocks.get(layer_group_idx)
        if state_blocks is None:
            raise RuntimeError("Mooncake layerwise Mamba transfer is missing worker-planned state blocks")
        local_state_block_id, remote_state_block_id = state_blocks
        sources = [
            base + local_state_block_id * stride
            for base, stride in zip(local_layer_metadata.kv_caches_base_addr, local_strides, strict=True)
        ]
        destinations = [
            base + remote_state_block_id * stride
            for base, stride in zip(remote_layer_metadata.kv_caches_base_addr, remote_strides, strict=True)
        ]
        tp_ratio = self.tp_size // req_meta.remote_tp_size
        if tp_ratio == 1:
            return sources, destinations, local_layer_metadata.block_len.copy()

        local_conv_addr, local_ssm_addr = sources
        remote_conv_addr, remote_ssm_addr = destinations
        src_list: list[int] = []
        dst_list: list[int] = []
        length_list: list[int] = []
        conv_shape, ssm_shape = layer_kv_cache_spec.shapes
        conv_dtype, ssm_dtype = layer_kv_cache_spec.dtypes
        rank = self.tp_rank % tp_ratio
        dim_first = is_conv_state_dim_first()
        width, state_len = conv_shape if dim_first else reversed(conv_shape)
        for p_offset, d_offset, length in conv_state_slices(
            self.vllm_config.model_config.hf_text_config,
            producer_tp=self.tp_size,
            tp_ratio=tp_ratio,
            shard=rank,
            state_len=state_len,
            producer_width=width,
            dim_first=dim_first,
            item_size=get_dtype_size(conv_dtype),
        ):
            src_list.append(local_conv_addr + p_offset)
            dst_list.append(remote_conv_addr + d_offset)
            length_list.append(length)
        src_list.append(local_ssm_addr)
        dst_list.append(remote_ssm_addr + rank * math.prod(ssm_shape) * get_dtype_size(ssm_dtype))
        length_list.append(local_layer_metadata.block_len[1])
        return src_list, dst_list, length_list

    def _attention_transfer_meta(
        self, task: SendTask, req: ReqMeta, name: str, group: int
    ) -> tuple[list[int], list[int], list[int]]:
        local = self.layer_metadata[name]
        if req.remote_layer_metadata is None:
            raise ValueError("Missing decoder metadata for attention transfer")
        remote = req.remote_layer_metadata[name]
        src_ids = req.local_block_ids[group]
        dst_ids = req.remote_block_ids[group]
        src_bases = local.kv_caches_base_addr
        src_strides = local.block_stride or local.block_len
        lengths = local.block_len
        # The staging buffers belong to the main layer. Indexers sharing
        # this task still read directly from their own caches.
        staged = name == task.layer_name and (task.k_cache is not None or task.k_quant_cache is not None)
        reshard = staged and self.pd_head_ratio > 1
        quantize = staged and task.k_quant_cache is not None and (self.enable_kv_quant or self.enable_c8_quant)
        if reshard or quantize:
            if len(lengths) != 2 or len(remote.kv_caches_base_addr) != 2:
                raise ValueError("Layerwise staging requires one key and one value tensor")
            if task.group_rearrange_block_ids is None:
                raise ValueError("Missing block table for staged attention transfer")
            positions = {block: index for index, block in enumerate(task.group_rearrange_block_ids[group])}
            src_ids = [positions[block] for block in src_ids]
            src_bases = [self.k_buffer.data_ptr(), self.v_buffer.data_ptr()]
            if reshard and self.enable_c8_quant:
                lengths = [size // 2 for size in lengths]
            elif quantize and not reshard:
                lengths = [lengths[0] // 2, lengths[1] if self.enable_kv_quant else lengths[1] // 2]
            src_strides = lengths

        sources, destinations, sizes = [], [], []
        scale = req.remote_block_id_scale[group] if req.remote_block_id_scale else None
        for k, (src_base, dst_base) in enumerate(zip(src_bases, remote.kv_caches_base_addr, strict=True)):
            size = lengths[k]
            targets, dst_stride = _destination_layout(
                dst_ids, remote, k, scale, size * self.pd_head_ratio if reshard else size
            )
            if reshard:
                offset = size * ((self.tp_rank // self.num_head_replica) % self.pd_head_ratio)
                for src, dst in zip(src_ids, targets, strict=True):
                    sources.append(src_base + src * src_strides[k])
                    destinations.append(dst_base + dst * dst_stride + offset)
                    sizes.append(size)
                continue
            local_groups, remote_groups = group_contiguous_transfers(
                src_ids, targets, src_block_stride=src_strides[k], dst_block_stride=dst_stride, block_len=size
            )
            for src_group, dst_group in zip(local_groups, remote_groups, strict=True):
                sources.append(src_base + src_group[0] * src_strides[k])
                destinations.append(dst_base + dst_group[0] * dst_stride)
                sizes.append(len(src_group) * size)
        return sources, destinations, sizes

    def _transfer_kv_cache(self, send_task: SendTask) -> str | None:
        key = send_task.k_cache
        value = send_task.v_cache
        if self.pd_head_ratio > 1 and key is not None and value is not None:
            with npu_stream_switch(self.resharding_stream):
                key = key.view(-1, key.shape[-1])  # type:ignore
                value = value.view(-1, key.shape[-1])  # type:ignore
                self.k_buffer[: key.shape[0]].copy_(key)  # [:4, 128] ->
                self.v_buffer[: value.shape[0]].copy_(value)
        if send_task.k_quant_cache is not None:
            with npu_stream_switch(self.resharding_stream):
                key_quant = send_task.k_quant_cache
                key_quant = key_quant.view(-1, key_quant.shape[-1])  # type:ignore
                self.k_buffer[: key_quant.shape[0]].copy_(key_quant)
                value_quant = send_task.v_quant_cache
                value_quant = value_quant.view(-1, value_quant.shape[-1])  # type:ignore
                self.v_buffer[: value_quant.shape[0]].copy_(value_quant)

        # Merge transmission tasks of the same session
        session_meta: dict[str, TransferMeta] = {}
        layer_names = send_task.layer_names or [send_task.layer_name]
        layer_group_idx = self.layer_metadata[send_task.layer_name].tensor_group_idx[0]
        for req_id, req_meta in send_task.send_request.items():
            session_id = f"{req_meta.remote_host}:{req_meta.remote_te_rpc_port}"
            if session_id not in session_meta:
                session_meta[session_id] = TransferMeta(src=[], dst=[], length=[], req_ids=[])

            for layer_name in layer_names:
                src_list, dst_list, length_list = self.get_transfer_meta(
                    send_task,
                    req_id,
                    req_meta,
                    layer_name,
                    layer_group_idx,
                )
                session_meta[session_id].src.extend(src_list)
                session_meta[session_id].dst.extend(dst_list)
                session_meta[session_id].length.extend(length_list)
            session_meta[session_id].req_ids.append(req_id)

        if send_task.k_quant_cache is not None:
            self.resharding_stream.synchronize()
        elif send_task.k_cache is None or self.pd_head_ratio == 1:
            """
            Note: Due to a bug in ADXL, calling current_event.synchronize() may occasionally hang.
            This issue will be fixed in CANN version 8.5.rc1.
            You can manually build the master branch of the project at https://gitcode.com/cann/hixl
            to resolve this issue before the 8.5.RC1 release.
            """
            send_task.wait_event.synchronize()  # type:ignore
        elif self.pd_head_ratio > 1:
            self.resharding_stream.synchronize()

        transfer_errors: list[str] = []
        for session_id, transfer_meta in session_meta.items():
            if len(transfer_meta.src) > 0:
                req_start_time = time.perf_counter()
                ret = self.engine.batch_transfer_sync_write(
                    session_id, transfer_meta.src, transfer_meta.dst, transfer_meta.length
                )
                if ret < 0:
                    self.failed_reqs.update(transfer_meta.req_ids)
                    transfer_errors.append(
                        "Mooncake transfer failed for send requests. "
                        f"req_ids={transfer_meta.req_ids}, destination={session_id}, ret={ret}"
                    )
                else:
                    req_end_time = time.perf_counter()
                    total_transfer_size = sum(transfer_meta.length) / 1024
                    req_transfer_elapsed = (req_end_time - req_start_time) * 1000
                    logger.debug(
                        "Layer%d KV cache transfer task %dKB to remote_session_id [%s] took %.3f ms.",
                        send_task.layer_idx,
                        total_transfer_size,
                        session_id,
                        req_transfer_elapsed,
                    )
        return "; ".join(transfer_errors) if transfer_errors else None


class KVCacheRecvingLayerThread(threading.Thread):
    def __init__(
        self,
        tp_rank: int,
        side_channel_port: int,
        tp_size: int,
        pd_head_ratio: int,
        local_engine_id: str,
        metadata: MooncakeAgentMetadata,
        ready_event: threading.Event,
    ):
        super().__init__(daemon=True, name="KVCacheRecvingLayerThread")
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.pd_head_ratio = pd_head_ratio
        self.local_engine_id = local_engine_id
        self.side_channel_host = get_ip()
        self.side_channel_port = side_channel_port
        self.lock = threading.Lock()
        self.done_requests: set[ReceiveRequestId] = set()
        self.failed_requests: set[ReceiveRequestId] = set()
        self.task_tracker: dict[ReceiveRequestId, set[str]] = {}
        self._expected_transfer_counts: dict[ReceiveRequestId, int | None] = {}
        self._pending_failed_requests: set[ReceiveRequestId] = set()
        self._completed_generation_ids = SizedDict(max_size=MAX_COMPLETED_GENERATION_IDS)
        self.ready_event = ready_event
        self.metadata = metadata
        # Set by stop() to let the recv loop exit; see run().
        self._stop_event = threading.Event()
        # First fatal (unrecoverable) error raised by run(); read by the worker.
        self.fatal_error: BaseException | None = None

    def get_and_clear_done_requests(self) -> set[ReceiveRequestId]:
        """
        Get and clear the requests that have been completed.
        Returns:
            A set of request IDs that have been completed.
        """
        with self.lock:
            finished_requests = self.done_requests
            self.done_requests = set()
        return finished_requests

    def get_and_clear_failed_requests(self) -> set[ReceiveRequestId]:
        """
        Get and clear the requests that have failed.
        Returns:
            A set of request IDs that have failed.
        """
        with self.lock:
            failed_requests = self.failed_requests
            self.failed_requests = set()
        return failed_requests

    def get_and_clear_transfer_results(self) -> tuple[set[ReceiveRequestId], set[ReceiveRequestId]]:
        """Atomically consume completed receives and their failure status."""
        with self.lock:
            done, failed = self.done_requests, self.failed_requests
            self.done_requests = set()
            self.failed_requests = set()
        return done, failed

    def update_failed_task(self, req_id: ReceiveRequestId, trans_count: int, side_channel_path: str) -> None:
        """Record a failed sender, but wait until every sender has stopped writing."""
        self._update_terminal_task(req_id, trans_count, side_channel_path, failed=True)

    def update_done_task(self, req_id: ReceiveRequestId, trans_count: int, side_channel_path: str) -> None:
        self._update_terminal_task(req_id, trans_count, side_channel_path, failed=False)

    def _update_terminal_task(
        self, req_id: ReceiveRequestId, trans_count: int, side_channel_path: str, *, failed: bool
    ) -> None:
        with self.lock:
            # A single sender may lose its ACK and retry after the worker
            # consumed the result. Reject that retry before it creates a new
            # partial quorum. Legacy external IDs can be reused immediately.
            generation = req_id[1] if isinstance(req_id, tuple) else None
            if req_id in self.done_requests or generation in self._completed_generation_ids:
                return
            expected = self._expected_transfer_counts.setdefault(req_id, trans_count)
            if expected != trans_count or not isinstance(trans_count, int) or trans_count <= 0:
                # Never let a smaller count release blocks after a conflicting
                # notification. Keep the request parked, including on retries.
                self._expected_transfer_counts[req_id] = None
                raise ValueError(f"Inconsistent sender count for request {req_id}: {expected} vs {trans_count}")
            if not isinstance(side_channel_path, str) or not side_channel_path:
                raise ValueError(f"Missing sender identity for request {req_id}")
            if failed:
                self._pending_failed_requests.add(req_id)
            senders = self.task_tracker.setdefault(req_id, set())
            senders.add(side_channel_path)
            if len(senders) == expected:
                self.task_tracker.pop(req_id)
                self._expected_transfer_counts.pop(req_id)
                self.done_requests.add(req_id)
                if generation is not None:
                    self._completed_generation_ids[generation] = None
                if req_id in self._pending_failed_requests:
                    self._pending_failed_requests.remove(req_id)
                    self.failed_requests.add(req_id)

    def stop(self) -> None:
        """Signal the recv loop to exit; idempotent."""
        self._stop_event.set()

    @staticmethod
    def _notification_request_id(msg: tuple) -> ReceiveRequestId:
        if len(msg) <= 4:
            return msg[1]
        generation_id = msg[4]
        if not isinstance(generation_id, str) or not generation_id:
            raise ValueError("Invalid decoder request generation in layerwise notification")
        return msg[1], generation_id

    def run(self):
        """Run the thread to handle KV cache transfer requests."""
        try:
            handshake_port = layerwise_handshake_port(base_port=self.side_channel_port, tp_rank=self.tp_rank)
            path = make_zmq_path("tcp", self.side_channel_host, handshake_port)
            logger.info("KVCacheRecvingLayerThread listening on %s, tp_rank=%d", path, self.tp_rank)
            encoder = msgspec.msgpack.Encoder()
            encoded_data = encoder.encode(self.metadata)
            with zmq_ctx(zmq.ROUTER, path) as sock:  # type: ignore
                self.ready_event.set()
                decoder = msgspec.msgpack.Decoder(type=tuple)
                while not self._stop_event.is_set():
                    try:
                        if sock.poll(int(THREAD_STOP_POLL_SECONDS * 1000)) == 0:
                            continue
                        frames = sock.recv_multipart()
                    except Exception as error:
                        # Only the transport layer is fatal: the ROUTER socket can
                        # no longer be used, so exit instead of spinning on it.
                        self.fatal_error = error
                        logger.exception(
                            "Mooncake KVCacheRecvingLayerThread transport failure. tp_rank=%d. error=%s. ",
                            self.tp_rank,
                            error,
                        )
                        return
                    response = None
                    try:
                        if len(frames) < 2:
                            logger.error(
                                "Invalid message format. expected>=2 frames, got %d. frames=%s", len(frames), frames
                            )
                            continue

                        identity = frames[0]
                        payload = [f for f in frames[1:] if f != b""]
                        if len(payload) != 1:
                            logger.error("Invalid payload count. expected=1, got %d. frames=%s", len(payload), frames)
                            continue

                        msg = decoder.decode(payload[0])
                        if msg[0] == GET_META_MSG:
                            logger.info("Got GET META INFO for request %s", msg[0])
                            response = (identity, b"", encoded_data)
                        elif msg[0] == DONE_SENDING_MSG:
                            logger.debug("Got DONE_RECVING_MSG for request %s", msg[1])
                            request_id = self._notification_request_id(msg)
                            trans_count = msg[2]
                            side_channel_path = msg[3]
                            self.update_done_task(request_id, trans_count, side_channel_path)
                            response = (identity, b"", b"ACK")
                        elif msg[0] == FAILED_SENDING_MSG:
                            request_id = self._notification_request_id(msg)
                            logger.error("Got FAILED_SENDING_MSG for request. request_id=%s. ", msg[1])
                            self.update_failed_task(request_id, msg[2], msg[3])
                            response = (identity, b"", b"ACK")
                        else:
                            logger.error(
                                "Unexpected message type: %s. expected GET_META_MSG or DONE_RECVING_MSG. msg=%s",
                                msg[0] if msg else "empty",
                                msg,
                            )
                    except Exception as e:
                        # Decode/format/protocol errors are recoverable: the
                        # next message on the same socket can still be handled.
                        logger.error(
                            "Failed to decode message. type=%s, error=%s. context=decoding payload",
                            type(e).__name__,
                            e,
                        )
                    if response is None:
                        continue
                    try:
                        sock.send_multipart(response)
                    except Exception as error:
                        # The response could not be written to the transport: the
                        # peer can no longer be answered, so stop the thread.
                        self.fatal_error = error
                        logger.exception(
                            "Mooncake KVCacheRecvingLayerThread failed to send response. tp_rank=%d. error=%s. ",
                            self.tp_rank,
                            error,
                        )
                        return
        except Exception as error:
            # Socket setup/teardown failures are fatal for this thread; record
            # and exit quietly so the worker reports it during shutdown.
            self.fatal_error = error
            logger.exception("Mooncake KVCacheRecvingLayerThread terminated unexpectedly. error=%s. ", error)


def group_contiguous_ids(src: list[int], dst: list[int] | None = None) -> tuple[list[list[int]], list[list[int]]]:
    """Group adjacent IDs, splitting on either side when destinations are available."""
    if dst:
        return group_contiguous_transfers(src, dst)
    src_indices = np.array(src, dtype=np.int64)
    if not src_indices.size:
        return [], []
    breaks = np.flatnonzero(np.diff(src_indices) != 1) + 1
    return [group.tolist() for group in np.split(src_indices, breaks)], []


# The historical layerwise name also accepts source IDs alone.
group_concurrent_contiguous = group_contiguous_ids
