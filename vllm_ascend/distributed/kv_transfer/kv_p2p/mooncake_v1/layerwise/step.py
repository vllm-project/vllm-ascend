# SPDX-License-Identifier: Apache-2.0
"""Layerwise step controller for the Mooncake layerwise connector.

The controller owns the per-forward layerwise step state and the step
arithmetic that used to live inside MooncakeLayerwiseConnectorWorker. It is
constructed once per forward with explicit dependencies and never holds or
imports the worker module. prepare() keeps scheduler metadata unchanged;
apply() retains the legacy metadata write-back for compatibility callers.
"""

import copy
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.constants import THREAD_STOP_POLL_SECONDS
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import SendTask
from vllm_ascend.distributed.kv_transfer.utils.utils import kv_alltoall_and_rearrange
from vllm_ascend.utils import npu_stream_switch


@dataclass
class LayerwiseSendTaskUpdate:
    group_rearrange_block_ids: list[list[int]]
    group_num_blocks: list[int]
    group_num_tokens: list[int]
    group_block_table: list[Any]
    group_block_len_tensor: list[Any]
    group_seq_start_tensor: list[Any]


@dataclass
class LayerwiseTransferPlan:
    producer: bool
    requests: dict[str, Any]
    aligned_remote_block_ids: list[tuple[Any, dict[int, list[int]], list[bool]]]
    send_task_update: LayerwiseSendTaskUpdate | None = None
    send_task: Any = None


class _ChunkFinishRecorder:
    """Proxy that records chunk_finish writes performed by split helpers."""

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "writes", [])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        if name == "chunk_finish":
            self.writes.append(value)
        setattr(self._target, name, value)


class LayerwiseStepController:
    def __init__(
        self,
        *,
        vllm_config: Any,
        kv_cache_specs: Any,
        num_kv_cache_groups: int,
        block_size: Any,
        kernel_block_size_scale: Any,
        attn_resharding_group_idx: Any,
        total_layers: int,
        index_to_name: Any,
        layer_metadata: Any,
        sparse_sfa_c8_layers: Any,
        pd_head_ratio: Any,
        enable_c8_quant: bool,
        enable_kv_quant: bool,
        k_buffer: Any,
        v_buffer: Any,
        kv_send_layer_thread: Any,
        resharding_stream: Any,
        current_layer: int,
        cache_write_events: Any,
        layer_storage_slots: Any,
        storage_send_done_events: Any,
        pending_reuse_layers: Any,
        storage_send_errors: Any,
        align_remote_block_ids: Callable[..., Any],
        get_kv_split_metadata: Callable[..., Any],
        get_kv_split_metadata_for_mamba: Callable[..., Any],
        get_kernel_block_ids: Callable[..., Any],
        update_decoder_info: Callable[..., Any],
        get_nz_cache: Callable[..., Any],
        mark_layer_reuse_pending: Callable[..., Any],
        complete_layer_reuse: Callable[..., Any],
        send_task_factory: Callable[..., Any],
    ) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_specs = kv_cache_specs
        self.num_kv_cache_groups = num_kv_cache_groups
        self.block_size = block_size
        self.kernel_block_size_scale = kernel_block_size_scale
        self.attn_resharding_group_idx = attn_resharding_group_idx
        self.total_layers = total_layers
        self.index_to_name = index_to_name
        self.layer_metadata = layer_metadata
        self.sparse_sfa_c8_layers = sparse_sfa_c8_layers
        self.pd_head_ratio = pd_head_ratio
        self.enable_c8_quant = enable_c8_quant
        self.enable_kv_quant = enable_kv_quant
        self.k_buffer = k_buffer
        self.v_buffer = v_buffer
        self.kv_send_layer_thread = kv_send_layer_thread
        self.resharding_stream = resharding_stream
        self.current_layer = current_layer
        self._cache_write_events = cache_write_events
        self.layer_storage_slots = layer_storage_slots
        self.storage_send_done_events = storage_send_done_events
        self._pending_reuse_layers = pending_reuse_layers
        self._storage_send_errors = storage_send_errors
        self._align_remote_block_ids = align_remote_block_ids
        self._get_kv_split_metadata = get_kv_split_metadata
        self._get_kv_split_metadata_for_mamba = get_kv_split_metadata_for_mamba
        self._get_kernel_block_ids = get_kernel_block_ids
        self.update_decoder_info = update_decoder_info
        self.get_nz_cache = get_nz_cache
        self._mark_layer_reuse_pending = mark_layer_reuse_pending
        self._complete_layer_reuse = complete_layer_reuse
        self.send_task_factory = send_task_factory

    def prepare(self, metadata: Any) -> LayerwiseTransferPlan:
        """Compute the layerwise step plan without mutating the input metadata."""
        self.current_layer = 0
        self._cache_write_events = [None] * self.total_layers
        producer = bool(self.vllm_config.kv_transfer_config.is_kv_producer)
        if not producer or not metadata.requests:
            return LayerwiseTransferPlan(
                producer=producer,
                requests=metadata.requests if not producer else {},
                aligned_remote_block_ids=[],
                send_task=metadata.send_task,
            )
        plan = LayerwiseTransferPlan(
            producer=True, requests={}, aligned_remote_block_ids=[], send_task=metadata.send_task
        )
        for index, (req_id, original) in enumerate(metadata.requests.items()):
            request = copy.deepcopy(original)
            self._align_remote_block_ids(request)
            # Keep alignment edits separate from the kernel table selected
            # below. Only legacy apply() writes them back to the caller.
            changed = {
                i: request.remote_block_ids[i]
                for i in range(self.num_kv_cache_groups)
                if request.remote_block_ids[i] != original.remote_block_ids[i]
            }
            recorder = _ChunkFinishRecorder(request)
            if self._select_request_blocks(recorder, index, req_id):
                plan.requests[req_id] = request
            plan.aligned_remote_block_ids.append((original, changed, recorder.writes))

        if self.attn_resharding_group_idx and plan.requests:
            plan.send_task_update = self._prepare_staging(plan.requests)
            plan.send_task = plan.send_task_update
        return plan

    def _select_request_blocks(self, request: _ChunkFinishRecorder, index: int, req_id: str) -> bool:
        """Combine the cache groups that this rank sends to one decoder."""
        destination: tuple[str, int] | None = None
        local: list[list[int]] = [[] for _ in range(self.num_kv_cache_groups)]
        remote: list[list[int]] = [[] for _ in range(self.num_kv_cache_groups)]
        counts = [0] * self.num_kv_cache_groups
        for group, spec in enumerate(self.kv_cache_specs):
            if isinstance(spec, MambaSpec):
                routes = self._get_kv_split_metadata_for_mamba(request, index, req_id, group)
                if routes:
                    request.completion_group_idx = group
            else:
                routes = self._get_kv_split_metadata(request, index, req_id, group)
            for peer, blocks in routes.items():
                if destination is not None and peer != destination:
                    raise AssertionError(f"Not support add mutil transfer task for req_id:{req_id}")
                destination = peer
                local[group].extend(blocks["local_block_ids"])
                remote[group].extend(blocks["remote_block_ids"])
                counts[group] = blocks["trans_count"]

        if destination is None:
            return False
        request.remote_host, request.remote_port = destination
        request.local_block_ids = self._get_kernel_block_ids(local)
        request.remote_block_ids = self._get_kernel_block_ids(remote)
        request.trans_count = counts
        return True

    def _prepare_staging(self, requests: dict[str, Any]) -> LayerwiseSendTaskUpdate:
        """Pack each source block once for all requests in this forward."""
        groups = self.num_kv_cache_groups
        update = LayerwiseSendTaskUpdate(
            group_rearrange_block_ids=[[] for _ in range(groups)],
            group_num_blocks=[0] * groups,
            group_num_tokens=[0] * groups,
            group_block_table=[None] * groups,
            group_block_len_tensor=[None] * groups,
            group_seq_start_tensor=[None] * groups,
        )
        device = self.k_buffer.device
        for group in self.attn_resharding_group_idx:
            blocks = sorted({block for req in requests.values() for block in req.local_block_ids[group]})
            tokens = len(blocks) * (self.block_size[group] // self.kernel_block_size_scale[group])
            update.group_rearrange_block_ids[group] = blocks
            update.group_num_blocks[group] = len(blocks)
            update.group_num_tokens[group] = tokens
            update.group_block_table[group] = torch.tensor(blocks, dtype=torch.int32, device=device).view(1, -1)
            update.group_block_len_tensor[group] = torch.tensor([tokens], dtype=torch.int32, device=device)
            update.group_seq_start_tensor[group] = torch.tensor([0], dtype=torch.int32, device=device)
        return update

    def apply(self, plan: LayerwiseTransferPlan, metadata: Any) -> None:
        """Reproduce the legacy metadata write-back for a prepared plan."""
        if not plan.producer:
            return
        for req_meta, changed_remote_block_ids, chunk_finish_writes in plan.aligned_remote_block_ids:
            for group_idx, block_ids in changed_remote_block_ids.items():
                req_meta.remote_block_ids[group_idx] = block_ids
            for value in chunk_finish_writes:
                req_meta.chunk_finish = value
        metadata.requests = plan.requests.copy()
        update = plan.send_task_update
        if update is not None:
            # Keep the legacy task mutable without aliasing the plan's lists.
            task = metadata.send_task
            task.group_rearrange_block_ids = [blocks.copy() for blocks in update.group_rearrange_block_ids]
            task.group_num_blocks = update.group_num_blocks.copy()
            task.group_num_tokens = update.group_num_tokens.copy()
            task.group_block_table = update.group_block_table.copy()
            task.group_block_len_tensor = update.group_block_len_tensor.copy()
            task.group_seq_start_tensor = update.group_seq_start_tensor.copy()

    def _layer_names(self, layer_name: str) -> list[str]:
        layer_names = self.index_to_name[self.current_layer]
        if not layer_names:
            raise RuntimeError(f"Mooncake layerwise metadata is missing physical layer {self.current_layer}")
        if layer_name and layer_name not in layer_names:
            raise RuntimeError(
                f"Mooncake layer hook {layer_name!r} does not belong to physical layer {self.current_layer}: "
                f"{layer_names}"
            )
        return layer_names

    def on_written(self, layer_name: str) -> None:
        if self.current_layer >= self.total_layers:
            return
        self._layer_names(layer_name)
        cache_write_event = torch.npu.Event()
        cache_write_event.record()
        self._cache_write_events[self.current_layer] = cache_write_event

    def save_layer(
        self,
        layer_name: str,
        kv_layer: list[Any],
        attn_metadata: Any,
        plan: LayerwiseTransferPlan,
        **kwargs,
    ) -> None:
        """Queue one physical layer after its cache writes have been recorded."""
        if not plan.producer or not plan.requests:
            return
        if self.current_layer >= self.total_layers:
            self.current_layer += 1
            return
        layer_names = self._layer_names(layer_name)
        layer_name = layer_name or layer_names[0]
        # A missing early hook costs overlap. Record here so the sender
        # still waits for the cache write before reading source blocks.
        cache_write_event = self._cache_write_events[self.current_layer]
        self._cache_write_events[self.current_layer] = None
        if cache_write_event is None:
            cache_write_event = torch.npu.Event()
            cache_write_event.record()
        send_task = plan.send_task
        if send_task is None:
            raise RuntimeError("Layerwise plan is missing send_task")
        layer_group_idx = self.layer_metadata[layer_name].tensor_group_idx[0]
        keys, values, quant_keys, quant_values = self._stage_layer(
            layer_name, layer_group_idx, kv_layer, cache_write_event, send_task
        )

        assert self.kv_send_layer_thread is not None
        layer_send_task = self.send_task_factory(
            wait_event=cache_write_event,
            k_cache=keys,
            v_cache=values,
            k_quant_cache=quant_keys,
            v_quant_cache=quant_values,
            layer_idx=self.current_layer,
            layer_name=layer_name,
            layer_names=layer_names,
            group_rearrange_block_ids=send_task.group_rearrange_block_ids,
        )
        for req_id, req_meta in plan.requests.items():
            if getattr(req_meta, "planning_error", None) is not None:
                # Rejected plans still need a terminal peer notification,
                # even when the invalid group has no source blocks.
                layer_send_task.failed_requests[req_id] = req_meta
                continue
            if len(req_meta.local_block_ids) <= layer_group_idx or not req_meta.local_block_ids[layer_group_idx]:
                # The FIFO must drain earlier state or chunk writes before
                # notifying D, even when this rank has no last-layer DMA.
                if self.current_layer == self.total_layers - 1 and req_meta.chunk_finish:
                    layer_send_task.completion_only[req_id] = req_meta
                continue
            try:
                req_meta_update = self.update_decoder_info(req_id, req_meta)
            except Exception as e:
                logger.warning(
                    "MooncakeLayerwiseConnector transfer fail. req_id=%s, layer_idx=%s, error=%s. ",
                    req_id,
                    self.current_layer,
                    e,
                )
                layer_send_task.failed_requests[req_id] = req_meta
                continue
            logger.debug("Add request %s to kv send layer thread. req_meta_update=%r", req_id, req_meta_update)
            layer_send_task.send_request[req_id] = req_meta_update

        needs_reuse_gate = any(
            len(req_meta.local_block_ids) > layer_group_idx and bool(req_meta.local_block_ids[layer_group_idx])
            for req_meta in plan.requests.values()
        )
        if needs_reuse_gate:
            # This must happen before AscendStore publishes StoreSaveDone.
            # Otherwise its receiver may consume the previous set state
            # and start H2D before this transfer is registered as pending.
            self._mark_layer_reuse_pending(self.current_layer)
        try:
            self._enqueue_send_task(layer_send_task)
        except Exception as error:
            if needs_reuse_gate:
                self._complete_layer_reuse(self.current_layer, str(error))
            raise
        self.current_layer += 1

    def _stage_layer(self, layer_name, layer_group_idx, kv_layer, cache_write_event, send_task):
        """Gather only active groups that need head redistribution or quantization."""
        if layer_name in self.sparse_sfa_c8_layers:
            return None, None, None, None
        reshard = self.pd_head_ratio != 1 and isinstance(
            self.kv_cache_specs[layer_group_idx], (FullAttentionSpec, SlidingWindowSpec)
        )
        c8 = self.enable_c8_quant and self.current_layer in self.vllm_config.quant_config.c8_quant_layers
        quant = self.enable_kv_quant and self.current_layer in self.vllm_config.quant_config.kvcache_quant_layers
        if not (reshard or c8 or quant) or not send_task.group_num_blocks[layer_group_idx]:
            return None, None, None, None

        quant_keys = quant_values = None
        assert self.resharding_stream is not None
        with npu_stream_switch(self.resharding_stream):
            cache_write_event.wait()
            device = self.k_buffer.device  # type: ignore
            # Initialize buffers
            keys = torch.empty(
                (send_task.group_num_tokens[layer_group_idx], *kv_layer[0].size()[-2:]),
                dtype=kv_layer[0].dtype,
                device=device,
            )
            values = torch.empty(
                (send_task.group_num_tokens[layer_group_idx], *kv_layer[1].size()[-2:]),
                dtype=kv_layer[1].dtype,
                device=device,
            )

            # Load cache data into buffers
            torch_npu.npu_gather_pa_kv_cache(
                kv_layer[0],
                kv_layer[1],
                send_task.group_block_table[layer_group_idx],
                send_task.group_block_len_tensor[layer_group_idx],
                seq_offset=send_task.group_seq_start_tensor[layer_group_idx],
                key=keys,
                value=values,
            )
            if self.pd_head_ratio != 1:
                # sort kv caches for each block
                keys = (
                    keys.view(send_task.group_num_blocks[layer_group_idx], self.pd_head_ratio, -1, *keys.shape[1:])
                    .transpose(0, 1)
                    .reshape_as(keys)
                )
                values = (
                    values.view(send_task.group_num_blocks[layer_group_idx], self.pd_head_ratio, -1, *values.shape[1:])
                    .transpose(0, 1)
                    .reshape_as(values)
                )
                # reshard kv cache
                keys = keys.reshape(-1, *kv_layer[0].shape[2:])
                values = values.reshape(-1, *kv_layer[1].shape[2:])

                (keys, values) = kv_alltoall_and_rearrange(self.pd_head_ratio, keys, values)
            if self.enable_c8_quant:
                layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                quant_keys = torch.clamp(
                    torch.round(keys * layer._c8_k_inv_scale + layer._c8_k_offset),
                    -128,
                    127,
                ).to(torch.int8)
                quant_values = torch.clamp(
                    torch.round(values * layer._c8_v_inv_scale + layer._c8_v_offset),
                    -128,
                    127,
                ).to(torch.int8)
                quant_keys = self.get_nz_cache(quant_keys, layer_group_idx)
                quant_values = self.get_nz_cache(quant_values, layer_group_idx)
            if quant:
                layer = self.vllm_config.compilation_config.static_forward_context[layer_name]
                keys = torch.ops.vllm.quantize(keys, layer.fak_descale, layer.fak_descale_reciprocal, layer.fak_offset)
                quant_keys = self.get_nz_cache(keys, layer_group_idx)
                quant_values = self.get_nz_cache(values, layer_group_idx)

        return keys, values, quant_keys, quant_values

    def _enqueue_send_task(self, send_task: SendTask) -> None:
        """Keep the common enqueue cheap, but bound waits on a full queue."""
        send_thread = self.kv_send_layer_thread
        assert send_thread is not None
        try:
            send_thread.send_queue.put(send_task, block=False)
            return
        except queue.Full:
            pass
        while True:
            send_thread.raise_if_stopped()
            try:
                send_thread.send_queue.put(send_task, timeout=THREAD_STOP_POLL_SECONDS)
                return
            except queue.Full:
                continue

    def init_reuse_state(self) -> None:
        slot_by_addr: dict[int, int] = {}
        layer_storage_slots: dict[int, tuple[int, ...]] = {}
        for layer_idx, layer_names in self.index_to_name.items():
            slots: list[int] = []
            for layer_name in layer_names:
                for addr in self.layer_metadata[layer_name].kv_caches_base_addr:
                    slot_id = slot_by_addr.setdefault(addr, len(slot_by_addr))
                    if slot_id not in slots:
                        slots.append(slot_id)
            layer_storage_slots[layer_idx] = tuple(slots)
        self.layer_storage_slots = layer_storage_slots
        self.storage_send_done_events = []
        for _ in range(len(slot_by_addr)):
            event = threading.Event()
            event.set()
            self.storage_send_done_events.append(event)


__all__ = [
    "LayerwiseSendTaskUpdate",
    "LayerwiseStepController",
    "LayerwiseTransferPlan",
]
