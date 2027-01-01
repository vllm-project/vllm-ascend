# SPDX-License-Identifier: Apache-2.0
"""Layerwise step controller for the Mooncake layerwise connector.

Each forward plans transfers on private request copies, leaving the
scheduler metadata unchanged. The worker owns storage reuse across forwards.
"""

import copy
import queue
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.constants import THREAD_STOP_POLL_SECONDS
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    ReqMeta,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import kv_alltoall_and_rearrange
from vllm_ascend.utils import npu_stream_switch

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker


@dataclass
class LayerwiseTransferPlan:
    requests: dict[str, ReqMeta]
    send_task: SendTask


class LayerwiseStepController:
    """One forward's inputs and cursor."""

    def __init__(self, worker: "MooncakeLayerwiseConnectorWorker") -> None:
        self.vllm_config = worker.vllm_config
        self.kv_cache_specs = worker.kv_cache_specs
        self.num_kv_cache_groups = worker.num_kv_cache_groups
        self.block_size = worker.block_size
        self.kernel_block_size_scale = worker.kernel_block_size_scale
        self.attn_resharding_group_idx = worker.attn_resharding_group_idx
        self.total_layers = worker.total_layers
        self.index_to_name = worker.index_to_name
        self.layer_metadata = worker.layer_metadata
        self.sparse_sfa_c8_layers = worker.sparse_sfa_c8_layers
        self.pd_head_ratio = worker.pd_head_ratio
        self.enable_c8_quant = worker.enable_c8_quant
        self.enable_kv_quant = worker.enable_kv_quant
        self.k_buffer = worker.k_buffer
        self.kv_send_layer_thread = worker.kv_send_layer_thread
        self.resharding_stream = worker.resharding_stream
        self.current_layer = worker.current_layer
        self._cache_write_events = worker._cache_write_events
        self.align_remote_block_ids = worker._align_remote_block_ids
        self.get_kv_split_metadata = worker._get_kv_split_metadata
        self.get_kv_split_metadata_for_mamba = worker._get_kv_split_metadata_for_mamba
        self.get_kernel_block_ids = worker._get_kernel_block_ids
        self.update_decoder_info = worker.update_decoder_info
        self.get_nz_cache = worker.get_nz_cache
        self._mark_layer_reuse_pending = worker._mark_layer_reuse_pending
        self._complete_layer_reuse = worker._complete_layer_reuse

    def prepare(self, metadata: MooncakeLayerwiseConnectorMetadata) -> LayerwiseTransferPlan:
        """Select the blocks this producer rank sends for the current forward."""
        self.current_layer = 0
        self._cache_write_events = [None] * self.total_layers
        requests = {}
        for req_id, original in metadata.requests.items():
            request = copy.deepcopy(original)
            self.align_remote_block_ids(request)
            if self._select_request_blocks(request, req_id):
                requests[req_id] = request

        send_task = (
            self._prepare_staging(requests) if self.attn_resharding_group_idx and requests else metadata.send_task
        )
        return LayerwiseTransferPlan(requests=requests, send_task=send_task)

    def _select_request_blocks(self, request: ReqMeta, req_id: str) -> bool:
        """Combine the cache groups that this rank sends to one decoder."""
        destination: tuple[str, int] | None = None
        local: list[list[int]] = [[] for _ in range(self.num_kv_cache_groups)]
        remote: list[list[int]] = [[] for _ in range(self.num_kv_cache_groups)]
        counts = [0] * self.num_kv_cache_groups
        for group, spec in enumerate(self.kv_cache_specs):
            if isinstance(spec, MambaSpec):
                routes = self.get_kv_split_metadata_for_mamba(request, req_id, group)
                if routes:
                    request.completion_group_idx = group
            else:
                routes = self.get_kv_split_metadata(request, req_id, group)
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
        request.local_block_ids = self.get_kernel_block_ids(local)
        request.remote_block_ids = self.get_kernel_block_ids(remote)
        request.trans_count = counts
        return True

    def _prepare_staging(self, requests: dict[str, ReqMeta]) -> SendTask:
        """Pack each source block once for all requests in this forward."""
        groups = self.num_kv_cache_groups
        task = SendTask()
        task.group_rearrange_block_ids = [[] for _ in range(groups)]
        task.group_num_blocks = [0] * groups
        task.group_num_tokens = [0] * groups
        task.group_block_table = [None] * groups
        task.group_block_len_tensor = [None] * groups
        task.group_seq_start_tensor = [None] * groups
        assert self.k_buffer is not None
        device = self.k_buffer.device
        for group in self.attn_resharding_group_idx:
            blocks = sorted({block for req in requests.values() for block in req.local_block_ids[group]})
            tokens = len(blocks) * (self.block_size[group] // self.kernel_block_size_scale[group])
            task.group_rearrange_block_ids[group] = blocks
            task.group_num_blocks[group] = len(blocks)
            task.group_num_tokens[group] = tokens
            task.group_block_table[group] = torch.tensor(blocks, dtype=torch.int32, device=device).view(1, -1)
            task.group_block_len_tensor[group] = torch.tensor([tokens], dtype=torch.int32, device=device)
            task.group_seq_start_tensor[group] = torch.tensor([0], dtype=torch.int32, device=device)
        return task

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
        layer_group_idx = self.layer_metadata[layer_name].tensor_group_idx[0]
        keys, values, quant_keys, quant_values = self._stage_layer(
            layer_name, layer_group_idx, kv_layer, cache_write_event, send_task
        )

        assert self.kv_send_layer_thread is not None
        layer_send_task = SendTask(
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
        assert self.k_buffer is not None
        with npu_stream_switch(self.resharding_stream):
            cache_write_event.wait()
            device = self.k_buffer.device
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
