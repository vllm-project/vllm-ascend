# SPDX-License-Identifier: Apache-2.0
"""Layerwise mooncake V1 worker.

Owns cache registration, layerwise staging, and peer metadata. Shared startup
readiness and shutdown handling live in mooncake_v1/base/worker.py.
"""

import copy
import math
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

import msgspec
import torch
import zmq
from mooncake.engine import TransferEngine  # type: ignore[import-untyped]
from vllm.config import VllmConfig
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.logger import logger
from vllm.utils.network_utils import (
    get_ip,
    make_zmq_path,
    make_zmq_socket,
)
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.utils import extract_layer_index

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base.worker import (
    MooncakeConnectorWorkerBase,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.block_selection import select_mamba_state_blocks
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.constants import THREAD_STOP_POLL_SECONDS
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.endpoints import (
    layerwise_handshake_port,
    layerwise_worker_base_port,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    DONE_SENDING_MSG,
    FAILED_SENDING_MSG,
    GET_META_MSG,
    LayerMetadata,
    LayerwiseAgentMetadata,
    get_external_request_id,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.transport import (
    SizedDict,
    ensure_zmq_recv_with_poller,
    ensure_zmq_send,
    string_to_int64_hash,
    zmq_ctx,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    ReqMeta,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.step import (
    LayerwiseStepController,
    LayerwiseTransferPlan,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import (
    KVCacheRecvingLayerThread,
    KVCacheSendingLayerThread,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    RegisterRegions,
    align_memory,
    collect_storage_merged_register_regions,
    context_parallel_parameters_check,
    get_cp_group,
    get_local_remote_block_port_mappings,
    get_transfer_mappings,
    get_transfer_timeout_value,
    inject_qos,
    parallel_info,
    validate_register_region_count,
)
from vllm_ascend.distributed.utils import get_decode_context_model_parallel_rank
from vllm_ascend.utils import (
    get_kv_cache_tensor_layers,
    get_mamba_cache_mode,
    trans_nd_to_nz,
)

MooncakeAgentMetadata = LayerwiseAgentMetadata

LAYERWISE_REUSE_WAIT_LOG_INTERVAL_SECONDS = 10.0
# A result can arrive before the worker sees its scheduler metadata. Never
# expire that result silently: reaching this bound must fail the engine.
MAX_PENDING_GENERATION_RESULTS = 65536


class MooncakeLayerwiseConnectorWorker(MooncakeConnectorWorkerBase):
    _thread_label = "Layerwise"
    _active_handshakes: int = 0
    _shutdown_log_name = "MooncakeLayerwiseConnectorWorker"
    _ready_thread_failed_message = "KV Cache layer thread failed to start."
    _ready_timeout_message = "Timeout waiting for KV Cache layer thread to be ready."

    def _transfer_threads(self):
        return (getattr(self, "kv_recv_layer_thread", None), getattr(self, "kv_send_layer_thread", None))

    def _rollback_registration(self) -> None:
        self._rollback_registered_memory()

    def _close_shutdown_resources(self) -> bool:
        # The last foreground handshake resumes cleanup after its I/O ends.
        if self._active_handshakes:
            return False
        try:
            self._close_remote_sockets()
        except Exception as error:
            logger.warning("Failed to close layerwise remote sockets. error=%s. ", error)
            return False
        return True

    def __init__(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, engine_id: str):
        os.environ["ASCEND_TRANSFER_TIMEOUT"] = str(get_transfer_timeout_value())

        if TransferEngine is None:
            raise RuntimeError("mooncake is not available")
        logger.info("Initializing Mooncake work %s", engine_id)

        # Metadata.
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.num_kv_cache_groups = len(self.kv_cache_config.kv_cache_groups)
        self.kv_cache_specs: list[KVCacheSpec] = [
            get_group_layout(group) for group in self.kv_cache_config.kv_cache_groups
        ]
        self.local_engine_id: str = " "
        self.engine_id = engine_id
        self.dp_rank: int = vllm_config.parallel_config.data_parallel_rank
        self.tp_rank: int = get_tensor_model_parallel_rank()
        self.tp_size: int = vllm_config.parallel_config.tensor_parallel_size
        self.pcp_size: int = vllm_config.parallel_config.prefill_context_parallel_size
        self.pcp_rank: int = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.dcp_size: int = vllm_config.parallel_config.decode_context_parallel_size
        self.dcp_rank: int = get_decode_context_model_parallel_rank() if self.dcp_size > 1 else 0
        self.tp_group = get_tp_group()
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.side_channel_host = get_ip()
        self.total_layers = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
        self.use_mla = self.vllm_config.model_config.use_mla
        self.request_map = dict[str, str]()
        self.use_attn_mamba_hybrid = False
        if self.use_mla:
            self.total_num_kv_heads = 1
        else:
            self.total_num_kv_heads = self.vllm_config.model_config.get_total_num_kv_heads()

        # Handshake base port
        self.side_channel_port = layerwise_worker_base_port(
            kv_port=vllm_config.kv_transfer_config.kv_port,
            dp_rank=self.dp_rank,
            pcp_size=self.pcp_size,
            tp_size=self.tp_size,
            pcp_rank=self.pcp_rank,
        )
        self.handshake_port = layerwise_handshake_port(base_port=self.side_channel_port, tp_rank=self.tp_rank)
        self.sockets: dict = {}
        logger.info("Initializing Mooncake work %s", engine_id)
        inject_qos(vllm_config.kv_transfer_config.kv_connector_extra_config)
        self.engine = global_te.get_transfer_engine(self.side_channel_host, device_name=None)
        self.te_rpc_port = self.engine.get_rpc_port()

        # Background thread for sending or receiving KV caches.
        self.kv_recv_layer_thread: KVCacheRecvingLayerThread | None = None
        self.kv_send_layer_thread: KVCacheSendingLayerThread | None = None
        # Idempotent shutdown state; see shutdown().
        self._shutdown_lock = threading.Lock()
        # Native registrations owned by this startup; rolled back on failure.
        # See _rollback_registered_memory().
        self._registered_kv_buffers: list[tuple[int, int]] = []
        self._registered_engine_buffers: list[int] = []
        self.layer_storage_slots: dict[int, tuple[int, ...]] = {}
        self.storage_send_done_events: list[threading.Event] = []
        self._storage_send_errors: dict[int, str] = {}
        self._pending_reuse_layers: set[int] = set()
        self._cache_write_events: list[torch.npu.Event | None] = [None] * self.total_layers
        self._layerwise_step_plan: LayerwiseTransferPlan | None = None
        self._layerwise_step_controller: LayerwiseStepController | None = None
        self._layerwise_step_metadata: MooncakeLayerwiseConnectorMetadata | None = None

        self.block_size: list[int] = [spec.block_size for spec in self.kv_cache_specs]
        self.kernel_block_size_scale: list[int] = [1 for _ in range(self.num_kv_cache_groups)]
        self.layer_metadata: dict[str, LayerMetadata] = {}
        self.sparse_sfa_c8_layers: set[str] = set()
        self.attn_resharding_group_idx = set[int]()

        self.enable_kv_quant = (
            vllm_config.quant_config.enable_fa_quant if vllm_config.quant_config is not None else False
        )
        self.enable_c8_quant = (
            vllm_config.quant_config.enable_c8_quant if vllm_config.quant_config is not None else False
        )
        self.pd_head_ratio = get_ascend_config().pd_head_ratio
        self.num_head_replica = get_ascend_config().num_head_replica
        self.resharding_stream = None
        if self.pd_head_ratio > 1 or self.enable_kv_quant or self.enable_c8_quant:
            self.resharding_stream = torch.npu.Stream()

        self.decoder = msgspec.msgpack.Decoder(MooncakeAgentMetadata)
        self.encoder = msgspec.msgpack.Encoder()

        self.index_to_name: defaultdict[int, list[str]] = defaultdict(list)
        self.remote_layer_metadata: dict[str | None, dict[int, dict[str, LayerMetadata]]] = SizedDict()
        self.remote_te_port: dict[str | None, dict[int, int]] = SizedDict()
        self.remote_sockets_lock = threading.Lock()
        self.remote_sockets: dict[str, deque[zmq.Socket]] = defaultdict(deque)  # type: ignore
        # ZMQ contexts created by _get_remote_socket(); see _close_remote_sockets().
        self.remote_socket_contexts: dict[Any, Any] = {}
        self.remote_poller = zmq.Poller()  # type: ignore
        self.timeout = 1.0  # seconds
        self.k_buffer: torch.Tensor | None = None
        self.v_buffer: torch.Tensor | None = None
        self.virtual_request: set[str] = set()
        # Only the legacy get_finished() API reports single-group block errors.
        # The V1 facade uses request-level failures from get_transfer_results().
        self._invalid_block_ids: set[int] = set()
        self._recving_metadata: dict[str, ReqMeta] = {}
        self._pending_generation_results: dict[str, bool] = {}
        self._metaserver_no_dispatch_failures: set[str] = set()

    def _rollback_registered_memory(self) -> None:
        """Release the native memory registrations made by this startup.

        Idempotent and best effort: the engine buffers registered by
        ``create_kv_buffer`` are unregistered in reverse order, then the
        process-wide transfer engine registration is released only if this
        startup made it. Normal shutdown does not unregister.
        """
        if not self._can_rollback_registration():
            return
        engine_buffers = list(getattr(self, "_registered_engine_buffers", None) or [])
        for ptr in reversed(engine_buffers):
            try:
                ret_value = self.engine.unregister_memory(ptr)
                if ret_value != 0:
                    logger.warning(
                        "Mooncake engine buffer unregistration failed on rollback. ptr=%s. ret_value=%s. ",
                        ptr,
                        ret_value,
                    )
                else:
                    self._registered_engine_buffers.remove(ptr)
            except Exception as error:
                logger.warning(
                    "Failed to unregister mooncake engine buffer on rollback. ptr=%s. error=%s. ",
                    ptr,
                    error,
                )
        if not getattr(self, "_registered_kv_buffers", []):
            return
        try:
            self._registered_kv_buffers = global_te.release_buffers(self._registered_kv_buffers)
        except Exception as error:
            logger.warning(
                "Failed to roll back mooncake KV cache registration. engine_id=%s. error=%s. ",
                getattr(self, "engine_id", None),
                error,
            )

    def _init_layerwise_reuse_state(self) -> None:
        """Thin delegate to the layerwise step controller."""
        controller = self._new_layerwise_step_controller()
        controller.init_reuse_state()
        self.layer_storage_slots = controller.layer_storage_slots
        self.storage_send_done_events = controller.storage_send_done_events
        self._layerwise_step_controller = None

    def _mark_layer_reuse_pending(self, layer_idx: int) -> None:
        if layer_idx not in self.layer_storage_slots:
            raise RuntimeError(f"Mooncake layerwise reuse mapping is missing layer {layer_idx}")
        if layer_idx in self._pending_reuse_layers:
            return
        self._pending_reuse_layers.add(layer_idx)
        for slot_id in self.layer_storage_slots[layer_idx]:
            self._storage_send_errors.pop(slot_id, None)
            self.storage_send_done_events[slot_id].clear()

    def _complete_layer_reuse(self, layer_idx: int, error: str | None) -> None:
        if layer_idx not in self._pending_reuse_layers:
            return
        self._pending_reuse_layers.remove(layer_idx)
        for slot_id in self.layer_storage_slots[layer_idx]:
            if error is not None:
                self._storage_send_errors[slot_id] = error
            self.storage_send_done_events[slot_id].set()

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        send_thread = self.kv_send_layer_thread
        if send_thread is None:
            return
        if layer_idx not in self.layer_storage_slots:
            raise RuntimeError(f"Mooncake layerwise reuse mapping is missing layer {layer_idx}")
        for slot_id in self.layer_storage_slots[layer_idx]:
            event = self.storage_send_done_events[slot_id]
            while not event.wait(timeout=LAYERWISE_REUSE_WAIT_LOG_INTERVAL_SECONDS):
                if self._shutdown_started or not send_thread.is_alive():
                    raise RuntimeError("Mooncake send thread stopped while waiting for layerwise buffer reuse")
                logger.info("Waiting for Mooncake transfer to release physical KV slot %d", slot_id)
            error = self._storage_send_errors.get(slot_id)
            if error is not None:
                raise RuntimeError(f"Mooncake failed to transfer physical KV slot {slot_id}: {error}")

    def create_kv_buffer(self, first_kv_cache_tuple):
        alignment = 2 * 1024 * 1024
        first_k_cache = first_kv_cache_tuple[0]
        first_v_cache = first_kv_cache_tuple[1]
        if self.pd_head_ratio > 1 or self.enable_kv_quant or self.enable_c8_quant:
            if self.enable_kv_quant:
                k_dtype = torch.int8
                v_dtype = first_v_cache.dtype
            elif self.enable_c8_quant:
                k_dtype = torch.int8
                v_dtype = torch.int8
            else:
                k_dtype = first_k_cache.dtype
                v_dtype = first_v_cache.dtype
            self.k_buffer = torch.zeros(first_k_cache.numel() + alignment, dtype=k_dtype, device=first_k_cache.device)
            self.k_buffer = align_memory(self.k_buffer, alignment)[: first_k_cache.numel()].view(
                -1, first_k_cache.shape[-1]
            )
            self.v_buffer = torch.zeros(first_v_cache.numel() + alignment, dtype=v_dtype, device=first_k_cache.device)
            self.v_buffer = align_memory(self.v_buffer, alignment)[: first_v_cache.numel()].view(
                -1, first_v_cache.shape[-1]
            )
        for tensor in (self.k_buffer, self.v_buffer):
            assert tensor is not None
            assert tensor.data_ptr() % alignment == 0, "The address of the registered kv cache should be aligned to 2M"
            ret_value = self.engine.register_memory(tensor.data_ptr(), tensor.numel() * tensor.element_size())
            logger.info("Register memory buffer for transfer, buffer size:%s", tensor.numel() * tensor.element_size())
            if ret_value != 0:
                raise RuntimeError("Mooncake memory registration failed. ")
            # Registered by this startup; _rollback_registered_memory() undoes it
            # if a later step fails.
            self._registered_engine_buffers.append(tensor.data_ptr())

    def _register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        layer2group_ids: dict[str, int] = {}
        kv_cache_groups = self.kv_cache_config.kv_cache_groups
        for i, kv_cache_group_spec in enumerate(kv_cache_groups):
            for layer_name in kv_cache_group_spec.layer_names:
                layer2group_ids[layer_name] = i

        use_mamba, use_attn = False, False
        conv_total_padding_size = 0
        for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:
            for layer_name in get_kv_cache_tensor_layers(kv_cache_tensor):
                layer_kv_cache_spec = self.kv_cache_specs[layer2group_ids[layer_name]]
                if isinstance(layer_kv_cache_spec, MambaSpec):
                    use_mamba = True
                    conv_shape, conv_dtype = layer_kv_cache_spec.shapes[0], layer_kv_cache_spec.dtypes[0]
                    conv_total_padding_size = (
                        self.kv_cache_config.num_blocks * math.prod(conv_shape) * get_dtype_size(conv_dtype)
                    )
                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    use_attn = True
            if use_mamba and use_attn:
                self.use_attn_mamba_hybrid = True
                break

        kv_buffer = None
        group_block_size_scales: dict[int, int] = {}
        for layer_name, kv_cache_tuple in kv_caches.items():
            if isinstance(kv_cache_tuple, (list, tuple)) is False:
                kv_cache_tuple = [kv_cache_tuple]
            layer_kv_group_id = layer2group_ids[layer_name]
            layer_kv_cache_spec = get_group_layout(kv_cache_groups[layer_kv_group_id])
            if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[layer_name]
            # Read the layout flags directly: some Ascend versions expose the
            # cache spec flags without the corresponding utils helpers.
            is_mla = isinstance(layer_kv_cache_spec, MLAAttentionSpec)
            sparse_sfa_c8 = is_mla and bool(getattr(layer_kv_cache_spec, "cache_sparse_sfa_c8", False))
            sparse_sfa_turboquant = is_mla and bool(getattr(layer_kv_cache_spec, "cache_sparse_sfa_turboquant", False))
            if sparse_sfa_turboquant:
                raise NotImplementedError(
                    "Mooncake layerwise connector does not support packed SFA main KV caches other than C8."
                )
            if sparse_sfa_c8:
                # Attention already packs quantized NoPE, BF16 RoPE and scales
                # into one byte tensor on both P and D. Transfer it unchanged.
                if len(kv_cache_tuple) != 1 or not kv_cache_tuple[0].is_contiguous():
                    raise NotImplementedError("SFA C8 layerwise transfer requires one contiguous packed cache tensor.")
                self.sparse_sfa_c8_layers.add(layer_name)
            if (
                not sparse_sfa_c8
                and "indexer" not in layer_name.lower()
                and (
                    (
                        self.pd_head_ratio > 1
                        and (isinstance(layer_kv_cache_spec, (FullAttentionSpec, SlidingWindowSpec)))
                    )
                    or self.enable_kv_quant
                    or self.enable_c8_quant
                )
            ):
                self.attn_resharding_group_idx.add(layer_kv_group_id)
                if kv_buffer is None:
                    kv_buffer = kv_cache_tuple
            single_layer_meta = LayerMetadata([], [], [], [])
            for single_kv_cache in kv_cache_tuple:
                block_start_rank = 1
                num_blocks = self.kv_cache_config.num_blocks
                tensor_num_blocks = single_kv_cache.shape[0]
                assert tensor_num_blocks % num_blocks == 0, (
                    "The external block size must be an integer multiple of the kernel block size."
                )
                block_size_scale = tensor_num_blocks // num_blocks
                group_block_size_scale = group_block_size_scales.setdefault(
                    layer_kv_group_id,
                    block_size_scale,
                )
                if group_block_size_scale != block_size_scale:
                    raise NotImplementedError(
                        "Mooncake layerwise connector does not support KV cache components "
                        "with different block size scales in one group, including DCP replicated indexer cache."
                    )
                block_shape = single_kv_cache.shape[block_start_rank:]
                single_layer_meta.tensor_group_idx.append(layer_kv_group_id)
                single_layer_meta.kv_caches_base_addr.append(single_kv_cache.data_ptr())
                single_layer_meta.block_len.append(single_kv_cache.element_size() * math.prod(block_shape))
                single_layer_meta.block_stride.append(single_kv_cache.stride(0) * single_kv_cache.element_size())
                single_layer_meta.block_size_scale.append(block_size_scale)
                self.kernel_block_size_scale[layer2group_ids[layer_name]] = block_size_scale
                logger.info("layer: %s, num_blocks: %s, block_shape: %s", layer_name, num_blocks, block_shape)
            self.layer_metadata[layer_name] = single_layer_meta

        if self.use_attn_mamba_hybrid:
            ptrs = []
            lengths = []
            for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:
                tensor_addrs = []
                for layer_name in get_kv_cache_tensor_layers(kv_cache_tensor):
                    tensor_addrs.extend(self.layer_metadata[layer_name].kv_caches_base_addr)
                    if "mtp" in layer_name:
                        tensor_addrs.append(min(tensor_addrs) - conv_total_padding_size)
                assert min(tensor_addrs) % (2 * 1024 * 1024) == 0, "Tensor start addr is not align with 2M."
                ptrs.append(min(tensor_addrs))
                lengths.append(kv_cache_tensor.size)
            register_regions = RegisterRegions(ptrs=ptrs, lengths=lengths)
        else:
            # For normal attention / sparse-c8 KV cache, register merged memory
            # ranges while keeping layer metadata at logical tensor addresses.
            register_regions = collect_storage_merged_register_regions(kv_caches)

        validate_register_region_count(register_regions)
        self._claim_kv_buffer_registration(register_regions)
        if kv_buffer is not None:
            self.create_kv_buffer(kv_buffer)

        model_type = self.vllm_config.model_config.hf_text_config.model_type
        num_attn_module = 2 if model_type in ("longcat_flash", "longcat_flash_ngram") else 1
        mtp_layer_name = ""
        for layer_name in kv_caches:
            if "mtp" in layer_name:
                mtp_layer_name = layer_name
                continue
            layer_idx = extract_layer_index(layer_name, num_attn_module)
            self.index_to_name[layer_idx].append(layer_name)
        for layer_names in self.index_to_name.values():
            layer_names.sort(key=lambda name: "indexer" in name.lower())
            primary_group_idx = self.layer_metadata[layer_names[0]].tensor_group_idx[0]
            assert all(self.layer_metadata[name].tensor_group_idx[0] == primary_group_idx for name in layer_names), (
                f"Mooncake layerwise merged components must share one KV cache group. layer_names={layer_names}"
            )
        if mtp_layer_name != "":
            self.index_to_name[max(self.index_to_name.keys()) + 1].append(mtp_layer_name)
        if self.index_to_name:
            self.total_layers = max(self.total_layers, max(self.index_to_name) + 1)

        self._init_layerwise_reuse_state()

        # After KV Caches registered, start the sending or receiving thread.
        metadata = MooncakeAgentMetadata(
            te_rpc_port=self.te_rpc_port,
            layer_metadata=self.layer_metadata,
        )
        if self.vllm_config.kv_transfer_config.is_kv_producer:
            ready_event = threading.Event()
            self.kv_send_layer_thread = KVCacheSendingLayerThread(
                engine=self.engine,
                vllm_config=self.vllm_config,
                kv_cache_config=self.kv_cache_config,
                kv_cache_specs=self.kv_cache_specs,
                attn_resharding_group_idx=self.attn_resharding_group_idx,
                total_layers=self.total_layers,
                ready_event=ready_event,
                tp_size=self.tp_size,
                tp_rank=self.tp_rank,
                pd_head_ratio=self.pd_head_ratio,
                num_head_replica=self.num_head_replica,
                layer_metadata=self.layer_metadata,
                use_mla=self.use_mla,
                use_attn_mamba_hybrid=self.use_attn_mamba_hybrid,
                k_buffer=self.k_buffer,
                v_buffer=self.v_buffer,
                enable_kv_quant=self.enable_kv_quant,
                enable_c8_quant=self.enable_c8_quant,
                resharding_stream=self.resharding_stream,
                callback_func=self.send_done_send_signal,
                reuse_completion_callback=self._complete_layer_reuse,
            )
            self._start_transfer_thread(self.kv_send_layer_thread)
            self._wait_until_ready(self.kv_send_layer_thread, ready_event)

        if self.vllm_config.kv_transfer_config.is_kv_consumer:
            ready_event = threading.Event()
            self.kv_recv_layer_thread = KVCacheRecvingLayerThread(
                self.tp_rank,
                self.side_channel_port,
                self.tp_size,
                self.pd_head_ratio,
                self.engine_id,
                metadata,
                ready_event,
            )
            self._start_transfer_thread(self.kv_recv_layer_thread)
            self._wait_until_ready(self.kv_recv_layer_thread, ready_event)

    def get_finished(self, finished_req_ids: set[str] | None = None) -> tuple[set[str], set[str]]:
        """Keep the legacy completion tuple and single-group block errors."""
        results = self._collect_transfer_results(finished_req_ids, legacy_block_errors=True)
        return results.finished_sending, results.finished_recving

    def wait_for_save(self) -> None:
        """Finish this step's source reads before its KV blocks can be reused.

        Layer sends still overlap forward computation. Only the final runner
        hook waits, including the draft forward when finalization is deferred.
        """
        self._raise_if_transfer_failed()
        send_thread = self.kv_send_layer_thread
        if send_thread is None:
            return
        send_queue = send_thread.send_queue
        with send_queue.all_tasks_done:
            while True:
                self._raise_if_transfer_failed()
                send_thread.raise_if_stopped()
                if self._shutdown_started:
                    raise RuntimeError("Mooncake send thread stopped before all saves finished")
                if not send_queue.unfinished_tasks:
                    return
                # Queue.join has no timeout: a fatal callback or shutdown drop
                # must wake this wait through the periodic health check.
                send_queue.all_tasks_done.wait(timeout=THREAD_STOP_POLL_SECONDS)

    def get_transfer_results(self, finished_req_ids: set[str] | None = None) -> KVConnectorTransferResults:
        """Return completed receives and request-level failures in one snapshot."""
        return self._collect_transfer_results(finished_req_ids)

    @cached_property
    def _request_by_generation(self) -> dict[str, str]:
        """Active D transfers, separate from legacy external request IDs."""
        return {}

    def _resolve_receive_results(self, done_wire_ids, failed_wire_ids) -> tuple[set[str], set[str]]:
        # Compatibility callers may construct the legacy worker without its
        # device-dependent initializer.
        if not hasattr(self, "_pending_generation_results"):
            self._pending_generation_results = {}
        done: set[str] = set()
        failed: set[str] = set()
        for wire_id in done_wire_ids | failed_wire_ids:
            is_failed = wire_id in failed_wire_ids
            if isinstance(wire_id, tuple):
                # An explicit generation never falls back to an external ID,
                # even if the strings happen to be identical.
                generation = wire_id[1]
                req_id = self._request_by_generation.get(generation)
                if req_id is not None:
                    was_failed = self._pending_generation_results.pop(generation, False)
                    done.add(req_id)
                    if is_failed or was_failed:
                        failed.add(req_id)
                else:
                    if (
                        generation not in self._pending_generation_results
                        and len(self._pending_generation_results) >= MAX_PENDING_GENERATION_RESULTS
                    ):
                        raise RuntimeError(
                            "Mooncake layerwise has too many completion generations awaiting scheduler metadata; "
                            "refusing to discard a completion and leave a request waiting forever"
                        )
                    self._pending_generation_results[generation] = (
                        self._pending_generation_results.get(generation, False) or is_failed
                    )
            elif wire_id in self.request_map:
                req_id = self.request_map[wire_id]
                done.add(req_id)
                if is_failed:
                    failed.add(req_id)
        if self._pending_generation_results:
            for generation in self._pending_generation_results.keys() & self._request_by_generation.keys():
                req_id = self._request_by_generation[generation]
                done.add(req_id)
                if self._pending_generation_results.pop(generation):
                    failed.add(req_id)
        return done, failed

    def _collect_transfer_results(
        self, finished_req_ids: set[str] | None, *, legacy_block_errors: bool = False
    ) -> KVConnectorTransferResults:
        self._raise_if_transfer_failed()
        if finished_req_ids and self.kv_send_layer_thread is not None:
            # post_forward receives the *previous* step's finished IDs.
            # A new generation may already have failed in this forward.
            current = getattr(self, "_layerwise_step_metadata", None)
            retired = finished_req_ids.difference(current.requests) if current is not None else finished_req_ids
            self.kv_send_layer_thread.retire_finished_requests(retired)
        done_recving, failed_recving = (
            self.kv_recv_layer_thread.get_and_clear_transfer_results(  # type: ignore[union-attr]
            )
            if self.vllm_config.kv_transfer_config.is_kv_consumer
            else (set(), set())
        )
        done_recving, failed_recving = self._resolve_receive_results(done_recving, failed_recving)
        done_recving.update(self.virtual_request)
        self.virtual_request = set()

        no_dispatch_failures: set[str] = getattr(self, "_metaserver_no_dispatch_failures", set())
        failed_recving.update(no_dispatch_failures)
        no_dispatch_failures.clear()
        if legacy_block_errors and self.num_kv_cache_groups == 1:
            for req_id in failed_recving:
                if meta := self._recving_metadata.get(req_id):
                    self._invalid_block_ids.update(meta.local_block_ids[0])
        # Failed transfers must also finish the scheduler's async wait. Keep
        # their request IDs separate: block IDs can overlap across KV groups.
        done_recving.update(failed_recving)
        for req_id in done_recving:
            org_req_id = get_external_request_id(req_id)
            if self.request_map.get(org_req_id) == req_id:
                self.request_map.pop(org_req_id)
            if meta := self._recving_metadata.pop(req_id, None):
                generation = getattr(meta, "remote_request_id", None) or req_id
                self._request_by_generation.pop(generation, None)
                self._pending_generation_results.pop(generation, None)
        if len(done_recving) > 0:
            logger.info(
                "Number of completed KV cache recv requests: %s, receive requests: %s", len(done_recving), done_recving
            )
        return KVConnectorTransferResults(
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return and clear single-group errors from legacy get_finished calls."""
        result = self._invalid_block_ids
        self._invalid_block_ids = set()
        return result

    # {(ip, port)]: {local_block_ids: [], remote_block_ids: {}}}
    def _get_kv_split_metadata(
        self, req_meta: ReqMeta, req_idx: int, req_id: str, group_idx: int, *, completion_only: bool = False
    ):
        remote_pcp_size = req_meta.remote_pcp_size
        remote_dcp_size = req_meta.remote_dcp_size
        remote_tp_size = req_meta.remote_tp_size
        remote_host, remote_port = req_meta.remote_host, req_meta.remote_port
        if remote_host is None or remote_port is None:
            raise ValueError("Missing layerwise decoder endpoint")
        if remote_tp_size is None or remote_pcp_size is None or remote_dcp_size is None:
            raise ValueError("Missing layerwise decoder parallel sizes")
        remote_hosts = [remote_host]
        local_transed_tokens = max(req_meta.remote_cache_tokens, req_meta.local_transed_tokens)
        # local_transed_tokens tokens that have already been transmitted on the local side
        local_computed_tokens = req_meta.local_computed_tokens
        prompt_len = req_meta.prompt_len
        p_tp_size, p_tp_rank = self.tp_size, self.tp_rank
        p_pcp_size, p_pcp_rank = self.pcp_size, self.pcp_rank
        if self.pcp_size > 1 and self.dcp_size > 1:
            # DCP already spans PCP or all TP x PCP ranks. Flatten the
            # workers once and use the runtime DCP rank within each group,
            # since vLLM versions differ in their group member ordering.
            p_tp_size = self.tp_size * self.pcp_size
            group = (self.tp_rank * self.pcp_size + self.pcp_rank) // self.dcp_size
            p_tp_rank = group * self.dcp_size + self.dcp_rank
            p_pcp_size, p_pcp_rank = 1, 0
        p_parallel_info = parallel_info(
            tp_size=p_tp_size,
            pcp_size=p_pcp_size,
            dcp_size=self.dcp_size,
            pd_head_ratio=self.pd_head_ratio,
            use_mla=self.use_mla,
        )
        d_parallel_info = parallel_info(
            tp_size=remote_tp_size,
            pcp_size=remote_pcp_size,
            dcp_size=remote_dcp_size,
            pd_head_ratio=self.pd_head_ratio,
            use_mla=self.use_mla,
        )
        # Completion is global. A CP rank can exhaust its own blocks before
        # the final chunk, when the Mamba state is still unavailable.
        if local_computed_tokens >= prompt_len:
            req_meta.chunk_finish = True
        if req_meta.chunk_finish:
            to_trans_idx = math.ceil(prompt_len / self.block_size[group_idx])
        else:
            to_trans_idx = math.floor(local_computed_tokens / self.block_size[group_idx])
        transed_idx = to_trans_idx if completion_only else math.floor(local_transed_tokens / self.block_size[group_idx])

        p_cp_group = get_cp_group(p_tp_size, self.total_num_kv_heads, self.dcp_size)
        d_cp_group = get_cp_group(remote_tp_size, self.total_num_kv_heads, remote_dcp_size)
        logger.debug("Compute cp group for P&D req_id=%r p_cp_group=%r d_cp_group=%r", req_id, p_cp_group, d_cp_group)

        # A request can move within its batch between chunks. Keep one
        # replica for its lifetime so earlier failures reach the same D rank.
        cp_ratio = len(p_cp_group) // len(d_cp_group)
        assert cp_ratio >= 1, "Layerwise P needs at least as many KV replicas as D"
        replica = string_to_int64_hash(req_id) % cp_ratio if cp_ratio > 1 else 0
        p_head_group_rank = p_tp_rank // self.dcp_size
        for index, selected_d_cp_group in enumerate(d_cp_group):
            selected_p_cp_group = p_cp_group[index * cp_ratio + replica]
            if p_head_group_rank in selected_p_cp_group:
                break
        else:
            return {}

        logger.debug(
            "MooncakeLayerwiseConnector _get_kv_split_metadata req_id=%r "
            "P-side selected head_group cp group: %s, D-side selected head_group cp group: %s",
            req_id,
            selected_p_cp_group,
            selected_d_cp_group,
        )

        context_parallel_parameters_check(
            remote_pcp_size, remote_dcp_size, p_parallel_info, d_parallel_info, self.total_num_kv_heads
        )
        p_rank_block_mapping, d_block_rank_mapping, pd_head_mapping, d_trans_count_mapping = (
            get_local_remote_block_port_mappings(
                to_trans_idx,
                p_parallel_info,
                d_parallel_info,
                remote_hosts,
                remote_port,
                selected_p_cp_group,
                selected_d_cp_group,
                prompt_len,
                self.block_size[group_idx],
                req_meta,
                self.total_num_kv_heads,
                req_id,
                complete_cp_group=(
                    self.pcp_size * self.dcp_size > 1
                    and any(
                        size != self.block_size[group_idx] and not isinstance(spec, MambaSpec)
                        for size, spec in zip(self.block_size, self.kv_cache_specs, strict=True)
                    )
                ),
            )
        )
        # SWA block zero is the shared null page. After alignment it
        # occupies a full range of P-sized sub-blocks at the start.
        first_data_block = 0
        if isinstance(self.kv_cache_specs[group_idx], SlidingWindowSpec):
            first_data_block = req_meta.remote_block_size[group_idx] // self.block_size[group_idx]
        return get_transfer_mappings(
            p_rank_block_mapping,
            d_block_rank_mapping,
            pd_head_mapping,
            d_trans_count_mapping,
            req_meta,
            group_idx,
            p_parallel_info,
            req_id,
            transed_idx,
            to_trans_idx,
            p_tp_rank,
            p_pcp_rank,
            self.dcp_rank,
            first_data_block=first_data_block,
        )

    def _get_kv_split_metadata_for_mamba(
        self, req_meta: ReqMeta, req_idx: int, req_id: str, group_idx: int, *, completion_only: bool = False
    ):
        remote_tp_size = req_meta.remote_tp_size
        remote_host = req_meta.remote_host
        if remote_host is None or req_meta.remote_port is None or remote_tp_size is None:
            raise ValueError("Missing Mamba decoder endpoint or TP size")
        assert self.tp_size >= remote_tp_size, "Mamba prefill TP size must be at least the decode TP size."
        tp_ratio = self.tp_size // remote_tp_size
        remote_port = req_meta.remote_port + self.tp_rank // tp_ratio
        if not req_meta.chunk_finish:
            return {}
        if not completion_only:
            try:
                # In align mode both tables are indexed by token position.
                # P and D can reserve different numbers of speculative slots
                # after the last committed state. The prompt is already N - 1.
                aligned_indices = None
                mode = get_mamba_cache_mode(self.vllm_config.cache_config)
                if mode == "align" and req_meta.prompt_len and req_meta.remote_block_size:
                    last_token = req_meta.prompt_len - 1
                    aligned_indices = (
                        last_token // self.block_size[group_idx],
                        last_token // req_meta.remote_block_size[group_idx],
                    )
                req_meta.mamba_state_blocks[group_idx] = select_mamba_state_blocks(
                    req_meta.local_block_ids[group_idx],
                    req_meta.remote_block_ids[group_idx],
                    mamba_cache_mode=mode,
                    aligned_state_indices=aligned_indices,
                    num_speculative_tokens=(
                        self.vllm_config.speculative_config.num_speculative_tokens
                        if self.vllm_config.speculative_config is not None
                        else 0
                    ),
                    is_pull=False,
                )
            except Exception as error:
                # Preserve the route and completion count so the existing send
                # failure path can notify the peer instead of failing bind.
                req_meta.planning_error = req_meta.planning_error or str(error)
        return {
            (remote_host, remote_port): {
                "local_block_ids": req_meta.local_block_ids[group_idx],
                "remote_block_ids": req_meta.remote_block_ids[group_idx],
                "trans_count": tp_ratio * getattr(self, "pcp_size", 1),
            }
        }

    def _align_remote_block_ids(self, req_meta: ReqMeta):
        remote_block_size = req_meta.remote_block_size
        remote_block_ids = req_meta.remote_block_ids
        req_meta.remote_block_id_scale = list(self.kernel_block_size_scale)
        for i in range(self.num_kv_cache_groups):
            if isinstance(self.kv_cache_specs[i], MambaSpec):
                continue
            if remote_block_size[i] != self.block_size[i] and len(req_meta.remote_block_ids[i]) > 0:
                assert remote_block_size[i] > self.block_size[i] and remote_block_size[i] % self.block_size[i] == 0, (
                    "Remote block size must be divisible by local block size."
                )
                assert self.pcp_size == self.dcp_size == req_meta.remote_pcp_size == req_meta.remote_dcp_size == 1, (
                    "Context parallel does not support different P/D block size now."
                )
                pd_block_size_ratio = remote_block_size[i] // self.block_size[i]
                req_meta.remote_block_id_scale[i] *= pd_block_size_ratio
                remote_block_ids[i] = [
                    block_id * pd_block_size_ratio + j
                    for block_id in remote_block_ids[i]
                    for j in range(pd_block_size_ratio)
                ]

    def _get_kernel_block_ids(self, block_ids):
        for i in range(self.num_kv_cache_groups):
            if isinstance(self.kv_cache_specs[i], MambaSpec):
                continue
            if len(block_ids[i]) > 0:
                block_ids[i] = [
                    block_id * self.kernel_block_size_scale[i] + j
                    for block_id in block_ids[i]
                    for j in range(self.kernel_block_size_scale[i])
                ]
        return block_ids

    def start_load_kv(self, metadata: MooncakeLayerwiseConnectorMetadata):
        """Track D-side receives without resetting forward/MTP send state."""
        if self.vllm_config.kv_transfer_config.is_kv_consumer:
            plan = getattr(self, "_layerwise_step_plan", None)
            requests = plan.requests if plan is not None else metadata.requests
            for req_id, meta in requests.items():
                if meta.do_virtual:
                    self.virtual_request.add(req_id)
                    continue
                external_req_id = get_external_request_id(req_id)
                assert self.kv_recv_layer_thread is not None
                self.request_map[external_req_id] = req_id
                self._recving_metadata[req_id] = meta
                generation = getattr(meta, "remote_request_id", None) or req_id
                self._request_by_generation[generation] = req_id
            self._record_metaserver_errors(metadata)

    def _record_metaserver_errors(self, metadata: MooncakeLayerwiseConnectorMetadata) -> None:
        """Fail a pending receive only when the proxy could not have dispatched P."""
        for req_id, definitely_not_dispatched in metadata.metaserver_errors.items():
            # The proxy can wait for P until after the HTTP read deadline.
            # If dispatch is uncertain, keep the receive and let all senders'
            # terminal notifications determine when it ends and whether it failed.
            if not definitely_not_dispatched or req_id not in self._recving_metadata:
                continue
            if not hasattr(self, "_metaserver_no_dispatch_failures"):
                self._metaserver_no_dispatch_failures = set()
            self._metaserver_no_dispatch_failures.add(req_id)

    def _new_layerwise_step_controller(self) -> LayerwiseStepController:
        return LayerwiseStepController(
            vllm_config=self.vllm_config,
            kv_cache_specs=getattr(self, "kv_cache_specs", None),
            num_kv_cache_groups=getattr(self, "num_kv_cache_groups", 0),
            block_size=getattr(self, "block_size", None),
            kernel_block_size_scale=getattr(self, "kernel_block_size_scale", None),
            attn_resharding_group_idx=getattr(self, "attn_resharding_group_idx", None),
            total_layers=getattr(self, "total_layers", 0),
            index_to_name=getattr(self, "index_to_name", None),
            layer_metadata=getattr(self, "layer_metadata", None),
            sparse_sfa_c8_layers=getattr(self, "sparse_sfa_c8_layers", None),
            pd_head_ratio=getattr(self, "pd_head_ratio", None),
            enable_c8_quant=getattr(self, "enable_c8_quant", False),
            enable_kv_quant=getattr(self, "enable_kv_quant", False),
            k_buffer=getattr(self, "k_buffer", None),
            v_buffer=getattr(self, "v_buffer", None),
            kv_send_layer_thread=getattr(self, "kv_send_layer_thread", None),
            resharding_stream=getattr(self, "resharding_stream", None),
            current_layer=getattr(self, "current_layer", 0),
            cache_write_events=getattr(self, "_cache_write_events", None),
            layer_storage_slots=getattr(self, "layer_storage_slots", None),
            storage_send_done_events=getattr(self, "storage_send_done_events", None),
            pending_reuse_layers=getattr(self, "_pending_reuse_layers", None),
            storage_send_errors=getattr(self, "_storage_send_errors", None),
            align_remote_block_ids=self._align_remote_block_ids,
            get_kv_split_metadata=self._get_kv_split_metadata,
            get_kv_split_metadata_for_mamba=self._get_kv_split_metadata_for_mamba,
            get_kernel_block_ids=self._get_kernel_block_ids,
            update_decoder_info=self.update_decoder_info,
            get_nz_cache=self.get_nz_cache,
            mark_layer_reuse_pending=self._mark_layer_reuse_pending,
            complete_layer_reuse=self._complete_layer_reuse,
            send_task_factory=SendTask,
        )

    def _fail_cancelled_sends(self, cancelled: list[tuple[str, ReqMeta]]) -> None:
        """Reconstruct the final sender quorum even if no full block was sent."""
        self.wait_for_save()
        assert self.kv_send_layer_thread is not None
        self.kv_send_layer_thread.retire_finished_requests({req_id for req_id, _ in cancelled})
        # Hybrid models require every Mamba shard. Otherwise attention
        # groups share a final quorum, including any idle CP ranks.
        state_group = next((i for i, spec in enumerate(self.kv_cache_specs) if isinstance(spec, MambaSpec)), None)
        split = self._get_kv_split_metadata if state_group is None else self._get_kv_split_metadata_for_mamba
        for req_id, req in cancelled:
            routes = split(req, 0, req_id, state_group or 0, completion_only=True)
            for (host, port), route in routes.items():
                peer = replace(req, remote_host=host, remote_port=port, trans_count=[route["trans_count"]])
                self.send_done_send_signal(req_id, peer, 0, trans_flag=False)

    def prepare_layerwise_step(self, metadata: MooncakeLayerwiseConnectorMetadata) -> None:
        """Prepare layerwise hooks once, when metadata is bound before forward."""
        self._raise_if_transfer_failed()
        if metadata.cancelled_sends:
            self._fail_cancelled_sends(metadata.cancelled_sends)
        self._layerwise_step_controller = None
        self._layerwise_step_plan = None
        self._layerwise_step_metadata = None
        producer = bool(self.vllm_config.kv_transfer_config.is_kv_producer)
        if not producer or not metadata.requests:
            self.current_layer = 0
            self._cache_write_events = [None] * self.total_layers
            self._layerwise_step_plan = LayerwiseTransferPlan(
                producer=producer,
                requests=metadata.requests if not producer else {},
                aligned_remote_block_ids=[],
                send_task=metadata.send_task,
            )
            self._layerwise_step_metadata = metadata
            return
        controller = self._new_layerwise_step_controller()
        plan = controller.prepare(metadata)
        self.current_layer = controller.current_layer
        self._cache_write_events = controller._cache_write_events
        self._layerwise_step_plan = plan
        self._layerwise_step_controller = controller
        self._layerwise_step_metadata = metadata

    def on_kv_cache_written(self, layer_name: str) -> None:
        """Record the write on this forward's controller."""
        if not self.vllm_config.kv_transfer_config.is_kv_producer:
            return
        plan = getattr(self, "_layerwise_step_plan", None)
        if plan is not None and not plan.requests:
            return
        controller = getattr(self, "_layerwise_step_controller", None)
        if controller is None:
            # Legacy direct worker calls have no bind boundary to own a
            # controller. Preserve their worker-owned counter/event state.
            controller = self._new_layerwise_step_controller()
        controller.on_written(layer_name)
        self.current_layer = controller.current_layer

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: list[torch.Tensor],
        attn_metadata: "AttentionMetadata",
        connector_metadata: MooncakeLayerwiseConnectorMetadata,
        **kwargs,
    ) -> None:
        """MooncakeLayerwiseConnector does not save explicitly."""
        if not self.vllm_config.kv_transfer_config.is_kv_producer:
            return
        self._raise_if_transfer_failed()
        bound_metadata = getattr(self, "_layerwise_step_metadata", None)
        if bound_metadata is not None and bound_metadata is not connector_metadata:
            # A direct worker caller may supply new metadata without binding
            # it. Do not send the previous forward's planned requests.
            self._layerwise_step_plan = None
            self._layerwise_step_controller = None
            self._layerwise_step_metadata = None
        plan = getattr(self, "_layerwise_step_plan", None)
        if plan is None:
            if not connector_metadata.requests:
                return
            plan = self._compat_layerwise_plan(connector_metadata)
        if not plan.requests:
            return
        controller = getattr(self, "_layerwise_step_controller", None)
        if controller is None:
            controller = self._new_layerwise_step_controller()
        controller.save_layer(layer_name, kv_layer, attn_metadata, plan, **kwargs)
        self.current_layer = controller.current_layer

    def _compat_layerwise_plan(self, connector_metadata: MooncakeLayerwiseConnectorMetadata) -> LayerwiseTransferPlan:
        """Build a read-only plan for direct worker calls that skipped prepare."""
        send_task = connector_metadata.send_task
        return LayerwiseTransferPlan(
            producer=True,
            requests=copy.deepcopy(connector_metadata.requests),
            aligned_remote_block_ids=[],
            send_task_update=None,
            send_task=send_task,
        )

    # NOTE: Due to the FIA operator constraints, the expected kv cache is ND format, NZ shape,
    # while the npu_format_cast method only modifies the memory layout, we manually convert it to NZ shape here
    def get_nz_cache(self, cache_tensor: torch.Tensor, layer_group_idx: int):
        head_num, head_dim = cache_tensor.shape[-2], cache_tensor.shape[-1]
        cache_tensor = cache_tensor.view(-1, self.block_size[layer_group_idx], head_num * head_dim)
        cache_tensor = trans_nd_to_nz(cache_tensor)
        cache_tensor = cache_tensor.reshape(-1, head_num, head_dim)
        return cache_tensor

    def _get_remote_socket(self, remote_host: str, remote_handshake_port: int) -> zmq.Socket:  # type: ignore
        """Get a socket to the remote host."""
        remote_path = make_zmq_path("tcp", remote_host, remote_handshake_port)
        with self.remote_sockets_lock:
            if self._shutdown_started:
                raise RuntimeError(
                    "Mooncake layerwise worker is shutting down; refusing to create a new remote socket."
                )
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
            # recv() is gated by the shared remote_poller, which also wakes for
            # other peers' sockets; bound it so it can never block forever.
            sock.setsockopt(
                zmq.RCVTIMEO,  # type: ignore
                int(self.timeout * 1000),
            )
            self.remote_poller.register(sock, zmq.POLLIN)  # type: ignore
            self.remote_socket_contexts[sock] = ctx
            return sock

    def _close_remote_sockets(self) -> None:
        """Close the remote sockets and ZMQ contexts created by this worker.

        Release every tracked socket after the layer threads and foreground
        handshakes finish. The recv thread's ROUTER socket belongs to ``zmq_ctx``.
        """
        lock = getattr(self, "remote_sockets_lock", None)
        with lock if lock is not None else nullcontext():
            sockets = getattr(self, "remote_sockets", None)
            contexts = getattr(self, "remote_socket_contexts", None)
            if not sockets and not contexts:
                return
            self.remote_sockets = defaultdict(deque)
            self.remote_socket_contexts = {}

        # A checked-out socket can still own a context without being in the pool.
        tracked = contexts or {}
        owned = set(tracked)
        for queue in (sockets or {}).values():
            owned.update(queue)
        for sock in owned:
            self._release_remote_socket(sock, tracked.get(sock))

    def _discard_remote_socket(self, sock: Any) -> None:
        """Release a checked-out REQ socket after a failed metadata query."""
        if sock is None:
            return
        lock = getattr(self, "remote_sockets_lock", None)
        with lock if lock is not None else nullcontext():
            contexts = getattr(self, "remote_socket_contexts", None)
            ctx = contexts.pop(sock, None) if contexts is not None else None
        self._release_remote_socket(sock, ctx)

    def _release_remote_socket(self, sock: Any, ctx: Any) -> None:
        """Release detached resources outside the pool lock, even if one step fails."""
        poller = getattr(self, "remote_poller", None)
        if poller is not None:
            try:
                poller.unregister(sock)
            except Exception as error:
                logger.warning("Failed to unregister layerwise remote socket. error=%s. ", error)
        try:
            sock.close(linger=0)
        except Exception as error:
            logger.warning("Failed to close layerwise remote socket. error=%s. ", error)
        if ctx is not None:
            try:
                ctx.destroy(linger=0)
            except Exception as error:
                logger.warning("Failed to destroy layerwise remote socket context. error=%s. ", error)

    def update_decoder_info(self, req_id, req_meta: ReqMeta):
        if self._shutdown_started:
            raise RuntimeError("Mooncake layerwise worker is shutting down")
        if req_meta.remote_host is None or req_meta.remote_port is None:
            raise ValueError("Missing layerwise decoder endpoint")
        if (
            req_meta.remote_engine_id not in self.remote_layer_metadata
            or req_meta.remote_port not in self.remote_layer_metadata[req_meta.remote_engine_id]
        ):
            # Only cache misses perform foreground I/O. Count these under
            # the shutdown lock, but never hold it while polling or writing.
            with self._shutdown_lock:
                if self._shutdown_started:
                    raise RuntimeError("Mooncake layerwise worker is shutting down")
                self._active_handshakes += 1
            try:
                self._query_decoder_info(req_id, req_meta.remote_engine_id, req_meta.remote_host, req_meta.remote_port)
            finally:
                with self._shutdown_lock:
                    self._active_handshakes -= 1
                    finish_shutdown = self._shutdown_started and not self._active_handshakes
                if finish_shutdown:
                    self.shutdown()
        req_meta.remote_te_rpc_port = self.remote_te_port[req_meta.remote_engine_id][req_meta.remote_port]
        req_meta.remote_layer_metadata = self.remote_layer_metadata[req_meta.remote_engine_id][req_meta.remote_port]
        return req_meta

    def _query_decoder_info(
        self, req_id: str, remote_engine_id: str | None, remote_host: str, remote_port: int
    ) -> None:
        sock: Any = None
        try:
            encoded_data = self.encoder.encode((GET_META_MSG, req_id))
            sock = self._get_remote_socket(remote_host, remote_port)
            path = f"{remote_host}:{remote_port}"
            ensure_zmq_send(sock, encoded_data, path)
            metadata_bytes = ensure_zmq_recv_with_poller(sock, self.remote_poller, path)
            agent_meta: MooncakeAgentMetadata = self.decoder.decode(metadata_bytes)
        except Exception as e:
            logger.error(
                "Query to port and kv base addr for request fail. req_id=%s, source=%s:%s, error=%s. ",
                req_id,
                remote_host,
                remote_port,
                e,
            )
            self._discard_remote_socket(sock)
            raise e
        assert remote_engine_id != self.engine_id, (
            f"Conflict engine id {remote_engine_id} with local engine id {self.local_engine_id}."
        )
        self.remote_layer_metadata[remote_engine_id][remote_port] = agent_meta.layer_metadata
        self.remote_te_port[remote_engine_id][remote_port] = agent_meta.te_rpc_port
        logger.debug(
            "Query to port and kv base addr for request %s from %s:%s success "
            "agent_meta.layer_metadata=%r agent_meta.te_rpc_port=%r",
            req_id,
            remote_host,
            remote_port,
            agent_meta.layer_metadata,
            agent_meta.te_rpc_port,
        )
        if self.pd_head_ratio > 1:
            # for tp inequal, pre-create link to prevent alltoall out of memory
            session_id = f"{remote_host}:{agent_meta.te_rpc_port}"
            first_layer_name = next(iter(self.layer_metadata.keys()))
            ret = self.engine.batch_transfer_sync_write(
                session_id,
                [self.layer_metadata[first_layer_name].kv_caches_base_addr[0]],
                [agent_meta.layer_metadata[first_layer_name].kv_caches_base_addr[0]],
                [128],
            )
            if ret < 0:
                logger.error("Mooncake transfer failed to create link. session_id=%s, ret=%d. ", session_id, ret)

    def send_done_send_signal(self, req_id, req_meta, group_idx, trans_flag: bool = True):
        external_req_id = req_meta.remote_external_request_id or get_external_request_id(req_id)
        send_msg_type = DONE_SENDING_MSG if trans_flag else FAILED_SENDING_MSG
        logger.info(
            "Sending transmitting signal %s for request %s to %s:%d",
            send_msg_type,
            external_req_id,
            req_meta.remote_host,
            req_meta.remote_port,
        )
        try:
            path = make_zmq_path("tcp", req_meta.remote_host, req_meta.remote_port)
            msg_encoder = msgspec.msgpack.Encoder()
            side_channel_path = f"{self.side_channel_host}:{self.handshake_port}"
            notification: tuple[bytes | str | int, ...] = (
                send_msg_type,
                external_req_id,
                req_meta.trans_count[group_idx],
                side_channel_path,
            )
            if req_meta.remote_request_id is not None:
                notification += (req_meta.remote_request_id,)
            encoded_data = msg_encoder.encode(notification)
            max_retries = 3
            for attempt in range(1, max_retries + 1):
                try:
                    with zmq_ctx(zmq.REQ, path) as sock:  # type: ignore
                        sock.setsockopt(zmq.SNDTIMEO, int(self.timeout * 1000))  # type: ignore[attr-defined]
                        ensure_zmq_send(sock, encoded_data, f"{req_meta.remote_host}:{req_meta.remote_port}")
                        if not sock.poll(int(self.timeout * 1000), zmq.POLLIN):  # type: ignore[attr-defined]
                            raise TimeoutError(
                                f"Timed out waiting for ACK from {req_meta.remote_host}:{req_meta.remote_port}"
                            )
                        ack = sock.recv()
                        if ack != b"ACK":
                            raise ValueError(f"Unexpected ACK response: {ack}")
                        return
                except Exception as e:
                    if attempt < max_retries:
                        logger.warning(
                            "Failed to send done sending signal. "
                            "request_id=%s, destination=%s:%d, attempt=%d/%d, error=%s. ",
                            external_req_id,
                            req_meta.remote_host,
                            req_meta.remote_port,
                            attempt,
                            max_retries,
                            e,
                        )
                        time.sleep(0.1)
                    else:
                        raise RuntimeError(f"Failed to receive ACK after {max_retries} attempts: {e}") from e
        except Exception as e:
            logger.error(
                "Sending signal fail. signal_type=%s, request_id=%s, destination=%s:%s, error=%s. ",
                send_msg_type,
                external_req_id,
                req_meta.remote_host,
                req_meta.remote_port,
                e,
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass


if TYPE_CHECKING:
    from vllm.v1.attention.backend import AttentionMetadata  # type: ignore
