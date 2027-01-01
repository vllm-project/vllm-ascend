# SPDX-License-Identifier: Apache-2.0
"""Pull (non-layerwise) mooncake V1 worker.

Owns cache registration, transfer queues, and peer resources. Shared startup
readiness and shutdown handling live in mooncake_v1/base/worker.py.
"""

import copy
import logging
import math
import os
import random
import threading
from collections import OrderedDict
from dataclasses import fields, is_dataclass
from typing import Any

import msgspec
import torch
from vllm.config import VllmConfig
from vllm.distributed import get_dcp_group, get_pcp_group
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.parallel_state import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tp_group,
)
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.network_utils import get_ip
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.core.kv_cache_interface import (
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import get_group_distinct_specs, string_to_int64_hash
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base.worker import (
    MooncakeConnectorWorkerBase,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.block_selection import (
    expand_block_ids,
    is_dcp_replicated_attention_group,
    transfer_groups_need_independent_block_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.constants import (
    SHUTDOWN_JOIN_TIMEOUT_SECONDS,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.endpoints import (
    pull_base_port,
    pull_handshake_port,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    PullAgentMetadata,
    RemotePortInfo,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import transfer_plan
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.metadata import (
    GroupPull,
    MooncakeConnectorMetadata,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.reformat import group_skip_kv_reformat
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads import (
    KVCacheRecvingThread,
    KVCacheSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.transfer_plan import plan_mamba_group_pulls
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te
from vllm_ascend.distributed.kv_transfer.utils.utils import (
    RegisterRegions,
    collect_storage_merged_register_regions,
    get_transfer_timeout_value,
    inject_qos,
    tensor_storage_key,
    validate_register_region_count,
)
from vllm_ascend.utils import (
    enable_sfa_dcp_replicated_indexer,
    get_kv_cache_tensor_layers,
    get_mamba_cache_mode,
    model_uses_sfa_sparse,
)

MooncakeAgentMetadata = PullAgentMetadata

KV_CACHE_BUFFER_ALIGNMENT = 2 * 1024 * 1024

# The three block/port tables are ordered by shard. Pulls also follow the port order within each shard.
_PullPlan = tuple[list[list[int]], list[BlockIds], list[BlockIds], list[list[list[GroupPull]]]]


class MooncakeConnectorWorker(MooncakeConnectorWorkerBase):
    _recv_executor_shutdown: tuple[threading.Thread, list[BaseException]] | None = None
    _thread_label = "Mooncake"
    _shutdown_log_name = "MooncakeConnectorWorker"
    _ready_thread_failed_message = "KV Cache sending/receiving thread failed to start."
    _ready_timeout_message = "Timeout waiting for KV Cache thread to be ready."

    def _transfer_threads(self):
        return (self.kv_recv_thread, self.kv_send_thread)

    def _close_shutdown_resources(self) -> bool:
        if self.kv_recv_thread is not None:
            try:
                if isinstance(self.kv_recv_thread, threading.Thread) and self.kv_recv_thread.ident is None:
                    # No submissions are possible before the receiver starts.
                    # Thread creation itself may be the reason startup failed.
                    self.kv_recv_thread.executor.shutdown(wait=True)
                elif not self._shutdown_recv_executor(self.kv_recv_thread.executor):
                    return False
            except Exception as error:
                logger.warning("Failed to shutdown mooncake recv executor. error=%s. ", error)
                return False
            try:
                self.kv_recv_thread.remote_socket_pool.close()
            except Exception as error:
                logger.warning("Failed to close mooncake remote socket pool. error=%s. ", error)
                return False
        return True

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
        self.use_sfa_sparse = model_uses_sfa_sparse(vllm_config.model_config)
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.tp_group = get_tp_group()
        self.pp_rank = get_pp_group().rank_in_group
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self.kv_caches: dict[str, torch.Tensor] = {}
        self.side_channel_host = get_ip()
        self.pcp_size = get_pcp_group().world_size
        self.total_layers = vllm_config.model_config.get_total_num_hidden_layers()
        # Assert that pp_size and pcp_size cannot both be greater than 1
        assert not (self.pp_size > 1 and self.pcp_size > 1), "pp and pcp cannot open in same time"
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        dcp_group = get_dcp_group()
        self.dcp_size = dcp_group.world_size
        self.dcp_rank = dcp_group.rank_in_group if self.dcp_size > 1 else 0

        self.kv_role = vllm_config.kv_transfer_config.kv_role
        if self.kv_role == "kv_consumer" and self.pcp_size > 1:
            raise ValueError(
                "In P/D disaggregation, Mooncake supports PCP only on the prefill (kv_producer) engine. "
                "Set prefill_context_parallel_size=1 on the decode (kv_consumer) engine."
            )
        self.num_key_value_heads = self.vllm_config.model_config.hf_text_config.num_key_value_heads

        # kv cache config
        self.kv_cache_config = kv_cache_config
        self.num_blocks: int = kv_cache_config.num_blocks
        self.kv_group2layeridx: dict[int, tuple[dict[str, Any], list[int]]] = {}
        _is_fullattn_group = [
            issubclass(g.manager_cls, FullAttentionManager) for g in self.kv_cache_config.kv_cache_groups
        ]
        self.use_hybrid = (
            not self.vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and not all(_is_fullattn_group)
            and len(self.kv_cache_config.kv_cache_groups) > 1
        )
        self._is_hma_required = not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager and not all(
            _is_fullattn_group
        )
        # Use the logical cache layout and HMA state, before registration expands
        # _is_hma_required for transfer-only groups sharing one block table.
        self._use_request_level_recv_errors = self._is_hma_required or len(kv_cache_config.kv_cache_groups) > 1
        self._layer_specs = self._build_layer_specs_from_kv_cache_config(kv_cache_config)

        # Use the serving index, which survives dense-engine DP rank reset.
        # Keep scheduler metadata and worker handshake ports consistent.
        self.side_channel_port = pull_base_port(
            kv_port=vllm_config.kv_transfer_config.kv_port,
            dp_index=vllm_config.parallel_config.data_parallel_index,
            tp_size=vllm_config.parallel_config.tensor_parallel_size,
            pp_size=vllm_config.parallel_config.pipeline_parallel_size,
            pcp_size=self.pcp_size,
        )
        self.handshake_port = pull_handshake_port(
            base_port=self.side_channel_port,
            pp_rank=self.pp_rank,
            pcp_size=self.pcp_size,
            pcp_rank=self.pcp_rank,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
        )
        # The Ascend ADXL transport requires an explicit device binding even
        # for single-PP workers; without it rtsHostRegister fails with an
        # invalid device handle during HcclCommPrepare.
        device_name = str(torch.npu.current_device())
        inject_qos(vllm_config.kv_transfer_config.kv_connector_extra_config)
        self.engine = global_te.get_transfer_engine(
            self.side_channel_host,
            device_name=device_name,
        )
        self.te_rpc_port = self.engine.get_rpc_port()

        # Background thread for sending or receiving KV caches.
        self.kv_send_thread: KVCacheSendingThread | None = None
        self.kv_recv_thread: KVCacheRecvingThread | None = None
        # Idempotent shutdown state; see shutdown().
        self._shutdown_lock = threading.Lock()

        # Handshake metadata of this worker
        self.xfer_handshake_metadata: MooncakeAgentMetadata | None = None

        # kv_transfer variables
        self.block_size = vllm_config.cache_config.block_size
        if self.vllm_config.model_config.is_deepseek_mla:
            self.tp_num_need_pulls = 1
        else:
            num_d_block_heads = max(1, self.num_key_value_heads // self.tp_size)
            num_p_block_heads = max(1, self.num_key_value_heads // self._prefill_tp_size)
            self.tp_num_need_pulls = num_d_block_heads // num_p_block_heads
        self.local_remote_block_port_mapping: dict[str, dict[int, list[list[int]]]] = {}
        self.remote_port_send_num: dict[str, dict[int, RemotePortInfo]] = {}
        # Track the native regions owned by this startup for rollback.
        self._registered_kv_buffers: list[tuple[int, int]] = []

    def _shutdown_recv_executor(self, executor) -> bool:
        """Stop the recv executor without waiting forever on in-flight transfers.

        ThreadPoolExecutor.shutdown(wait=True) blocks until every queued task
        finishes, so a native transfer stuck in the runtime would hang worker
        shutdown indefinitely. Run it in a daemon thread and bound the wait the
        same way the transfer threads are joined. Reuse that thread on retry
        so a stuck native call cannot accumulate more shutdown threads.
        """
        if self._recv_executor_shutdown is None:
            errors: list[BaseException] = []

            def _shutdown() -> None:
                try:
                    executor.shutdown(wait=True)
                except BaseException as error:
                    errors.append(error)

            shutdown_thread = threading.Thread(target=_shutdown, daemon=True, name="MooncakeRecvExecutorShutdown")
            shutdown_thread.start()
            self._recv_executor_shutdown = (shutdown_thread, errors)
        else:
            shutdown_thread, errors = self._recv_executor_shutdown
        shutdown_thread.join(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS)
        if shutdown_thread.is_alive():
            self._retry_shutdown_on_exit(shutdown_thread)
            logger.warning(
                "Mooncake recv executor did not shut down within %.1f s. Retaining transfer resources.",
                SHUTDOWN_JOIN_TIMEOUT_SECONDS,
            )
            return False
        if errors:
            self._recv_executor_shutdown = None
            logger.warning("Failed to shutdown mooncake recv executor. error=%s. ", errors[0])
            return False
        return True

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

    @staticmethod
    def _serialize_kv_group_spec(
        group: KVCacheGroup,
        layer_names: list[str] | None = None,
        kv_cache_spec: Any | None = None,
        kv_cache_group_id: int | None = None,
        total_num_kv_heads: int | None = None,
    ) -> dict[str, Any]:
        def to_msgpackable(value: Any) -> Any:
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, dict):
                return {str(k): to_msgpackable(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [to_msgpackable(item) for item in value]
            if is_dataclass(value) and not isinstance(value, type):
                return {field.name: to_msgpackable(getattr(value, field.name)) for field in fields(value)}
            try:
                builtins_value = msgspec.to_builtins(value)
                if builtins_value is value:
                    return repr(value)
                return to_msgpackable(builtins_value)
            except TypeError:
                return repr(value)

        if layer_names is None:
            layer_names = list(group.layer_names)
        if kv_cache_spec is None:
            distinct_specs = get_group_distinct_specs(group)
            kv_cache_spec = distinct_specs[0]
            spec: Any = (
                {layer_name: group.kv_cache_specs[layer_name] for layer_name in layer_names}
                if len(distinct_specs) > 1
                else kv_cache_spec
            )
        else:
            spec = kv_cache_spec
        serialized_kv_cache_spec = to_msgpackable(spec)
        if not isinstance(serialized_kv_cache_spec, dict):
            serialized_kv_cache_spec = {"repr": serialized_kv_cache_spec}
        num_key_value_heads = MooncakeConnectorWorker._get_spec_num_key_value_heads(spec)
        if num_key_value_heads is not None:
            serialized_kv_cache_spec["num_kv_heads"] = num_key_value_heads
            serialized_kv_cache_spec["num_key_value_heads"] = num_key_value_heads
        if total_num_kv_heads is not None:
            serialized_kv_cache_spec["total_num_kv_heads"] = total_num_kv_heads

        serialized: dict[str, Any] = {
            "layer_names": layer_names,
            "kv_cache_spec_type": "MambaSpec" if isinstance(kv_cache_spec, MambaSpec) else type(kv_cache_spec).__name__,
            "kv_cache_spec": serialized_kv_cache_spec,
            "manager_cls": group.manager_cls.__name__,
            "is_circular": issubclass(group.manager_cls, CircularBufferManager),
            "dcp_sharded": group.dcp_sharded,
            "block_size": group.block_size,
        }
        params = group.manager_config.params
        if isinstance(params, SlidingWindowManager.Params):
            serialized["sliding_window"] = params.sliding_window
        if kv_cache_group_id is not None:
            serialized["kv_cache_group_id"] = kv_cache_group_id
        if isinstance(kv_cache_spec, MambaSpec):
            serialized["shapes"] = [list(shape) for shape in kv_cache_spec.shapes]
            serialized["dtype_sizes"] = [
                torch.tensor([], dtype=dtype).element_size()
                for dtype in kv_cache_spec.dtypes  # type: ignore[misc]
            ]
        return serialized

    def _is_index_cache_layer(self, layer_name: str) -> bool:
        """Whether a layer needs the independent SFA metadata plane.

        Indexer cache names are model-specific (for example ``.index_cache``
        in MiniMax M3 and ``.indexer.k_cache`` in GLM-5.2), so identify the
        physical layout from its cache spec instead of its name.
        """
        return isinstance(self._get_layer_spec(layer_name), AscendSFAIndexerCacheSpec)

    @staticmethod
    def _build_layer_specs_from_kv_cache_config(
        kv_cache_config: KVCacheConfig,
    ) -> dict[str, Any]:
        """Return the real per-layer specs retained by the KV cache config."""
        return {
            layer_name: spec
            for group in kv_cache_config.kv_cache_groups
            for layer_name, spec in group.kv_cache_specs.items()
        }

    @staticmethod
    def _get_spec_num_key_value_heads(spec: Any) -> int | None:
        for key in ("num_kv_heads", "num_key_value_heads"):
            num_key_value_heads = getattr(spec, key, None)
            if isinstance(num_key_value_heads, int):
                return num_key_value_heads
        return None

    @classmethod
    def _get_kv_transfer_spec_key(
        cls,
        spec: Any,
        total_num_kv_heads: int | None,
    ) -> tuple[str, int | None, int | None, bool, int]:
        # TODO: Extand this key with KV cache layout fields (for example num_dims)
        # if a future model has layers with the same number of kv heads but incompatiible
        # cache shapes.
        return (
            type(spec).__name__,
            cls._get_spec_num_key_value_heads(spec),
            total_num_kv_heads,
            spec.dcp_sharded,
            spec.block_size,
        )

    _group_skip_kv_reformat = staticmethod(group_skip_kv_reformat)

    def _get_spec_total_num_kv_heads(self, spec: Any, layer_idx: int) -> int | None:
        # AscendSFAIndexerCacheSpec inherits MLAAttentionSpec for scheduler
        # grouping, but remains a distinct key-only transfer layout.
        if isinstance(spec, AscendSFAIndexerCacheSpec):
            return 1
        if isinstance(spec, (MLAAttentionSpec, AscendSlidingWindowMLASpec)):
            return 1
        local_num_kv_heads = self._get_spec_num_key_value_heads(spec)
        if local_num_kv_heads is None:
            return local_num_kv_heads

        model_config = self.vllm_config.model_config
        speculative_config = self.vllm_config.speculative_config
        if (
            layer_idx >= self.total_layers
            and speculative_config is not None
            and speculative_config.draft_model_config is not None
        ):
            model_config = speculative_config.draft_model_config
        return model_config.get_total_num_kv_heads()

    def _build_kv_group2layeridx(self) -> dict[int, tuple[dict[str, Any], list[int]]]:
        from vllm.v1.worker.utils import extract_layer_index

        kv_group2layeridx: dict[int, tuple[dict[str, Any], list[int]]] = {}
        model_type = self.vllm_config.model_config.hf_text_config.model_type
        num_attn_module = 2 if model_type in ("longcat_flash", "longcat_flash_ngram") else 1
        index_cache_plane_base = self.total_layers * 2
        next_mtp_layer_idx = self.total_layers
        transfer_group_id = 0
        for kv_cache_group_id, group_spec in enumerate(self.kv_cache_config.kv_cache_groups):
            layer_entries: list[tuple[str, int]] = []
            # For eagle3 method there is no "mtp" in layer names, and upstream model initiation assigns the layer id
            # that is sliced by Pipeline Parallel. So the eagle layer id will confilt with target model layers.
            # Here we determine whether the current layer is an eagle layer based on whether the layer id has been
            # assigned to previous layers. If the layer id has been assigned, we treat the current layer as
            # an eagle layer and assign a new layer id starting from total_layers.
            for layer_name in group_spec.layer_names:
                if "mtp" in layer_name or "eagle" in layer_name:
                    layer_idx = next_mtp_layer_idx
                    next_mtp_layer_idx += 1
                elif self._is_index_cache_layer(layer_name):
                    layer_idx = index_cache_plane_base + extract_layer_index(layer_name, num_attn_module)
                else:
                    layer_idx = extract_layer_index(layer_name, num_attn_module)
                layer_entries.append((layer_name, layer_idx))

            spec_groups: OrderedDict[
                tuple[str, int | None, int | None, bool, int],
                list[tuple[str, int, Any, int | None]],
            ] = OrderedDict()
            for layer_name, layer_idx in layer_entries:
                kv_cache_spec = self._get_layer_spec(layer_name)
                total_num_kv_heads = self._get_spec_total_num_kv_heads(kv_cache_spec, layer_idx)
                spec_key = self._get_kv_transfer_spec_key(kv_cache_spec, total_num_kv_heads)
                spec_groups.setdefault(spec_key, []).append((layer_name, layer_idx, kv_cache_spec, total_num_kv_heads))

            if len(spec_groups) > 1:
                logger.info(
                    "Split KV cache manager group %d into %d Mooncake transfer groups by KV spec: %s",
                    kv_cache_group_id,
                    len(spec_groups),
                    list(spec_groups),
                )

            for entries in spec_groups.values():
                layer_names = [layer_name for layer_name, _, _, _ in entries]
                layer_indices = [layer_idx for _, layer_idx, _, _ in entries]
                kv_cache_spec = entries[0][2]
                total_num_kv_heads = entries[0][3]
                kv_group2layeridx[transfer_group_id] = (
                    self._serialize_kv_group_spec(
                        group_spec,
                        layer_names=layer_names,
                        kv_cache_spec=kv_cache_spec,
                        kv_cache_group_id=kv_cache_group_id,
                        total_num_kv_heads=total_num_kv_heads,
                    ),
                    layer_indices,
                )
                transfer_group_id += 1
        return kv_group2layeridx

    def _has_mamba_group(self) -> bool:
        return any(group_spec["kv_cache_spec_type"] == "MambaSpec" for group_spec, _ in self.kv_group2layeridx.values())

    def _requires_group_aware_attention_transfer(self) -> bool:
        total_num_kv_heads = {
            self._get_attention_group_num_key_value_heads(group_spec)
            for group_spec, layer_indices in self.kv_group2layeridx.values()
            if layer_indices and group_spec["kv_cache_spec_type"] != "MambaSpec"
        }
        return len(total_num_kv_heads) > 1

    @staticmethod
    def _as_kv_cache_tuple(kv_cache_tuple: Any) -> list[torch.Tensor]:
        # MRv1 can expose Attention as [K/V, blocks, block_size, heads, dim].
        # Transfer metadata indexes blocks on dimension 0 of each K/V view.
        # Unbind preserves the physical strides of the non-contiguous cache.
        if isinstance(kv_cache_tuple, torch.Tensor) and kv_cache_tuple.ndim == 5 and kv_cache_tuple.shape[0] == 2:
            return list(kv_cache_tuple.unbind(0))
        if isinstance(kv_cache_tuple, (list, tuple)):
            return list(kv_cache_tuple)
        return [kv_cache_tuple]

    def _get_layer_spec(self, layer_name: str) -> Any:
        return self._layer_specs[layer_name]

    @staticmethod
    def _recover_aligned_kv_tensor_base(
        shared_tensors: list[torch.Tensor],
        tensor_size: int,
    ) -> int | None:
        """Recover the aligned raw buffer base behind hybrid cache views."""
        candidates: set[int] = set()
        for tensor in shared_tensors:
            storage = tensor.untyped_storage()
            storage_base = tensor_storage_key(tensor)
            aligned_base = (
                (storage_base + KV_CACHE_BUFFER_ALIGNMENT - 1) // KV_CACHE_BUFFER_ALIGNMENT * KV_CACHE_BUFFER_ALIGNMENT
            )
            storage_end = storage_base + storage.nbytes()
            if aligned_base <= tensor.data_ptr() and aligned_base + tensor_size <= storage_end:
                candidates.add(aligned_base)

        if len(candidates) > 1:
            raise RuntimeError(
                "Unable to recover one aligned KV tensor base from hybrid cache views: "
                f"candidates={sorted(candidates)}, tensor_size={tensor_size}."
            )
        return candidates.pop() if candidates else None

    @staticmethod
    def _merge_overlapping_register_regions(ptrs: list[int], lengths: list[int]) -> tuple[list[int], list[int]]:
        """Coalesce ranges that Mooncake would reject as overlapping."""
        if len(ptrs) != len(lengths):
            raise ValueError("Mooncake register pointers and lengths must match.")

        ranges = sorted((ptr, ptr + length) for ptr, length in zip(ptrs, lengths) if length > 0)
        merged: list[tuple[int, int]] = []
        for start, end in ranges:
            if merged and start < merged[-1][1]:
                previous_start, previous_end = merged[-1]
                merged[-1] = (previous_start, max(previous_end, end))
            else:
                merged.append((start, end))

        if len(merged) != len(ranges):
            logger.warning(
                "Coalesced %d overlapping Mooncake KV registration ranges into %d ranges.",
                len(ranges),
                len(merged),
            )
        return (
            [start for start, _ in merged],
            [end - start for start, end in merged],
        )

    def _get_registered_kv_tensor_buffers(self, kv_caches: dict[str, torch.Tensor]) -> tuple[list[int], list[int]]:
        ptrs: list[int] = []
        lengths: list[int] = []
        private_layer_tensors: list[torch.Tensor] = []

        for kv_cache_tensor in self.kv_cache_config.kv_cache_tensors:
            shared_tensors: list[torch.Tensor] = []
            for layer_name in get_kv_cache_tensor_layers(kv_cache_tensor):
                for single_kv_cache in self._as_kv_cache_tuple(kv_caches[layer_name]):
                    shared_tensors.append(single_kv_cache)

            if not shared_tensors:
                continue
            # Hybrid cache views can begin after Mamba padding, and target and
            # draft MLA groups can use different padding.  Arithmetic based on
            # a previous group's padding can yield a wrong but still aligned
            # address, so always recover the allocation base from storage.
            base_addr = self._recover_aligned_kv_tensor_base(
                shared_tensors,
                kv_cache_tensor.size,
            )
            if base_addr is None:
                # vLLM #51718 describes all layers in one KVCacheTensor backed
                # by a shared allocation. Ascend's hybrid KV-transfer layout
                # can instead materialize one aligned allocation per layer,
                # including a single-layer descriptor with one private
                # storage. No individual storage then needs to span the
                # descriptor's total size, so register the real layer storage
                # ranges below.
                private_layer_tensors.extend(shared_tensors)
                continue
            if base_addr % KV_CACHE_BUFFER_ALIGNMENT != 0:
                raise RuntimeError(f"Tensor start addr {base_addr} is not aligned to 2 MiB.")
            ptrs.append(base_addr)
            lengths.append(kv_cache_tensor.size)

        if private_layer_tensors:
            regions_by_storage: OrderedDict[int, tuple[int, int]] = OrderedDict()
            for tensor in private_layer_tensors:
                if tensor.numel() == 0:
                    continue
                storage = tensor.untyped_storage()
                storage_base = tensor_storage_key(tensor)
                aligned_base = (
                    (storage_base + KV_CACHE_BUFFER_ALIGNMENT - 1)
                    // KV_CACHE_BUFFER_ALIGNMENT
                    * KV_CACHE_BUFFER_ALIGNMENT
                )
                tensor_span = tensor.element_size() + sum(
                    (size - 1) * stride * tensor.element_size() for size, stride in zip(tensor.shape, tensor.stride())
                )
                tensor_end = tensor.data_ptr() + tensor_span
                storage_end = storage_base + storage.nbytes()
                if not (aligned_base <= tensor.data_ptr() and tensor_end <= storage_end):
                    raise RuntimeError(
                        "Unable to recover an aligned private KV layer storage: "
                        f"data_ptr={tensor.data_ptr()}, tensor_end={tensor_end}, "
                        f"storage=[{storage_base}, {storage_end})."
                    )
                previous = regions_by_storage.get(storage_base)
                regions_by_storage[storage_base] = (
                    aligned_base,
                    max(previous[1] if previous is not None else aligned_base, tensor_end),
                )

            ptrs.extend(base for base, _ in regions_by_storage.values())
            lengths.extend(end - base for base, end in regions_by_storage.values())

        return self._merge_overlapping_register_regions(ptrs, lengths)

    def _register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self.use_mla = self.vllm_config.model_config.is_deepseek_mla
        self.use_sparse = hasattr(self.vllm_config.model_config.hf_text_config, "index_topk")
        self.enable_sfa_dcp_replicated_indexer = enable_sfa_dcp_replicated_indexer(self.vllm_config)

        self.num_blocks = self.kv_cache_config.num_blocks
        logger.info("num_blocks: %s", self.num_blocks)
        # Maps each KV cache group to its serialized group spec and physical
        # layer indices: {group_id: (group_spec, [layer_idx0, layer_idx1, ...])}.
        self.kv_group2layeridx = self._build_kv_group2layeridx()
        self._is_hma_required = self._is_hma_required or self._requires_group_aware_attention_transfer()
        has_mamba_group = self._has_mamba_group()
        layer_name_to_idx = {
            layer_name: layer_idx
            for _, (group_spec, layer_indices) in self.kv_group2layeridx.items()
            for layer_name, layer_idx in zip(group_spec["layer_names"], layer_indices)
        }
        metadata_layers = max(layer_name_to_idx.values(), default=-1) + 1
        # Per-layer registered KV cache base addresses:
        # [layer_idx][cache_idx] -> data_ptr of one cache tensor, e.g. K/V.
        self.kv_caches_base_addr: list[list[int]] = [[] for _ in range(metadata_layers)]
        # Per-layer block scaling between logical KV blocks and tensor blocks:
        # [layer_idx][cache_idx] -> cache tensor num_blocks / logical num_blocks.
        self.block_size_scale: list[list[int]] = [[] for _ in range(metadata_layers)]
        # Per-layer byte length of one tensor block:
        # [layer_idx][cache_idx] -> element_size * prod(block_shape).
        self.block_len_per_addr: list[list[int]] = [[] for _ in range(metadata_layers)]
        # Per-layer full tensor shape for each registered KV cache address:
        # [layer_idx][cache_idx] -> cache tensor shape, including num_blocks.
        self.block_shape_per_addr: list[list[int]] = [[] for _ in range(metadata_layers)]
        # Per-layer byte stride between consecutive tensor blocks:
        # [layer_idx][cache_idx] -> stride(0) * element_size.
        self.block_stride_per_addr: list[list[int]] = [[] for _ in range(metadata_layers)]

        # TODO: For DSV4 use_compress, metadata/transfer can be optimized by
        # aggregating layer views that share the same raw KVCacheTensor.
        for layer_name, kv_cache_tuple in kv_caches.items():
            layer_idx = layer_name_to_idx[layer_name]
            for single_kv_cache in self._as_kv_cache_tuple(kv_cache_tuple):
                tensor_num_blocks = single_kv_cache.shape[0]
                block_size_scale = tensor_num_blocks // self.num_blocks
                block_shape = single_kv_cache.shape[1:]
                self.block_len_per_addr[layer_idx].append(single_kv_cache.element_size() * math.prod(block_shape))
                self.block_stride_per_addr[layer_idx].append(single_kv_cache.stride(0) * single_kv_cache.element_size())
                self.block_shape_per_addr[layer_idx].append(single_kv_cache.shape)
                self.block_size_scale[layer_idx].append(block_size_scale)
                self.kv_caches_base_addr[layer_idx].append(single_kv_cache.data_ptr())

        if has_mamba_group or self.use_hybrid:
            # Native group descriptors can put a layer view at an offset from
            # the aligned backing buffer, including hybrid groups without Mamba.
            ptrs, lengths = self._get_registered_kv_tensor_buffers(kv_caches)
            register_regions = RegisterRegions(ptrs=ptrs, lengths=lengths)
        else:
            # For normal attention / sparse-c8 KV cache, keep metadata at the
            # logical tensor level but merge registration ranges by underlying
            # storage to avoid exceeding the HCCL per-process region limit.
            register_regions = collect_storage_merged_register_regions(kv_caches)

        validate_register_region_count(register_regions)
        self._claim_kv_buffer_registration(register_regions)

        logger.debug(
            "Mooncake register kv caches metadata: kv_group2layeridx=%s, kv_caches_base_addr=%s, "
            "block_len_per_addr=%s, block_stride_per_addr=%s, block_shape_per_addr=%s, "
            "block_size_scale=%s, ptrs=%s, lengths=%s",
            self.kv_group2layeridx,
            self.kv_caches_base_addr,
            self.block_len_per_addr,
            self.block_stride_per_addr,
            self.block_shape_per_addr,
            self.block_size_scale,
            register_regions.ptrs,
            register_regions.lengths,
        )
        # After KV Caches registered, start the sending or receiving thread.
        metadata = MooncakeAgentMetadata(
            engine_id=self.engine_id,
            te_rpc_port=self.te_rpc_port,
            kv_group2layeridx=self.kv_group2layeridx,
            block_size=self.block_size,
            kv_caches_base_addr=self.kv_caches_base_addr,
            block_size_scale=self.block_size_scale,
            num_blocks=self.num_blocks,
            block_lens=self.block_len_per_addr,
            block_strides=self.block_stride_per_addr,
            local_ip=get_ip(),
            handshake_port=self.handshake_port,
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
                self._is_hma_required,
                ready_event,
                self.vllm_config,
                self.kv_caches,
                self._prefill_pp_layer_partition,
                self.kv_group2layeridx,
                self.block_size_scale,
                use_request_level_recv_errors=self._use_request_level_recv_errors,
            )
        thread = self.kv_send_thread if self.kv_role == "kv_producer" else self.kv_recv_thread
        assert thread is not None
        self._start_transfer_thread(thread)
        self._wait_until_ready(thread, ready_event)

    def get_finished(self) -> tuple[set[str], set[str]]:
        results = self.get_transfer_results()
        return results.finished_sending, results.finished_recving

    def get_transfer_results(self) -> KVConnectorTransferResults:
        self._raise_if_transfer_failed()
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
        failed_recving = (
            self.kv_recv_thread.get_and_clear_failed_recv_requests(done_recving)  # type: ignore[union-attr]
            if self.kv_role == "kv_consumer"
            else set()
        )
        if self.tp_rank == 0:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Number of completed KV cache send requests: %d, receive requests: %d",
                    len(done_sending),
                    len(done_recving),
                )
        return KVConnectorTransferResults(
            finished_sending=done_sending,
            finished_recving=done_recving,
            failed_recving=failed_recving,
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self.kv_role == "kv_consumer" and self.kv_recv_thread is not None:
            return self.kv_recv_thread.get_and_clear_invalid_block_ids()
        return set()

    def _local_kernel_ids_for_shard(
        self,
        shard_first_p_block,
        num_blocks_to_pull,
        shard_cp_rank,
        num_prefix_p_blocks,
        rank_first_d_block,
        block_size_ratio,
        local_cp_size,
        remote_cp_size,
        remote_block_size,
        kernel_size,
        local_block_ids,
    ):
        """Map this shard's pulled P-blocks straight to D-side kernel block ids.

        The shard (CP rank ``shard_cp_rank``) pulls ``num_blocks_to_pull`` P-blocks
        starting at this rank's local index ``shard_first_p_block``. The destination
        kernel position is derived directly from the CP rank and the block index,
        replacing the previous two-step pipeline (local_chunk_token_starts + per-token
        expansion). TP rank does not affect the block id (it only selects ports / the
        head-dim offset at the transfer stage).
        """
        # Number of kernel blocks contained in one D-block (Bd/kernel) and one P-block (Bp/kernel).
        kernels_per_d_block = self.block_size // kernel_size
        kernels_per_p_block = remote_block_size // kernel_size
        # Tokens addressable by this rank's D-blocks; a kernel beyond this has no destination.
        local_token_limit = len(local_block_ids) * self.block_size
        kernel_block_ids: list[int] = []
        for block_idx in range(num_blocks_to_pull):
            # P-blocks are round-robin interleaved across the remote CP ranks, so this rank's
            # block_idx-th pulled block maps to global prompt block (in P-units):
            #   global_p_block = (shard_first_p_block + block_idx) * Rcp + shard_cp_rank
            global_p_block = (shard_first_p_block + block_idx) * remote_cp_size + shard_cp_rank
            if (global_p_block // block_size_ratio) % local_cp_size != rank_first_d_block % local_cp_size:
                continue
            if remote_block_size > self.block_size:
                # Bp > Bd (only supported when D-side has no CP): one P-block spans multiple
                # D-blocks, so walk it kernel by kernel via the absolute token offset within
                # the external (post-prefix) zone: p_block_token_start = (p - P0) * Bp.
                p_block_token_start = (global_p_block - num_prefix_p_blocks) * remote_block_size
                for kernel_idx in range(kernels_per_p_block):
                    token_offset = p_block_token_start + kernel_idx * kernel_size
                    if token_offset >= local_token_limit:
                        # P-side tail block is partial; its trailing kernels have no D token.
                        break
                    # Locate the D-block holding this token, then the kernel slot inside it.
                    d_block = local_block_ids[token_offset // self.block_size]
                    kernel_in_d_block = (token_offset % self.block_size) // kernel_size
                    kernel_block_ids.append(d_block * kernels_per_d_block + kernel_in_d_block)
            else:
                # Bd >= Bp: the P-block falls entirely inside one D-block.
                # Global D-block d = p // r (r = Bd/Bp); its index within this rank's local
                # list is (d - rank_first_d_block) // Lcp. The P-block occupies a contiguous
                # run of kernels_per_p_block kernels starting at intra-block kernel offset
                # ((p % r) * Bp) / kernel.
                d_block_local_idx = (global_p_block // block_size_ratio - rank_first_d_block) // local_cp_size
                if d_block_local_idx >= len(local_block_ids):
                    # Pairs with the remote-side truncation when the P-side tail block is partial.
                    continue
                d_block = local_block_ids[d_block_local_idx]
                first_kernel_in_d_block = ((global_p_block % block_size_ratio) * remote_block_size) // kernel_size
                for kernel_idx in range(kernels_per_p_block):
                    kernel_block_ids.append(d_block * kernels_per_d_block + first_kernel_in_d_block + kernel_idx)
        return kernel_block_ids

    @staticmethod
    def _group_compress_ratio(group_spec):
        # Tokens per KV slot for this group (>1 for compressed specs); defaults to 1.
        compress_ratio = 1
        kv_cache_spec = group_spec.get("kv_cache_spec")
        if isinstance(kv_cache_spec, dict):
            specs = [kv_cache_spec, *(spec for spec in kv_cache_spec.values() if isinstance(spec, dict))]
            for spec in specs:
                # Legacy compress_ratio expands a physical page's token
                # coverage. Native tokens_per_state instead reduces rows
                # within block_size, which already counts original tokens.
                ratio = spec.get("compress_ratio")
                if isinstance(ratio, int):
                    compress_ratio = max(1, ratio)
                    break
        return compress_ratio

    @staticmethod
    def _get_kv_cache_group_id(group_idx: int, group_spec: dict[str, Any]) -> int:
        return group_spec.get("kv_cache_group_id", group_idx)

    def _is_m3_index_cache_group(self, group_spec: dict[str, Any]) -> bool:
        if group_spec.get("kv_cache_spec_type") != "AscendSFAIndexerCacheSpec":
            return False
        if self.vllm_config.model_config.is_deepseek_mla:
            return False
        return any(".index_cache" in layer_name for layer_name in group_spec.get("layer_names", []))

    def _get_kernel_block_scale(self, layer_indices: list[int]) -> int:
        """Delegate kernel block scale computation to ``transfer_plan.kernel_block_scale``."""
        return transfer_plan.kernel_block_scale(layer_indices=layer_indices, block_size_scale=self.block_size_scale)

    def _get_kernel_block_ids(
        self, layer_indices: list[int], meta: ReqMeta, group_idx: int, group_spec: dict[str, Any]
    ) -> tuple[list[int], list[int]]:
        """Map sequence token offsets to physical pages when the group has DCP=1."""
        group_id = self._get_kv_cache_group_id(group_idx, group_spec)
        if group_spec.get("kv_cache_spec_type") == "MambaSpec" or group_spec.get("is_circular", False):
            return list(meta.local_block_ids[group_id]), list(meta.remote_block_ids[group_id])
        local_ids = meta.local_block_ids[group_id]
        if not local_ids or meta.num_external_tokens <= 0:
            return [], []
        local_scale = self._get_kernel_block_scale(layer_indices)
        compress_ratio = self._group_compress_ratio(group_spec)
        local_page_tokens = group_spec.get("block_size", self.block_size) * compress_ratio
        if local_page_tokens % local_scale:
            raise ValueError("KV cache page size must be divisible by its physical block scale.")
        kernel_size = local_page_tokens // local_scale
        remote_page_tokens = (meta.remote_block_size or self.block_size) * compress_ratio
        # Group pages can be smaller than the global cache block size.
        remote_group_page_tokens = getattr(meta, "remote_group_page_tokens", None)
        if remote_group_page_tokens is not None:
            remote_page_tokens = remote_group_page_tokens[group_id]
        if remote_page_tokens <= 0 or remote_page_tokens % kernel_size:
            raise ValueError("KV cache P/D pages must use the same kernel block granularity.")
        remote_scale = remote_page_tokens // kernel_size
        if not getattr(meta, "local_full_block_ids", ()):
            # Older scheduler metadata provides only the receive suffix. Keep
            # its physical ordering and skip the already cached remote kernels.
            local = expand_block_ids(list(local_ids), local_scale)
            remote = expand_block_ids(list(meta.remote_block_ids[group_id]), remote_scale)
            remote = remote[meta.num_computed_tokens // kernel_size :]
            count = min(len(local), len(remote))
            return local[:count], remote[:count]
        first_block = len(meta.local_full_block_ids[group_id]) - len(local_ids)
        if first_block < 0:
            raise ValueError("KV cache local block suffix exceeds the full block table.")
        end_token = meta.num_computed_tokens + meta.num_external_tokens
        remote_ids = meta.remote_block_ids[group_id]
        remote_first_page = 0
        remote_group_first_pages = getattr(meta, "remote_group_first_pages", None)
        sliding_window = group_spec.get("sliding_window")
        if remote_group_first_pages is not None:
            remote_first_page = remote_group_first_pages[group_id]
        elif isinstance(sliding_window, int) and sliding_window > 0:
            # Older senders only advertised the live SWA tail. Rebase the
            # absolute positions retained in the receiver's full block table.
            remote_prompt_tokens = getattr(meta, "num_prompt_blocks", 0) * (meta.remote_block_size or self.block_size)
            remote_first_page = max(0, cdiv(remote_prompt_tokens or end_token, remote_page_tokens) - len(remote_ids))
        local_kernel_ids, remote_kernel_ids = [], []
        for offset, block_id in enumerate(local_ids):
            page_start = (first_block + offset) * local_page_tokens
            for kernel_offset in range(local_scale):
                token_start = page_start + kernel_offset * kernel_size
                if token_start + kernel_size <= meta.num_computed_tokens:
                    continue
                if token_start >= end_token:
                    break
                remote_page, remote_offset = divmod(token_start, remote_page_tokens)
                remote_page -= remote_first_page
                if not 0 <= remote_page < len(remote_ids):
                    raise ValueError("Insufficient remote KV blocks for PD transfer.")
                local_kernel_ids.append(block_id * local_scale + kernel_offset)
                remote_kernel_ids.append(remote_ids[remote_page] * remote_scale + remote_offset // kernel_size)
        return local_kernel_ids, remote_kernel_ids

    def _get_unsharded_prefill_metadata(
        self,
        req_id: str,
        meta: ReqMeta,
        prefill_tp_size: int,
    ) -> _PullPlan:
        """Choose a single PCP replica, then slice its KV only for decode-side DCP."""
        if self.dcp_size > 1:
            assert (meta.remote_block_size or self.block_size) == self.block_size, (
                "Decode-only DCP requires equal P/D block sizes."
            )
        if self._is_hma_required or any(
            is_dcp_replicated_attention_group(spec) for spec, _ in self.kv_group2layeridx.values()
        ):
            chosen_rank_list, rank_pulls = self._get_hybrid_remote_rank_group_pulls(req_id, prefill_tp_size)
        else:
            chosen_rank_list = self._get_remote_rank(req_id, prefill_tp_size)
            rank_pulls = None
        pcp_offset = self._get_selected_pcp_rank(req_id, meta.remote_pcp_size) * prefill_tp_size
        remote_handshake_port_list = [[x + meta.remote_port + pcp_offset for x in chosen_rank_list]]
        use_transfer_group_block_ids = transfer_groups_need_independent_block_ids(
            self.kv_group2layeridx, self.block_size_scale
        )
        local_block_ids: list[list[int]] = [
            [] for _ in (self.kv_group2layeridx if use_transfer_group_block_ids else meta.local_block_ids)
        ]
        remote_block_ids: list[list[int]] = [
            [] for _ in (self.kv_group2layeridx if use_transfer_group_block_ids else meta.remote_block_ids)
        ]
        for group_idx, (group_spec, layer_indices) in self.kv_group2layeridx.items():
            spec_type = group_spec["kv_cache_spec_type"]
            group_id = self._get_kv_cache_group_id(group_idx, group_spec)
            block_id_idx = group_idx if use_transfer_group_block_ids else group_id
            if self.dcp_size == 1 or spec_type == "MambaSpec" or is_dcp_replicated_attention_group(group_spec):
                local_block_ids[block_id_idx], remote_block_ids[block_id_idx] = self._get_kernel_block_ids(
                    layer_indices, meta, group_idx, group_spec
                )
                continue
            if spec_type == "AscendSFAIndexerCacheSpec":
                # The full indexer cache is transferred separately.
                continue
            if spec_type not in ("MLAAttentionSpec", "AscendMLAAttentionSpec"):
                raise NotImplementedError(
                    f"Decode-only DCP does not support cache type {spec_type} "
                    f"in transfer group {group_idx} (layer indices {layer_indices})."
                )
            local_blocks = (meta.local_full_block_ids or meta.local_block_ids)[group_id]
            if not local_blocks:
                # Rejected requests enqueue an empty receive to release P-side KV.
                # Keep the selected ports and empty IDs for the completion signal.
                continue
            remote_blocks = meta.remote_block_ids[group_id]
            first_block = meta.num_computed_tokens // self.block_size
            first_block += (self.dcp_rank - first_block) % self.dcp_size
            # P owns the full sequence; D rank r owns r, r + DCP, ... .
            global_blocks = range(first_block, min(meta.num_prompt_blocks, len(remote_blocks)), self.dcp_size)
            scale = self._get_kernel_block_scale(layer_indices)
            local_block_ids[block_id_idx] = expand_block_ids(
                [local_blocks[block // self.dcp_size] for block in global_blocks], scale
            )
            remote_block_ids[block_id_idx] = expand_block_ids([remote_blocks[block] for block in global_blocks], scale)
        # Only wire ports carry a PCP offset. Pulls stay keyed by the original TP/PP ranks.
        pulls = (
            [[rank_pulls[rank] for rank in chosen_rank_list]]
            if rank_pulls is not None
            else self._uniform_group_pulls(remote_handshake_port_list, prefill_tp_size, meta.remote_port)
        )
        return remote_handshake_port_list, [tuple(local_block_ids)], [tuple(remote_block_ids)], pulls

    def _get_dcp_port_mappings(
        self, req_id: str, meta: ReqMeta, prefill_tp_size: int, r_blk: int, has_replicated_attention: bool
    ) -> dict[int, list[list[int]]]:
        """Cache the engine topology before request-specific replica and Mamba routing."""
        engine_id = meta.remote_engine_id
        if not has_replicated_attention and engine_id in self.local_remote_block_port_mapping:
            return self.local_remote_block_port_mapping[engine_id]

        p_node_cp_group_meta, d_node_cp_group_meta, mappings = transfer_plan.local_remote_block_port_mappings(
            num_key_value_heads=self.num_key_value_heads,
            use_mla=self.use_mla,
            use_sparse=self.use_sparse,
            prefill_tp_size=prefill_tp_size,
            remote_cp_size=meta.remote_dcp_size,
            local_cp_size=self.dcp_size,
            remote_pcp_size=meta.remote_pcp_size,
            remote_dcp_size=meta.remote_dcp_size,
            remote_port=meta.remote_port,
            decode_tp_size=self.tp_size,
            decode_pcp_size=self.pcp_size,
            decode_dcp_size=self.dcp_size,
            decode_side_channel_port=self.side_channel_port,
            r_blk=r_blk,
        )
        logger.info(
            "p_node_cp_group_meta is:: %s. d_node_cp_group_meta is:: %s. local_remote_block_port_mappings is:: %s. ",
            p_node_cp_group_meta,
            d_node_cp_group_meta,
            mappings,
        )
        if has_replicated_attention:
            self._add_group_source_ports(req_id, meta, mappings)
        else:
            self.local_remote_block_port_mapping[engine_id] = mappings
        return mappings

    def _get_dcp_shard_sources(
        self, req_id: str, meta: ReqMeta, prefill_tp_size: int, r_blk: int, has_replicated_attention: bool
    ) -> tuple[list[int], list[list[int]]]:
        """Count DONE messages for the same per-request routes that D enqueues."""
        mappings = self._get_dcp_port_mappings(req_id, meta, prefill_tp_size, r_blk, has_replicated_attention)

        def shard_sources(port: int, cp_rank: int) -> tuple[list[int], list[list[int]]]:
            return transfer_plan.dcp_shard_sources(
                port_mapping=mappings[port],
                local_cp_rank=cp_rank,
                local_cp_size=self.dcp_size,
                remote_cp_size=meta.remote_dcp_size,
                r_blk=r_blk,
                num_prompt_blocks=meta.num_prompt_blocks,
            )

        shard_cp_ranks, local_ports = shard_sources(self.handshake_port, self.dcp_rank)
        if self._is_hma_required and not (self.use_mla or self.use_sparse):
            # The last shard can share a port with Mamba. Reorder each D rank's
            # shards before deduplicating those ports and counting readers.
            chosen_ranks = self._get_remote_ranks_for_req(req_id, prefill_tp_size)
            routed = {}
            for port in mappings:
                tp_rank = (port - self.side_channel_port) % self.tp_size
                if port == self.handshake_port:
                    ports = local_ports
                else:
                    # Decode has no PCP, so each DCP group spans consecutive TP ranks.
                    _, ports = shard_sources(port, tp_rank % self.dcp_size)
                routed[port] = transfer_plan.set_hma_shared_port(
                    num_key_value_heads=self.num_key_value_heads,
                    prefill_tp_size=prefill_tp_size,
                    remote_port=meta.remote_port,
                    remote_dcp_size=meta.remote_dcp_size,
                    decode_tp_size=self.tp_size,
                    decode_tp_rank=tp_rank,
                    chosen_tp_list=chosen_ranks[tp_rank],
                    remote_handshake_port_list=ports,
                )
            mappings = routed
        elif not has_replicated_attention and meta.remote_engine_id in self.remote_port_send_num:
            return shard_cp_ranks, local_ports

        self.remote_port_send_num[meta.remote_engine_id] = transfer_plan.remote_port_send_num(
            meta=meta,
            prefill_tp_size=prefill_tp_size,
            kv_port=self.vllm_config.kv_transfer_config.kv_port,
            local_remote_block_port_mappings=mappings,
        )
        return shard_cp_ranks, local_ports

    def _get_kv_split_metadata(
        self,
        req_id: str,
        meta: ReqMeta,
    ) -> _PullPlan:
        """Plan ports, local/remote kernel blocks and group pulls together.

        The remote request ID selects the same TP ranks as P. PCP chooses a
        complete replica, while DCP divides the uncached blocks into shards.
        """
        if meta.num_external_tokens == 0 and not any(meta.local_block_ids):
            # Prefix replay can discard a short remote hit entirely. Keep the
            # normal PCP/DCP/HMA notification routing, but provide empty groups
            # before any path indexes logical cache IDs. Clear remote IDs too:
            # Mamba's whole-state path must not request a copy into an empty group.
            meta = copy.copy(meta)
            num_groups = (
                max(
                    (self._get_kv_cache_group_id(idx, spec) for idx, (spec, _) in self.kv_group2layeridx.items()),
                    default=-1,
                )
                + 1
            )
            meta.local_block_ids = tuple([] for _ in range(num_groups))
            meta.remote_block_ids = tuple([] for _ in range(num_groups))

        prefill_tp_size: int = meta.remote_ptp_size if meta.remote_ptp_size is not None else self._prefill_tp_size

        if meta.remote_dcp_size == 1:
            return self._get_unsharded_prefill_metadata(req_id, meta, prefill_tp_size)

        remote_block_size, local_cp_rank, local_cp_size, remote_cp_size, r_blk = transfer_plan.local_remote_cp_params(
            remote_block_size=meta.remote_block_size,
            block_size=self.block_size,
            dcp_rank=self.dcp_rank,
            dcp_size=self.dcp_size,
            remote_dcp_size=meta.remote_dcp_size,
        )
        group_kernel_params = transfer_plan.group_kernel_params(
            kv_group2layeridx=self.kv_group2layeridx,
            block_size=self.block_size,
            block_size_scale=self.block_size_scale,
            remote_block_size=remote_block_size,
        )

        has_replicated_attention = any(
            is_dcp_replicated_attention_group(spec) for spec, _ in self.kv_group2layeridx.values()
        )

        num_external_blocks = math.ceil(meta.num_external_tokens / self.block_size)
        num_external_blocks_p = math.ceil(meta.num_external_tokens / remote_block_size)

        kv_group_items = list(self.kv_group2layeridx.items())
        use_transfer_group_block_ids = transfer_groups_need_independent_block_ids(
            self.kv_group2layeridx,
            self.block_size_scale,
        )
        sequence_group_idx = next(
            (
                group_spec.get("kv_cache_group_id", group_idx)
                for group_idx, (group_spec, _) in kv_group_items
                if group_spec["kv_cache_spec_type"] != "MambaSpec" and not is_dcp_replicated_attention_group(group_spec)
            ),
            None,
        )
        if sequence_group_idx is not None:
            assert math.ceil(num_external_blocks / local_cp_size) == len(meta.local_block_ids[sequence_group_idx]), (
                f"num_external_blocks({num_external_blocks}), cp_size({local_cp_size}), "
                f"local_block_ids_len ({len(meta.local_block_ids[sequence_group_idx])})"
            )
        assert meta.num_prompt_blocks >= num_external_blocks_p, (
            f"meta.num_prompt_blocks({meta.num_prompt_blocks}), num_external_blocks({num_external_blocks})"
        )

        shard_cp_ranks, remote_handshake_port_list = self._get_dcp_shard_sources(
            req_id, meta, prefill_tp_size, r_blk, has_replicated_attention
        )
        num_prefix_p_blocks = meta.num_prompt_blocks - num_external_blocks_p
        if r_blk > 1:
            # The prefix match granularity for D is Bd = r_blk * Bp, so P0 must be an integer multiple of r_blk.
            assert num_prefix_p_blocks % r_blk == 0, (
                f"P0({num_prefix_p_blocks}) should be  r_blk({r_blk}) integer multiple "
            )

        # The first D-block in the external zone (global block ID in D-units)
        # and the first external D-block owned by this rank.
        num_prefix_d_blocks = num_prefix_p_blocks // r_blk
        first_d = num_prefix_d_blocks + ((local_cp_rank - num_prefix_d_blocks) % local_cp_size)

        local_block_ids_list, remote_block_ids_list = [], []
        if self._is_hma_required or has_replicated_attention:
            shard_pulls = self._get_dcp_shard_pulls(
                remote_handshake_port_list, prefill_tp_size, meta.remote_port, meta.remote_pcp_size, req_id
            )
        else:
            shard_pulls = self._uniform_group_pulls(remote_handshake_port_list, prefill_tp_size, meta.remote_port)
        for remote_kv_id in range(len(remote_handshake_port_list)):
            active_groups = {pull.group_id for pulls in shard_pulls[remote_kv_id] for pull in pulls}
            # This rank owns blocks rank, rank + remote_cp_size, ... . Skip its cached prefix.
            shard_cp_rank = shard_cp_ranks[remote_kv_id]
            remote_first = len(range(shard_cp_rank, num_prefix_p_blocks, remote_cp_size))
            remote_stop = len(range(shard_cp_rank, meta.num_prompt_blocks, remote_cp_size))
            num_blocks_to_pull = remote_stop - remote_first

            group_remote_block_ids: list[list[int]]
            group_local_block_ids: list[list[int]]
            if use_transfer_group_block_ids:
                group_remote_block_ids = [[] for _ in self.kv_group2layeridx]
                group_local_block_ids = [[] for _ in self.kv_group2layeridx]
            else:
                group_remote_block_ids = [[] for _ in meta.remote_block_ids]
                group_local_block_ids = [[] for _ in meta.local_block_ids]
            is_final_shard = remote_kv_id == len(remote_handshake_port_list) - 1
            for group_idx, (group_spec, layer_indices) in kv_group_items:
                kv_cache_group_id = self._get_kv_cache_group_id(group_idx, group_spec)
                block_id_idx = group_idx if use_transfer_group_block_ids else kv_cache_group_id
                if group_spec["kv_cache_spec_type"] == "MambaSpec":
                    # Mamba state is not context-block sharded like attention
                    # KV. Transfer the final state from the final PCP/DCP shard.
                    group_remote_block_ids[block_id_idx] = (
                        list(meta.remote_block_ids[kv_cache_group_id]) if is_final_shard else []
                    )
                    group_local_block_ids[block_id_idx] = (
                        list(meta.local_block_ids[kv_cache_group_id]) if is_final_shard else []
                    )
                    continue
                if is_dcp_replicated_attention_group(group_spec):
                    if group_idx in active_groups:
                        group_local_block_ids[block_id_idx], group_remote_block_ids[block_id_idx] = (
                            self._get_kernel_block_ids(layer_indices, meta, group_idx, group_spec)
                        )
                    continue
                # Attention: expand to kernel blocks here. Remote is sliced from remote_first
                # (skips this rank's prefix-cached blocks) then expanded; local kernels are
                # located directly from CP rank + block index. This removes the need to pass
                # chunk_starts down to the transfer stage. A shard that pulls nothing has
                # n == 0, so both kernel lists naturally come out empty.
                _, remote_scale, kernel_size = group_kernel_params[group_idx]
                remote_logical = list(meta.remote_block_ids[kv_cache_group_id][remote_first:remote_stop])
                if local_cp_size > remote_cp_size:
                    remote_logical = [
                        block_id
                        for offset, block_id in enumerate(remote_logical)
                        if ((remote_first + offset) * remote_cp_size + shard_cp_rank) // r_blk % local_cp_size
                        == local_cp_rank
                    ]
                kernel_remote = expand_block_ids(remote_logical, remote_scale)
                kernel_local = self._local_kernel_ids_for_shard(
                    remote_first,
                    num_blocks_to_pull,
                    shard_cp_rank,
                    num_prefix_p_blocks,
                    first_d,
                    r_blk,
                    local_cp_size,
                    remote_cp_size,
                    remote_block_size,
                    kernel_size,
                    list(meta.local_block_ids[kv_cache_group_id]),
                )
                num_kernel_blocks = min(len(kernel_remote), len(kernel_local))
                group_remote_block_ids[block_id_idx] = kernel_remote[:num_kernel_blocks]

                group_local_block_ids[block_id_idx] = kernel_local[:num_kernel_blocks]
            remote_block_ids_list.append(tuple(group_remote_block_ids))
            local_block_ids_list.append(tuple(group_local_block_ids))

        tp_num_need_pulls = self._get_tp_num_need_pulls(prefill_tp_size)
        if self._is_hma_required or has_replicated_attention:
            # HMA: The final shard might be padded with Mamba ports;
            # the total port count is permitted to exceed the number required by attention.
            assert len(remote_handshake_port_list[0]) >= tp_num_need_pulls, (
                f"tp_num_need_pulls: {tp_num_need_pulls}, remote_handshake_port_list: {remote_handshake_port_list}"
            )
        else:
            assert tp_num_need_pulls == len(remote_handshake_port_list[0]), (
                f"tp_num_need_pulls: {tp_num_need_pulls}, remote_handshake_port_list: {remote_handshake_port_list}"
            )

        return remote_handshake_port_list, local_block_ids_list, remote_block_ids_list, shard_pulls

    def _get_dcp_shard_pulls(
        self,
        remote_handshake_port_list: list[list[int]],
        prefill_tp_size: int,
        remote_base_port: int,
        remote_pcp_size: int,
        req_id: str = "",
    ) -> list[list[list[GroupPull]]]:
        """Thin delegate for transfer_plan.dcp_shard_pulls."""
        return transfer_plan.dcp_shard_pulls(
            remote_handshake_port_list=remote_handshake_port_list,
            prefill_tp_size=prefill_tp_size,
            remote_base_port=remote_base_port,
            remote_pcp_size=remote_pcp_size,
            tp_size=self.tp_size,
            tp_rank=self.tp_rank,
            kv_group2layeridx=self.kv_group2layeridx,
            get_tp_num_need_pulls=self._get_tp_num_need_pulls,
            req_id=req_id,
            get_attention_group_num_need_pulls=self._get_attention_group_num_need_pulls,
            get_attention_group_remote_rank=self._get_attention_group_remote_rank,
        )

    def _uniform_group_pulls(
        self, ports: list[list[int]], prefill_tp_size: int, base_port: int
    ) -> list[list[list[GroupPull]]]:
        return transfer_plan.group_pulls_metadata(
            remote_handshake_port_list=ports,
            prefill_tp_size=prefill_tp_size,
            remote_base_port=base_port,
            prefill_pp_size=self._prefill_pp_size,
            kv_group2layeridx=self.kv_group2layeridx,
            tp_num_need_pulls=self._get_tp_num_need_pulls(prefill_tp_size),
        )

    def _get_hybrid_remote_rank_group_pulls(
        self,
        req_id: str,
        prefill_tp_size: int,
        tp_rank: int | None = None,
    ) -> tuple[list[int], dict[int, list[GroupPull]]]:
        """Thin delegate for transfer_plan.hybrid_remote_rank_group_pulls."""
        return transfer_plan.hybrid_remote_rank_group_pulls(
            req_id=req_id,
            prefill_tp_size=prefill_tp_size,
            tp_rank=tp_rank,
            default_tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            prefill_pp_size=self._prefill_pp_size,
            kv_group2layeridx=self.kv_group2layeridx,
            get_attention_group_num_need_pulls=self._get_attention_group_num_need_pulls,
            get_attention_group_num_key_value_heads=self._get_attention_group_num_key_value_heads,
            get_attention_group_remote_rank=self._get_attention_group_remote_rank,
        )

    def _get_hybrid_remote_port_send_num(
        self,
        req_id: str,
        meta: ReqMeta,
        prefill_tp_size: int,
    ) -> dict[int, RemotePortInfo]:
        remote_port_send_num: dict[int, RemotePortInfo] = {}
        num_prefill_workers = prefill_tp_size * self._prefill_pp_size
        for remote_rank in range(num_prefill_workers):
            remote_port = meta.remote_port + remote_rank
            remote_host, _ = self._get_remote_host_info_by_port(meta, remote_port)
            remote_port_send_num[remote_port] = {"num": 0, "host": remote_host}

        for decode_tp_rank in range(self.tp_size):
            remote_ranks, _ = self._get_hybrid_remote_rank_group_pulls(
                req_id,
                prefill_tp_size,
                decode_tp_rank,
            )
            for remote_rank in remote_ranks:
                port = meta.remote_port + remote_rank
                if port in remote_port_send_num:
                    remote_port_send_num[port]["num"] += 1
                else:
                    logger.warning("remote_rank %d is out of prefill workers range", remote_rank)

        return remote_port_send_num

    def _get_attention_group_num_need_pulls(self, group_spec: dict[str, Any], prefill_tp_size: int) -> int:
        return self._get_attention_group_num_need_pulls_for_decode_tp(group_spec, prefill_tp_size, self.tp_size)

    def _get_attention_group_num_need_pulls_for_decode_tp(
        self,
        group_spec: dict[str, Any],
        prefill_tp_size: int,
        decode_tp_size: int,
    ) -> int:
        num_key_value_heads = self._get_attention_group_num_key_value_heads(group_spec)
        num_d_block_heads = max(1, num_key_value_heads // decode_tp_size)
        num_p_block_heads = max(1, num_key_value_heads // prefill_tp_size)
        return num_d_block_heads // num_p_block_heads

    def _group_use_mla_rank_routing(self, group_spec: dict[str, Any]) -> bool:
        # MiniMax M3 index caches inherit MLAAttentionSpec only to preserve
        # their per-layer spec. Their TP layout is replicated, not MLA-sharded.
        if self._is_m3_index_cache_group(group_spec):
            return False
        spec_type = group_spec.get("kv_cache_spec_type", "")
        if spec_type not in ("MLAAttentionSpec", "AscendSFAIndexerCacheSpec"):
            return False
        return self.vllm_config.model_config.is_deepseek_mla

    def _get_attention_group_num_key_value_heads(self, group_spec: dict[str, Any]) -> int:
        def model_num_key_value_heads() -> int:
            num_key_value_heads = getattr(self, "num_key_value_heads", None)
            if isinstance(num_key_value_heads, int):
                return num_key_value_heads
            return self.vllm_config.model_config.get_total_num_kv_heads()

        spec_type = group_spec.get("kv_cache_spec_type", "")
        if spec_type == "AscendSFAIndexerCacheSpec" and not self.vllm_config.model_config.is_deepseek_mla:
            # MiniMax M3 index_cache: replicated per TP rank; use model KV head count for
            # routing table sizing (P8->D4 needs 4 decode slots), not spec num_kv_heads=1.
            return model_num_key_value_heads()
        kv_cache_spec = group_spec.get("kv_cache_spec", {})
        if isinstance(kv_cache_spec, dict):
            total_num_kv_heads = kv_cache_spec.get("total_num_kv_heads")
            if isinstance(total_num_kv_heads, int):
                return total_num_kv_heads
            for key in ("num_kv_heads", "num_key_value_heads"):
                num_key_value_heads = kv_cache_spec.get(key)
                if isinstance(num_key_value_heads, int):
                    return num_key_value_heads
            for spec in kv_cache_spec.values():
                if not isinstance(spec, dict):
                    continue
                for key in ("total_num_kv_heads", "num_kv_heads", "num_key_value_heads"):
                    num_key_value_heads = spec.get(key)
                    if isinstance(num_key_value_heads, int):
                        return num_key_value_heads
        return model_num_key_value_heads()

    def _get_attention_group_remote_rank(
        self,
        req_id: str,
        group_spec: dict[str, Any],
        prefill_tp_size: int,
        tp_rank: int | None = None,
    ) -> list[int]:
        if tp_rank is None:
            tp_rank = self.tp_rank
        num_key_value_heads = self._get_attention_group_num_key_value_heads(group_spec)
        num_group_pulls = self._get_attention_group_num_need_pulls(group_spec, prefill_tp_size)
        return self._get_remote_ranks_for_req(
            req_id,
            prefill_tp_size,
            num_key_value_heads=num_key_value_heads,
            tp_num_need_pulls=num_group_pulls,
            use_mla=self._group_use_mla_rank_routing(group_spec),
        )[tp_rank]

    def _add_group_source_ports(self, req_id: str, meta: ReqMeta, mappings: dict[int, list[list[int]]]) -> None:
        """Include each group's TP sources before counting completion signals."""
        prefill_tp_size = meta.remote_ptp_size or self._prefill_tp_size
        pcp_offset = self._get_selected_pcp_rank(req_id, meta.remote_pcp_size) * prefill_tp_size
        for spec, layers in self.kv_group2layeridx.values():
            if not is_dcp_replicated_attention_group(spec) or not layers:
                continue
            ranks_by_decode = self._get_remote_ranks_for_req(
                req_id,
                prefill_tp_size,
                num_key_value_heads=self._get_attention_group_num_key_value_heads(spec),
                tp_num_need_pulls=self._get_attention_group_num_need_pulls(spec, prefill_tp_size),
                use_mla=self._group_use_mla_rank_routing(spec),
            )
            for decode_port, head_shards in mappings.items():
                decode_rank = (decode_port - self.side_channel_port) % self.tp_size
                ports = {port for shards in head_shards for port in shards}
                for rank in ranks_by_decode[decode_rank]:
                    pp_rank, tp_rank = divmod(rank, prefill_tp_size)
                    port = meta.remote_port + pp_rank * meta.remote_pcp_size * prefill_tp_size + pcp_offset + tp_rank
                    if port not in ports:
                        # One entry per CP shard preserves the mapping's
                        # rectangular shape. Only one pull carries group blocks;
                        # every entry participates in the source's done count.
                        head_shards.append([port] * len(head_shards[0]))
                        ports.add(port)

    def _get_sfa_replicate_k_block_ids(self, meta: ReqMeta) -> tuple[BlockIds, BlockIds]:
        """Thin delegate for transfer_plan.sfa_replicate_k_block_ids."""
        return transfer_plan.sfa_replicate_k_block_ids(
            meta=meta,
            use_sfa_sparse=self.use_sfa_sparse,
            enable_sfa_dcp_replicated_indexer=self.enable_sfa_dcp_replicated_indexer,
            dcp_size=self.dcp_size,
            block_size=self.block_size,
        )

    def start_load_kv(self, metadata: MooncakeConnectorMetadata):
        """Start loading KV blocks from remote engine."""
        if self.kv_send_thread is not None:
            # P already freed these blocks. Reporting finished_sending would
            # ask the scheduler to free the same request a second time.
            for req_id in metadata.discarded_sends:
                self.kv_send_thread.discard_request(req_id)

        for req_id in metadata.reqs_in_batch:
            if self.kv_send_thread is not None:
                self.kv_send_thread.task_tracker.add_req_to_process(req_id)
            if self.kv_recv_thread is not None:
                self.kv_recv_thread.task_tracker.add_req_to_process(req_id)

        for req_id, meta in metadata.requests.items():
            if meta.do_virtual:
                if self.kv_recv_thread is not None:
                    self.kv_recv_thread.task_tracker.add_not_transfer_request(req_id)
                continue
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "start_load_kv for request %s from remote engine %s. "
                    "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                    req_id,
                    meta.remote_engine_id,
                    len(meta.local_block_ids),
                    len(meta.remote_block_ids),
                )

            remote_req_id = meta.remote_request_id
            prefill_tp_size: int = meta.remote_ptp_size if meta.remote_ptp_size is not None else self._prefill_tp_size
            (
                local_block_ids_replicate_k,
                remote_block_ids_replicate_k,
            ) = self._get_sfa_replicate_k_block_ids(meta)

            (
                remote_handshake_port_list,
                local_block_ids_list,
                remote_block_ids_list,
                group_pulls_list,
            ) = self._get_kv_split_metadata(remote_req_id, meta)
            has_replicate_k_blocks = any(local_block_ids_replicate_k) and any(remote_block_ids_replicate_k)
            remote_transfer_ports = [port for remote_ports in remote_handshake_port_list for port in remote_ports]
            replicate_k_transfer_port = (
                remote_transfer_ports[0] if has_replicate_k_blocks and remote_transfer_ports else None
            )
            if meta.remote_dcp_size > 1:
                remote_port_send_num = self.remote_port_send_num[meta.remote_engine_id]
            elif self._is_hma_required and meta.remote_pcp_size <= 1:
                remote_port_send_num = self._get_hybrid_remote_port_send_num(
                    remote_req_id,
                    meta,
                    prefill_tp_size,
                )
            else:
                remote_port_send_num = None

            for shard_idx, remote_ports in enumerate(remote_handshake_port_list):
                for remote_tp_offset, remote_handshake_port in enumerate(remote_ports):
                    assert self.kv_recv_thread is not None
                    remote_host, remote_engine_id = self._get_remote_host_info_by_port(meta, remote_handshake_port)
                    local_block_ids_replicate_k_for_port = (
                        local_block_ids_replicate_k
                        if replicate_k_transfer_port is not None and remote_handshake_port == replicate_k_transfer_port
                        else None
                    )
                    remote_block_ids_replicate_k_for_port = (
                        remote_block_ids_replicate_k
                        if replicate_k_transfer_port is not None and remote_handshake_port == replicate_k_transfer_port
                        else None
                    )
                    group_pulls = group_pulls_list[shard_idx][remote_tp_offset]
                    if has_replicate_k_blocks and remote_handshake_port != replicate_k_transfer_port:
                        # The indexer is replicated, not an attention DCP shard.
                        # Other ports must not overwrite its full-cache transfer.
                        group_pulls = [
                            pull
                            for pull in group_pulls
                            if self.kv_group2layeridx[pull.group_id][0]["kv_cache_spec_type"]
                            != "AscendSFAIndexerCacheSpec"
                        ]
                    planning_error = None
                    try:
                        group_pulls = plan_mamba_group_pulls(
                            group_pulls,
                            self.kv_group2layeridx,
                            local_block_ids_list[shard_idx],
                            remote_block_ids_list[shard_idx],
                            block_size_scale=self.block_size_scale,
                            mamba_cache_mode=get_mamba_cache_mode(self.vllm_config.cache_config),
                            num_speculative_tokens=(
                                self.vllm_config.speculative_config.num_speculative_tokens
                                if self.vllm_config.speculative_config is not None
                                else 0
                            ),
                        )
                    except Exception as error:
                        # Keep invalid metadata inside the per-request failure
                        # boundary, including completion and P-side cleanup.
                        planning_error = str(error)
                    self.kv_recv_thread.add_request(
                        request_id=req_id,
                        remote_request_id=remote_req_id,
                        local_block_ids=local_block_ids_list[shard_idx],
                        remote_block_ids=remote_block_ids_list[shard_idx],
                        group_pulls=group_pulls,
                        remote_engine_id=remote_engine_id,
                        remote_host=remote_host,
                        remote_handshake_port=remote_handshake_port,
                        remote_port_send_num=remote_port_send_num,
                        num_computed_tokens=meta.num_computed_tokens,
                        all_task_done=(
                            shard_idx == len(remote_handshake_port_list) - 1
                            and remote_tp_offset == len(remote_ports) - 1
                        ),
                        shard_idx=shard_idx,
                        remote_block_size=meta.remote_block_size,
                        local_block_ids_replicate_k=local_block_ids_replicate_k_for_port,
                        remote_block_ids_replicate_k=remote_block_ids_replicate_k_for_port,
                        awaiting_kvs=meta.num_external_tokens > 0,
                        planning_error=planning_error,
                    )

        if self.kv_send_thread is not None and self.dcp_size == 1:
            for req_id, delay_start_time in metadata.requests_to_send.items():
                # Unused PCP replicas report completion locally; only transfer
                # sources wait for the D-side completion signal.
                selected_pcp_rank = self._get_selected_pcp_rank(req_id, self.pcp_size)
                if self.pcp_rank == selected_pcp_rank and self.tp_rank in self._prefill_get_remote_rank(req_id):
                    self.kv_send_thread.add_delayed_request(req_id, delay_start_time)
                else:
                    self.kv_send_thread.add_not_transfer_request(req_id)

        if self.kv_send_thread is not None and self.dcp_size > 1:
            for req_id, delay_start_time in metadata.requests_to_send.items():
                self.kv_send_thread.add_delayed_request(req_id, delay_start_time)

    def _get_tp_num_need_pulls(self, prefill_tp_size: int | None) -> int:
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

    @staticmethod
    def _get_selected_pcp_rank(req_id: str, pcp_size: int) -> int:
        if pcp_size == 1:
            return 0
        # P and D use the P request ID to select the same replica, independently
        # of TP routing.
        return random.Random(string_to_int64_hash(f"pcp:{req_id}")).randrange(pcp_size)

    def _get_remote_host_info_by_port(self, meta: ReqMeta, remote_handshake_port: int) -> tuple[str, str]:
        return transfer_plan.remote_host_info_by_port(
            meta, remote_handshake_port, kv_port=self.vllm_config.kv_transfer_config.kv_port
        )

    def _prefill_get_remote_rank(self, req_id: str) -> list[int]:
        if self._is_hma_required:
            prefill_ranks: set[int] = set()
            for group_spec, layer_indices in self.kv_group2layeridx.values():
                if layer_indices:
                    prefill_ranks.update(self._get_prefill_ranks_for_group(req_id, group_spec))
            return sorted(prefill_ranks)
        return sum(self._get_remote_ranks_for_req(req_id), [])

    def _get_prefill_ranks_for_group(self, req_id: str, group_spec: dict[str, Any]) -> set[int]:
        if group_spec["kv_cache_spec_type"] == "MambaSpec":
            assert self._prefill_tp_size % self._decode_tp_size == 0, (
                f"Hybrid Mamba prefill tp size({self._prefill_tp_size}) must be divisible by "
                f"decode tp size({self._decode_tp_size})."
            )
            return set(range(self._prefill_tp_size * self._prefill_pp_size))

        num_key_value_heads = self._get_attention_group_num_key_value_heads(group_spec)
        num_group_pulls = self._get_attention_group_num_need_pulls_for_decode_tp(
            group_spec,
            self._prefill_tp_size,
            self._decode_tp_size,
        )
        remote_ranks_by_decode_rank = self._get_remote_ranks_for_req(
            req_id,
            self._prefill_tp_size,
            num_key_value_heads=num_key_value_heads,
            tp_num_need_pulls=num_group_pulls,
            use_mla=self._group_use_mla_rank_routing(group_spec),
        )
        return {rank for remote_ranks in remote_ranks_by_decode_rank for rank in remote_ranks}

    def _get_remote_rank(self, req_id: str, prefill_tp_size: int | None = None) -> list[int]:
        return self._get_remote_ranks_for_req(req_id, prefill_tp_size)[self.tp_rank]

    def _get_remote_ranks_for_req(
        self,
        req_id: str,
        prefill_tp_size: int | None = None,
        num_key_value_heads: int | None = None,
        tp_num_need_pulls: int | None = None,
        use_mla: bool | None = None,
    ) -> list[list[int]]:
        if prefill_tp_size is None:
            prefill_tp_size = self._prefill_tp_size
        model_mla = self.vllm_config.model_config.is_deepseek_mla
        if num_key_value_heads is None:
            num_key_value_heads = 1 if model_mla or self.use_sparse else self.num_key_value_heads
        if tp_num_need_pulls is None:
            tp_num_need_pulls = self._get_tp_num_need_pulls(prefill_tp_size)
        return transfer_plan.remote_ranks_for_req(
            req_id=req_id,
            prefill_tp_size=prefill_tp_size,
            decode_tp_size=self._decode_tp_size,
            prefill_pp_size=self._prefill_pp_size,
            num_key_value_heads=num_key_value_heads,
            tp_num_need_pulls=tp_num_need_pulls,
            use_mla=model_mla if use_mla is None else use_mla,
            use_sparse=self.use_sparse,
        )
