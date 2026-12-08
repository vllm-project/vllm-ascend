from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed import (
    get_pcp_group,
    get_tp_group,
)
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    get_attention_load_gate,
    reset_attention_load_gate,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    get_backend_class,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import (
    DSparkPrefixCache,
    DSparkPrefixKeys,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVTransferThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    KVCacheStoreLayerSendingThreadBase,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LayerwiseCacheConfig,
    get_layerwise_kv_cache_specs,
    get_layerwise_reuse_layout,
    has_shared_kv_sources,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
    SharedBlockData,
    get_partial_block_index,
    masked_block_runs,
    sliding_window_pages,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import make_data_plane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
    LAYERWISE_READ_LEASE_TTL_MS,
    MEMCACHE_SSD_HIT_GVA,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    ReqMeta,
    block_hash_to_str,
    get_block_hashes,
    get_group_block_size,
    infer_dcp_mismatch_info,
    is_kv_save_role,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker
from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel

if TYPE_CHECKING:
    from .planes.block_key_offload import BlockKeySnapshot


class LayerwiseKVPoolWorker(BaseKVPoolWorker):
    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        self.external_slot_release_waiter: Callable[[int], None] | None = None
        self._put_started_keys: set[str] = set()
        self._put_started_keys_lock = threading.Lock()
        self._load_session_lock = threading.Lock()
        self._layer_load_aborted = threading.Event()
        self._layerwise_session_tracker = LayerwiseSessionTracker()
        self._current_layerwise_request_ids: set[str] = set()
        self._current_layerwise_last_chunk_req_ids: set[str] = set()
        self._completed_boundary_saves: dict[int, int] = {}
        self._gva_boundary_workspace: torch.Tensor | None = None
        self._boundary_sender: KVCacheStoreLayerSendingThread | None = None
        self._boundary_sender_unavailable = False
        self._gva_boundary_keys: set[str] = set()
        self._boundary_put_keys: set[str] = set()
        self._boundary_put_keys_lock = threading.Lock()
        self._gva_boundary_pending: tuple[threading.Event, list[int]] | None = None
        # (tag, req_id, group_id, start_block, end_block) -> runs, cleared per
        # step in process_layer_data(). masked_block_runs inputs are
        # layer-invariant, so only the first layer pays the O(blocks) scan.
        self._masked_runs_cache: dict[tuple[str, str, int, int, int], list[tuple[int, int]]] = {}
        self._dspark_prefix_keys: DSparkPrefixKeys | None = None
        self.dspark_prefix_cache: DSparkPrefixCache | None = None
        self._init_layerwise_config()

    def _init_kv_transfer_config(self, vllm_config, extra_config, use_layerwise, kv_cache_config) -> None:
        backend_name = extra_config.get("backend", "mooncake").lower()
        self.layerwise_backend = get_backend_class(backend_name)
        self.layerwise_data_plane = (
            self.layerwise_backend.layerwise_data_plane if self.layerwise_backend is not None else None
        )
        self.use_block_key_layerwise = self.layerwise_data_plane == "block_key"
        self.use_layerwise_transfer = self.layerwise_data_plane == "gva"
        self.has_shared_kv = has_shared_kv_sources(vllm_config)
        # Limit early submission to eager forward with independent KV sources.
        self._enable_early_tail_save = (
            use_layerwise
            and backend_name == "memcache"
            and not self.has_shared_kv
            and vllm_config.model_config.enforce_eager
        )
        self._step_load_keys: set[str] = set()
        # Request ID -> cache group ID -> request block index -> private pool key.
        self._snapshot_keys: dict[str, dict[int, dict[int, str]]] = {}
        self._snapshot_batch_id: str | None = None
        self._block_key_snapshots: dict[str, dict[int, dict[int, BlockKeySnapshot]]] = {}
        super()._init_kv_transfer_config(vllm_config, extra_config, use_layerwise, kv_cache_config)
        self.block_key_hybrid = self.use_block_key_layerwise and (self.use_hybrid or self.enable_partial_hash_hits)
        self._dspark_draft_layer_names = set(getattr(kv_cache_config, "dspark_draft_layer_names", ()))
        self.dflash_draft_layer_names = (
            frozenset(getattr(kv_cache_config, "dflash_draft_layer_names", ()))
            if self.use_layerwise_transfer
            else frozenset()
        )
        self._dflash_save_pending = False
        if (
            self.backend_name != "memcache"
            and not self.use_block_key_layerwise
            and len(self.cacheable_group_ids) != len(self.original_block_size)
        ):
            raise ValueError("AscendStore private KV state requires Mooncake block-key or non-layerwise transfer")
        self.layerwise_keys = (
            self.layerwise_backend.bind_layerwise_keys(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                model_name=self.model_name,
                use_hybrid=self.use_hybrid,
                grouped_block_size=self.grouped_block_size,
            )
            if self.layerwise_backend is not None and self.layerwise_data_plane is not None
            else None
        )
        # The plane routes the plane-specific parts of each transfer step; it
        # resolves worker helpers at call time, so post-init flag adjustments
        # in tests keep affecting it.
        self._data_plane = make_data_plane(self)

    def _compute_use_hybrid(self, vllm_config, kv_cache_groups) -> bool:
        return super()._compute_use_hybrid(vllm_config, kv_cache_groups) or (
            self.use_block_key_layerwise and kv_cache_groups is not None and len(kv_cache_groups) > 1
        )

    def _get_num_local_layers(self) -> int:
        if not self.use_block_key_layerwise and self.pp_size > 1:
            return self.layerwise_key_layers or self.num_layers
        return self.num_layers

    def _init_key_head_config(self, model_config) -> None:
        super()._init_key_head_config(model_config)
        if self.tp_mismatch:
            raise ValueError(
                f"TP mismatch (local_tp={self.tp_size}, peer_tp={self.peer_tp_size}) "
                "is not supported with layerwise KV transfer (use_layerwise=True). "
                "The layerwise threads do not implement TP-mismatch handling."
            )
        if self.dcp_size > 1 and self.pcp_size == 1:
            expected_dcp_rank = self.tp_rank % self.dcp_size
            if expected_dcp_rank != self.dcp_rank:
                raise ValueError(
                    f"Layerwise DCP rank mapping mismatch: tp_rank={self.tp_rank}, "
                    f"dcp_size={self.dcp_size} maps to dcp_rank={expected_dcp_rank}, "
                    f"but the DCP group reports {self.dcp_rank}."
                )
        # Both PD sides must derive the same GVA shard layout.
        if self.kv_role in ("kv_producer", "kv_consumer") and infer_dcp_mismatch_info(
            self.kv_role, self._extra_config, self.dcp_size, self.pcp_size
        ):
            peer_role = "prefill" if self.kv_role == "kv_consumer" else "decode"
            raise ValueError(
                f"Decode-context-parallel mismatch in PD-disaggregation "
                f"(local dcp_size={self.dcp_size}, local pcp_size={self.pcp_size}, "
                f"peer role={peer_role}) is not supported with layerwise KV "
                f"transfer. Both the producer and consumer must use the same "
                f"dcp_size/pcp_size so the layerwise GVA shard layout is consistent."
            )

    def _init_layerwise_config(self) -> None:
        reuse_layout = get_layerwise_reuse_layout(self.kv_cache_config)

        # Build mapping: physical_layer -> [(group_id, layer_idx_in_group), ...]
        # layer_idx_in_group is the index of the physical layer within the
        # group (not the index in layer_names). Multiple cache names at the
        # same physical layer are treated as entries of one layer.
        self.physical_layer_to_group_layers: dict[int, list[tuple[int, int]]] = {}
        self._global_to_local_layer: dict[int, int] = {}
        self._reused_layers_by_group: dict[int, set[int]] = {}
        self._recurrent_layers: set[int] = set()
        stage_num_layers = self.num_layers
        dflash_draft_names = set(getattr(self, "dflash_draft_layer_names", ()))
        self._dflash_draft_start_layer: int | None = None
        # Defaults for partial initialization (unit tests construct the worker
        # without the full _init_parallelism_info path).
        if not hasattr(self, "layerwise_key_layers"):
            self.layerwise_key_layers = 0
            self.layerwise_key_layer_offset = 0

        # Layerwise pool-key layer addressing. Without pipeline parallel the
        # key space is the local layer range [0, num_layers) with offset 0
        # (identical to previous releases). With PP>1 each stage emits global
        # layer ids derived from its actual stage start, so producers and
        # consumers share one global layer key space regardless of which
        # stage computed the layer.
        if getattr(self, "pp_size", 1) > 1 and getattr(self, "total_layers", None) is not None:
            self.layerwise_key_layers = self.num_layers
            self.layerwise_key_layer_offset = self.pp_layer_offset
            logger.info(
                "Layerwise PP key space: stage %d/%d writes global layers [%d, %d) (total %d).",
                self.pp_rank,
                self.pp_size,
                self.layerwise_key_layer_offset,
                self.layerwise_key_layer_offset + self.num_layers,
                self.total_layers,
            )
        else:
            self.layerwise_key_layers = self.num_layers
            self.layerwise_key_layer_offset = 0

        if self.kv_cache_config is not None:
            draft_names = getattr(self, "_dspark_draft_layer_names", ())
            layer_specs = get_layerwise_kv_cache_specs(self.kv_cache_config)
            target_specs = {name: spec for name, spec in layer_specs.items() if name not in draft_names}
            if draft_names and reuse_layout is None and getattr(self, "_dspark_prefix_keys", None) is None:
                # Draft KV stays in the pool and must be saved after the speculator writes it.
                dflash_draft_names.update(draft_names)
                self._dspark_draft_layer_names = draft_names = set()
                target_specs = layer_specs
            physical_layers = {
                self._extract_physical_layer_index(layer_name)
                for group_spec in self.kv_cache_config.kv_cache_groups
                for layer_name in group_spec.layer_names
                if layer_name not in draft_names
            }
            incoming_mirrors = set()
            if getattr(self, "has_shared_kv", False):
                if self.pp_size > 1 and self.pp_layer_end is not None:
                    start = self.pp_layer_offset
                    incoming_mirrors = {layer for layer in physical_layers if layer < start}
                    physical_layers.difference_update(incoming_mirrors)
                    physical_layers.update(range(start, self.pp_layer_end))
                    self.num_layers = len(physical_layers)
                else:
                    # Execution layers include holes; group ordinals stay dense.
                    physical_layers.update(range(getattr(self.hf_config, "num_hidden_layers", self.num_layers)))
                    self.num_layers = max(physical_layers) + 1
            if physical_layers:
                self._global_to_local_layer = {
                    global_layer: local_layer for local_layer, global_layer in enumerate(sorted(physical_layers))
                }
                # PP receive writes incoming mirrors before the first local forward.
                # Service their prefix transfers there without inventing a callback.
                self._global_to_local_layer.update(dict.fromkeys(incoming_mirrors, 0))
                if getattr(self, "use_layerwise", False) or self.use_layerwise_transfer:
                    self._recurrent_layers = {
                        self._global_to_local_layer[self._extract_physical_layer_index(name)]
                        for name, spec in target_specs.items()
                        if isinstance(spec, MambaSpec)
                    }
                effective_num_layers = max(self.num_layers, len(physical_layers))
                if effective_num_layers != self.num_layers:
                    logger.info(
                        "KVPoolWorker: updated num_layers %d -> %d from cache group layout.",
                        self.num_layers,
                        effective_num_layers,
                    )
                    self.num_layers = effective_num_layers
                # Connector defers these DFlash/DSpark layers to finish_forward and wait_for_save.
                self.dflash_draft_layer_names = frozenset(target_specs.keys() & dflash_draft_names)
                self._init_dflash_draft_layers(self.dflash_draft_layer_names)
        if self.kv_cache_config is not None and self.num_kv_cache_groups > 1:
            for group_id, group_spec in enumerate(self.kv_cache_config.kv_cache_groups):
                if group_id not in self.cacheable_group_ids:
                    continue
                physical_layers = set()
                for layer_name in group_spec.layer_names:
                    if layer_name in draft_names:
                        continue
                    physical_layer = self._extract_physical_layer_index(layer_name)
                    physical_layers.add(self._global_to_local_layer[physical_layer])
                phys_to_layer_idx = {
                    physical_layer: layer_index for layer_index, physical_layer in enumerate(sorted(physical_layers))
                }

                # Add one entry per unique physical layer (no duplicates)
                for physical_layer, layer_idx_in_group in phys_to_layer_idx.items():
                    existing = self.physical_layer_to_group_layers.setdefault(physical_layer, [])
                    entry = (group_id, layer_idx_in_group)
                    if entry not in existing:
                        existing.append(entry)

                if getattr(self, "use_layerwise", False) or self.use_layerwise_transfer:
                    logger.info(
                        "layerwise group %d: %d layer_names, %d unique physical layers",
                        group_id,
                        len(group_spec.layer_names),
                        len(phys_to_layer_idx),
                    )

        self.layer_load_tasks: list[list[LayerTransferTask]] = [[] for _ in range(self.num_layers)]
        self.layer_save_tasks: list[list[LayerTransferTask]] = [[] for _ in range(self.num_layers)]
        self.layer_load_finished_events: list[threading.Event] | None = None
        self.layer_save_finished_events: list[threading.Event] | None = None

        self.next_layer_to_submit = 0
        self.layerwise_offload = False
        self.prefetch_layer_map: dict[int, tuple[int, ...]] = {}
        if reuse_layout is not None:
            self.prefetch_layer_map = self._remap_layout_to_stage_local(
                reuse_layout.prefetch_layer_map, self._global_to_local_layer
            )
            self.layerwise_offload = reuse_layout.has_layer_reuse
            self.num_prefetch_layers = reuse_layout.num_prefetch_layers
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups):
                layers = {
                    self._global_to_local_layer[reuse_layout.cache_layer_indices[name]]
                    for name in group.layer_names
                    if name in reuse_layout.reused_cache_names
                }
                if layers:
                    self._reused_layers_by_group[group_id] = layers
        elif self.use_layerwise_transfer:
            stage_start = self.layerwise_key_layer_offset
            stage_layers = range(stage_start, stage_start + stage_num_layers)
            total_layers = getattr(self, "total_layers", None)
            base_layers = getattr(self.hf_config, "num_hidden_layers", stage_num_layers)
            layerwise_settings = LayerwiseCacheConfig.parse(
                total_layers if isinstance(total_layers, int) else base_layers,
                self._extra_config,
                stage_layers=stage_layers,
            )
            self.num_prefetch_layers = layerwise_settings.num_prefetch_layers
        else:
            self.num_prefetch_layers = 2
            if self.use_layerwise:
                prefetch_layers = self._extra_config.get("layerwise_prefetch_layers", 2)
                if isinstance(prefetch_layers, bool):
                    raise ValueError("layerwise_prefetch_layers must be a positive integer")
                try:
                    self.num_prefetch_layers = int(prefetch_layers)
                except (TypeError, ValueError) as exc:
                    raise ValueError("layerwise_prefetch_layers must be a positive integer") from exc
                if self.num_prefetch_layers <= 0:
                    raise ValueError("layerwise_prefetch_layers must be a positive integer")
        self.sync_save_events: list[torch.npu.Event] | None = None

        logger.info(
            "layerwise config: num_layers=%d num_groups=%d physical_layer_to_group_layers_sample=%s",
            self.num_layers,
            self.num_kv_cache_groups,
            {k: v for k, v in list(self.physical_layer_to_group_layers.items())[:3]},
        )

    def _init_dflash_draft_layers(self, draft_names: frozenset[str]) -> None:
        # Only ordinary-pool layers participate; companion caches own the rest.
        # DSpark attention hooks and SWA caches name the same physical layer differently.
        self.dflash_draft_layer_indices = frozenset(self._extract_physical_layer_index(name) for name in draft_names)
        draft_layers = {self._global_to_local_layer[layer] for layer in self.dflash_draft_layer_indices}
        if not draft_layers:
            return
        first_draft_layer = min(draft_layers)
        if draft_layers != set(range(first_draft_layer, self.num_layers)):
            raise ValueError("DFlash draft layers must follow target layers in the pool")
        self._dflash_draft_start_layer = first_draft_layer

    @staticmethod
    def _remap_layout_to_stage_local(
        prefetch_layer_map: dict[int, tuple[int, ...]],
        global_to_local: dict[int, int],
    ) -> dict[int, tuple[int, ...]]:
        """Translate a global-indexed reuse layout to stage-local indices."""
        return {
            global_to_local[layer]: tuple(global_to_local[source] for source in sources)
            for layer, sources in prefetch_layer_map.items()
        }

    def _build_group_layer_builders(self) -> list[LayerBatchBuilder]:
        builders = []
        # Sync layerwise_key_layers with the (possibly updated) num_layers.
        # When num_kv_cache_groups == 1 and extra layers (e.g. MTP or
        # spec-decode draft layers) are present, num_layers is updated in
        # register_kv_caches to include them; the key layer count must follow
        # or those extra layers are skipped during the save/load lifecycle. A
        # pool object owns a stage-local payload; hook counts stay local under PP.
        if (
            self.use_block_key_layerwise
            or (self.num_kv_cache_groups == 1 and getattr(self, "pp_size", 1) == 1)
            or (self.use_layerwise_transfer and getattr(self, "pp_size", 1) > 1)
        ):
            self.layerwise_key_layers = self.num_layers
        for group_id in range(self.num_kv_cache_groups):
            group_num_layers = self.group_num_layers.get(group_id, self.num_layers)
            group_page_size = (
                sum(self.group_block_len[group_id])
                if self.use_block_key_layerwise
                else self._global_group_alloc_size(group_id)
            )
            # Byte offsets within each GVA object:
            #   PP: stages have distinct keys, so no PP byte offset is added.
            #   DCP (shard-major): ranks sharing head_or_tp_rank (put_step>1)
            #       hold different context shards of the same logical block
            #       and share ONE region; shard d's payload starts at d * shard_stride
            #       within [d * shard_stride, (d+1) * shard_stride), where the stride
            #       is the group byte total aligned up to the GVA hugepage
            #       size (unaligned strides yield misaligned GVA addresses).
            #       With put_step == 1 every rank owns a distinct region key
            #       and no shard separation is needed.
            layer_byte_offset = 0
            gbl = self.group_block_len.get(group_id) or []
            if not self.use_block_key_layerwise and gbl and group_num_layers > 0:
                if self.dcp_size > 1 and self.put_step > 1:
                    # Derive shard origins from the same aligned allocation size.
                    shard_stride = group_page_size // self.dcp_size
                    shard_idx = self.dcp_rank
                    layer_byte_offset += shard_idx * shard_stride
            builders.append(
                LayerBatchBuilder(
                    self.token_database,
                    group_page_size,
                    group_num_layers,
                    group_id=group_id,
                    layer_byte_offset=layer_byte_offset,
                )
            )
        return builders

    def configure_dspark_prefix_cache(self, keys: DSparkPrefixKeys) -> None:
        self._dspark_prefix_keys = keys
        self._dspark_draft_layer_names = set(getattr(self.kv_cache_config, "dspark_draft_layer_names", ()))
        assert self.kv_cache_config is not None
        # Companion objects own draft-only groups; retain original group IDs
        # and the existing cacheability policy for the ordinary target pool.
        self.cacheable_group_ids = [
            group_id
            for group_id in self.cacheable_group_ids
            if any(
                name not in self._dspark_draft_layer_names
                for name in self.kv_cache_config.kv_cache_groups[group_id].layer_names
            )
        ]
        # A non-reuse initial plan may have included draft physical layers.
        # Reset the target hook extent before rebuilding its separate view.
        self.num_layers = len(
            {
                self._extract_physical_layer_index(name)
                for group in self.kv_cache_config.kv_cache_groups
                for name in group.layer_names
                if name not in self._dspark_draft_layer_names
            }
        )
        self._init_layerwise_config()

    def shutdown(self) -> None:
        if self._closed:
            return
        boundary_sender = getattr(self, "_boundary_sender", None)
        if boundary_sender is not None:
            with suppress(RuntimeError):
                self._finish_gva_boundary_snapshot(wait=True)
        threads = [
            thread for thread in (self.kv_send_thread, self.kv_recv_thread, boundary_sender) if thread is not None
        ]
        for thread in threads:
            thread.stop()
        for thread in threads:
            if thread.is_alive():
                thread.join()
        try:
            if self._step_load_keys:
                result = self.m_store.batch_remove_lease(list(self._step_load_keys))
                if result != 0:
                    logger.error("AscendStore shutdown lease cleanup returned %s", result)
                self._step_load_keys.clear()
        finally:
            self.m_store.close()
        self._closed = True

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        """Accept the MultiConnector composite slot-release waiter.

        Only the layerwise transfer mode has receive threads waiting on an
        externally supplied slot-release callback, so the gate lives here
        (at the data-plane consumer) instead of at the connector proxy.
        """
        if not (self.use_layerwise_transfer or self.layerwise_offload):
            return False
        self.external_slot_release_waiter = waiter
        # The receive thread snapshots the waiter at construction; if it is
        # already running, hand the waiter over directly so a late
        # registration still takes effect.
        if isinstance(self.kv_recv_thread, KVCacheStoreLayerRecvingThread):
            self.kv_recv_thread.external_slot_release_waiter = waiter
        return True

    def _start_kv_transfer_threads(self) -> None:
        if self.use_layerwise_transfer:
            self.m_store.ensure_initialized()
        elif self.use_block_key_layerwise:
            self.m_store.validate_layerwise_support()
        if len(self.layer_load_tasks) != self.num_layers:
            self.layer_load_tasks = [[] for _ in range(self.num_layers)]
            self.layer_save_tasks = [[] for _ in range(self.num_layers)]
        if self._transfer_threads_started:
            return
        self.layer_load_finished_events = [threading.Event() for i in range(self.num_layers)]
        self.layer_save_finished_events = [threading.Event() for i in range(self.num_layers)]
        self.sync_save_events = [torch.npu.Event() for i in range(self.num_layers)]
        can_save = is_kv_save_role(self.kv_role, self.save_decode_cache)
        if (self.use_block_key_layerwise or self.use_layerwise_transfer) and can_save:
            ready_event_sending = threading.Event()
            self.kv_send_thread = KVCacheStoreLayerSendingThread(
                self.m_store,
                self.token_database,
                self.block_size,
                self.tp_rank,
                self.dcp_size,
                self.page_size_bytes,
                ready_event_sending,
                self.num_layers,
                self.layer_save_finished_events,
                self.sync_save_events,
                group_builders=self._build_group_layer_builders(),
                put_started_keys=self._put_started_keys,
                put_started_keys_lock=self._put_started_keys_lock,
                session_tracker=self._layerwise_session_tracker if self.use_block_key_layerwise else None,
                raise_on_transfer_failure=self.layerwise_offload,
                invalid_block_ids=self._invalid_block_ids,
                invalid_block_ids_lock=self._invalid_block_ids_lock,
            )
            self.kv_send_thread.start()
            ready_event_sending.wait()
        ready_event = threading.Event()
        self.kv_recv_thread = KVCacheStoreLayerRecvingThread(
            self.m_store,
            self.token_database,
            self.block_size,
            self.tp_rank,
            self.dcp_size,
            self.page_size_bytes,
            ready_event,
            self.layer_load_finished_events,
            self.layer_save_finished_events,
            self.sync_save_events,
            self.num_layers,
            group_builders=self._build_group_layer_builders(),
            external_slot_release_waiter=self.external_slot_release_waiter,
            save_failure_checker=(self.kv_send_thread.raise_if_failed if self.kv_send_thread is not None else None),
            invalid_block_ids=self._invalid_block_ids,
            invalid_block_ids_lock=self._invalid_block_ids_lock,
            load_abort_event=self._layer_load_aborted,
            load_session_lock=self._load_session_lock,
        )
        self.kv_recv_thread.save_disabled = self._save_disabled
        if self.kv_send_thread is not None:
            self.kv_send_thread.save_disabled = self._save_disabled
        self.kv_recv_thread.start()
        ready_event.wait()
        self._transfer_threads_started = True

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self.use_recoverssm:
            kv_caches = self._recoverssm_store_caches(kv_caches)
        draft_names = set(getattr(self, "_dspark_draft_layer_names", ()))
        draft_caches = {name: cache for name, cache in kv_caches.items() if name in draft_names}
        target_caches = (
            {name: cache for name, cache in kv_caches.items() if name not in draft_names} if draft_names else kv_caches
        )
        self._set_num_blocks(target_caches)
        self._register_dspark_prefix_cache(draft_caches)
        auxiliary_caches = draft_caches if getattr(self, "dspark_prefix_cache", None) is not None else None
        self._register_kv_caches(target_caches, auxiliary_caches, draft_names)

    def _register_dspark_prefix_cache(self, draft_caches: dict[str, torch.Tensor]) -> None:
        prefix_keys: DSparkPrefixKeys | None = getattr(self, "_dspark_prefix_keys", None)
        if prefix_keys is not None and self.pp_rank == self.pp_size - 1:
            self.dspark_prefix_cache = DSparkPrefixCache(
                prefix_keys,
                self.m_store,
                self.tp_rank,
                self.block_size,
                self.hash_block_size,
                self._copy_dspark_prefix,
            )
            assert self.kv_cache_config is not None
            layer_group_ids = {
                name: group_id
                for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups)
                for name in group.layer_names
                if name in self._dspark_draft_layer_names
            }
            self.dspark_prefix_cache.register(draft_caches, layer_group_ids, self.original_block_size, self.num_blocks)

    def _copy_dspark_prefix(self, gvas: Any, addrs: Any, sizes: Any, direction: int) -> int:
        assert isinstance(self.kv_recv_thread, KVTransferThread)
        return self.kv_recv_thread._batch_copy(gvas, addrs, sizes, direction)

    def start_load_kv(self, metadata: AscendConnectorMetadata) -> None:
        # wait_for_layer_load submits loads from tasks prepared at bind.
        # A deferred call must not reset state between target and MTP.
        return

    def get_finished(self, finished_req_ids: set[str], meta: AscendConnectorMetadata) -> tuple[set[str], set[str]]:
        if self._snapshot_keys or self._block_key_snapshots:
            for req_id in finished_req_ids | meta.preempted_req_ids:
                self._snapshot_keys.pop(req_id, None)
                self._block_key_snapshots.pop(req_id, None)
        if self._step_load_keys:
            if self.kv_recv_thread is not None:
                self._drain_attention_transfers(full=True)
            keys, self._step_load_keys = list(self._step_load_keys), set()
            result = self.m_store.batch_remove_lease(keys)
            if result != 0:
                logger.error("AscendStore lease cleanup returned %s; backend TTL will reclaim leases", result)
        if self.use_block_key_layerwise:
            self._release_layerwise_requests_terminal(finished_req_ids | meta.preempted_req_ids)
        return super().get_finished(finished_req_ids, meta)

    def _build_lookup_keys(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        group_id: int,
    ) -> tuple[list[str], list[int], list[int]]:
        keys: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        for start, end, pool_key in self.token_database.process_tokens(
            token_len, block_hashes, kv_cache_group_id=group_id
        ):
            keys.extend(
                item.to_string()
                for item in pool_key.split_layers(
                    getattr(self, "layerwise_key_layers", 0) or self.num_layers,
                    getattr(self, "layerwise_key_layer_offset", 0),
                )
            )
            starts.append(start)
            ends.append(end)
        return keys, starts, ends

    def prepare_layerwise_step(self, metadata: AscendConnectorMetadata) -> None:
        """Prepare per-step hook state when the runner binds metadata."""
        assert self.use_layerwise
        self.wait_for_previous_save()
        try:
            store_masks = [self._compute_reachable_store_masks(request) for request in metadata.requests]
        finally:
            # Every rank must reach the publication barrier even when local
            # mask preparation fails.
            if self.layerwise_offload:
                if self.tp_size > 1:
                    get_tp_group().barrier()
                if self.pcp_size > 1:
                    get_pcp_group().barrier()
        self.current_layer = 0
        self._dflash_save_pending = False
        self.layerwise_retrievers: list[Any] = []
        self.next_layer_to_submit = 0
        reset_attention_load_gate()
        if self.use_kvpp:
            assert self.layer_load_finished_events is not None
            for event in self.layer_load_finished_events:
                event.clear()
        self._save_disabled.clear()
        if self.kv_recv_thread is not None:
            self.kv_recv_thread.load_disabled.clear()
        self._snapshot_batch_id = metadata.snapshot_batch_id
        self.process_layer_data(metadata.requests, store_masks=store_masks)

    def _is_layerwise_save_leader(self) -> bool:
        """Exactly one rank per (pcp, dcp, head_or_tp) group saves/allocates.

        Without DCP the plain ``tp_rank % put_step == 0`` dedup is correct
        because all TP ranks hold identical KV. With DCP the context is
        sharded: ranks sharing (dcp_rank, head_or_tp_rank) hold the same
        shard, while the put_step groups span DIFFERENT shards -- the plain
        dedup would drop every non-zero DCP shard from the pool. The leader
        is the smallest tp_rank inside the rank's own (dcp, head) group.
        """
        if self.dcp_size <= 1:
            return self.tp_rank % self.put_step == 0
        head = self.tp_rank // self.put_step
        peers = [
            t for t in range(head * self.put_step, (head + 1) * self.put_step) if t % self.dcp_size == self.dcp_rank
        ]
        if not peers:
            return True
        return self.tp_rank == min(peers)

    def _is_layerwise_save_owner(self, group_id: int = 0) -> bool:
        if not is_kv_save_role(self.kv_role, self.save_decode_cache):
            return False

        # KVPP owners persist disjoint layer shards; every owner saves.
        if getattr(self, "use_kvpp", False):
            return True

        # Each rank must save its own Mamba state shard.
        if group_id in self.sharded_mamba_group_ids:
            return True

        # Deduplicate PCP replicas only when DCP does not shard their KV.
        if self.dcp_size == 1 and self.pcp_rank != 0:
            return False

        return self._is_layerwise_save_leader() or self.group_uses_align_state[group_id]

    def _groups_for_layerwise_transfer(self, local_layer: int) -> list[tuple[int, int]]:
        if self.use_block_key_layerwise:
            # The map and buffer builders both use stage-local physical layer
            # indices. A group's dense layer index is a third, distinct axis.
            if self.num_kv_cache_groups == 1 and not getattr(self, "use_kvpp", False):
                return [(0, local_layer)]
            groups = self.physical_layer_to_group_layers.get(local_layer)
            if groups is None:
                if getattr(self, "use_kvpp", False) or getattr(self, "has_shared_kv", False):
                    return []
                raise RuntimeError(f"Mooncake layerwise: no KV cache group for local layer {local_layer}")
            return [(group_id, layer_idx) for group_id, layer_idx in groups if group_id in self.cacheable_group_ids]
        # GVA groups use stage-local indices too; PP offsets apply to pool keys and remote addresses.
        skip_unregistered = getattr(self, "use_kvpp", False) or getattr(self, "has_shared_kv", False)
        return self.physical_layer_to_group_layers.get(local_layer, [] if skip_unregistered else [(0, local_layer)])

    def _masked_block_runs_cached(
        self,
        tag: str,
        request: ReqMeta,
        group_id: int,
        start_block: int,
        end_block: int,
        mask: Sequence[bool] | None,
    ) -> list[tuple[int, int]]:
        # masked_block_runs is O(end_block - start_block); the layer loop
        # calls it with identical (mask, range) for every layer, so memoize
        # per step. start_block/end_block stay in the key: the load path
        # varies them across independent layers.
        key = (tag, request.req_id, group_id, start_block, end_block)
        runs = self._masked_runs_cache.get(key)
        if runs is None:
            runs = masked_block_runs(mask, start_block, end_block)
            self._masked_runs_cache[key] = runs
        return runs

    def _make_layerwise_full_key(self, group_id: int, block_hash_hex: str) -> str:
        """Use the backend-bound layout shared with scheduler hit checks."""
        assert self.layerwise_keys is not None
        return self.layerwise_keys.make_full_key(
            group_id,
            block_hash_hex,
            self.metadata[group_id].head_or_tp_rank,
            self.pp_rank,
            self.pcp_rank,
            self.dcp_rank,
        )

    def _make_layerwise_partial_key(
        self,
        request: ReqMeta,
        group_id: int,
        block_index: int,
        end_token: int,
    ) -> str:
        """Use the backend-bound layout shared with full-key construction."""
        assert self.layerwise_keys is not None
        return self.layerwise_keys.make_partial_key(
            self.model_name,
            request.req_id,
            group_id,
            block_index,
            end_token,
            self.metadata[group_id].head_or_tp_rank,
            self.pp_rank,
            self.pcp_rank,
            self.dcp_rank,
        )

    def _get_layerwise_load_snapshot(
        self,
        request: ReqMeta,
        group_id: int,
        num_computed_tokens: int,
        block_hashes: Sequence[BlockHash],
    ) -> tuple[int, Callable[[int], tuple[str, bool] | None]] | None:
        if group_id not in self._reused_layers_by_group:
            # Resident pages remain available for the running request.
            return None

        full_blocks = num_computed_tokens // self.grouped_block_size[group_id]
        snapshot = self._snapshot_keys.get(request.req_id, {}).get(group_id, {})

        def get_saved_key(block_idx: int) -> tuple[str, bool] | None:
            """Return the pool key and whether it is public."""
            if block_idx < full_blocks and block_idx < len(block_hashes):
                block_hash = block_hash_to_str(block_hashes[block_idx])
                return self._make_layerwise_full_key(group_id, block_hash), True
            private_key = snapshot.get(block_idx)
            if private_key is not None:
                return private_key, False
            logger.error("No saved KV page for request %s group %d block %d", request.req_id, group_id, block_idx)
            return None

        return full_blocks, get_saved_key

    def _probe_pool_missing_keys(self, keys: list[str], exists, error_context: str) -> list[str]:
        """Batched existence probe returning the keys not yet in the pool.

        Shared by both layerwise data planes. Failing open (treat as missing)
        is intentional: an unreadable pool costs hits or transfer bandwidth,
        while a bogus skip would cost the blocks themselves. Keys are returned
        in input order, duplicates preserved; callers deduplicate when the
        probe pattern, not the key list, must stay minimal.
        """
        if not keys:
            return []
        try:
            states = exists(keys)
            if len(states) != len(keys):
                raise RuntimeError(
                    f"{error_context} existence check returned unexpected number of states: "
                    f"expected={len(keys)}, actual={len(states)}"
                )
            return [key for key, state in zip(keys, states, strict=True) if int(state) != 1]
        except Exception as exc:
            logger.error(
                "%s existence check failed keys=%d error=%s; treating all as missing", error_context, len(keys), exc
            )
            return keys

    def _filter_pool_existing_keys(self, keys: list[str]) -> list[str]:
        """Drop keys whose block is already readable in the pool.

        A block-key backend may reject overwriting a committed object: the put
        session start fails for that key and a following range write can make
        the readable object unusable. The layerwise save path must therefore
        never open a session over a key that is already complete.

        This mirrors ``KVCacheStoreSendingThread._get_missing_indices``, which
        is what keeps the non-layerwise path immune to both repeat requests
        sharing a prefix and concurrent prefill ranks writing the same keys.

        Returns the subset of ``keys`` that is safe to start a session for.
        Failing open (treat as missing) is intentional: an unreadable pool costs
        hits, while a bogus skip would cost the blocks themselves.
        """
        if not keys:
            return []
        owned = getattr(self, "_boundary_put_keys", None)
        if owned is not None:
            with self._boundary_put_keys_lock:
                collision = not owned.isdisjoint(keys)
            if collision:
                self._finish_gva_boundary_snapshot(wait=True)
        if not getattr(self.m_store, "requires_exists_before_put", True):
            return keys
        exists = getattr(self.m_store, "exists", None)
        if not callable(exists):
            exists = getattr(self.m_store, "batch_is_exist", None)
        if not callable(exists):
            return keys
        return self._probe_pool_missing_keys(keys, exists, "Block-key pool")

    def _start_layerwise_put_keys(self, keys: list[str], object_size: int) -> list[int]:
        if not keys:
            return []
        return require_aligned_batch_results(
            "batch_put_start", keys, self.m_store.batch_put_start(keys, [object_size] * len(keys))
        )

    def _start_layerwise_get_keys(self, keys: list[str]) -> list[int]:
        if not keys:
            return []
        return require_aligned_batch_results("batch_get_start", keys, self.m_store.batch_get_start(keys))

    def _layerwise_object_size_bytes(self) -> int:
        group_block_len = getattr(self, "group_block_len", {}).get(0, [])
        object_size = sum(group_block_len) if group_block_len else self.page_size_bytes
        if object_size <= 0:
            raise RuntimeError(f"Layerwise object size must be positive, got {object_size}")
        return object_size

    def _queue_layerwise_revoke_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        try:
            assert isinstance(self.kv_send_thread, KVCacheStoreLayerSendingThread)
            self.kv_send_thread.add_revoke_request(keys)
        except Exception as exc:
            logger.error("Failed to queue layerwise revoke keys=%s error=%s", keys, exc)
            with self._put_started_keys_lock:
                self._put_started_keys.difference_update(keys)

    def _end_layerwise_load_keys(self, keys: list[str]) -> None:
        if not keys:
            return
        keys = list(dict.fromkeys(keys))
        try:
            result = self.m_store.batch_get_end(keys)
            if result != 0:
                logger.error("Layerwise batch_get_end failed keys=%s result=%s", keys, result)
        except Exception as exc:
            logger.error("Layerwise batch_get_end raised keys=%s error=%s", keys, exc)

    def _release_layerwise_requests_for_retry(self, req_ids: set[str]) -> None:
        with self._load_session_lock:
            self._end_layerwise_load_keys(self._layerwise_session_tracker.release_for_retry(req_ids))

    def _release_layerwise_requests_terminal(self, req_ids: set[str]) -> None:
        with self._load_session_lock:
            self._end_layerwise_load_keys(self._layerwise_session_tracker.release_terminal(req_ids))

    def _release_failed_layerwise_get_attempts(self, request_ids_by_key: dict[str, set[str]]) -> None:
        with self._load_session_lock:
            keys = self._layerwise_session_tracker.release_failed_get_attempts(request_ids_by_key)
            self._end_layerwise_load_keys(keys)

    def _open_layerwise_get_sessions(self, request_key_slots: list[tuple[ReqMeta, str, int, int | None]]) -> None:
        if not request_key_slots:
            return
        keys = list(dict.fromkeys(key for _, key, _, _ in request_key_slots))
        request_ids_by_key: dict[str, set[str]] = {}
        for request, key, _, _ in request_key_slots:
            request_ids_by_key.setdefault(key, set()).add(request.req_id)
        try:
            results = self._start_layerwise_get_keys(keys)
        except Exception as exc:
            logger.error("Layerwise batch_get_start failed keys=%s error=%s", keys, exc)
            self._release_failed_layerwise_get_attempts(request_ids_by_key)
            self._record_invalid_blocks_ids([block_id for _, _, block_id, _ in request_key_slots])
            for request, _, _, slot in request_key_slots:
                if slot is None:
                    request.load_last_block_key = None
                else:
                    request.load_block_keys[slot] = None
            return

        results_by_key = dict(zip(keys, results, strict=True))
        for key, result in results_by_key.items():
            self._layerwise_session_tracker.record_get_result(key, request_ids_by_key[key], succeeded=result == 0)
        request_load_keys: dict[int, list[str]] = {}
        request_seen_keys: dict[int, set[str]] = {}
        requests_by_id: dict[int, ReqMeta] = {}
        for request, key, block_id, slot in request_key_slots:
            request_identity = id(request)
            requests_by_id[request_identity] = request
            request_load_keys.setdefault(request_identity, [])
            request_seen_keys.setdefault(request_identity, set())
            if results_by_key[key] == 0:
                if key not in request_seen_keys[request_identity]:
                    request_load_keys[request_identity].append(key)
                    request_seen_keys[request_identity].add(key)
                continue
            self._record_invalid_blocks_ids([block_id])
            if slot is None:
                request.load_last_block_key = None
            else:
                request.load_block_keys[slot] = None
        for request_identity, request in requests_by_id.items():
            request.load_keys = request_load_keys[request_identity]

    def _process_save_for_layer_batch(
        self,
        requests: list[ReqMeta],
        layer_id: int,
        group_id: int = 0,
        layer_idx_in_group: int = 0,
    ) -> None:
        # MLA replicas share a writer; recurrent state is saved by every TP rank.
        if not self._is_layerwise_save_owner(group_id):
            return
        block_size = get_group_block_size(self.grouped_block_size, group_id)
        request_block_ranges = []
        for request in requests:
            if request.can_save is None or not request.can_save:
                continue
            if self.use_block_key_layerwise and self.layerwise_offload:
                start = request.save_key_block_offset
                end = start + len(request.save_block_keys)
                tail = request.partial_block_index if request.save_last_block_key else None
                if end > start or tail is not None:
                    request_block_ranges.append(LayerBlockRange(request, start, end, tail))
                continue
            save_start_block = request.save_start_token // block_size
            group_block_hashes = get_block_hashes(
                request.block_hashes,
                block_size,
                self.hash_block_size,
            )
            partial_block_index = get_partial_block_index(
                request.target_token_len,
                block_size,
                len(group_block_hashes),
                self.layerwise_offload,
            )
            save_end_block = self._layerwise_save_full_end(request, block_size, partial_block_index)
            # External hits already have full keys. A previous-step hit may
            # instead use snapshots, which still need promotion to full keys.
            if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                save_start_block = request.load_spec.clamp_save_start(save_start_block, block_size)
            if partial_block_index is None:
                partial_block_index = request.partial_block_index
            num_allocated_blocks = (
                len(request.block_ids_by_group_np[group_id])
                if request.block_ids_by_group_np is not None and group_id < len(request.block_ids_by_group_np)
                else len(request.block_ids_by_group[group_id])
            )
            save_end_block = min(save_end_block, num_allocated_blocks)
            save_start_block = min(save_start_block, save_end_block)
            if partial_block_index is not None and partial_block_index >= num_allocated_blocks:
                partial_block_index = None
            group_store_mask = (
                request.store_masks[group_id]
                if request.store_masks is not None and group_id < len(request.store_masks)
                else None
            )
            block_runs = self._masked_block_runs_cached(
                "save", request, group_id, save_start_block, save_end_block, group_store_mask
            )
            if not block_runs and partial_block_index is None:
                continue
            for run_idx, (run_start_block, run_end_block) in enumerate(block_runs):
                # The trailing partial block rides on the last run (or on its
                # own zero-length range) so it is transferred exactly once.
                is_last_run = run_idx == len(block_runs) - 1
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=run_start_block,
                        end_block=run_end_block,
                        partial_block_index=partial_block_index if is_last_run else None,
                    )
                )
            if not block_runs and partial_block_index is not None:
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=partial_block_index,
                        end_block=partial_block_index,
                        partial_block_index=partial_block_index,
                    )
                )
        if request_block_ranges:
            self.layer_save_tasks[layer_id].append(
                LayerTransferTask(
                    layer_id=layer_id,
                    block_ranges=request_block_ranges,
                    group_id=group_id,
                    layer_idx_in_group=layer_idx_in_group,
                    use_key_major_ranges=self.use_block_key_layerwise,
                    final_group_layer=layer_idx_in_group
                    == getattr(self, "group_num_layers", {}).get(group_id, self.num_layers) - 1,
                )
            )

    def _layerwise_save_full_end(self, request: ReqMeta, block_size: int, partial_block_index: int | None) -> int:
        """Return the exclusive end of the group's full-block save range."""
        end = request.save_end_token // block_size
        if self.use_layerwise_transfer and self.layerwise_offload:
            end = request.target_token_len // block_size
            if partial_block_index is not None:
                end = min(end, partial_block_index)
        return end

    def _pool_keys_missing(self, keys: list[str]) -> set[str]:
        """Return the subset of ``keys`` not yet committed in the pool.

        The check is medium-agnostic on purpose: a block committed on any
        medium (DRAM or SSD) does not need re-saving, and the load path
        rewarms SSD blocks on read. Fails open (treats check errors as
        missing) so an unreadable pool costs transfer bandwidth, never the
        blocks themselves.
        """
        if not keys:
            return set()
        if not getattr(self, "_gva_boundary_keys", set()).isdisjoint(keys):
            self._finish_gva_boundary_snapshot(wait=True)
        unique_keys = list(dict.fromkeys(keys))
        return set(self._probe_pool_missing_keys(unique_keys, self.m_store.batch_is_exist, "Pool"))

    def _build_shared_save_data(self) -> None:
        """Build shared block data once and attach to all layer save tasks.

        For the layerwise send thread (KVCacheStoreLayerSendingThread):
        pre-computes SharedBlockData via LayerBatchBuilder.build_shared().

        In multi-group mode, shared data is built per-group because each
        group has different block_ranges (different effective_block_size).
        """
        for tasks in self.layer_save_tasks:
            for task in tasks:
                task.block_ranges = [br for br in task.block_ranges if br.request.can_save is not False]
        if isinstance(self.kv_send_thread, KVCacheStoreLayerSendingThread):
            all_save_keys: list[str] = []
            for group_id in range(self.num_kv_cache_groups):
                first_task = None
                for layer_id in range(self.num_layers):
                    for task in self.layer_save_tasks[layer_id]:
                        if task.group_id == group_id:
                            first_task = task
                            break
                    if first_task:
                        break
                if first_task is None:
                    continue
                shared = self.kv_send_thread.build_shared_data(first_task)
                if shared is not None:
                    all_save_keys.extend(shared.save_keys)
                    for layer_id in range(self.num_layers):
                        for task in self.layer_save_tasks[layer_id]:
                            if task.group_id == group_id:
                                task.shared_block_data = shared
            last_task = None
            for tasks in self.layer_save_tasks:
                for task in tasks:
                    task.write_finish_keys.clear()
                    if task.shared_block_data is not None:
                        last_task = task
            if last_task is not None:
                last_task.write_finish_keys.extend(dict.fromkeys(all_save_keys))

    def _get_continuation_window_pages(
        self, request: ReqMeta, end: int
    ) -> list[tuple[int, int, Sequence[int] | np.ndarray, slice]]:
        """Return logical page ranges needed to resume each rotating sliding-window group."""
        # This calculation uses the spec page size. AscendStore also scales
        # sliding-window group page sizes under DCP, so require DCP=1 here.
        if not self.layerwise_offload or self.cache_coordinator is None or self.dcp_size != 1:
            return []
        if not self._reused_layers_by_group or end <= 0 or not request.num_prompt_tokens:
            return []
        blocks: Sequence[Sequence[int] | np.ndarray] = request.block_ids_by_group
        if request.block_ids_by_group_np is not None:
            blocks = request.block_ids_by_group_np
        pages = []
        for spec, groups, manager in self.cache_coordinator.attention_groups:
            if manager is not SlidingWindowManager:
                continue
            window = sliding_window_pages(end, spec.num_retained_tokens, spec.block_size)
            for group in groups:
                if group not in self._reused_layers_by_group:
                    continue
                ids = blocks[group]
                pages.append((group, spec.block_size, ids, window))
        return pages

    @staticmethod
    def _validate_window_endpoint(
        request: ReqMeta, group: int, ids: Sequence[int] | np.ndarray, window: slice, *, private_tail: bool = False
    ) -> None:
        if (window.start < window.stop or private_tail) and (window.stop > len(ids) or ids[window.stop - 1] == 0):
            raise ValueError(f"Window endpoint has no allocated page: request={request.req_id} group={group}")

    def _apply_sliding_window_masks(
        self,
        request: ReqMeta,
        windows: Sequence[tuple[int, int, Sequence[int] | np.ndarray, slice]],
        masks: list[Sequence[bool] | None],
        *,
        include_checkpoint: bool,
    ) -> None:
        """Select allocated live-window pages and optionally retain checkpoint pages."""
        private_tail = include_checkpoint and (
            request.target_token_len > len(request.block_hashes) * self.hash_block_size
        )
        for group, block_size, ids, window in windows:
            self._validate_window_endpoint(request, group, ids, window, private_tail=private_tail)
            mask = np.zeros(len(ids), dtype=np.bool_)

            if include_checkpoint:
                checkpoint = masks[group]
                limit = min(len(ids), request.save_end_token // block_size)
                if checkpoint is None:
                    np.not_equal(ids[:limit], 0, out=mask[:limit])
                else:
                    limit = min(limit, len(checkpoint))
                    # Skip checkpoint pages before the save range used by allocation and transfer tasks.
                    start = request.save_start_token // block_size
                    if request.load_spec is not None and not request.load_spec.layerwise_previous_step:
                        start = request.load_spec.clamp_save_start(start, block_size)
                    if start < limit:
                        mask[start:limit] = np.fromiter(
                            checkpoint[start:limit] if start else checkpoint, dtype=np.bool_, count=limit - start
                        )
                        mask[start:limit] &= np.not_equal(ids[start:limit], 0)

            np.not_equal(ids[window], 0, out=mask[window])
            masks[group] = cast(Sequence[bool], mask)

    def _compute_reachable_store_masks(
        self,
        request: ReqMeta,
    ) -> tuple[Sequence[bool] | None, ...] | None:
        """Select pages for prefix reuse and for continuation of a running request.

        Start with the coordinator's checkpoint mask. Rotating sliding-window
        groups also save the live pages the next step will need.
        """
        if getattr(self, "block_key_hybrid", False) and request.can_save and request.save_end_token > 0:
            if self.cache_coordinator is None or request.save_end_token % self.cache_transfer_granularity:
                raise ValueError("Block-key hybrid saves require a coordinator-aligned full-block boundary")
            return self.token_database.store_mask(request.save_end_token, request.num_prompt_tokens)
        masks = None
        if (
            self.cache_coordinator is not None
            and request.save_end_token > 0
            and request.save_end_token % self.cache_transfer_granularity == 0
        ):
            try:
                masks = self.token_database.store_mask(request.save_end_token, request.num_prompt_tokens)
            except AssertionError as exc:
                raise RuntimeError(
                    f"Invalid pool store mask for request {request.req_id} at {request.save_end_token} tokens"
                ) from exc
        align_groups = getattr(self, "group_uses_align_state", [])
        windows = (
            self._get_continuation_window_pages(request, request.target_token_len)
            if request.can_save and self.can_put
            else []
        )
        if not windows and not any(align_groups):
            return masks
        result: list[Sequence[bool] | None] = list(masks) if masks is not None else [None] * self.num_kv_cache_groups
        if windows:
            self._apply_sliding_window_masks(request, windows, result, include_checkpoint=True)
        # Mamba align slots can be null even when their token range is
        # reachable. They do not contain a state snapshot. Do not allocate
        # readable pool keys or copy block zero for these holes; the
        # non-layerwise path applies the same skip_null_blocks rule.
        for group_id, uses_align in enumerate(align_groups):
            if not uses_align:
                continue
            block_ids = request.block_ids_by_group[group_id]
            original_mask = result[group_id]
            num_blocks = request.save_end_token // self.grouped_block_size[group_id]
            if self.layerwise_offload:
                num_blocks = self._layerwise_save_full_end(request, self.grouped_block_size[group_id], None)
            # An aligned prefill chunk ends with a real recurrent checkpoint,
            # even when it is not the final prompt replay boundary. Keep that
            # checkpoint before the next chunk moves/reuses its state slots.
            chunk_checkpoint = (
                request.num_prompt_tokens is not None
                and request.target_token_len == num_blocks * self.grouped_block_size[group_id]
                and (self.layerwise_offload or request.save_end_token % self.cache_transfer_granularity == 0)
                and 0 < request.target_token_len < request.num_prompt_tokens
            )
            if request.block_ids_by_group_np is not None:
                block_ids_array = request.block_ids_by_group_np[group_id]
                present = min(num_blocks, len(block_ids_array))
                reachable: np.ndarray = np.zeros(num_blocks, dtype=np.bool_)
                if original_mask is None:
                    reachable[:present] = True
                else:
                    mask_end = min(present, len(original_mask))
                    reachable[:mask_end] = original_mask[:mask_end]
                    if chunk_checkpoint and num_blocks == present:
                        reachable[num_blocks - 1] = True
                reachable[:present] &= block_ids_array[:present] != 0
                result[group_id] = cast(Sequence[bool], reachable)
                continue
            result[group_id] = [
                index < len(block_ids)
                and block_ids[index] != 0
                and (
                    original_mask is None
                    or (index < len(original_mask) and original_mask[index])
                    or (chunk_checkpoint and index == num_blocks - 1)
                )
                for index in range(num_blocks)
            ]
        return tuple(result)

    def _process_load_for_layer_batch(
        self,
        requests: list[ReqMeta],
        layer_id: int,
        group_id: int = 0,
        layer_idx_in_group: int = 0,
    ) -> None:
        block_size = get_group_block_size(self.grouped_block_size, group_id)
        reuses_buffer = self.layerwise_offload and layer_id in self._reused_layers_by_group.get(group_id, ())
        request_block_ranges = []
        for request in requests:
            if self.use_block_key_layerwise:
                # Block-key sessions retain committed block ownership across
                # chunked-prefill steps.  A later chunk can therefore have no
                # new load_spec while still needing to restore the previously
                # committed prefix into its newly allocated local blocks.
                if (
                    self.layerwise_offload
                    and request.load_spec is not None
                    and request.load_spec.layerwise_previous_step
                    and not reuses_buffer
                ):
                    continue
                keys = request.load_block_keys
                start_block = next((index for index, key in enumerate(keys) if key is not None), None)
                if start_block is None:
                    continue
                trailing_empty = next(index for index, key in enumerate(reversed(keys)) if key is not None)
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=start_block,
                        end_block=len(keys) - trailing_empty,
                    )
                )
                continue
            if request.load_spec is None or not request.load_spec.can_load:
                continue
            cached_tokens = request.load_spec.kvpool_cached_tokens
            if not getattr(self, "use_eagle", False):
                cached_tokens = request.load_spec.pool_hit_tokens
            if (
                getattr(self, "use_eagle", False)
                and request.load_spec.kvpool_cached_tokens == request.target_token_len - 1
            ):
                # Full-hit path: the trailing block is recomputed and will be
                # re-stored by the normal save path, so never skip it here.
                logger.debug(
                    "Reqid: %s full-hit tail recompute path, tail block will be re-stored",
                    request.req_id,
                )
            group_block_hashes = get_block_hashes(
                request.block_hashes,
                block_size,
                self.hash_block_size,
            )
            load_start_block = request.load_spec.vllm_cached_tokens // block_size if not reuses_buffer else 0
            cached_full_blocks = cached_tokens // block_size
            full_blocks = min(cached_full_blocks, len(group_block_hashes))
            partial_block_index = None
            if self.layerwise_offload and request.load_spec.layerwise_previous_step:
                if not reuses_buffer:
                    continue
                full_blocks = cached_full_blocks
                partial_block_index = self._resolve_layerwise_load_partial(cached_tokens, block_size)
            elif request.load_spec.tail_key_boundaries:
                partial_block_index = self._resolve_layerwise_load_partial(cached_tokens, block_size)
            partial_gva = (
                request.partial_load_gva_per_group[group_id]
                if group_id < len(request.partial_load_gva_per_group)
                else request.last_block_gva
            )
            if partial_gva is None or partial_gva <= 0:
                partial_block_index = None
            if partial_block_index is not None and partial_block_index < load_start_block:
                partial_block_index = None
            group_load_mask = (
                request.load_masks[group_id]
                if request.load_masks is not None and group_id < len(request.load_masks)
                else None
            )
            block_runs = self._masked_block_runs_cached(
                "load", request, group_id, load_start_block, full_blocks, group_load_mask
            )
            # A preserved partial snapshot may now sit on a hash boundary
            # after speculative rollback.  It must be transferred exactly
            # once through the partial GVA, not also as a full-key block.
            if partial_block_index is not None and partial_block_index < full_blocks:
                split_runs = []
                for run_start, run_end in block_runs:
                    if partial_block_index < run_start or partial_block_index >= run_end:
                        split_runs.append((run_start, run_end))
                        continue
                    if run_start < partial_block_index:
                        split_runs.append((run_start, partial_block_index))
                    if partial_block_index + 1 < run_end:
                        split_runs.append((partial_block_index + 1, run_end))
                block_runs = split_runs
            if not block_runs and partial_block_index is None:
                continue
            for run_idx, (run_start_block, run_end_block) in enumerate(block_runs):
                # The trailing partial block rides on the last run (or on its
                # own zero-length range) so it is transferred exactly once.
                is_last_run = run_idx == len(block_runs) - 1
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=run_start_block,
                        end_block=run_end_block,
                        partial_block_index=partial_block_index if is_last_run else None,
                    )
                )
            if not block_runs and partial_block_index is not None:
                request_block_ranges.append(
                    LayerBlockRange(
                        request=request,
                        start_block=partial_block_index,
                        end_block=partial_block_index,
                        partial_block_index=partial_block_index,
                    )
                )
        if request_block_ranges:
            self.layer_load_tasks[layer_id].append(
                LayerTransferTask(
                    layer_id=layer_id,
                    block_ranges=request_block_ranges,
                    group_id=group_id,
                    layer_idx_in_group=layer_idx_in_group,
                    use_key_major_ranges=self.use_block_key_layerwise,
                    final_group_layer=layer_idx_in_group
                    == getattr(self, "group_num_layers", {}).get(group_id, self.num_layers) - 1,
                )
            )

    @staticmethod
    def _resolve_layerwise_load_partial(cached_tokens: int, block_size: int) -> int | None:
        """Return the incomplete block at the end of the previous step."""
        if cached_tokens % block_size:
            return cached_tokens // block_size
        return None

    def _check_hybrid_load_errors(self) -> None:
        # Memcache reports invalid blocks through the existing scheduler policy.
        if self.use_layerwise_transfer and not self.layerwise_offload:
            return
        if self.layerwise_offload:
            # Completion events also fire on failure. Reused buffers no longer
            # have a resident copy to fall back to after a failed PUT or GET.
            if self._save_disabled.is_set() or (self.kv_recv_thread and self.kv_recv_thread.load_disabled.is_set()):
                self._layer_load_aborted.set()
                raise RuntimeError("Layerwise transfer failed; refusing incomplete KV/state")
        # A hybrid block ID can belong to SWA, compressed KV or compressor
        # state. Do not feed partially restored state to the attention kernel.
        with self._invalid_block_ids_lock:
            if self._invalid_block_ids or (self.layerwise_offload and self._failed_requests):
                self._layer_load_aborted.set()
                raise RuntimeError("Layerwise transfer failed; refusing incomplete KV/state")

    def _build_shared_load_data(self) -> None:
        """Share load metadata, preserving layer-specific selections for reuse."""
        if not isinstance(self.kv_recv_thread, KVCacheStoreLayerRecvingThread):
            return
        if not self.layerwise_offload:
            # Ordinary layerwise storage has the same load range per group.
            # Preserve its single-build path without selection snapshots.
            for group_id in range(self.num_kv_cache_groups):
                first_task = None
                for layer_id in range(self.num_layers):
                    for task in self.layer_load_tasks[layer_id]:
                        if task.group_id == group_id:
                            first_task = task
                            break
                    if first_task:
                        break
                if first_task is None:
                    continue
                shared = self.kv_recv_thread.build_shared_data(first_task)
                if shared is not None:
                    for layer_id in range(self.num_layers):
                        for task in self.layer_load_tasks[layer_id]:
                            if task.group_id == group_id:
                                task.shared_block_data = shared
            return
        for group_id in range(self.num_kv_cache_groups):
            shared_by_ranges: dict[
                tuple[bool, tuple[tuple[int, int, int, int | None], ...]], SharedBlockData | None
            ] = {}
            for layer_id in range(self.num_layers):
                for task in self.layer_load_tasks[layer_id]:
                    if task.group_id != group_id:
                        continue
                    # Independent layers retain local prefix KV, while reused
                    # layers must restore it, including any partial block.
                    # Request identity also matters: different requests can
                    # select the same logical range but different blocks/GVAs.
                    ranges = tuple(
                        (id(r.request), r.start_block, r.end_block, r.partial_block_index) for r in task.block_ranges
                    )
                    key = (task.use_key_major_ranges, ranges)
                    if key not in shared_by_ranges:
                        shared = self.kv_recv_thread.build_shared_data(task)
                        if shared is not None:
                            # The builder reuses scratch arrays on the next
                            # call; retain each selection's own snapshot.
                            shared.block_ids_arr = shared.block_ids_arr.copy()
                            if shared.block_gvas_arr is not None:
                                shared.block_gvas_arr = shared.block_gvas_arr.copy()
                        shared_by_ranges[key] = shared
                    task.shared_block_data = shared_by_ranges[key]

    def _compute_reachable_load_masks(
        self,
        request: ReqMeta,
        cached_tokens: int,
    ) -> tuple[Sequence[bool] | None, ...] | None:
        """Select pages for a prefix hit or for continuation at cached_tokens."""
        if cached_tokens <= 0:
            return None
        if getattr(self, "block_key_hybrid", False):
            if self.cache_coordinator is None:
                raise ValueError("Block-key hybrid loads require a reachability coordinator")
            return self.token_database.load_mask(request.block_hashes, cached_tokens)
        if self.cache_coordinator is None:
            masks = None
        else:
            try:
                masks = self.token_database.load_mask(request.block_hashes, cached_tokens)
            except AssertionError as exc:
                raise RuntimeError(
                    f"Invalid pool load mask for request {request.req_id} at {cached_tokens} tokens"
                ) from exc
        if not self.layerwise_offload or request.load_spec is None or not request.load_spec.layerwise_previous_step:
            return masks
        windows = self._get_continuation_window_pages(request, cached_tokens)
        reused_state_groups = [
            group_id
            for group_id, uses_align in enumerate(self.group_uses_align_state)
            if uses_align and group_id in self._reused_layers_by_group
        ]
        if not windows and not reused_state_groups:
            return masks
        result: list[Sequence[bool] | None] = list(masks) if masks is not None else [None] * self.num_kv_cache_groups
        if windows:
            self._apply_sliding_window_masks(request, windows, result, include_checkpoint=False)
        # Mamba restores one state snapshot. At an aligned endpoint the mask
        # selects the last full page. GVA handles a partial page separately.
        for group_id in reused_state_groups:
            block_ids = request.block_ids_by_group[group_id]
            mask = [False] * len(block_ids)
            full_blocks, tail_tokens = divmod(cached_tokens, self.grouped_block_size[group_id])
            last_full_block = full_blocks - 1
            if tail_tokens == 0 and 0 <= last_full_block < len(block_ids) and block_ids[last_full_block] != 0:
                mask[last_full_block] = True
            result[group_id] = mask
        return tuple(result)

    def wait_for_previous_save(self) -> None:
        """Complete pending saves before reusing KV buffers."""
        if not self._attention_saved_layers:
            return
        assert self.kv_send_thread is not None
        self._wait_for_final_layer_save(self._get_num_local_layers())
        self._attention_saved_layers.clear()

    def process_layer_data(
        self, requests: list[ReqMeta], *, store_masks: list[tuple[Sequence[bool] | None, ...] | None] | None = None
    ) -> None:
        self._masked_runs_cache.clear()
        # Keep this method safe for direct callers as well as metadata binding.
        # Worker threads may still own the lists from the preceding step.
        self.layer_save_tasks = [[] for _ in range(self.num_layers)]
        self.layer_load_tasks = [[] for _ in range(self.num_layers)]
        if self.enable_partial_hash_hits:
            # Core can emit a checkpoint-only entry without a scheduled
            # forward range or the normal array-form block table.
            # save_boundary_states transfers it from the pinned source IDs.
            requests = [
                request
                for request in requests
                if not (request.boundary_puts and not request.target_token_len and request.load_spec is None)
            ]
        if not requests:
            return
        # Mooncake uses the projected stage-local cache layout, including any
        # draft layers. The GVA plane retains its existing PP key count.
        num_local = self._get_num_local_layers()
        if store_masks is None:
            store_masks = [self._compute_reachable_store_masks(request) for request in requests]
        for request, masks in zip(requests, store_masks, strict=True):
            request.store_masks = masks
        group_requests = self._data_plane.prepare_sessions(requests)
        for local_layer in range(num_local):
            for group_id, layer_idx_in_group in self._groups_for_layerwise_transfer(local_layer):
                self._process_save_for_layer_batch(
                    group_requests.get(group_id, requests), local_layer, group_id, layer_idx_in_group
                )
        self._build_shared_save_data()
        for local_layer in range(num_local):
            for group_id, layer_idx_in_group in self._groups_for_layerwise_transfer(local_layer):
                self._process_load_for_layer_batch(
                    group_requests.get(group_id, requests), local_layer, group_id, layer_idx_in_group
                )
        if self.use_block_key_layerwise and self.layerwise_offload:
            # A resident layer can finish a group without needing a restore.
            last_loads = {task.group_id: task for tasks in self.layer_load_tasks for task in tasks}
            for task in last_loads.values():
                task.final_group_layer = True
        self._build_shared_load_data()
        if self.layerwise_offload:
            self._check_hybrid_load_errors()

    def _finish_attention_window(self) -> None:
        try:
            self._drain_attention_transfers()
        except Exception:
            self._layer_load_aborted.set()
            self._data_plane.finish_sessions()
            raise

    def _submit_layer_save(self, layer_id: int) -> None:
        """Queue this layer's PUT after its cache writes, without advancing the layer."""
        if layer_id in self._attention_saved_layers:
            return
        assert self.sync_save_events is not None
        assert self.layer_save_finished_events is not None
        assert self.kv_send_thread is not None
        send_thread = cast(KVCacheStoreLayerSendingThreadBase, self.kv_send_thread)
        send_thread.raise_if_failed()
        self.sync_save_events[layer_id].record()
        self._attention_saved_layers.add(layer_id)
        tasks = self.layer_save_tasks[layer_id]
        if not tasks:
            self.layer_save_finished_events[layer_id].set()
            return
        for task in tasks:
            for block_range in task.block_ranges:
                send_thread.add_stored_request(block_range.request.req_id)
        send_thread.add_request(tasks)

    def _submit_tail_save_at_attention(self, layer_id: int) -> None:
        if layer_id == self.current_layer:
            self._submit_layer_save(layer_id)

    def _drain_attention_transfers(self, drain_recv: bool | None = None, full: bool = False) -> None:
        """Apply the configured transfer policy at an attention boundary.

        The LOAD queue is deliberately left running. Every load this rank needs
        is already guaranteed complete by ``wait_for_layer_load`` before the
        layer consumes it, and the rest of that queue is exactly the prefetch
        issued for layers L+1..L+P to overlap with the compute currently in
        flight. Draining it here therefore waited, on every single layer, for
        transfers that were scheduled early on purpose, which is what pinned the
        fence at ~900 ms per layer and made layerwise slower than the
        non-layerwise bulk path. MemCache layerwise loads start after the
        current layer's connector wait, or at the attention boundary for
        callers that use the upstream wait wrapper. Neither path quiesces the
        load queue here.

        The SAVE queue is bounded rather than drained. A committed block-key
        object is unreadable until the put session ends, so a put that is
        still open while the next collective launches cannot expose a partial
        block to any reader; the cost of waiting for it here is purely that the
        transfer stops overlapping compute. Letting the send thread run a bounded
        number of layers behind the compute stream keeps the ranged puts off the
        critical path, and ordering is preserved because that thread still
        consumes the queue in submission order. The step fence drains all saves,
        including earlier PUTs when the final layer has no save task.

        ``full`` drains the selected queues to zero, defaulting to both queues
        for teardown. Each layer waits for its own GET before compute, so the
        final layer has already consumed this step's receiver tasks. Step
        completion only drains writers before resetting save completion events.
        """
        assert self.layerwise_backend is not None
        if full and drain_recv is None:
            drain_recv = True
        elif drain_recv is None:
            drain_recv = self.layerwise_backend.fence_drains_recv()
        channels = [("send", self.kv_send_thread)]
        if drain_recv:
            channels.insert(0, ("recv", self.kv_recv_thread))
        for channel, thread in channels:
            if thread is None:
                continue
            backlog_limit = 0 if (full or channel != "send") else self.layerwise_backend.send_fence_backlog()
            queue = thread.request_queue
            with queue.all_tasks_done:
                while queue.unfinished_tasks > backlog_limit:
                    thread.raise_if_failed()
                    queue.all_tasks_done.wait(timeout=0.1)
            thread.raise_if_failed()
        if drain_recv and self.kv_recv_thread is not None:
            # Errors are still surfaced per layer by wait_for_layer_load.
            self._check_hybrid_load_errors()

    def _submit_ready_layer_loads(self, compute_boundary: torch.npu.Event | None = None) -> None:
        assert self.kv_recv_thread is not None
        recv_thread = self.kv_recv_thread

        def submit_layer_load(layer_id: int, boundary: torch.npu.Event | None) -> bool:
            reuse_sources = self.prefetch_layer_map.get(layer_id, ())
            if not self.layer_load_tasks[layer_id] and not reuse_sources:
                return False
            load_gate = None
            if (
                self.layer_load_tasks[layer_id]
                and layer_id != self.current_layer
                and not getattr(self, "has_shared_kv", False)
            ):
                load_gate = get_attention_load_gate()
            recv_thread.add_request(
                LayerLoadTask(  # type: ignore[arg-type]
                    wait_for_save_layers=reuse_sources,
                    transfer_tasks=self.layer_load_tasks[layer_id],
                    layer_id=layer_id,
                    load_gate=load_gate,
                    compute_boundary=boundary,
                )
            )
            return True

        if getattr(self, "has_shared_kv", False):
            assert self.hf_config is not None
            source_layers = self.hf_config.kv_source_layer_ids
            window_end = self.current_layer
            if self.current_layer >= source_layers[-1]:
                # Keep tail SWA and draft loads one layer ahead.
                window_end += 1
            elif self.current_layer == 0 or self.current_layer in source_layers:
                # Submit intervening SWA along with the shared sources in the window.
                future_sources = [layer for layer in source_layers if layer > self.current_layer]
                sources_ahead = 2 if self._shared_read_ahead_enabled() else 1
                window_end = future_sources[min(sources_ahead, len(future_sources)) - 1]
        else:
            window_end = self.current_layer + self.num_prefetch_layers
        window_end = min(window_end, self.num_layers - 1)
        draft_start = getattr(self, "_dflash_draft_start_layer", None)
        if draft_start is not None:
            # Draft context load runs after target attention has stopped creating gates.
            if self.current_layer < draft_start:
                window_end = min(window_end, draft_start - 1)
            else:
                window_end = self.current_layer
        while self.next_layer_to_submit <= window_end:
            layer_id = self.next_layer_to_submit
            self.next_layer_to_submit += 1
            if submit_layer_load(layer_id, compute_boundary):
                compute_boundary = None

    def wait_for_layer_load_ready(self, layer_name: str) -> None:
        physical_layer = self._extract_physical_layer_index(layer_name)
        layer_id = self._global_to_local_layer.get(physical_layer)
        if layer_id is None:
            if self._global_to_local_layer:
                return
            layer_id = physical_layer
        if not 0 <= layer_id < len(self.layer_load_tasks):
            return
        if self.kv_recv_thread is None:
            raise RuntimeError("kv_recv_thread is not initialized")
        self.kv_recv_thread.raise_if_failed()
        if not self.layer_load_tasks[layer_id] and layer_id not in self.prefetch_layer_map:
            return
        if self.layer_load_finished_events is None:
            raise RuntimeError("layer_load_finished_events is not initialized")
        while not self.layer_load_finished_events[layer_id].wait(timeout=1):
            self.kv_recv_thread.raise_if_failed()
            if self._layer_load_aborted.is_set():
                raise RuntimeError("Layerwise load aborted before KVPP broadcast")
        self.kv_recv_thread.raise_if_failed()

    def load_dflash_draft_kv(self) -> None:
        # Finish draft reads before post_forward releases the step's pool leases.
        first_draft_layer = self._dflash_draft_start_layer
        if first_draft_layer is None:
            return
        # no_forward also calls finish_forward, without running any layer hooks.
        if self.current_layer == 0 and self.next_layer_to_submit == 0:
            return
        if self.current_layer != first_draft_layer:
            raise RuntimeError("Target KV hooks did not reach the DFlash draft layer boundary")
        for layer_id in range(first_draft_layer, self.num_layers):
            self.current_layer = layer_id
            self.wait_for_layer_load()
        self.current_layer = first_draft_layer
        self._dflash_save_pending = self.can_put

    def save_dflash_draft_kv(self, metadata: AscendConnectorMetadata) -> None:
        if not self._dflash_save_pending:
            return
        # This runs after the speculator has written its context KV.
        self._dflash_save_pending = False
        num_local = self._get_num_local_layers()
        while self.current_layer < num_local:
            self.save_kv_layer(metadata)
        self.wait_for_previous_save()

    def _shared_read_ahead_enabled(self) -> bool:
        # Only extend the window for the persistent full-attention pages.
        return (
            self.has_shared_kv
            and getattr(self._data_plane, "_retain_running_prefix", False)
            and not self.prefetch_layer_map
        )

    def wait_for_layer_load(self) -> None:
        num_local = self._get_num_local_layers()
        if self.current_layer >= num_local:
            return
        assert self.layer_load_finished_events is not None
        assert self.kv_recv_thread is not None
        load_gate = reset_attention_load_gate()
        try:
            self.kv_recv_thread.raise_if_failed()
            should_wait = (
                bool(self.layer_load_tasks[self.current_layer]) or self.current_layer in self.prefetch_layer_map
            )
            compute_boundary = None
            # A shared-source segment can start with an empty layer. Fence
            # upcoming reads, including lookahead, only when there is work.
            if (
                getattr(self, "block_key_hybrid", False)
                and self.next_layer_to_submit <= self.current_layer
                and (not getattr(self, "has_shared_kv", False) or any(self.layer_load_tasks))
            ):
                # Fence earlier collectives before a new read window starts.
                boundary = torch.npu.Event()
                boundary.record()
                if self._shared_read_ahead_enabled() and not should_wait:
                    # The first queued read waits on this event. The receiver
                    # preserves submission order for all reads in the window.
                    compute_boundary = boundary
                else:
                    boundary.synchronize()
            self._submit_ready_layer_loads(compute_boundary)
            if should_wait:
                while not self.layer_load_finished_events[self.current_layer].wait(timeout=10):
                    self.kv_recv_thread.raise_if_failed()
                    logger.info("Layerwise %d load not done, keep waiting", self.current_layer)
                self.kv_recv_thread.raise_if_failed()
            elif self.external_slot_release_waiter is not None:
                self.external_slot_release_waiter(self.current_layer)
            if getattr(self, "layerwise_offload", False) or getattr(self, "block_key_hybrid", False):
                self._check_hybrid_load_errors()
        except Exception:
            if hasattr(self, "_layer_load_aborted"):
                self._layer_load_aborted.set()
            if getattr(self, "block_key_hybrid", False):
                load_gate.cancel()
                # Range calls must finish before releasing their get sessions.
                with suppress(Exception):
                    self._drain_attention_transfers(full=True)
            if getattr(self, "use_block_key_layerwise", False):
                self._data_plane.finish_sessions()
            raise
        if (
            self._enable_early_tail_save
            and self.can_put
            and self.current_layer == num_local - 1
            and self.current_layer not in self._recurrent_layers
            and self.layer_save_tasks[self.current_layer]
        ):
            layer_id = self.current_layer
            load_gate.on_attention_enter = lambda: self._submit_tail_save_at_attention(layer_id)
        # KVPP can observe completion after attention; reset at the next bind.
        if not self.use_kvpp:
            self.layer_load_finished_events[self.current_layer].clear()
        if (
            getattr(self, "block_key_hybrid", False) or (self.use_kvpp and self.use_block_key_layerwise)
        ) and self.current_layer == self.num_layers - 1:
            # The final model layer can have no reachable load rows. Completion
            # belongs to the whole request, not whichever group happens to end here.
            for req_id in self._current_layerwise_last_chunk_req_ids:
                self.kv_recv_thread.set_finished_request(req_id)
        if getattr(self, "use_block_key_layerwise", False) and (
            self._layer_load_aborted.is_set() or self.current_layer == self.num_layers - 1
        ):
            self._data_plane.finish_sessions()
        if hasattr(self, "kv_role") and not is_kv_save_role(self.kv_role, getattr(self, "save_decode_cache", False)):
            self.current_layer += 1

    def _collect_boundary_save_blocks(self, requests: list[ReqMeta]) -> dict[int, dict[str, int]]:
        """Group the exact pinned physical source IDs by their pool keys."""
        groups: dict[int, dict[str, int]] = {}
        local_groups = {
            group_id
            for layer_id in range(self.num_layers)
            for group_id, _ in self._groups_for_layerwise_transfer(layer_id)
        }
        for request in requests:
            for group_id, block_id, boundary in request.boundary_puts or ():
                if group_id not in local_groups or not self._is_layerwise_save_owner(group_id):
                    continue
                index = boundary // self.hash_block_size - 1
                if block_id <= 0 or boundary % self.hash_block_size or not 0 <= index < len(request.block_hashes):
                    raise ValueError("Invalid Core boundary-state handoff")
                key = self._make_layerwise_full_key(group_id, block_hash_to_str(request.block_hashes[index]))
                groups.setdefault(group_id, {}).setdefault(key, block_id)
        return groups

    def _alloc_boundary_saves(self, requests: list[ReqMeta]) -> dict[int, SharedBlockData]:
        groups = self._collect_boundary_save_blocks(requests)
        if self.use_block_key_layerwise:
            return self._alloc_boundary_put_sessions(groups)
        shared = {}
        for group_id, blocks in groups.items():
            missing = self._pool_keys_missing(list(blocks))
            keys = [key for key in blocks if key in missing]
            if not keys:
                continue
            size = self._global_group_alloc_size(group_id)
            gvas = self.m_store.batch_alloc(keys, [size] * len(keys), LAYERWISE_READ_LEASE_TTL_MS)
            if gvas is None or len(gvas) != len(keys):
                logger.error("Memcache boundary save allocation returned invalid results for group %d", group_id)
                continue
            allocated = [(key, gva) for key, gva in zip(keys, gvas, strict=True) if 0 < gva < MEMCACHE_SSD_HIT_GVA]
            if any(gva <= 0 for gva in gvas):
                logger.warning("Memcache boundary save allocation failed for one or more objects in group %d", group_id)
            if allocated:
                shared[group_id] = SharedBlockData(
                    block_ids_arr=np.asarray([blocks[key] for key, _ in allocated], dtype=np.int64),
                    block_gvas_arr=np.asarray([gva for _, gva in allocated], dtype=np.int64),
                    req_ids=[],
                    is_last_chunks=[],
                    save_keys=[key for key, _ in allocated],
                )
        return shared

    def _alloc_boundary_put_sessions(self, groups: dict[int, dict[str, int]]) -> dict[int, SharedBlockData]:
        shared = {}
        started_keys: list[str] = []
        try:
            for group_id, blocks in groups.items():
                keys = self._filter_pool_existing_keys(list(blocks))
                if not keys:
                    continue
                results = self._start_layerwise_put_keys(keys, sum(self.group_block_len[group_id]))
                accepted = [key for key, result in zip(keys, results, strict=True) if result == 0]
                if not accepted:
                    continue
                started_keys.extend(accepted)
                with self._put_started_keys_lock:
                    self._put_started_keys.update(accepted)
                shared[group_id] = SharedBlockData(
                    block_ids_arr=np.asarray([blocks[key] for key in accepted], dtype=np.int64),
                    block_gvas_arr=None,
                    req_ids=[],
                    is_last_chunks=[],
                    block_keys=accepted,
                )
        except Exception:
            self._queue_layerwise_revoke_keys(started_keys)
            raise
        return shared

    def _boundary_save_tasks(self, shared: dict[int, SharedBlockData]) -> list[tuple[int, list[LayerTransferTask]]]:
        all_tasks = []
        for layer_id in range(self.num_layers):
            tasks = [
                LayerTransferTask(
                    layer_id=layer_id,
                    block_ranges=[],
                    shared_block_data=shared[group_id],
                    group_id=group_id,
                    layer_idx_in_group=layer_idx,
                    use_key_major_ranges=self.use_block_key_layerwise,
                    final_group_layer=layer_idx + 1 == self.group_num_layers[group_id],
                )
                for group_id, layer_idx in self._groups_for_layerwise_transfer(layer_id)
                if group_id in shared
            ]
            if tasks:
                all_tasks.append((layer_id, tasks))
        return all_tasks

    def save_boundary_states(self, metadata: AscendConnectorMetadata) -> None:
        """Publish pinned boundary objects after ordinary layer hooks finish.

        Finish-only steps also run this path, so checkpoints handed off when
        a request terminates do not need a subsequent real model forward.
        """
        if not self.enable_partial_hash_hits:
            return
        requests = [request for request in metadata.requests if request.event_id is not None]
        if not requests:
            return

        self._finish_gva_boundary_snapshot(wait=True)
        if not self._save_disabled.is_set():
            assert self.kv_send_thread is not None and self.sync_save_events is not None
            if getattr(self, "backend_name", None) == "memcache" and self._try_batch_boundary_put(requests):
                return
            shared = self._alloc_boundary_saves(requests)
            all_tasks = self._boundary_save_tasks(shared)
            if all_tasks:
                if self.use_block_key_layerwise:
                    all_tasks = self._combine_boundary_range_tasks(all_tasks)
                    if len(all_tasks) == 1:
                        boundary_tasks = all_tasks[0][1]
                        if all(task.final_group_layer for task in boundary_tasks) and self._stage_boundary_snapshot(
                            boundary_tasks, requests
                        ):
                            return
                if self.use_layerwise_transfer:
                    # The boundary is available after forward. GVA copies can
                    # share an event and use the existing bounded transfer.
                    boundary_tasks = [task for _, tasks in all_tasks for task in tasks]
                    boundary_tasks[-1].write_finish_keys.extend(
                        key for group in shared.values() for key in group.save_keys
                    )
                    if self._stage_boundary_snapshot(boundary_tasks, requests):
                        return
                    all_tasks = [(boundary_tasks[0].layer_id, boundary_tasks)]
                # The fallback shares the ordinary sender and its layer
                # events. Let it consume the existing recordings first.
                self.wait_for_previous_save()
                for layer_id, tasks in all_tasks:
                    self.sync_save_events[layer_id].record()
                    self.kv_send_thread.add_request(tasks)
                self._wait_for_final_layer_save(self.num_layers)

        for request in requests:
            assert request.event_id is not None
            self._completed_boundary_saves[request.event_id] = 1

    def _try_batch_boundary_put(self, requests: list[ReqMeta]) -> bool:
        if self.layerwise_offload or self.current_layer <= 0:
            return False
        # Mooncake uses the layerwise PUT session below so allocations and
        # range writes follow the same lifecycle as ordinary layerwise saves.
        if not self.use_layerwise_transfer:
            return False
        groups = self._collect_boundary_save_blocks(requests)
        if not groups:
            return False
        # A whole PUT must own every byte of its object. Keep GVA range
        # writes when DCP shards share the allocation or it has padding.
        if any(self._global_group_alloc_size(group) != sum(self.group_block_len[group]) for group in groups):
            return False
        keys = [key for blocks in groups.values() for key in blocks]
        missing = self._pool_keys_missing(keys)
        shared: dict[int, SharedBlockData] = {}
        for group_id, blocks in groups.items():
            keys = [key for key in blocks if key in missing]
            if keys:
                shared[group_id] = SharedBlockData(
                    block_ids_arr=np.asarray([blocks[key] for key in keys], dtype=np.int64),
                    block_gvas_arr=None,
                    req_ids=[],
                    is_last_chunks=[],
                    block_keys=keys,
                )
        if not shared:
            return False
        layers = self._combine_boundary_range_tasks(self._boundary_save_tasks(shared))
        if len(layers) != 1 or not all(task.final_group_layer for task in layers[0][1]):
            return False
        for task in layers[0][1]:
            task.use_key_major_ranges = True
        return self._stage_boundary_snapshot(layers[0][1], requests, whole_keys=True)

    def _combine_boundary_range_tasks(
        self, layers: list[tuple[int, list[LayerTransferTask]]]
    ) -> list[tuple[int, list[LayerTransferTask]]]:
        """Copy each fully available block-key object in one bounded batch."""
        by_group: dict[int, list[LayerTransferTask]] = {}
        for _, tasks in layers:
            for task in tasks:
                by_group.setdefault(task.group_id, []).append(task)
        for group_id, tasks in by_group.items():
            if [task.layer_idx_in_group for task in tasks] != list(range(self.group_num_layers[group_id])):
                return layers

        # The entire boundary is ready after forward on the same compute stream.
        first_layer = layers[0][0]
        combined = []
        for tasks in by_group.values():
            task = tasks[0]
            task.layer_id = first_layer
            task.contiguous_group_layers = len(tasks)
            task.final_group_layer = True
            combined.append(task)
        return [(first_layer, combined)]

    def _stage_boundary_snapshot(
        self, tasks: list[LayerTransferTask], requests: list[ReqMeta], *, whole_keys: bool = False
    ) -> bool:
        # Finish-only steps and unsupported devices use the normal sender.
        # The snapshot must be recorded on the same model stream as its source.
        if (
            getattr(self, "current_layer", 0) <= 0
            or self.backend_name not in ("memcache", "mooncake")
            or self.layerwise_offload
            or not get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY)
        ):
            return False
        sender = self.kv_send_thread
        assert isinstance(sender, KVCacheStoreLayerSendingThread)
        rows: list[LayerBatchReqMeta | LayerRangeReqMeta] = []
        direct_groups = self.group_uses_align_state if whole_keys else ()
        source_batches = []
        size_batches = []
        for task in tasks:
            assert task.shared_block_data is not None
            builder = sender.group_builders[task.group_id] if sender.group_builders else sender.layer_batch_builder
            row = builder.build_addrs(
                task.shared_block_data, task.layer_idx_in_group, contiguous_group_layers=task.contiguous_group_layers
            )
            if isinstance(row, LayerRangeReqMeta):
                if not (direct_groups and direct_groups[task.group_id]):
                    source_batches.append(
                        np.asarray([addr for buffers in row.all_buffers for addr in buffers], dtype=np.int64)
                    )
                    size_batches.append(np.asarray([size for sizes in row.all_sizes for size in sizes], dtype=np.int64))
            else:
                assert isinstance(row, LayerBatchReqMeta)
                source_batches.append(row.addr_array)
                size_batches.append(row.size_array)
            rows.append(row)
        snapshot_sender = self._get_boundary_sender(sender)
        if snapshot_sender is None:
            return False
        packed = self._pack_staged_boundary_spans(source_batches, size_batches)
        if packed is None:
            return False
        ready = torch.npu.Event()
        ready.record()
        done = threading.Event()

        offset = 0
        for task, row in zip(tasks, rows, strict=True):
            if isinstance(row, LayerRangeReqMeta):
                if direct_groups and direct_groups[task.group_id]:
                    # Core gives the exact committed/copy-on-write aligned
                    # state, or a finished tail that was never advanced.
                    # Its connector pin survives until this sender completes.
                    task.snapshot_range_addrs = row.all_buffers
                    logger.info_once(
                        "%s native PUT from a pinned aligned checkpoint enabled",
                        self.backend_name,
                        scope="process",
                    )
                    continue
                group_addrs = []
                for buffers in row.all_buffers:
                    end = offset + len(buffers)
                    group_addrs.append(packed[offset:end].tolist())
                    offset = end
                task.snapshot_range_addrs = group_addrs
            else:
                end = offset + len(row.addr_array)
                task.snapshot_src_addrs = packed[offset:end]
                offset = end
        assert offset == len(packed)
        tasks[0].snapshot_wait = ready.synchronize
        tasks[0].snapshot_done = done
        event_ids = [request.event_id for request in requests if request.event_id is not None]
        assert len(event_ids) == len(requests) and self._gva_boundary_pending is None
        tasks[0].snapshot_whole_keys = whole_keys
        if self.use_block_key_layerwise:
            self._move_boundary_put_keys(tasks)
        else:
            self._gva_boundary_keys = {
                key
                for task in tasks
                if (shared := task.shared_block_data) is not None
                for key in ((shared.block_keys or []) if whole_keys else shared.save_keys)
            }
        self._gva_boundary_pending = (done, event_ids)
        snapshot_sender.add_request(tasks)
        return True

    def _pack_staged_boundary_spans(
        self, source_batches: list[np.ndarray], size_batches: list[np.ndarray]
    ) -> np.ndarray | None:
        if not size_batches:
            return np.empty(0, dtype=np.int64)
        sizes = np.concatenate(size_batches)
        if len(sizes) == 0 or len(sizes) > 65535 or (sizes <= 0).any():
            return None
        strides = (sizes + 511) // 512 * 512
        total = int(strides.sum())
        workspace_mib = 1152 if self.use_block_key_layerwise else 768
        workspace_bytes = workspace_mib * 1024 * 1024
        if total > workspace_bytes:
            return None
        if self._gva_boundary_workspace is None:
            if torch.npu.mem_get_info()[0] < workspace_bytes + 128 * 1024 * 1024:
                return None
            try:
                workspace = torch.empty(workspace_bytes, device="npu", dtype=torch.uint8)
            except torch.OutOfMemoryError:
                return None
            self.m_store.ensure_initialized()
            self.m_store.register_buffer([BufferDescriptor(address=workspace.data_ptr(), size_bytes=workspace_bytes)])
            self._gva_boundary_workspace = workspace
            logger.info("%s boundary snapshot staging enabled (%d bytes)", self.backend_name, workspace_bytes)
        workspace = self._gva_boundary_workspace
        assert workspace is not None
        packed = workspace.data_ptr() + np.concatenate((np.zeros(1, dtype=np.int64), strides.cumsum()[:-1]))
        source = torch.as_tensor(np.concatenate(source_batches), device=workspace.device)
        dst = torch.as_tensor(packed, device=workspace.device)
        lengths = torch.as_tensor(sizes, device=workspace.device)
        batch_memcpy_kernel[(len(sizes),)](source, dst, lengths, BLOCK_SIZE=8192)
        return packed

    def _move_boundary_put_keys(self, tasks: list[LayerTransferTask]) -> None:
        keys: set[str] = set()
        for task in tasks:
            shared = task.shared_block_data
            assert shared is not None and shared.block_keys is not None
            keys.update(shared.block_keys)
        with self._put_started_keys_lock, self._boundary_put_keys_lock:
            assert not self._boundary_put_keys and keys.issubset(self._put_started_keys)
            self._put_started_keys.difference_update(keys)
            self._boundary_put_keys.update(keys)

    def _get_boundary_sender(self, current: KVCacheStoreLayerSendingThread) -> KVCacheStoreLayerSendingThread | None:
        if self._boundary_sender_unavailable:
            return None
        if self._boundary_sender is not None:
            return self._boundary_sender
        assert self.layer_save_finished_events is not None and self.sync_save_events is not None
        ready = threading.Event()
        sender = KVCacheStoreLayerSendingThread(
            m_store=self.m_store,
            token_database=self.token_database,
            block_size=self.block_size,
            tp_rank=self.tp_rank,
            dcp_size=self.dcp_size,
            page_size_bytes=self.page_size_bytes,
            ready_event=ready,
            num_layers=self.num_layers,
            layer_save_finished_events=self.layer_save_finished_events,
            sync_save_events=self.sync_save_events,
            group_builders=current.group_builders,
            put_started_keys=self._boundary_put_keys if self.use_block_key_layerwise else None,
            put_started_keys_lock=self._boundary_put_keys_lock if self.use_block_key_layerwise else None,
            session_tracker=self._layerwise_session_tracker if self.use_block_key_layerwise else None,
            raise_on_transfer_failure=current.raise_on_transfer_failure,
            invalid_block_ids=self._invalid_block_ids,
            invalid_block_ids_lock=self._invalid_block_ids_lock,
        )
        sender.name = f"{self.backend_name.capitalize()}BoundarySnapshotSender"
        sender.save_disabled = self._save_disabled
        sender.start()
        if not ready.wait(timeout=10):
            sender.stop()
            sender.join(timeout=10)
            self._boundary_sender_unavailable = True
            return None
        self._boundary_sender = sender
        logger.info("%s dedicated boundary snapshot sender ready", self.backend_name.capitalize())
        return sender

    def _finish_gva_boundary_snapshot(self, wait: bool) -> None:
        pending = getattr(self, "_gva_boundary_pending", None)
        if pending is None:
            return
        done, ids = pending
        sender = getattr(self, "_boundary_sender", None) or self.kv_send_thread
        assert sender is not None
        sender.raise_if_failed()
        if wait:
            while not done.wait(timeout=0.1):
                sender.raise_if_failed()
                if not sender.is_alive():
                    raise RuntimeError("Boundary snapshot sender stopped before completion")
        elif not done.is_set():
            return
        sender.raise_if_failed()
        self._completed_boundary_saves.update(dict.fromkeys(ids, 1))
        self._gva_boundary_pending = None
        self._gva_boundary_keys.clear()

    def build_connector_worker_meta(self) -> AscendStoreKVConnectorWorkerMetadata | None:
        self._finish_gva_boundary_snapshot(wait=getattr(self, "current_layer", 0) == 0)
        if not self._completed_boundary_saves:
            return None
        completed, self._completed_boundary_saves = self._completed_boundary_saves, {}
        return AscendStoreKVConnectorWorkerMetadata(completed)

    def save_kv_layer(self, connector_metadata: AscendConnectorMetadata) -> None:
        num_local = self._get_num_local_layers()
        layer_id = self.current_layer
        if layer_id >= num_local:
            return
        self._submit_layer_save(layer_id)
        if self.block_key_hybrid:
            # Apply the send backlog policy after this layer's put is enqueued.
            self._finish_attention_window()
        if layer_id == num_local - 1 and self.use_block_key_layerwise and self.layerwise_offload:
            self._wait_for_final_layer_save(num_local)
        self.current_layer += 1

    def _wait_for_final_layer_save(self, num_local: int) -> None:
        """Drain step saves before rearming completion events for the next step."""
        assert self.layer_save_finished_events is not None
        save_finished_events = self.layer_save_finished_events
        self._drain_attention_transfers(drain_recv=False, full=True)
        if getattr(self, "layerwise_offload", False):
            self._check_hybrid_load_errors()
        for event in save_finished_events[:num_local]:
            event.clear()
