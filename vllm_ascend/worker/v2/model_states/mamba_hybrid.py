# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_states/mamba_hybrid.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker import mamba_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
    MambaHybridAttnMetadata,
    MambaHybridModelState,
)
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    get_mamba_group_ids,
    get_mamba_group_params,
    get_mamba_groups,
    preprocess_mamba_align_fused_kernel,
    validate_mamba_state_copy_funcs,
)
from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
from vllm_ascend.utils import (
    model_uses_kimi_kda,
    model_uses_kpool_indexer,
    vllm_version_is,
)
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.kv_connector import needs_mamba_state_copy_after_load
from vllm_ascend.worker.v2.model_states.default import AscendModelState

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheSpec

    from vllm_ascend.ops.triton.mamba.graph_state import GDNGraphStateUpdater
    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

# Copy block size used by the upstream fused mamba kernels.
_COPY_BLOCK_SIZE = 1024
_PREPROCESS_BLOCK_SIZE = 256


def _partition_gdn_groups(attn_groups: list[list[AttentionGroup]]):
    """Keep one full build per compatible GDN spec and preserve cache-group indices."""
    leaders: dict[tuple[KVCacheSpec, type[AscendGDNAttentionMetadataBuilder]], tuple[str, GDNGraphStateUpdater]] = {}
    followers = []
    build_groups = []
    for group_id, groups in enumerate(attn_groups):
        retained = []
        for group in groups_with_metadata_builders(groups):
            builder = group.get_metadata_builder(0)
            # Hook owners must stay in the build loop so their hooks are collected.
            if (
                isinstance(builder, AscendGDNAttentionMetadataBuilder)
                and builder.supports_update_block_table
                and not callable(getattr(builder, "prepare_step_metadata", None))
            ):
                key = (group.kv_cache_spec, type(builder))
                if key in leaders:
                    followers.append((group_id, group, builder, leaders[key]))
                    continue
                leaders[key] = (group.layer_names[0], builder.graph_state_updater)
            retained.append(group)
        build_groups.append(retained)
    return build_groups, followers


@dataclass
class _LayerwiseMambaCopyState:
    """Per-step bookkeeping for the deferred mamba align pre-copy.

    With a layerwise KV pool connector, each mamba layer's running-state copy
    must wait until that layer's remote load has landed. The copies stay
    GPU-resident (same fused kernel as the bulk path) and are launched from
    ``AscendMambaHybridModelState.do_mamba_copy_for_layer`` by the connector's
    ``wait_for_layer_load`` hook.
    """

    ctx: MambaSpecDecodeGPUContext
    num_reqs: int
    idx_mapping: torch.Tensor
    pending_layers: set[str]


class AscendMambaHybridModelState(MambaHybridModelState, AscendModelState):
    """Mamba state with Ascend-specific attention metadata construction.

    Mamba request lifecycle and cache-state handling are inherited from
    :class:`MambaHybridModelState`. ``AscendModelState`` remains the second
    base so cooperative ``super()`` calls retain the Ascend model-state MRO.

    On top of the upstream behaviour this class supports deferring the align
    pre-copy per layer when a layerwise KV transfer connector is active: the
    decision kernel still runs during ``preprocess_state`` (it only advances
    GPU state indices), while the actual state copies execute one layer at a
    time right after that layer's KV load finishes.
    """

    # Annotated locally because mypy (``--follow-imports skip``) does not
    # analyze the upstream base class body where these are defined.
    _mamba_ctx: MambaSpecDecodeGPUContext | None
    _mamba_state_copy_funcs: Any

    @property
    def mamba_prefix_caching(self) -> bool:
        return self.prefix_caching

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._xlite_graph_enabled = get_ascend_config().xlite_graph_config.enabled
        self._mamba_spec: MambaSpec | None = None
        self._mamba_group_ids: list[int] = []
        self._layerwise_mamba_copy: _LayerwiseMambaCopyState | None = None
        self._layer_state_ranges: dict[str, tuple[int, int]] | None = None
        self._pending_bulk_copy: tuple[MambaSpecDecodeGPUContext, int, torch.Tensor] | None = None
        self._megakdn_trackers: list[Any] = []
        self._megakdn_reset_slots: list[int] = []
        self._active_megakdn_deferred: list[
            tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]
        ] = []
        self._active_megakdn_boundary_ctxs: list[Any] = []
        self._megakdn_req_id_to_index: dict[str, int] | None = None

    def add_request(self, req_index: int, *args, **kwargs) -> None:
        super().add_request(req_index, *args, **kwargs)
        if getattr(self, "_megakdn_trackers", None):
            if isinstance(req_index, int):
                self._megakdn_reset_slots.append(int(req_index))
            elif (req_map := getattr(self, "_megakdn_req_id_to_index", None)) is not None:
                mapped = req_map.get(req_index)
                if isinstance(mapped, int):
                    self._megakdn_reset_slots.append(mapped)

    def remove_request(self, req_id: str) -> None:
        if getattr(self, "_megakdn_trackers", None):
            req_map = getattr(self, "_megakdn_req_id_to_index", None)
            if req_map is not None:
                req_idx = req_map.get(req_id)
                if isinstance(req_idx, int):
                    self._megakdn_reset_slots.append(req_idx)
        super().remove_request(req_id)

    def _drain_megakdn_reset_slots(self) -> None:
        slots = getattr(self, "_megakdn_reset_slots", None)
        if not slots:
            return
        self._megakdn_reset_slots = []
        for tracker in getattr(self, "_megakdn_trackers", ()):
            tracker.reset_slots(slots)

    def _megakdn_live_slots(self) -> set[int] | None:
        req_map = getattr(self, "_megakdn_req_id_to_index", None)
        if req_map is None:
            return None
        return {int(v) for v in req_map.values()}

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig, block_tables: BlockTables) -> None:
        if kv_cache_config.hisparse_host_num_blocks is not None:
            layer_names = (name for group in kv_cache_config.kv_cache_groups for name in group.layer_names)
            for layer in get_layers_from_vllm_config(self.vllm_config, MambaBase, layer_names).values():
                # The connector keeps the raw page. Only the layer needs its state views.
                if isinstance(layer.kv_cache, torch.Tensor):
                    layer.bind_kv_cache(layer.kv_cache)
        super().initialize_kv_cache(kv_cache_config, block_tables)

    def _get_aligned_state_index_views(self, indices: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # The gather refreshes values in fixed storage. Reuse only row views;
        # a request-count, stride or backing-storage change rebuilds them.
        key = (indices.data_ptr(), indices.shape, indices.stride(), indices.dtype, indices.device)
        cached = getattr(self, "_aligned_state_index_views", None)
        if cached is None or cached[0] != key:
            cached = (key, indices.unbind(0))
            self._aligned_state_index_views = cached
        return cached[1]

    def _get_mamba_group_info(self, kv_cache_config: KVCacheConfig) -> tuple[list[int], MambaSpec]:
        if self._mamba_spec is None:
            groups = get_mamba_groups(kv_cache_config)
            group_ids = get_mamba_group_ids(groups)
            # Native manager params carry scheduling policy after #61452.
            get_mamba_group_params(kv_cache_config, group_ids)
            self._mamba_group_ids = group_ids
            self._mamba_spec = next(iter(groups))
        return self._mamba_group_ids, self._mamba_spec

    def _get_layer_state_ranges(self, kv_cache_config: KVCacheConfig) -> dict[str, tuple[int, int]]:
        """Map every mamba layer name to its (start, end) range in the
        flattened (layer, state-type) metadata arrays of
        ``MambaSpecDecodeGPUContext`` (same iteration order as
        ``initialize_from_forward_context``)."""
        if self._layer_state_ranges is None:
            assert self._mamba_spec is not None
            ranges: dict[str, tuple[int, int]] = {}
            idx = 0
            for mamba_group_id in self._mamba_group_ids:
                group = kv_cache_config.kv_cache_groups[mamba_group_id]
                for layer_name in group.layer_names:
                    # Match the per-type rows populated by the existing copy context.
                    spec = mamba_utils._get_mamba_spec_for_layer(group, layer_name)
                    num_state_types = len(self._mamba_state_copy_funcs[spec.mamba_type])
                    ranges[layer_name] = (idx, idx + num_state_types)
                    idx += num_state_types
            self._layer_state_ranges = ranges
        return self._layer_state_ranges

    def _prepare_layerwise_mamba_copy(
        self,
        ctx: MambaSpecDecodeGPUContext,
        num_reqs: int,
        idx_mapping: torch.Tensor,
        kv_cache_config: KVCacheConfig,
    ) -> bool:
        """Hand the deferred pre-copy over to a layerwise-capable connector.

        Returns True when the connector takes over executing the per-layer
        copies (it will call ``do_mamba_copy_for_layer`` from its
        ``wait_for_layer_load``); in that case the bulk pre-copy launch is
        skipped for this step.
        """
        if not has_kv_transfer_group():
            return False
        connector = get_kv_transfer_group()
        prepare_mamba_state_copy = getattr(connector, "prepare_mamba_state_copy", None)
        if not callable(prepare_mamba_state_copy):
            return False
        if not prepare_mamba_state_copy(self):
            return False
        self._layerwise_mamba_copy = _LayerwiseMambaCopyState(
            ctx=ctx,
            num_reqs=num_reqs,
            idx_mapping=idx_mapping,
            pending_layers=set(self._get_layer_state_ranges(kv_cache_config)),
        )
        return True

    def _finish_previous_layerwise_mamba_copy(self) -> None:
        """Validate and drop the previous step's deferral, if any.

        Runs at the start of the next ``preprocess_state`` so the check is
        serialized behind every per-layer hook of the previous step even under
        async scheduling (the sample-path postprocess may lag one step).
        """
        pending = self._layerwise_mamba_copy
        self._layerwise_mamba_copy = None
        if pending is None:
            return
        if pending.pending_layers:
            raise RuntimeError(f"Mamba state copy was not executed for loaded layers: {sorted(pending.pending_layers)}")
        connector = get_kv_transfer_group()
        finish_mamba_state_copy = getattr(connector, "finish_mamba_state_copy", None)
        if callable(finish_mamba_state_copy):
            finish_mamba_state_copy()

    def do_mamba_copy_for_layer(self, layer_name: str) -> None:
        """Execute one layer's deferred align pre-copy.

        Called by the layerwise connector after ``layer_name``'s KV load (the
        layer's conv/ssm state included) has completed. The launch reuses the
        per-request src/dst columns produced by this step's decision kernel
        and slices the GPU-resident metadata arrays down to the layer's own
        (layer, state-type) entries, so no CPU-GPU sync is needed.
        """
        pending = self._layerwise_mamba_copy
        if pending is None or layer_name not in pending.pending_layers:
            return
        state_range = (self._layer_state_ranges or {}).get(layer_name)
        if state_range is None:
            return
        start, end = state_range
        ctx = pending.ctx
        # Same kernel and arguments as MambaSpecDecodeGPUContext.run_fused_
        # precopy, restricted to one layer's state rows: the grid's second
        # axis is the state index and the kernel fast-exits per request when
        # src_col < 0 or src_col == dst_col (no copy for that request).
        # Resolved through the mamba_utils module attribute so the NPU-safe
        # kernel installed by the NPU platform's triton-kernel override
        # registration is used (upstream's uint64 vectorized temporal copy
        #  faults the Ascend vector core).
        mamba_utils.precopy_mamba_align_fused_kernel[(pending.num_reqs, end - start)](
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            ctx.block_table_ptrs,
            ctx.block_table_stride_req,
            ctx.state_base_addrs[start:end],
            ctx.state_block_strides[start:end],
            ctx.state_elem_sizes[start:end],
            ctx.state_inner_sizes[start:end],
            ctx.state_conv_widths[start:end],
            ctx.state_group_indices[start:end],
            ctx.state_dim_row_count[start:end],
            ctx.state_dim_row_stride[start:end],
            pending.idx_mapping,
            pending.num_reqs,
            COPY_BLOCK_SIZE=_COPY_BLOCK_SIZE,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=True,
            # Mirrors the upstream bulk call: ReplaySSM models zero the
            # temporal token bias on copy, the layerwise path must agree.
            ZERO_TEMPORAL_TOKEN_BIAS=ctx.replayssm is not None,
        )
        pending.pending_layers.discard(layer_name)

    def _ensure_align_ctx(
        self,
        kv_cache_config: KVCacheConfig,
        mamba_group_ids: list[int],
        block_tables: tuple[torch.Tensor, ...],
    ) -> MambaSpecDecodeGPUContext:
        if self._mamba_ctx is None:
            if self._mamba_state_copy_funcs is None:
                mamba_groups = get_mamba_groups(kv_cache_config)
                mamba_types = {spec.mamba_type for spec in mamba_groups}
                copy_funcs = self.model.get_mamba_state_copy_funcs(mamba_types)
                validate_mamba_state_copy_funcs(mamba_groups, copy_funcs)
                self._mamba_state_copy_funcs = copy_funcs
            # vLLM #55688 counts state tensors from each layer's bindings.
            self._mamba_ctx = MambaSpecDecodeGPUContext.create(
                max_num_reqs=self.max_num_reqs,
                kv_cache_config=kv_cache_config,
                copy_funcs=self._mamba_state_copy_funcs,
                device=self.device,
                forward_context=self.vllm_config.compilation_config.static_forward_context,
            )
        ctx = self._mamba_ctx
        if not ctx.is_initialized:
            ctx.initialize_from_forward_context(
                kv_cache_config,
                self.vllm_config.compilation_config.static_forward_context,
                self._mamba_state_copy_funcs,
                [block_tables[gid] for gid in mamba_group_ids],
            )
        return ctx

    def preprocess_state(
        self,
        input_batch: AscendInputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        """Migrate each request's mamba state across block boundaries before
        the forward (V1 align semantics, done on GPU).

        Mirrors the upstream flow, but when a layerwise KV pool connector is
        active the actual state copies are deferred: they are launched per
        layer from the connector's ``wait_for_layer_load`` hook so each copy
        only reads state that has already been loaded remotely. Running the
        bulk pre-copy here instead would race with the in-flight layerwise
        loads and read half-loaded state. Non-layerwise connectors can opt in
        to a bulk copy after the runner connector completes pre_forward.
        """
        self._drain_megakdn_reset_slots()
        if not self.mamba_prefix_caching:
            return
        pcp_manager = getattr(self, "pcp_manager", None)
        if pcp_manager is not None and self._uses_global_mamba_pcp():
            pcp_context = pcp_manager.build_attention_context(input_batch, block_tables)
            input_batch = pcp_context.global_batch
            block_tables = pcp_context.global_block_tables
        num_reqs = input_batch.num_reqs
        if num_reqs == 0:
            return
        self._finish_previous_layerwise_mamba_copy()
        mamba_group_ids, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)

        # The state-advance + pre-copy kernels run every step; they fast-exit
        # per request when src_col < 0 or src_col == dst_col, so no copy
        # happens on steps that don't cross a block boundary.
        grid = ((num_reqs + _PREPROCESS_BLOCK_SIZE - 1) // _PREPROCESS_BLOCK_SIZE,)
        preprocess_mamba_align_fused_kernel[grid](
            input_batch.idx_mapping,
            self._mamba_state_idx_gpu,
            num_computed_tokens,
            input_batch.query_start_loc,
            self.num_accepted_tokens_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            num_reqs,
            BLOCK_SIZE=_PREPROCESS_BLOCK_SIZE,
            MAMBA_BLOCK_SIZE=mamba_spec.block_size,
        )
        if self._prepare_layerwise_mamba_copy(ctx, num_reqs, input_batch.idx_mapping, kv_cache_config):
            # Per-layer copies are executed by the connector right after each
            # layer's KV load finishes (do_mamba_copy_for_layer).
            return
        if has_kv_transfer_group() and needs_mamba_state_copy_after_load(get_kv_transfer_group()):
            # Sync KV loads run later in KVConnector.pre_forward. Keep the
            # decision kernel above before attention metadata construction,
            # but copy the loaded state only after pre_forward has completed.
            if self._pending_bulk_copy is not None:
                raise RuntimeError("Previous Mamba bulk copy was not consumed")
            self._pending_bulk_copy = (ctx, num_reqs, input_batch.idx_mapping)
            return
        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            input_batch.idx_mapping,
        )

    def copy_state_after_kv_load(self) -> None:
        """Run bulk pre-copy before eager execution or FULL graph replay."""
        pending = self._pending_bulk_copy
        if pending is None:
            return
        self._pending_bulk_copy = None
        ctx, num_reqs, idx_mapping = pending
        ctx.run_fused_precopy(
            num_reqs,
            self._mamba_state_idx_gpu,
            self._mamba_src_col_gpu,
            self._mamba_src_off_gpu,
            idx_mapping,
        )

    def finish_execution(self, *, failed: bool) -> None:
        active_deferred = getattr(self, "_active_megakdn_deferred", [])
        self._active_megakdn_deferred = []
        boundary_ctxs = getattr(self, "_active_megakdn_boundary_ctxs", [])
        self._active_megakdn_boundary_ctxs = []
        if failed:
            self._pending_bulk_copy = None
            for md, tracker, rec_rows, *_ in active_deferred:
                if getattr(md, "_megakdn_deferred_commit", False):
                    md._megakdn_deferred_commit = False
                    tracker.reset_slots(rec_rows)
            for ctx in boundary_ctxs:
                if callable(getattr(ctx, "set_step_record_rows", None)):
                    ctx.set_step_record_rows(None)
        super().finish_execution(failed=failed)

    def postprocess_state(self, *args, **kwargs):
        result = super().postprocess_state(*args, **kwargs)
        active_deferred = getattr(self, "_active_megakdn_deferred", [])
        self._active_megakdn_deferred = []
        if active_deferred:
            num_sampled = args[1] if len(args) > 1 else kwargs.get("num_sampled")
            for md, tracker, rec_rows, full_pages, q_starts, req_indices, step_window in active_deferred:
                if not getattr(md, "_megakdn_deferred_commit", False):
                    continue
                md._megakdn_deferred_commit = False
                if isinstance(num_sampled, int):
                    const_acc = torch.full(
                        (int(rec_rows.numel()),),
                        max(int(num_sampled), 1),
                        dtype=torch.int32,
                        device=tracker.device,
                    )
                    tracker.advance(
                        rec_rows,
                        const_acc,
                        full_pages,
                        query_start_loc=q_starts,
                        request_indices=req_indices,
                        max_step_window=step_window,
                    )
                elif isinstance(num_sampled, torch.Tensor):
                    tracker.advance(
                        rec_rows,
                        num_sampled,
                        full_pages,
                        query_start_loc=q_starts,
                        request_indices=req_indices,
                        max_step_window=step_window,
                    )
        return result

    def _uses_global_mamba_pcp(self) -> bool:
        model_config = self.vllm_config.model_config
        return model_uses_kpool_indexer(model_config) or model_uses_kimi_kda(model_config)

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        self._check_finegrained_tp_idle_graph_step(cudagraph_mode)
        # Match the upstream Mamba contract without enabling DBO.
        assert ubatch_idx == 0, "DBO is not supported on Ascend"
        # Same wiring as default.py: rebuild the per-group table each step and feed the
        # xlite adapter's per-group consumer via the build-time callback.
        self._decoder_replay_common_metadata = {}
        pcp_manager = getattr(self, "pcp_manager", None)
        pcp_context = None
        if pcp_manager is not None and self._uses_global_mamba_pcp() and pcp_manager.is_target_attn_groups(attn_groups):
            pcp_context = pcp_manager.build_attention_context(input_batch, block_tables, slot_mappings)

        def build_metadata(**kwargs):
            if pcp_context is not None and (
                not getattr(input_batch, "is_dummy", False)
                or getattr(input_batch, "is_cpp_profile", False)
                or pcp_context.global_batch is not input_batch
                or (
                    pcp_manager is not None
                    and model_uses_kpool_indexer(self.vllm_config.model_config)
                    and pcp_manager.shard_decode_requests
                )
            ):
                # Recurrent state uses global request order; SFA keeps local queries.
                # Sharded GLM decode capture must use the same global KDA
                # extent as replay, even on a rank with no live requests.
                local_groups = [
                    [group for group in groups if not isinstance(group.kv_cache_spec, MambaSpec)]
                    for groups in attn_groups
                ]
                mamba_groups = [
                    [group for group in groups if isinstance(group.kv_cache_spec, MambaSpec)] for groups in attn_groups
                ]
                metadata = AscendMambaHybridModelState._build_attn_metadata_for_batch(
                    self,
                    input_batch,
                    cudagraph_mode,
                    block_tables,
                    slot_mappings,
                    local_groups,
                    kv_cache_config,
                    for_capture,
                    use_pcp_padding=True,
                    pcp_context=pcp_context,
                )
                metadata.update(
                    AscendMambaHybridModelState._build_attn_metadata_for_batch(
                        self,
                        pcp_context.global_batch,
                        cudagraph_mode,
                        pcp_context.global_block_tables,
                        pcp_context.global_slot_mappings,
                        mamba_groups,
                        kv_cache_config,
                        for_capture,
                        use_pcp_padding=False,
                        pcp_context=pcp_context,
                    )
                )
                return metadata
            return AscendMambaHybridModelState._build_attn_metadata_for_batch(
                self,
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture,
                use_pcp_padding=pcp_context is not None,
                pcp_context=pcp_context,
            )

        device_metadata = getattr(self, "device_metadata", None)
        if device_metadata is not None:
            # Real, capture and idle batches share one producer lifecycle.
            self.attn_metadata = device_metadata.run_build(
                build_metadata,
                attn_groups=attn_groups,
                full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
                for_cudagraph_capture=for_capture,
            )
        else:
            self.attn_metadata = build_metadata()
        AscendMambaHybridModelState._prepare_megakdn_watermark(
            self, input_batch, cudagraph_mode, pcp_context, for_capture
        )
        if self.recoverssm is not None:
            self.recoverssm.record_step(self.attn_metadata, attn_groups, for_capture=for_capture)
        return self.attn_metadata

    def _prepare_megakdn_watermark(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        pcp_context: "AscendPCPAttentionContext | None",
        for_capture: bool,
    ) -> None:
        """Stage per-group fixed-address watermark metadata or flush lazy records before fallback."""
        self._active_megakdn_deferred = []
        self._active_megakdn_boundary_ctxs = []
        attn_metadata = getattr(self, "attn_metadata", None)
        if not isinstance(attn_metadata, dict):
            return
        groups: list[Any] = []
        seen: set[int] = set()
        trackers = getattr(self, "_megakdn_trackers", None)
        if trackers is None:
            trackers = []
            self._megakdn_trackers = trackers
        for md in attn_metadata.values():
            if id(md) in seen or getattr(md, "_megakdn_tracker", None) is None:
                continue
            seen.add(id(md))
            groups.append(md)
            tracker = md._megakdn_tracker
            if all(t is not tracker for t in trackers):
                trackers.append(tracker)
        self._drain_megakdn_reset_slots()
        if not groups or for_capture:
            return

        from vllm_ascend.models.glm5next.megakdn import compute_may_cross_boundary

        batch = getattr(pcp_context, "global_batch", None) if pcp_context is not None else None
        if batch is None:
            batch = input_batch
        num_live_batch_reqs = int(getattr(batch, "num_reqs", 0) or 0)
        is_dummy = bool(getattr(batch, "is_dummy", False)) or num_live_batch_reqs <= 0
        is_full_graph = cudagraph_mode == CUDAGraphMode.FULL
        padded_tokens = int(getattr(batch, "num_tokens_after_padding", 0) or getattr(batch, "num_tokens", 0) or 0)
        idx_mapping = getattr(batch, "idx_mapping", None)
        live_slots = self._megakdn_live_slots()
        max_concurrent_batches = getattr(getattr(self, "vllm_config", None), "max_concurrent_batches", 1)

        for md in groups:
            tracker = md._megakdn_tracker
            group_layers = getattr(md, "_megakdn_group_layers", ())
            binding = getattr(md, "_megakdn_binding", None)
            eff_wm = int(getattr(md, "_megakdn_eff_wm", 1))
            step_window = int(getattr(md, "_megakdn_step_window", 6))
            ctx = getattr(md, "recoverssm_context", None)
            spec_pages = getattr(md, "spec_state_indices_tensor", None)
            padded_bs = (
                int(spec_pages.shape[0])
                if (spec_pages is not None and spec_pages.ndim >= 1)
                else int(getattr(batch, "num_reqs_after_padding", 0) or 0)
            )
            if is_dummy:
                if is_full_graph and padded_bs > 0:
                    tracker.prepare_capture(padded_bs)
                if ctx is not None and callable(getattr(ctx, "set_step_record_rows", None)):
                    ctx.set_step_record_rows(None)
                md._megakdn_deferred_commit = False
                continue

            num_spec = int(getattr(md, "num_spec_decodes", 0) or 0)
            num_prefills = int(getattr(md, "num_prefills", 0) or 0)
            num_decodes = int(getattr(md, "num_decodes", 0) or 0)
            can_replay_megakdn = bool(
                is_full_graph
                and binding is not None
                and eff_wm > 1
                and num_spec > 0
                and num_prefills == 0
                and num_decodes == 0
                and spec_pages is not None
                and idx_mapping is not None
                and 0 < padded_bs <= tracker.max_records
                and binding.has_captured_shape(padded_bs, padded_tokens)
            )
            if not can_replay_megakdn:
                if tracker._has_unflushed and group_layers:
                    tracker.flush_active(group_layers, live_slots=live_slots)
                if ctx is not None and callable(getattr(ctx, "set_step_record_rows", None)):
                    ctx.set_step_record_rows(None)
                md._megakdn_deferred_commit = False
                continue

            commit = getattr(md, "recoverssm_commit", None)
            align = getattr(commit, "align", None)
            req_indices = getattr(commit, "request_indices", None)
            live_reqs = min(num_spec, num_live_batch_reqs, int(spec_pages.shape[0]))
            if req_indices is not None:
                req_idx_dev = req_indices[:live_reqs].to(device=idx_mapping.device, dtype=torch.long)
                live_idx_mapping = idx_mapping.index_select(0, req_idx_dev)
            else:
                live_idx_mapping = idx_mapping[:live_reqs]
            live_pages = spec_pages[:live_reqs, 0] if spec_pages.ndim == 2 else spec_pages[:live_reqs]
            full_pages = spec_pages[:padded_bs, 0] if spec_pages.ndim == 2 else spec_pages[:padded_bs]

            may_cross = False
            if align is not None:
                seq_lens_np = getattr(batch, "seq_lens_np", None)
                seq_lens_cpu = (
                    torch.from_numpy(seq_lens_np[:num_live_batch_reqs]) if seq_lens_np is not None else None
                )
                req_idx_cpu = req_indices.detach().to("cpu") if req_indices is not None else None
                may_cross = compute_may_cross_boundary(
                    seq_lens_cpu,
                    live_reqs,
                    getattr(align, "block_size", None),
                    step_window,
                    request_indices_cpu=req_idx_cpu,
                    max_concurrent_batches=max_concurrent_batches,
                )

            spec_meta = getattr(md, "spec_decode_metadata", None)
            conv_meta = getattr(spec_meta, "spec_causal_conv1d", None) if spec_meta is not None else None
            orig_commit = getattr(md, "commit_recoverssm_state", None)
            q_starts = getattr(md, "spec_query_start_loc", None)

            if may_cross:
                # Flush lazy state before a potential block-boundary step so megakdn runs with pending=0
                # and post-sampling Triton commit creates exact boundary snapshots via record_rows.
                if tracker._has_unflushed and group_layers:
                    tracker.flush_active(group_layers, live_slots=live_slots)
                rec_rows, conv_acc = tracker.prepare_step(
                    live_idx_mapping,
                    live_pages,
                    padded_batch_size=padded_bs,
                )
                md.record_rows = rec_rows
                md.pending = tracker.pending
                md.commit_watermark = tracker.commit_watermark
                md.num_accepted_tokens = conv_acc
                if conv_meta is not None:
                    conv_meta.num_accepted_tokens = conv_acc
                md._megakdn_deferred_commit = False
                if ctx is not None and callable(getattr(ctx, "set_step_record_rows", None)):
                    ctx.set_step_record_rows(rec_rows)
                    self._active_megakdn_boundary_ctxs.append(ctx)

                def _commit_boundary(
                    accepted_tokens: torch.Tensor,
                    *,
                    _tracker=tracker,
                    _rec_rows=rec_rows,
                    _ctx=ctx,
                    _orig=orig_commit,
                ):
                    try:
                        return _orig(accepted_tokens) if callable(_orig) else None
                    finally:
                        if _ctx is not None and callable(getattr(_ctx, "set_step_record_rows", None)):
                            _ctx.set_step_record_rows(None)
                        _tracker.reset_slots(_rec_rows)

                md.commit_recoverssm_state = _commit_boundary
                continue

            rec_rows, conv_acc = tracker.prepare_step(
                live_idx_mapping,
                live_pages,
                padded_batch_size=padded_bs,
            )
            md.record_rows = rec_rows
            md.pending = tracker.pending
            md.commit_watermark = tracker.commit_watermark
            md.num_accepted_tokens = conv_acc
            if conv_meta is not None:
                conv_meta.num_accepted_tokens = conv_acc
            md._megakdn_deferred_commit = True
            if ctx is not None and callable(getattr(ctx, "set_step_record_rows", None)):
                ctx.set_step_record_rows(None)

            def _commit_with_megakdn_watermark(
                accepted_tokens: torch.Tensor,
                *,
                _md=md,
                _tracker=tracker,
                _rec_rows=rec_rows,
                _full_pages=full_pages,
                _q_starts=q_starts,
                _req_indices=req_indices,
                _step_window=step_window,
                _orig=orig_commit,
            ):
                if getattr(_md, "_megakdn_deferred_commit", False):
                    _md._megakdn_deferred_commit = False
                    _tracker.advance(
                        _rec_rows,
                        accepted_tokens,
                        _full_pages,
                        query_start_loc=_q_starts,
                        request_indices=_req_indices,
                        max_step_window=_step_window,
                    )
                    return None
                res = _orig(accepted_tokens) if callable(_orig) else None
                _tracker.reset_slots(_rec_rows)
                return res

            md.commit_recoverssm_state = _commit_with_megakdn_watermark
            self._active_megakdn_deferred.append(
                (md, tracker, rec_rows, full_pages, q_starts, req_indices, step_window)
            )

    def _build_attn_metadata_for_batch(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool,
        *,
        use_pcp_padding: bool,
        pcp_context: "AscendPCPAttentionContext | None" = None,
    ) -> dict[str, Any]:
        if cudagraph_mode == CUDAGraphMode.FULL:
            num_reqs = input_batch.num_reqs_after_padding
            num_tokens = input_batch.num_tokens_after_padding
        else:
            num_reqs = input_batch.num_reqs
            # PCP pads all ranks to the largest local token count. Attention
            # metadata must describe the actual model-input tensor width.
            num_tokens = input_batch.num_tokens_after_padding if use_pcp_padding else input_batch.num_tokens

        # Keep recurrent queries logical while attention inputs include graph padding.
        # TODO: Remove this dummy-padding special case once the common metadata
        # path handles padded attention inputs separately from logical queries.
        num_input_tokens = num_tokens
        if cudagraph_mode == CUDAGraphMode.PIECEWISE and input_batch.is_dummy:
            num_input_tokens = input_batch.num_tokens_after_padding

        is_prefilling_np = input_batch.is_prefilling_np[: input_batch.num_reqs]
        if input_batch.prefill_runs_as_decode_np is not None:
            # vLLM #58400 runs one-token prompt tails as decodes. Their
            # placeholder drafts need rollback-capable decode metadata.
            is_prefilling_np = is_prefilling_np & ~input_batch.prefill_runs_as_decode_np[: input_batch.num_reqs]
        is_prefilling = torch.zeros(num_reqs, dtype=torch.bool, device="cpu")
        is_prefilling[: input_batch.num_reqs] = torch.from_numpy(is_prefilling_np)

        num_accepted_tokens = None
        num_decode_draft_tokens_cpu = None
        num_scheduled_spec_tokens = self.vllm_config.num_scheduled_spec_tokens
        # PCP local SFA rows can repeat or omit requests. Only the global
        # Mamba pass consumes the per-request draft counts retained by vLLM #75226.
        if (
            not for_capture
            and num_scheduled_spec_tokens > 0
            and (pcp_context is None or input_batch is pcp_context.global_batch)
        ):
            num_accepted_tokens = self.num_accepted_tokens_gpu.new_ones(num_reqs)
            num_accepted_tokens[: input_batch.num_reqs] = self.num_accepted_tokens_gpu[
                input_batch.idx_mapping[: input_batch.num_reqs]
            ]

            num_decode_draft_tokens_np: npt.NDArray[np.int32] = np.full(num_reqs, -1, dtype=np.int32)
            num_draft_tokens_per_req = input_batch.num_draft_tokens_per_req
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(input_batch.num_reqs, dtype=np.int32)
            # Match upstream request-state classification: no-draft decode
            # rows still need the previous accepted-state offset. Adaptive
            # verification also changes query lengths independently of drafts.
            scheduled_tokens = input_batch.num_scheduled_tokens[: input_batch.num_reqs]
            spec_decode_mask = (
                ~is_prefilling_np & (scheduled_tokens > 0) & (scheduled_tokens <= num_scheduled_spec_tokens + 1)
            )
            num_decode_draft_tokens_np[: input_batch.num_reqs] = np.where(
                spec_decode_mask, num_draft_tokens_per_req[: input_batch.num_reqs], -1
            )
            if cudagraph_mode == CUDAGraphMode.FULL and num_reqs > input_batch.num_reqs and spec_decode_mask.all():
                padded_query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])[input_batch.num_reqs :]
                expected_query_len = num_scheduled_spec_tokens + 1
                if np.all(padded_query_lens == expected_query_len):
                    num_decode_draft_tokens_np[input_batch.num_reqs :] = padded_query_lens - 1
            num_decode_draft_tokens_cpu = torch.from_numpy(num_decode_draft_tokens_np)

        if self.mamba_prefix_caching:
            mamba_group_ids, _ = self._get_mamba_group_info(kv_cache_config)
            aligned_builders = [
                (group_idx, builder)
                for group_idx, group_id in enumerate(mamba_group_ids)
                for group in groups_with_metadata_builders(attn_groups[group_id])
                if hasattr(builder := group.get_metadata_builder(0), "mamba_aligned_state_indices")
            ]
            if aligned_builders:
                ctx = self._ensure_align_ctx(kv_cache_config, mamba_group_ids, block_tables)
                indices = ctx.compute_aligned_state_indices(input_batch.seq_lens, num_reqs)
                index_views = self._get_aligned_state_index_views(indices)
                for group_idx, builder in aligned_builders:
                    builder.mamba_aligned_state_indices = index_views[group_idx]

        model_specific_metadata = MambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        )
        if not vllm_version_is("0.35.0"):
            model_specific_metadata.mamba_prefill_checkpoints = input_batch.mamba_prefill_checkpoints
        # Varlen graphs capture evenly split dummy rows (possibly one token
        # each), but must allow the descriptor's full K+1 replay query bound.
        max_query_len = getattr(input_batch, "max_query_len", None)
        if max_query_len is None:
            max_query_len = input_batch.num_scheduled_tokens.max().item()
        build_groups, followers = attn_groups, []
        if pcp_context is None and len(attn_groups) > 1:
            build_groups, followers = _partition_gdn_groups(attn_groups)

        pre_step_metadata_callback: Callable[[dict[str, Any]], None] | None = None
        if followers:

            def bind_gdn_followers(metadata: dict[str, Any]) -> None:
                # Complete the layer map and graph state writes before step hooks run.
                graph_updates: dict[GDNGraphStateUpdater, list] = {}
                for group_id, group, builder, (first_layer, updater) in followers:
                    updated = builder.update_block_table(
                        metadata[first_layer],
                        group.map_to_kernel_block_table(block_tables[group_id]),
                        slot_mappings[group_id],
                        graph_state_updates=graph_updates.setdefault(updater, []),
                    )
                    for layer_name in group.layer_names:
                        metadata[layer_name] = updated
                for updater, updates in graph_updates.items():
                    if updates:
                        updater.apply(updates)

            pre_step_metadata_callback = bind_gdn_followers

        xlite_enabled = getattr(self, "_xlite_graph_enabled", False)
        decoder_replay = getattr(self, "decoder_replay", None)
        return build_attn_metadata(
            attn_groups=build_groups,
            num_reqs=num_reqs,
            num_actual_reqs=input_batch.num_reqs,
            num_tokens=num_tokens,
            num_actual_tokens=input_batch.num_tokens,
            num_input_tokens=num_input_tokens,
            query_start_loc_gpu=input_batch.query_start_loc,
            query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
            max_query_len=max_query_len,
            seq_lens=input_batch.seq_lens,
            max_seq_len=self.max_model_len,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            dcp_local_seq_lens=input_batch.dcp_local_seq_lens,
            parallel_config=self.vllm_config.parallel_config,
            seq_lens_np=input_batch.seq_lens_np,
            positions=input_batch.positions,
            attn_state=input_batch.attn_state,
            model_specific_attn_metadata=self.with_idle_dp_attn_metadata(model_specific_metadata),
            pcp_context=pcp_context,
            full_graph_mode=cudagraph_mode == CUDAGraphMode.FULL,
            for_cudagraph_capture=for_capture,
            common_metadata_callback=(
                lambda group_id, common: self._decoder_replay_common_metadata.__setitem__(group_id, common)
            )
            if decoder_replay is not None or xlite_enabled
            else None,
            pre_step_metadata_callback=pre_step_metadata_callback,
        )
