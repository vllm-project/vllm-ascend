# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import replace
from typing import Any, cast

import numpy as np
import torch
from vllm import envs
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
from vllm_ascend.attention.flashmla import FlashMLAMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAImpl
from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import prepare_dflash_inputs_triton
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.aclgraph_utils import _get_graph_update_backend
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory, build_attn_metadata_wrapper
from vllm_ascend.worker.v2.spec_decode.draft_metadata import prepare_draft_fia_lengths, update_draft_attn_metadata
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin
from vllm_ascend.worker.v2.spec_decode.pcp_utils import prepare_replicated_draft_profile_inputs


def detect_draft_attn_architecture(attn_groups: Any) -> tuple[str | None, bool, bool]:
    """Return the draft architecture and whether all MLA groups use FlashMLA or the A3 sink."""
    backend = _get_graph_update_backend(attn_groups)
    if issubclass(backend, AscendMLABackend):
        builders = [
            group.get_metadata_builder(0)
            for groups in attn_groups
            for group in groups_with_metadata_builders(groups)
            if issubclass(group.backend, AscendMLABackend)
        ]
        use_a3 = all(getattr(builder, "use_a3_mla_sink", False) for builder in builders)
        use_flashmla = all(
            getattr(builder, "flashmla_state", None) is not None and not getattr(builder, "use_a3_mla_sink", False)
            for builder in builders
        )
        return "MLA", bool(builders) and use_flashmla, bool(builders) and use_a3
    if issubclass(backend, AscendAttentionBackend):
        return "GQA", False, False
    return None, False, False


def install_ascend_dflash_input_preparation() -> None:
    # DFlash and DSpark share the input-preparation symbol in the upstream module.
    dflash_speculator.prepare_dflash_inputs = _prepare_dflash_inputs_with_block_stride


def _prepare_dflash_inputs_with_block_stride(
    input_buffers: InputBuffers,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    input_batch: InputBatch,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    input_temperature: torch.Tensor,
    input_seeds: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    block_stride: int,
    *args: Any,
    **kwargs: Any,
) -> None:
    # Upstream main passes block_stride between block_size and cp_rank.
    prepare_dflash_inputs_triton(
        input_buffers,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        input_temperature,
        input_seeds,
        block_table,
        block_size,
        *args,
        block_stride=block_stride,
        **kwargs,
    )


class AscendDFlashSpeculator(LmheadTPDraftSamplingMixin, DFlashSpeculator):
    _sp_aux_projected = False
    _aux_staging: torch.Tensor | None = None
    _inactive_aux_staging: torch.Tensor | None = None
    _bound_sp_aux_draft_ref: weakref.ReferenceType[Any] | None = None
    _sp_aux_target_ref: weakref.ReferenceType[Any] | None = None
    _target_cudagraph_manager_ref: weakref.ReferenceType[Any] | None = None
    query_cudagraph_manager: Any = None

    @property
    def target_cudagraph_manager(self) -> Any:
        ref = self._target_cudagraph_manager_ref
        return ref() if ref is not None else None

    @target_cudagraph_manager.setter
    def target_cudagraph_manager(self, manager: Any) -> None:
        self._target_cudagraph_manager_ref = weakref.ref(manager) if manager is not None else None

    # Cache builder metadata for FIA parameter updates during UpdatableGraph replay.
    draft_graph_replay_metadata: dict[str, Any] | None = None

    use_a3_mla_sink: bool = False
    _windowed_fia_layers: tuple[str, ...] = ()
    _windowed_flashmla_builders: tuple[FlashMLAMetadataBuilder, ...] = ()

    if not vllm_version_is("0.33.0"):

        def supports_batch_sharded_draft_logits(self) -> bool:
            # NPU draft-logits kernels index the cache by request state.
            return False

    @draft_config_context()
    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        if self.query_cudagraph_manager is not None and self.query_cudagraph_manager.graphs:
            self.query_cudagraph_manager.release_graphs()
        # Clear any prior draft callable and release stale target graphs before loading a new draft.
        self._bind_sp_aux_projection(target_model, None)
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # QuaRot targets require draft weights to be aligned after sharing
        # target layers, using the target Ascend configuration.
        if hasattr(model, "post_process"):
            model.post_process(self.vllm_config)
        self._bind_sp_aux_projection(target_model, model)
        return model

    def shutdown(self) -> None:
        self._clear_sp_aux_binding()
        super().shutdown()

    def _clear_sp_aux_binding(self) -> None:
        target = self._sp_aux_target_ref() if self._sp_aux_target_ref is not None else None
        self._bind_sp_aux_projection(target, None)

    def sync_target_cudagraph_manager(
        self, manager: Any, target_model: Any = None, *, before_capture: bool = False
    ) -> None:
        self.target_cudagraph_manager = manager
        manager._sp_aux_unbind = self._clear_sp_aux_binding
        if target_model is None:
            return
        draft = getattr(self, "model", None)
        get_original = getattr(draft, "get_original_model", None)
        if callable(get_original):
            draft = get_original()
        bound = self._bound_sp_aux_draft_ref() if self._bound_sp_aux_draft_ref is not None else None
        if before_capture or draft is not bound:
            self._bind_sp_aux_projection(target_model, draft)

    def _sync_sp_aux_staging(self, *, projected: bool, target: Any, input_size: int = 0) -> None:
        self._sp_aux_projected = projected
        if self._aux_staging is not None:
            self._inactive_aux_staging = self._aux_staging
        if projected:
            # FULL graphs now read the same fixed-address hidden_states buffer
            # as drafts without an auxiliary FC. Never project the prefix twice.
            self._aux_staging = None
            return

        template = self._inactive_aux_staging
        if template is None:
            return
        raw_width = input_size
        if raw_width <= 0:
            aux_layers = getattr(target, "aux_hidden_state_layers", ())
            target_config = getattr(target, "config", None)
            target_hidden = getattr(target_config, "hidden_size", self.hidden_size)
            if aux_layers and isinstance(target_hidden, int) and target_hidden > 0:
                raw_width = len(aux_layers) * target_hidden
        if raw_width <= 0:
            self._aux_staging = None
            return
        if template.shape[1] != raw_width:
            template = template.new_zeros((template.shape[0], raw_width))
            self._inactive_aux_staging = template
        self._aux_staging = template

    def _bind_sp_aux_projection(self, target_model: Any, draft: Any) -> bool:
        """Connect the target and draft hooks and keep staging and graphs synced."""
        get_original = getattr(target_model, "get_original_model", None)
        if callable(get_original):
            target_model = get_original()
        language_model = getattr(target_model, "language_model", target_model)
        target = getattr(language_model, "model", language_model)
        if isinstance(target, torch.nn.Module):
            self._sp_aux_target_ref = weakref.ref(target)

        bound_draft = self._bound_sp_aux_draft_ref() if self._bound_sp_aux_draft_ref is not None else None
        if bound_draft is not None:
            bound_draft._sp_aux_refresh_callback = None
            self._bound_sp_aux_draft_ref = None

        target_cg_ref = self._target_cudagraph_manager_ref
        if target_cg_ref is not None and hasattr(target, "_sp_aux_graph_invalidator"):
            target._sp_aux_graph_invalidator = lambda: (
                mgr.release_sp_aux_graphs() if (mgr := target_cg_ref()) is not None else None
            )
        bind = getattr(target, "bind_sp_aux_projection", None)
        if not callable(bind):
            self._sync_sp_aux_staging(projected=False, target=target)
            return False

        get_projection = getattr(draft, "get_sp_aux_projection", None)
        config = self.vllm_config
        # DFlash can replace the target's context parallel sizes with its own.
        parallel = getattr(getattr(language_model, "vllm_config", None), "parallel_config", None)
        if (
            draft is None
            or not callable(get_projection)
            # Changing the GEMM row count can change BF16 rounding.
            or envs.VLLM_BATCH_INVARIANT
            # Pre-gather projection only saves collectives under pure TP>1 SP;
            # PP, PCP, and target/draft DCP repartition token rows differently.
            or parallel is None
            or parallel.tensor_parallel_size <= 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or config.parallel_config.decode_context_parallel_size != 1
            # Keep LoRA, disaggregated KV transfer, and non-DFlash subclasses
            # (e.g. LiLiCorr) on the standard post-gather projection path.
            or config.lora_config is not None
            or config.kv_transfer_config is not None
            or config.speculative_config is None
            or config.speculative_config.method != "dflash"
        ):
            bind(None)
            self._sync_sp_aux_staging(projected=False, target=target)
            return False

        if isinstance(draft, torch.nn.Module) and hasattr(draft, "_sp_aux_refresh_callback"):
            draft._sp_aux_refresh_callback = getattr(target, "_refresh_sp_aux_projection", None)
            self._bound_sp_aux_draft_ref = weakref.ref(draft)

        # Target graphs capture fc.weight's storage address when the draft FC
        # runs inside target forward. DFlash2 keeps fc in ND storage so
        # in-place reloads update weights at that address; any draft reload,
        # tap change, or weight update that replaces fc.weight storage changes
        # the target's projection key and releases captured target and draft graphs.
        def resolve_projection(input_size: int):
            projection = (
                get_projection(input_size, output_size=self.hidden_size, dtype=self.dtype) if input_size > 0 else None
            )
            self._sync_sp_aux_staging(projected=projection is not None, target=target, input_size=input_size)
            return projection

        return bind(resolve_projection) is True

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        if self._sp_aux_projected and aux_hidden_states:
            (last_hidden_states,) = aux_hidden_states
            aux_hidden_states = None
        super()._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)

    def _build_attn_metadata(
        self,
        num_reqs: int,
        batch_desc: BatchExecutionDescriptor,
        query_start_loc_np: np.ndarray,
        seq_lens_cpu_upper_bound: torch.Tensor,
        step: int,
        causal: bool | Mapping[int, bool] = True,
        dcp_local_seq_lens: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Build Ascend draft metadata through the upstream attention hook.

        FIA needs rejection-adjusted host lengths after input preparation.
        A windowed FlashMLA group consumes the device KV lengths directly
        and needs the valid Q prefix when a proposal hits the model limit.
        """
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        # The draft forward may process padded inputs outside FULL graphs, but
        # attention only consumes the tokens owned by real requests there.
        num_tokens = batch_desc.num_tokens if batch_desc.cg_mode == CUDAGraphMode.FULL else int(query_start_loc_np[-1])
        use_fia = self.attn_architecture == "MLA" and not (self.use_flashmla or self.use_a3_mla_sink)
        use_band = self.attn_architecture == "MLA" and bool(self._windowed_flashmla_builders)
        valid_queries = None
        seq_lens_cpu = None
        with build_attn_metadata_wrapper(), ExitStack() as stack:
            if use_fia:
                capped_fia = self._windowed_fia_layers and self.draft_max_seq_len == self.max_model_len
                seq_lens_cpu, valid_queries = prepare_draft_fia_lengths(
                    self, num_reqs, num_reqs_padded, window_step=step if capped_fia else None
                )
            if use_band and self.draft_max_seq_len == self.max_model_len:
                # Both DFlash sampling layouts store first Q position + 1 in the first sample slot.
                stride = self.num_speculative_steps
                first_positions = self.sample_pos[: num_reqs * stride : stride] - 1
                for builder in self._windowed_flashmla_builders:
                    stack.enter_context(builder.limit_query_positions(first_positions, self.max_model_len))
            if use_fia or use_band:
                stack.enter_context(
                    build_attn_metadata_factory(
                        self.input_buffers.positions,
                        num_tokens,
                        seq_lens_cpu=seq_lens_cpu,
                        attn_state=AscendAttentionState.ChunkedPrefill,
                        parallel_config=self.attn_vllm_config.parallel_config,
                    )
                )
            attn_metadata = super()._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=batch_desc,
                query_start_loc_np=query_start_loc_np,
                seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                step=step,
                causal=causal,
                dcp_local_seq_lens=dcp_local_seq_lens,
            )
        if batch_desc.cg_mode == CUDAGraphMode.FULL and attn_metadata is not None:
            # FULL replay uses the captured padded Q, so FIA needs cumulative
            # query lengths through every padded request slot. This covers
            # FIA-backed GQA and MLA drafts alike, as in DSpark.
            self._update_draft_attn_metadata(attn_metadata, num_reqs_padded)
        if use_fia and attn_metadata and valid_queries is not None and any(count < step for count in valid_queries):
            self._split_window_query_padding(attn_metadata, valid_queries)
        if batch_desc.cg_mode == CUDAGraphMode.FULL and attn_metadata is not None:
            self.draft_graph_replay_metadata = attn_metadata
        return attn_metadata

    def _split_window_query_padding(self, attn_metadata, valid_queries: list[int]) -> None:
        """Give FIA the valid query prefix and a separate zero-KV sequence for its padding."""
        # TODO: Remove this split and _windowed_fia_layers once FIA device tiling
        # right-aligns the causal window to the valid Q prefix at max_model_len,
        # including fixed-width padded queries during FULL graph replay.
        width = self.num_query_per_req
        by_group = {}
        for name in self._windowed_fia_layers:
            metadata = attn_metadata[name]
            group = id(metadata)
            if group not in by_group:
                decode = metadata.decode
                query_ends, kv_lens, rows = [], [], []
                for req, end in enumerate(decode.actual_seq_lengths_q):
                    count = valid_queries[req] if req < len(valid_queries) else 0
                    if 0 < count < width:
                        query_ends.append(end - width + count)
                        kv_lens.append(decode.seq_lens_list[req])
                        rows.append(req)
                    query_ends.append(end)
                    kv_lens.append(decode.seq_lens_list[req] if count == width else 0)
                    rows.append(req if count == width else 0)
                # Layers in one attention group share metadata. Leave any other
                # consumer of that metadata on its original request layout.
                split = replace(
                    decode, actual_seq_lengths_q=query_ends, seq_lens_list=kv_lens, block_table=decode.block_table[rows]
                )
                by_group[group] = replace(metadata, decode=split)
            attn_metadata[name] = by_group[group]

    _update_draft_attn_metadata = update_draft_attn_metadata

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if not self.context_kv_only:
            self._lmhead_tp_validate_draft_sampling()

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        if self.speculative_config.enforce_eager:
            cudagraph_mode = CUDAGraphMode.NONE
        super().init_cudagraph_manager(cudagraph_mode)
        # The Ascend graph manager is patched onto the upstream module and
        # created by super().init_cudagraph_manager without a speculator ref.
        # It needs this speculator to update full-graph params, so set it here.
        self.query_cudagraph_manager.speculator = self
        self.query_cudagraph_manager.update_stream = self.update_stream

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int],
    ) -> None:
        # Model loading has already restored the backbone tag. Reapply the draft
        # tag so builder selection accounts for replicated queries even when PCP > 1.
        with set_model_tag("dflash_head"):
            super().set_attn(
                model_state,
                kv_cache_config,
                block_tables,
                target_input_buffers,
                target_attn_groups,
                kernel_block_sizes=kernel_block_sizes,
            )
        self._context_slot_mappings = torch.zeros(
            len(self.draft_kv_cache_group_ids),
            self.max_num_tokens,
            dtype=torch.int32,
            device=self.device,
        )
        # npu needs attn_backends to update full graph params in run_fullgraph.
        attn_backends: dict[str, type[AttentionBackend]] = {}
        get_layer_names = getattr(self.model, "get_draft_kv_cache_layer_names", None)
        get_causal = getattr(self.model, "get_draft_attn_causal", None)
        # Causality belongs to the model layer even when several layers share a KV group.
        draft_causal = dict(zip(get_layer_names(), get_causal())) if get_layer_names and get_causal else {}
        windowed_fia_layers: list[str] = []
        windowed_flashmla_layers: set[str] = set()
        active_layer_names = self.draft_attn_layer_names
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            layer_names = kv_cache_group_spec.layer_names
            if active_layer_names is not None:
                layer_names = list(active_layer_names.intersection(layer_names))

            layer_type = cast(type[Any], AttentionLayerBase)
            attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type, layer_names)

            for layer_name in layer_names:
                layer = attn_layers[layer_name]
                attn_backends[layer_name] = layer.get_attn_backend()
                impl = getattr(layer, "impl", None)
                if layer_name not in draft_causal or not isinstance(impl, AscendMLAImpl) or impl.sliding_window is None:
                    continue
                if not draft_causal[layer_name]:
                    raise ValueError(f"Windowed MLA draft layers must be causal (layer {layer_name}).")
                if isinstance(impl, AscendMlaDCPImpl):
                    raise ValueError(f"Windowed MLA draft layer {layer_name} cannot use decode context parallelism.")
                if impl.use_flashmla or getattr(impl, "use_a3_mla_sink", False):
                    windowed_flashmla_layers.add(layer_name)
                else:
                    windowed_fia_layers.append(layer_name)

        self.attn_backends = attn_backends
        self._windowed_fia_layers = tuple(windowed_fia_layers)
        self._windowed_flashmla_builders = tuple(
            group.get_metadata_builder(0).flashmla_state
            for groups in self.attn_groups
            for group in groups_with_metadata_builders(groups)
            if not windowed_flashmla_layers.isdisjoint(group.layer_names)
        )
        install_ascend_dflash_input_preparation()
        self.attn_architecture, self.use_flashmla, self.use_a3_mla_sink = detect_draft_attn_architecture(
            self.attn_groups
        )

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        sync_state = dp_sync_state
        if self.pcp_manager is not None:
            # The target's DP sync describes PCP-local requests. The replicated
            # draft consumes the restored global batch and must negotiate its
            # own capacity, including on idle/profile steps.
            sync_state = None
        if dummy_run and skip_attn_for_dummy_run:
            # Profiling runs the draft with its own query token count, which
            # can differ from the target batch. Let forward_context coordinate
            # the actual draft counts instead of reusing the target DP state.
            # TODO: Drop the sync_state reset once main2main includes upstream vLLM
            # #54856 (facd9a74a1), which resets the profiling DP counts.
            sync_state = None
            input_batch, last_hidden_states, aux_hidden_states = prepare_replicated_draft_profile_inputs(
                input_batch, last_hidden_states, aux_hidden_states, self.input_buffers
            )
        self.draft_graph_replay_metadata = None
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
