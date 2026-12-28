# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash_speculator
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_ascend.ascend_config import draft_config_context, get_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.attention.context_parallel.mla_cp import AscendMlaDCPImpl
from vllm_ascend.attention.flashmla import FlashMLAMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAImpl
from vllm_ascend.ops.triton.spec_decode.prepare_dflash_inputs import prepare_dflash_inputs_triton
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.aclgraph_utils import _get_graph_update_backend
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata_factory, build_attn_metadata_wrapper
from vllm_ascend.worker.v2.spec_decode.dflash.prompt_lookup import MAX_BATCH, MAX_DEFERRED_ROWS, PromptLookup
from vllm_ascend.worker.v2.spec_decode.draft_metadata import prepare_draft_fia_lengths, update_draft_attn_metadata
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import LmheadTPDraftSamplingMixin
from vllm_ascend.worker.v2.spec_decode.pcp_utils import prepare_replicated_draft_profile_inputs

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState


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
    _lookup: PromptLookup | None = None
    _prepared_lookup: "tuple[InputBatch, RequestState] | None" = None
    _can_defer = False
    _deferring = False
    _buffered = 0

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
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # QuaRot targets require draft weights to be aligned after sharing
        # target layers, using the target Ascend configuration.
        if hasattr(model, "post_process"):
            model.post_process(self.vllm_config)
        return model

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
            if getattr(get_ascend_config(), "enable_dflash_prompt_lookup", False) is True:
                self._lookup = PromptLookup(self.num_speculative_steps, device)

    def prepare_propose(
        self, input_batch: InputBatch, num_sampled: torch.Tensor, num_rejected: torch.Tensor, sampler: "Sampler"
    ) -> None:
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        if self._lookup is None:
            return
        self._prepared_lookup = None
        n = input_batch.num_reqs
        if not 0 < n <= MAX_BATCH:
            return
        # Only use CPU mirrors here. A greedy drafter can have a sampling target.
        slots = input_batch.idx_mapping_np[:n]
        temperatures = sampler.sampling_states.temperature.np
        if len(set(slots)) != n or min(slots) < 0 or max(slots) >= len(temperatures):
            return
        if np.all(temperatures[slots] == 0):
            self._prepared_lookup = (input_batch, sampler.req_states)

    def finish_prompt_lookup(self, removed: set[str]) -> None:
        """Drain pending writes before request slots can be reassigned."""
        if self._lookup is not None:
            self._prepared_lookup = None
            self._lookup.invalidate(removed)
            self._flush_context()

    def _flush_context(self) -> None:
        """Materialize all pending draft context before the next neural query."""
        n = self._buffered
        if not n:
            return
        slots = self._saved_slots[:, :n]
        mapping = slots[0] if self._layer_group_idx is None else [slots[g] for g in self._layer_group_idx]
        hidden = self.model.combine_hidden_states(self._saved_aux[:n])
        self.model.precompute_and_store_context_kv(hidden, self._saved_positions[:n], mapping)
        self._buffered = 0

    def _store_hidden_states(
        self,
        num_tokens: int,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_graph_tokens: int = 0,
    ) -> None:
        if not self._deferring:
            return super()._store_hidden_states(num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)
        assert aux_hidden_states and self._aux_staging is not None and not num_graph_tokens
        if not hasattr(self, "_saved_aux"):
            self._saved_aux = self._aux_staging.new_empty((MAX_DEFERRED_ROWS, self._aux_staging.size(-1)))
            self._saved_slots = self._context_slot_mappings.new_empty(
                (self._context_slot_mappings.size(0), MAX_DEFERRED_ROWS)
            )
            self._saved_positions = self.context_positions.new_empty(MAX_DEFERRED_ROWS)
        if self._buffered + num_tokens > MAX_DEFERRED_ROWS:
            self._flush_context()
        dst = slice(self._buffered, self._buffered + num_tokens)
        torch.cat([v[:num_tokens] for v in aux_hidden_states], dim=-1, out=self._saved_aux[dst])
        self._saved_slots[:, dst].copy_(self._context_slot_mappings[:, :num_tokens])
        self._saved_positions[dst].copy_(self.context_positions[:num_tokens])
        self._buffered += num_tokens

    def _precompute_context_kv(self, start: int, end: int, dummy_run: bool = False) -> None:
        if not self._deferring:
            super()._precompute_context_kv(start, end, dummy_run)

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
        # Shared or evictable draft blocks need immediate writes even on hits.
        if self._lookup is not None:
            self._can_defer = not self.vllm_config.cache_config.enable_prefix_caching and not any(
                issubclass(kv_cache_config.kv_cache_groups[g].manager_cls, SlidingWindowManager)
                for g in self.draft_kv_cache_group_ids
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
        proposal = None
        if self._lookup is not None:
            prepared, self._prepared_lookup = self._prepared_lookup, None
            if (
                prepared is not None
                and prepared[0] is input_batch
                and not dummy_run
                and not is_profile
                and mm_inputs is None
                and self.pcp_manager is None
                and self.dp_size == 1
                and num_speculative_tokens in (None, self.num_speculative_steps)
            ):
                proposal = self._lookup.propose(input_batch, prepared[1], num_sampled)
            else:
                self._lookup.invalidate()
            self._deferring = (
                proposal is not None
                and self._can_defer
                and bool(aux_hidden_states)
                and self._aux_staging is not None
                and input_batch.num_tokens <= MAX_DEFERRED_ROWS
            )
            if not self._deferring:
                self._flush_context()

        # Width zero still prepares the rejection-adjusted context slot mappings.
        # Only skip the neural query when the entire batch has a continuation.
        try:
            drafts = super().propose(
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
                num_speculative_tokens=0 if proposal is not None else num_speculative_tokens,
            )
        finally:
            self._deferring = False
        return drafts if proposal is None else proposal.to(dtype=drafts.dtype)
