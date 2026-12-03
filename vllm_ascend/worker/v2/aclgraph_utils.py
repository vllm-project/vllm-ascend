# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/aclgraph_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cp_utils import maybe_prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.compilation.acl_graph import (
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.core.kv_cache_interface import uses_kimi_k31_gqa_draft
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.attn_utils import target_attn_groups
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.utils import communicator_switch


def _prepare_pcp_inputs_to_capture(
    num_reqs: int,
    num_tokens: int,
    model_state: ModelState,
    input_buffers: InputBuffers,
    _block_tables: BlockTables,
    attn_groups: list[list[AttentionGroup]],
    kv_cache_config: KVCacheConfig,
    full_cudagraph: bool,
    max_query_len: int | None = None,
    *,
    pcp_manager: Any,
) -> cudagraph_utils.AttentionState:
    """Build graph inputs with the same PCP-local layout used on replay."""
    # vLLM #53515 passes PCP-local input buffers into graph capture, so the
    # dummy batch must not be partitioned a second time. vLLM #53869
    # supplies capture-only PCP metadata instead. The block tables must
    # retain the same PCP-local backing that runtime prepare_attn updates,
    # because the SFA full graph cannot rebind their captured pointer.
    # The Ascend dummy carries the seq_lens_np/attn_state views consumed
    # by Ascend metadata builders and doubles as the capture-time PCP
    # global batch (is_dummy=True).
    input_batch = AscendInputBatch.make_dummy(  # type: ignore[call-arg]
        num_reqs, num_tokens, input_buffers, max_query_len=max_query_len
    )
    input_block_tables = pcp_manager.get_dummy_block_tables(num_reqs)
    slot_mappings = pcp_manager.get_dummy_slot_mappings(num_tokens)
    slot_mappings_by_layer = cudagraph_utils.build_slot_mappings_by_layer(slot_mappings, kv_cache_config)

    input_batch.dcp_local_seq_lens = maybe_prepare_dcp_local_seq_lens(
        input_buffers.dcp_local_seq_lens,
        input_batch.seq_lens,
        input_batch.num_reqs,
        _block_tables.cp_size,
        _block_tables.cp_rank,
        _block_tables.cp_interleave,
        num_reqs_padded=input_batch.num_reqs_after_padding,
    )

    attn_metadata = model_state.prepare_attn(
        input_batch,
        CUDAGraphMode.NONE,
        input_block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=full_cudagraph,
    )
    return cudagraph_utils.AttentionState(attn_metadata, slot_mappings_by_layer)


def collect_sorted_captured_token_sizes(capture_descs: dict) -> list[int]:
    """Collect the actual per-graph token counts that will be captured.

    With speculative decoding under FULL_DECODE_ONLY, each raw
    ``cudagraph_capture_size`` is rounded up to a multiple of
    ``decode_query_len`` (see ``CudaGraphManager._init_candidates``), so the
    real graph sizes differ from ``compilation_config.cudagraph_capture_sizes``.
    The attention backend keys its per-size graph params (events/handles/...)
    by these rounded token counts, so they must be derived from the actual
    capture descriptors, not the raw config sizes.
    """
    return sorted({desc.num_tokens for descs in capture_descs.values() for desc in descs})


def _get_graph_update_backend(
    attn_groups: list[list[AttentionGroup]],
) -> type[AttentionBackend]:
    for groups in attn_groups:
        for group in groups:
            backend = group.backend
            try:
                impl_cls = backend.get_impl_cls()
            except NotImplementedError:
                # Metadata-only backends such as GDN have no attention impl.
                continue
            if impl_cls is not None:
                return backend
    raise RuntimeError("No executable attention backend is available for full-graph parameter updates.")


class ModelAclGraphManager(ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(  # type: ignore[misc]
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_len: int,
        model_runner: Any,
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        ubatch_runner: UBatchRunner | None = None,
    ):
        # vLLM main (#51700) passes the microbatch runner into the graph
        # manager.
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_len,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.update_stream = self.model_runner.update_stream
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        if super().needs_capture():
            set_graph_params(self.capture_sizes)

    def init_breakable_cg_runner(self, model: nn.Module) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config)

    def _allocate_aux_hidden_states(self, states: list[torch.Tensor]) -> list[torch.Tensor]:
        if states and uses_kimi_k31_gqa_draft(self.vllm_config):
            first = states[0]
            if first.ndim == 2 and all(
                x.shape == first.shape and x.dtype == first.dtype and x.device == first.device for x in states
            ):
                # Capture copies each layer into its own columns. The eager
                # draft projection then reads all columns as one dense matrix.
                rows, width = first.shape
                return list(first.new_empty((rows, width * len(states))).split(width, dim=1))
        # Stock v0.30 allocates these buffers inline in capture(). Its
        # manager has no allocation hook to delegate to.
        return [torch.empty_like(state) for state in states]

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        with set_current_vllm_config(self.vllm_config):
            attn_backend = _get_graph_update_backend(
                target_attn_groups(self.model_runner.attn_groups, self.model_runner.kv_cache_config)
            )
        attn_metadata = self.model_runner.model_state.attn_metadata

        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            if prepare_engram is not None:
                # Match FULL replay's DP padding before lookup consumes it.
                with (
                    set_current_vllm_config(self.vllm_config),
                    set_forward_context(
                        attn_metadata,
                        self.vllm_config,
                        num_tokens=num_tokens,
                        cudagraph_runtime_mode=desc.cg_mode,
                        num_tokens_across_dp=torch.full([self.model_runner.dp_size], num_tokens),
                        batch_descriptor=None,
                        slot_mapping=None,
                    ),
                ):
                    prepare_engram()
            if use_updatable_graph(attn_backend):
                ret = self._updatable_graph_replay(desc, attn_metadata)
            elif getattr(attn_backend, "requires_graph_param_update", True):
                # This will be removed once the refactoring is fully complete.
                ret = self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
            else:
                ret = super().run_fullgraph(desc)
            logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
            return ret
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _graph_relay(self, attn_backend, desc, num_tokens, attn_metadata):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)

        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.model_runner.dp_size], num_tokens)
        # sfa_v1.py:AscendSFABackend.get_impl_cls reaches
        # sfa_cp.py:resolve_sfa_impl, whose SFA CP selector reads the current
        # ModelConfig. Publish the target config because set_forward_context()
        # does not update it.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(self.vllm_config),
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            forward_context = get_forward_context()
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                self.vllm_config,
                self.model_runner.speculative_config,
            )
        return ret

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

    def capture(
        self,
        model: nn.Module,
        model_state: ModelState,
        input_buffers: InputBuffers,
        intermediate_tensors: IntermediateTensors | None,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        has_lora: bool = False,
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        model = ModelWithContext(model, device_metadata=metadata)
        pcp_manager = getattr(self.model_runner, "pcp_manager", None)
        if pcp_manager is not None:
            cudagraph_utils.prepare_inputs_to_capture = partial(
                _prepare_pcp_inputs_to_capture,
                pcp_manager=pcp_manager,
            )
        try:
            with set_current_vllm_config(self.vllm_config), communicator_switch():
                return super().capture(
                    model,
                    model_state,
                    input_buffers,
                    intermediate_tensors,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    pcp_manager=pcp_manager,
                    has_lora=has_lora,
                    use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                    lora_capture_hook=lora_capture_hook,
                    progress_bar_desc=progress_bar_desc,
                )
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(self, original_model, is_draft_model=False, is_draft_model_prefill=False, device_metadata=None):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        if self.is_draft_model:
            _EXTRA_CTX.is_draft_model = True
        if self.is_draft_model_prefill:
            _EXTRA_CTX.is_draft_model_prefill = True

        flash_producers = []
        try:
            if _EXTRA_CTX.capturing:
                self._start_flashmla_metadata(forward_context.attn_metadata, flash_producers)
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            # A conditional or dummy forward may not consume every producer.
            # Join all of them before capture exits, including unused ones.
            for builder, flash in flash_producers:
                builder.wait_metadata(flash)
            # Warmup and actual capture receive separate prepare_attn calls.
            # Retire each submission, including unused producers, after its
            # consumers; do not wait for metadata at graph entry.
            if self.device_metadata is not None:
                self.device_metadata.finish()

    def _start_flashmla_metadata(self, attn_metadata, producers) -> None:
        """Fork active FlashMLA producers at the beginning of FULL capture."""
        if not isinstance(attn_metadata, dict):
            return
        started = set()
        for module in self.original_model.modules():
            impl = getattr(module, "impl", None)
            builder = getattr(impl, "flash_mla_metadata_builder", None)
            if builder is None:
                continue
            name = getattr(module, "layer_name", None) or getattr(impl, "layer_name", None)
            metadata = attn_metadata.get(name)
            if metadata is None or getattr(metadata, "num_decode_tokens", 0) <= 0:
                continue
            flash = metadata.get_external_flashmla(getattr(impl, "flash_mla_layout", None))
            if flash is None or not flash.metadata_async or id(flash) in started:
                continue
            # Force a fresh fork inside the graph even if warmup used the same
            # buffer. The model-level hook must not start it a second time.
            flash.metadata_started = False
            flash.metadata_capture_started = True
            builder.start_metadata(flash)
            if flash.metadata_async:
                flash.metadata_capture_events.append((flash.metadata_start, flash.metadata_ready))
            producers.append((builder, flash))
            started.add(id(flash))

    def get_original_model(self):
        return self.original_model

    def compute_logits(self, hidden_states: torch.Tensor):
        # draft model has `compute_logits`, which is not in ModelWithContext
        return self.original_model.compute_logits(hidden_states)

    def compute_draft_logits(self, hidden_states: torch.Tensor):
        return self.original_model.compute_draft_logits(hidden_states)

    def markov_embed(self, token_ids: torch.Tensor):
        return self.original_model.markov_embed(token_ids)

    def markov_bias(self, markov_embed: torch.Tensor):
        return self.original_model.markov_bias(markov_embed)

    def apply_markov_bias_gathered(
        self, markov_embed: torch.Tensor, logits: torch.Tensor, values: torch.Tensor, index: torch.Tensor
    ):
        return self.original_model.apply_markov_bias_gathered(markov_embed, logits, values, index)

    def map_draft_to_target(self, draft_ids: torch.Tensor):
        return self.original_model.map_draft_to_target(draft_ids)

    def embed_input_ids(self, *args, **kwargs):
        return self.original_model.embed_input_ids(*args, **kwargs)

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor):
        return self.original_model.compute_confidence(head_hidden, markov_embed)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
