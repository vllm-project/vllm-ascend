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
from collections.abc import Callable, Hashable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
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
from vllm.v1.worker.gpu.block_table import BlockTables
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
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.utils import communicator_switch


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


@dataclass(frozen=True)
class _OffloadDecodeDescriptor(BatchExecutionDescriptor):
    """Select the decode graph that fetches missing HiSparse rows on the device."""


def _offload_variants(
    descs: Mapping[CUDAGraphMode, list[BatchExecutionDescriptor]],
) -> list[_OffloadDecodeDescriptor]:
    """The row-fetch counterpart of every uniform decode graph.

    Missing rows are masked per request on the device, which relies on one
    query length for the whole batch. Graphs with LoRA inputs are left out.
    """
    return [
        _OffloadDecodeDescriptor(**vars(desc))
        for desc in descs.get(CUDAGraphMode.FULL, [])
        if desc.uniform_token_count is not None and desc.num_active_loras == 0
    ]


def _offload_graph_desc(
    graphs: Mapping[BatchExecutionDescriptor, Any],
    desc: BatchExecutionDescriptor,
    num_tokens: int,
) -> _OffloadDecodeDescriptor | None:
    """The captured row-fetch graph for the decode batch ``desc``, if any.

    The eager step never pads a batch. Padded rows have no counterpart in it,
    so a batch that needs padding to fit a graph keeps the eager step.
    """
    if desc.cg_mode != CUDAGraphMode.FULL or desc.uniform_token_count is None or desc.num_tokens != num_tokens:
        return None
    variant = _OffloadDecodeDescriptor(**vars(desc))
    return variant if variant in graphs else None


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


class AscendGraphManagerMixin:
    vllm_config: VllmConfig
    breakable_cg_runner: BreakableACLGraphWrapper | None

    def init_breakable_cg_runner(self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config, key_fn=key_fn)


class ModelAclGraphManager(AscendGraphManagerMixin, ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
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
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            ubatch_runner=ubatch_runner,
        )
        self.breakable_cg_runner: BreakableACLGraphWrapper | None = None
        self.model_runner = model_runner
        self.force_eager_target = False
        self.update_stream = self.model_runner.update_stream
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        if super().needs_capture():
            set_graph_params(self.capture_sizes)
        # Row-fetch graphs for batches with HiSparse pages off the device.
        self._offload_variants: list[_OffloadDecodeDescriptor] = []

    def _offload_variants_to_capture(self) -> list[_OffloadDecodeDescriptor]:
        # Captured only with cudagraph_mode FULL_DECODE_ONLY and the paged HiSparse
        # decode graphs; every other model and mode has no row-fetch graphs.
        if not self._has_paged_hisparse_decode_graphs():
            return []
        return _offload_variants(self._capture_descs)

    def _has_paged_hisparse_decode_graphs(self) -> bool:
        # Imported on use, as model_runner.py does for the same predicate.
        from vllm_ascend.attention.sfa_hisparse import supports_hisparse_resident_decode_graph

        return supports_hisparse_resident_decode_graph(self.vllm_config)

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        if not self.force_eager_target:
            return super().dispatch(
                num_reqs,
                num_tokens,
                uniform_token_count,
                num_active_loras,
                max_query_len=max_query_len,
                num_ubatches=num_ubatches,
            )
        # Batches with pages off the device keep the eager descriptor as fallback.
        # FULL_DECODE_ONLY has no mixed-graph candidate.
        eager_desc = super().dispatch(
            num_reqs,
            num_tokens,
            None,
            num_active_loras,
            max_query_len=None,
            num_ubatches=num_ubatches,
        )
        if uniform_token_count is None or num_active_loras or not self._offload_variants:
            return eager_desc
        # The graph an all-resident batch of this shape would take.
        resident_desc = super().dispatch(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )
        offload_desc = _offload_graph_desc(self.graphs, resident_desc, num_tokens)
        if offload_desc is None:
            logger.warning_once(
                "[hisparse] no row-fetch decode graph covers a batch with pages off the "
                "device (num_reqs=%d, num_tokens=%d, uniform_token_count=%s); it runs eagerly.",
                num_reqs,
                num_tokens,
                uniform_token_count,
            )
            return eager_desc
        return offload_desc

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        with set_current_vllm_config(self.vllm_config):
            attn_backend = _get_graph_update_backend(self.model_runner.attn_groups)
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
                return self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                return self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _graph_relay(self, attn_backend, desc, num_tokens, attn_metadata):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)

        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.model_runner.dp_size], num_tokens)
        # Attention graph updates must see the target ModelConfig.
        # set_forward_context() does not update the current VllmConfig.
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
        logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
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
        use_aux_hidden_state_outputs: bool = False,
        lora_capture_hook: Callable[[int, int, int], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
        # vLLM #53869 supplies PCP slot mappings during graph capture.
        pcp_manager: Any = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)

        def capture_graphs(wrapped_model: nn.Module) -> None:
            super(ModelAclGraphManager, self).capture(
                wrapped_model,
                model_state,
                input_buffers,
                intermediate_tensors,
                block_tables,
                attn_groups,
                kv_cache_config,
                pcp_manager=pcp_manager,
                use_aux_hidden_state_outputs=use_aux_hidden_state_outputs,
                lora_capture_hook=lora_capture_hook,
                progress_bar_desc=progress_bar_desc,
            )

        try:
            with communicator_switch():
                capture_graphs(ModelWithContext(model, device_metadata=metadata))
                self._capture_offload_graphs(model, metadata, capture_graphs)
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()

    def _capture_offload_graphs(
        self,
        model: nn.Module,
        metadata: Any,
        capture_graphs: Callable[[nn.Module], None],
    ) -> None:
        """Capture the row-fetch graph of every uniform decode size.

        The base class walks ``_capture_descs``, so a second pass over the
        variants alone records them. Its model wrapper makes the HiSparse
        layers fetch missing rows inside the graph.
        """
        variants = self._offload_variants_to_capture()
        if not variants:
            return
        logger.info(
            "[hisparse] Capturing %d row-fetch decode graphs for batches with pages off the device.",
            len(variants),
        )
        base_descs = self._capture_descs
        self._capture_descs = {CUDAGraphMode.FULL: list(variants)}
        fetched = RowFetchCaptureLedger()
        try:
            capture_graphs(ModelWithContext(model, device_metadata=metadata, hisparse_offload_graph=fetched))
            self._offload_variants = variants
        except Exception:
            self._discard_offload_graphs()
            logger.exception(
                "[hisparse] Capturing the row-fetch decode graphs failed; batches with pages off the "
                "device run eagerly."
            )
        finally:
            # A capture that stopped after a leader fetched the rows of its group
            # leaves the layers that did not run marked as served.
            _release_staged_rows(fetched.runtimes)
            # The memory profiling pass sizes the graph pool from the descriptors
            # it finds here after capturing.
            self._capture_descs = {
                **base_descs,
                CUDAGraphMode.FULL: [*base_descs.get(CUDAGraphMode.FULL, []), *self._offload_variants],
            }

    def _discard_offload_graphs(self) -> None:
        """Drop every row-fetch graph after a failed capture and settle the device."""
        self._offload_variants = []
        for desc in [desc for desc in self.graphs if isinstance(desc, _OffloadDecodeDescriptor)]:
            del self.graphs[desc]
        # A failed recording must not leave the capture stream in capture state.
        if torch.npu.is_current_stream_capturing():
            raise
        torch.npu.synchronize()


class RowFetchCaptureLedger:
    """HiSparse layers that fetched rows from host memory during one capture.

    The first layer of an index group fetches the rows of every layer of the
    group and marks them before those layers run. A capture that stops in
    between leaves that mark on the layers that did not run, so the next eager
    step would skip their fetch. Layers record their group here, and the capture
    clears the mark of every recorded layer when it ends.
    """

    def __init__(self) -> None:
        self.runtimes: list[Any] = []

    def record(self, runtime: Any) -> None:
        if all(recorded is not runtime for recorded in self.runtimes):
            self.runtimes.append(runtime)


def _release_staged_rows(runtimes: list[Any]) -> None:
    """Clear the staged mark of ``runtimes``.

    ``HiSparseRuntime.wait_for_staged_swap`` is not used for that: it waits on
    an event that a failed capture may have recorded inside its graph.
    """
    for runtime in runtimes:
        runtime._swap_staged = False


class ModelWithContext(nn.Module):
    """Define a wrapper model to inject forward context.
    so we can inherit vllm's CudaGraphManager._capture_full_graph.
    """

    def __init__(
        self,
        original_model,
        is_draft_model=False,
        is_draft_model_prefill=False,
        device_metadata=None,
        hisparse_offload_graph: RowFetchCaptureLedger | None = None,
    ):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata
        self.hisparse_offload_graph = hisparse_offload_graph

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
        if self.hisparse_offload_graph is not None:
            _EXTRA_CTX.hisparse_offload_graph = self.hisparse_offload_graph

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            return self.original_model(*args, **kwargs)
        finally:
            if self.hisparse_offload_graph is not None:
                _EXTRA_CTX.hisparse_offload_graph = None
            # Warmup and actual capture receive separate prepare_attn calls.
            # Retire each submission, including unused producers, after its
            # consumers; do not wait for metadata at graph entry.
            if self.device_metadata is not None:
                self.device_metadata.finish()

    def get_original_model(self):
        return self.original_model

    def __getattr__(self, name: str):
        # vLLM #57632 moved the draft context-K/V precompute into the
        # capture path, which reaches model methods through this wrapper.
        try:
            return super().__getattr__(name)
        except AttributeError:
            original_model = self._modules.get("original_model")
            if original_model is None:
                raise
            return getattr(original_model, name)


@contextmanager
def model_capture_wrapper(speculator, is_draft_model_prefill):
    """Context manager to override speculator's model for speculator capturing."""
    try:
        speculator.model = ModelWithContext(speculator.model, True, is_draft_model_prefill)
        yield
    finally:
        speculator.model = speculator.model.get_original_model()
