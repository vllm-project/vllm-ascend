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
from typing import Any

import torch
import torch.nn as nn
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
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
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator
from vllm.v1.worker.gpu.ubatch_utils import UBatchRunner
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.static_kernel import prepare_static_kernels
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.ops.fused_moe.routed_experts_capture import (
    DeferredRoutingGather,
    deferred_routing_capture,
    finalize_deferred_routing_gather,
    get_routed_experts_capturer,
)
from vllm_ascend.worker.v2.utils import communicator_switch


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

    def _warmup_for_capture(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        if self.vllm_config.attention_config.hisparse_config is not None:
            from vllm_ascend.hisparse.backend import ensure_hisparse_prefetch_streams

            ensure_hisparse_prefetch_streams(self.vllm_config.compilation_config.static_forward_context)
        config = get_ascend_config().ascend_compilation_config
        if not config.enable_static_kernel or config.enable_npugraph_ex:
            forward_fn(CUDAGraphMode.NONE)
            return

        self._before_static_kernel_capture()
        prepare_static_kernels(forward_fn, config)

    def _before_static_kernel_capture(self) -> None:
        """Prepare graph-external dependencies for the temporary dump graph."""

    def init_breakable_cg_runner(self, model: nn.Module, key_fn: Callable[..., Hashable] | None = None) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config, key_fn=key_fn)


class ModelAclGraphManager(AscendGraphManagerMixin, ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    graphs: dict[BatchExecutionDescriptor, Any]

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
        self.update_stream = self.model_runner.update_stream
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.recovery_replayed_graphs: set[BatchExecutionDescriptor] | None = None
        self._fullgraph_routing_gathers: dict[BatchExecutionDescriptor, DeferredRoutingGather] = {}

    def release_graphs(self) -> None:
        super().release_graphs()
        self._fullgraph_routing_gathers.clear()

    # TODO(#28523): Revert the metadata wait workaround from #27968 once #28561 lands.
    def _before_static_kernel_capture(self) -> None:
        # PIECEWISE may have recorded metadata events before the dump graph.
        # FULL submits its producers inside forward, so there is nothing to join yet.
        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        if metadata is not None:
            metadata.wait_for_pending_metadata()

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        try:
            if self.use_breakable_cg:
                model_state = self.model_runner.model_state
                prepare_engram = getattr(model_state, "prepare_engram", None)
                has_pending_engram = getattr(model_state, "has_pending_engram", False)
                if prepare_engram is not None and has_pending_engram:
                    # Breakable PIECEWISE capture replays its segments directly,
                    # so the model forward pre-hook does not run on replay.
                    # Refresh pending Engram lookups outside the graph, on the
                    # current stream, writing the fixed buffers the captured
                    # graph consumes.
                    model_inputs.update(prepare_engram())
            return super().run_pw_graph(model, model_inputs)
        finally:
            if self.use_breakable_cg:
                metadata = getattr(self.model_runner.model_state, "device_metadata", None)
                if metadata is not None:
                    metadata.finish()

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        assert self.update_stream is not None
        attn_metadata = self.model_runner.model_state.attn_metadata
        metadata = getattr(self.model_runner.model_state, "device_metadata", None)
        try:
            prepare_engram = getattr(self.model_runner.model_state, "prepare_engram", None)
            has_pending_engram = getattr(self.model_runner.model_state, "has_pending_engram", True)
            if prepare_engram is not None and has_pending_engram:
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
            if self.graphs[desc].tasks:
                result = self._updatable_graph_replay(desc, attn_metadata)
            else:
                result = super().run_fullgraph(desc)
            routing_gathers = getattr(self, "_fullgraph_routing_gathers", None)
            gather = routing_gathers.get(desc) if routing_gathers is not None else None
            if gather is not None:
                capturer = get_routed_experts_capturer(self.model_runner)
                if capturer is not None:
                    finalize_deferred_routing_gather(capturer, gather)
            if self.recovery_replayed_graphs is not None:
                self.recovery_replayed_graphs.add(desc)
            logger.info_once("ACL graph replay is active for the V2 target model (logged once).")
            return result
        finally:
            if metadata is not None:
                metadata.finish_replay()

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret

    def _draft_prefill_reuses_pcp_inputs(self) -> bool:
        speculator = self.model_runner.speculator
        if not isinstance(speculator, TargetDependentARSpeculator):
            return False
        prefill = speculator.prefill_cudagraph_manager
        assert prefill is not None
        return prefill.needs_capture()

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
        pp_handler: PPHandler | None = None,
    ) -> None:
        """Capture CUDA graphs for model forward pass."""
        metadata = getattr(model_state, "device_metadata", None)
        capturer = get_routed_experts_capturer(getattr(self, "model_runner", None))
        if not hasattr(self, "_fullgraph_routing_gathers"):
            self._fullgraph_routing_gathers = {}
        pending_gather: list[DeferredRoutingGather | None] = [None]

        def record_fullgraph_gather(gather: DeferredRoutingGather | None) -> None:
            pending_gather[0] = gather

        def pop_fullgraph_gather() -> DeferredRoutingGather | None:
            gather = pending_gather[0]
            pending_gather[0] = None
            return gather

        model = ModelWithContext(
            model,
            device_metadata=metadata,
            routing_capture_max_rows=capturer.device_buffer.shape[0] if capturer is not None else None,
            on_fullgraph_routing_gather=record_fullgraph_gather if capturer is not None else None,
        )
        # Without routing capture, leave the graph table untouched.
        base_graphs: dict[BatchExecutionDescriptor, Any] | None = None
        if capturer is not None:
            base_graphs = self.graphs
            self.graphs = _RoutingGatherGraphDict(base_graphs, pop_fullgraph_gather, self._fullgraph_routing_gathers)
        # vLLM main supplies a handler for layout-aware PP capture.
        capture_kwargs: dict[str, Any] = {"pp_handler": pp_handler}
        try:
            with communicator_switch():
                super().capture(
                    model,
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
                    **capture_kwargs,
                )
                # Draft warmup can overwrite global and rank-local lengths still in use on the target stream.
                # TODO(vLLM 0.37): Revisit this wait once target and draft use separate dummy buffers.
                if pcp_manager is not None and self._draft_prefill_reuses_pcp_inputs():
                    assert self.capture_stream is not None
                    torch.npu.current_stream().wait_stream(self.capture_stream)
        finally:
            if base_graphs is not None:
                self.graphs = base_graphs
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


class _RoutingGatherGraphDict(dict[BatchExecutionDescriptor, Any]):
    """Bind each captured FULL descriptor to the routing gather recorded during capture."""

    def __init__(
        self,
        base: dict[BatchExecutionDescriptor, Any],
        pop_gather: Callable[[], DeferredRoutingGather | None],
        gathers: dict[BatchExecutionDescriptor, DeferredRoutingGather],
    ) -> None:
        super().__init__(base)
        self._base = base
        self._pop_gather = pop_gather
        self._gathers = gathers

    def __setitem__(self, key: BatchExecutionDescriptor, value: Any) -> None:
        self._base[key] = value
        super().__setitem__(key, value)
        gather = self._pop_gather()
        if gather is not None:
            self._gathers[key] = gather
        else:
            self._gathers.pop(key, None)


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
        routing_capture_max_rows: int | None = None,
        on_fullgraph_routing_gather: Callable[[DeferredRoutingGather | None], None] | None = None,
    ):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata
        self.routing_capture_max_rows = routing_capture_max_rows
        self.on_fullgraph_routing_gather = on_fullgraph_routing_gather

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

        is_full_capture = (
            self.routing_capture_max_rows is not None and forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
        )
        if is_full_capture and self.on_fullgraph_routing_gather is not None:
            self.on_fullgraph_routing_gather(None)

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
            if is_full_capture:
                assert self.routing_capture_max_rows is not None
                with deferred_routing_capture(max_buffer_rows=self.routing_capture_max_rows) as routing_state:
                    result = self.original_model(*args, **kwargs)
                if self.on_fullgraph_routing_gather is not None:
                    self.on_fullgraph_routing_gather(routing_state.gather)
                return result
            return self.original_model(*args, **kwargs)
        finally:
            # Breakable PIECEWISE records metadata events before capture.
            # run_pw_graph retires unused producers after the last segment closes.
            if self.device_metadata is not None and (
                forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
                or not BreakableCUDAGraphCapture.is_active()
            ):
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
