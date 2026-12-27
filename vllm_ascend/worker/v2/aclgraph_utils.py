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
from vllm_ascend.ascend_forward_context import (
    _EXTRA_CTX,
    MoECommType,
    select_draft_moe_comm_routes,
    select_moe_comm_method,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.static_kernel import prepare_static_kernels
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.distributed.expert_transfer import expert_offload_utils as expert_offload
from vllm_ascend.utils import vllm_version_is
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


def _forward_context_uses_allgather_eplb() -> bool:
    """Return whether the active forward context routes any MoE layer through AllGather on A5."""
    if get_current_hardware_profile().moe_comm_policy is not MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
        return False
    routes = getattr(_EXTRA_CTX, "draft_moe_comm_types", None)
    if routes:
        return MoECommType.ALLGATHER in routes.values()
    return _EXTRA_CTX.moe_comm_type is MoECommType.ALLGATHER


class AscendGraphManagerMixin:
    vllm_config: VllmConfig
    breakable_cg_runner: BreakableACLGraphWrapper | None

    def _get_eplb_state(self) -> Any | None:
        model_runner = getattr(self, "model_runner", None)
        if model_runner is not None:
            eplb = getattr(model_runner, "eplb", None)
            return None if eplb is None else getattr(eplb, "state", None)
        speculator = getattr(self, "speculator", None)
        return None if speculator is None else getattr(speculator, "eplb_state", None)

    def _desc_uses_allgather_eplb(self, desc: BatchExecutionDescriptor) -> bool:
        if get_current_hardware_profile().moe_comm_policy is not MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
            return False
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            draft_config = getattr(speculator, "draft_vllm_config", None) or self.vllm_config
            default_route, layer_routes = select_draft_moe_comm_routes(
                desc.num_tokens, draft_config, CUDAGraphMode.FULL
            )
            routes = layer_routes.values() if layer_routes else (default_route,)
            return MoECommType.ALLGATHER in routes
        return (
            select_moe_comm_method(
                desc.num_tokens,
                self.vllm_config,
                cudagraph_runtime_mode=CUDAGraphMode.FULL,
            )
            is MoECommType.ALLGATHER
        )

    def _mark_fullgraph_allgather_eplb(self, desc: BatchExecutionDescriptor) -> None:
        # Graph replay skips Python record_load(); cache per-descriptor route
        # selection so A5 non-AllGather steps avoid reading allgather_record_tensor.
        state = self._get_eplb_state()
        if state is None or getattr(state, "allgather_record_tensor", None) is None:
            return
        cache = getattr(self, "_allgather_eplb_descs", None)
        if cache is None:
            cache = {}
            self._allgather_eplb_descs = cache
        uses_allgather = cache.get(desc)
        if uses_allgather is None:
            uses_allgather = self._desc_uses_allgather_eplb(desc)
            cache[desc] = uses_allgather
        if uses_allgather:
            state.mark_allgather_used()

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> Any:
        self._mark_fullgraph_allgather_eplb(desc)
        return super().run_fullgraph(desc)

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        state = self._get_eplb_state()
        if (
            state is not None
            and getattr(state, "allgather_record_tensor", None) is not None
            and _forward_context_uses_allgather_eplb()
        ):
            state.mark_allgather_used()
        return super().run_pw_graph(model, model_inputs)

    def _warmup_for_capture(self, forward_fn: Callable[[CUDAGraphMode], None]) -> None:
        if self.vllm_config.attention_config.hisparse_config is not None:
            from vllm_ascend.hisparse.backend import ensure_hisparse_prefetch_streams

            ensure_hisparse_prefetch_streams(self.vllm_config.compilation_config.static_forward_context)
        config = get_ascend_config().ascend_compilation_config
        if not config.enable_static_kernel or config.enable_npugraph_ex:
            forward_fn(CUDAGraphMode.NONE)
            return

        prepare_static_kernels(forward_fn, config)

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
        self.update_stream = self.model_runner.update_stream
        expert_offload.prepare_graph_capture(self, super().needs_capture)
        self.recovery_replayed_graphs: set[BatchExecutionDescriptor] | None = None

    def run_pw_graph(self, model: nn.Module, model_inputs: dict[str, Any]) -> Any:
        try:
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
        model = ModelWithContext(model, device_metadata=metadata)
        # vLLM main supplies a handler for layout-aware PP capture.
        capture_kwargs: dict[str, Any] = {} if vllm_version_is("0.35.0") else {"pp_handler": pp_handler}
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

        try:
            if self.device_metadata is not None:
                self.device_metadata.begin_forward()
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
