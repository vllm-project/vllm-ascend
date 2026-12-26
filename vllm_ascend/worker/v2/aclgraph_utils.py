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
        self.tree_full_graph_manager = None
        self.tree_shape = getattr(getattr(model_runner, "speculator", None), "tree_shape", None)
        if self.tree_shape is not None and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL:
            # Only a full, uniform verification can share these scratch lanes.
            # The proposal graph retains its own model-defined query length.
            cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
            decode_query_lens = {self.tree_shape.target_query_len: vllm_config.scheduler_config.max_num_seqs}
            varlen_decode = False
        elif self.tree_shape is not None:
            cudagraph_mode = CUDAGraphMode.NONE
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
        # Query the final descriptor set after offload capacity filtering.
        expert_offload.prepare_graph_capture(self, lambda: self.needs_capture())
        self.recovery_replayed_graphs: set[BatchExecutionDescriptor] | None = None

    def _capture_stream(self, desc):
        # Called after the last create_forward_fn, including re-preparation
        # after warmup, immediately before the native FULL capture.
        stream = super()._capture_stream(desc)
        if self.tree_full_graph_manager is not None:
            from vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk import reserve_private_scores

            self.tree_full_graph_manager.finish_target(desc)
            with torch.npu.stream(stream):
                reserve_private_scores(self.device, desc.num_tokens, self.tree_shape.depth + 1)
        return stream

    def release_graphs(self):
        super().release_graphs()
        tree = self.tree_full_graph_manager
        if tree is not None:
            verify_state = getattr(self.model_runner.speculator, "verify_state", None)
            if verify_state is not None:
                verify_state.release()
            else:
                tree.release_graphs()
            self.tree_full_graph_manager = None
            self.model_runner.model_state.tree_full_graph_manager = None
            graph_outputs = getattr(self, "graph_outputs", None)
            if graph_outputs is not None:
                graph_outputs.clear()
            self.hidden_states = None
            self.aux_hidden_states.clear()
            # Target recapture is followed by speculator.capture(). Drop the
            # draft graphs that still reference the old model and KV storage.
            draft = getattr(self.model_runner.speculator, "query_cudagraph_manager", None)
            if draft is not None:
                draft.release_graphs()

    def clear_graphs(self):
        self.release_graphs()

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
            if self.tree_full_graph_manager is not None:
                self.tree_full_graph_manager.stage(
                    desc, runtime_idle=self.model_runner.model_state.is_runtime_idle_dp_run
                )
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
            if self.tree_full_graph_manager is not None:
                self.tree_full_graph_manager.stats.record_replay("target")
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
        if self.tree_shape is not None and self.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY:
            width = self.tree_shape.target_query_len
            requests = self.vllm_config.compilation_config.decode_cudagraph_capture_request_sizes or ()
            descriptors = self._capture_descs.get(CUDAGraphMode.FULL, ())
            expected = {(n, n * width) for n in requests}
            actual = {(desc.num_reqs, desc.num_tokens) for desc in descriptors}
            if actual != expected:
                raise ValueError(f"Tree capture grid mismatch for width {width}: expected {expected}, got {actual}")
        if self.tree_shape is not None and self.needs_capture():
            from vllm_ascend.ops.cannbot_dsl import preload_available_cbd_kernels
            from vllm_ascend.worker.v2.spec_decode.tree.full_graph import TreeFullGraphManager

            preload_available_cbd_kernels()
            verify_state = self.model_runner.speculator.verify_state
            self.tree_full_graph_manager = TreeFullGraphManager(self.tree_shape, verify_state.graph_stats)
            verify_state.graph_manager = self.tree_full_graph_manager
            model_state.tree_full_graph_manager = self.tree_full_graph_manager
        model = ModelWithContext(model, device_metadata=metadata, tree_manager=self.tree_full_graph_manager)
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
                if self.tree_full_graph_manager is not None:
                    descriptors = self._capture_descs[CUDAGraphMode.FULL][: self._max_full_descs_to_capture]
                    if set(descriptors) != self.tree_full_graph_manager.targets.keys() or any(
                        desc not in self.graphs for desc in descriptors
                    ):
                        raise RuntimeError("Incomplete FULL tree target capture")
                    self.tree_full_graph_manager.stats.record_capture("target", len(descriptors))
                    self.tree_full_graph_manager.capture_tails(self)
                # Draft warmup can overwrite global and rank-local lengths still in use on the target stream.
                # TODO(vLLM 0.37): Revisit this wait once target and draft use separate dummy buffers.
                if pcp_manager is not None and self._draft_prefill_reuses_pcp_inputs():
                    assert self.capture_stream is not None
                    torch.npu.current_stream().wait_stream(self.capture_stream)
        except BaseException:
            if self.tree_full_graph_manager is not None:
                self.release_graphs()
            raise
        finally:
            # Input preparation can fail before ModelWithContext.forward runs.
            if metadata is not None:
                metadata.finish()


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
        tree_manager=None,
    ):
        super().__init__()
        self.original_model = original_model
        self.is_draft_model = is_draft_model
        self.is_draft_model_prefill = is_draft_model_prefill
        self.device_metadata = device_metadata
        self.tree_manager = tree_manager

    def forward(self, *args, **kwargs):
        forward_context = get_forward_context()
        # In warmup phase, capturing=False by default.
        # when capturing, we need to set capturing=True in forward context.
        _EXTRA_CTX.capturing = (
            torch.npu.is_current_stream_capturing()
            and forward_context.cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
        )
        # A FULL capture may enter with runtime mode NONE. Warmup must
        # never bind the previous descriptor's mask.
        if self.tree_manager is not None and _EXTRA_CTX.capturing and self.tree_manager.recording is not None:
            # The native forward context has resolved this EP group's route.
            # Bind outside the model so both overlap streams see the same view.
            self.tree_manager.recording.mc2_mask.bind(
                forward_context, getattr(self.original_model, "moe_comm_methods", None)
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
