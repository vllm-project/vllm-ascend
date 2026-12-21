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
import os
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import groupby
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

from vllm_ascend.ascend_forward_context import BF16_LINEAR_CHUNK_ROWS, _EXTRA_CTX
from vllm_ascend.compilation.acl_graph import (
    set_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3 import (
    DSPARK_GRAPH_QUERY_LEN,
    DSPARK_GRAPH_SEQ_LENS,
    use_ling_dspark_dual_graph,
    use_ling_dspark_graph,
)
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.utils import communicator_switch

# Four K=5 requests retain the small-batch BF16 GEMM path on A3.
_LING_LINEAR_CHUNK_ROWS = 4 * DSPARK_GRAPH_QUERY_LEN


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


@dataclass(frozen=True, kw_only=True)
class _LingGraphDescriptor(BatchExecutionDescriptor):
    """Include the CSA score capacity in the replay key for each uniform batch."""

    indexer_max_seq_len: int


class ModelAclGraphManager(ModelCudaGraphManager):
    """ACL Model Cuda Graph Manager for Ascend NPUs."""

    _ling_dspark_graph = False
    _ling_dual_graph = False
    _ling_linear_chunking = False
    _ling_required_len: int | None = None
    _ling_replays = 0

    def __init__(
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
        self._ling_dspark_graph = use_ling_dspark_graph(vllm_config)
        self._ling_dual_graph = use_ling_dspark_dual_graph(vllm_config)
        self._ling_linear_chunking = (
            self._ling_dual_graph
            and model_runner.ascend_config.enable_ling_dspark_linear_chunking
            and get_ascend_device_type() == AscendDeviceType.A3
            and getattr(vllm_config.kv_transfer_config, "kv_role", None) == "kv_consumer"
        )
        if self._ling_dspark_graph:
            self._init_ling_graphs()
        self.update_stream = self.model_runner.update_stream
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        if super().needs_capture():
            set_graph_params(self.capture_sizes)

    def init_breakable_cg_runner(self, model: nn.Module) -> None:
        if self.breakable_cg_runner is None:
            self.breakable_cg_runner = BreakableACLGraphWrapper(model, self.vllm_config)

    def _init_ling_graphs(self) -> None:
        # Leave upstream's shape/LoRA candidate matching intact. Only the
        # capture plan and the final replay key depend on context length.
        full = self._capture_descs.get(CUDAGraphMode.FULL, [])
        if self._ling_dual_graph:
            # Near max_model_len there may be no room for another full set
            # of drafts. The scheduler groups anchor-only rows separately.
            # Append to the candidate lists as well as the capture plan:
            # upstream's default K=5 dispatch only recognises q=6.
            if {d.num_reqs for d in full if d.uniform_token_count == DSPARK_GRAPH_QUERY_LEN} != set(
                range(1, self.max_num_reqs + 1)
            ):
                raise RuntimeError("Ling DSpark needs one verification graph per decode batch size")
            short = []
            for desc in full:
                if desc.uniform_token_count != DSPARK_GRAPH_QUERY_LEN or desc.num_reqs is None:
                    continue
                anchor = replace(desc, num_tokens=desc.num_reqs, uniform_token_count=1)
                self._candidates.setdefault((anchor.num_tokens, anchor.num_active_loras), []).append(anchor)
                short.append(anchor)
            full = sorted(full + short, key=lambda desc: desc.num_tokens, reverse=True)
        self._ling_seen_shapes: set[tuple[int, int]] = set()
        self._ling_variants = {
            desc: tuple(_LingGraphDescriptor(**vars(desc), indexer_max_seq_len=n) for n in DSPARK_GRAPH_SEQ_LENS)
            for desc in full
        }
        if full:
            self._capture_descs[CUDAGraphMode.FULL] = [
                variants[i]
                for i in reversed(range(len(DSPARK_GRAPH_SEQ_LENS)))
                for variants in self._ling_variants.values()
            ]

    def _ling_chunk_rows(self, desc: _LingGraphDescriptor) -> int:
        if (
            self._ling_linear_chunking
            and desc.uniform_token_count == DSPARK_GRAPH_QUERY_LEN
            and desc.num_tokens > _LING_LINEAR_CHUNK_ROWS
        ):
            return _LING_LINEAR_CHUNK_ROWS
        return 0

    def _capture_ling_graphs(self, capture: Callable[[], None], attn_groups: list[list[AttentionGroup]]) -> None:
        # Upstream prepares fresh metadata twice (warmup and capture) without
        # passing the graph key to the builders. Scope each width to both calls.
        builders = [
            builder
            for groups in attn_groups
            for group in groups
            for builder in group.metadata_builders
            if hasattr(builder, "dspark_capture_max_seq_len")
        ]
        if not builders:
            raise RuntimeError("Ling DSpark graph capture requires a Bailing SFA metadata builder")
        saved = [builder.dspark_capture_max_seq_len for builder in builders]
        plan = self._capture_descs
        # Keep memory profiling's global sample limit and capture the largest
        # graph first so that the shorter one can reuse the same pool.
        full = plan[CUDAGraphMode.FULL][: self._max_full_descs_to_capture]
        try:
            for capacity in reversed(DSPARK_GRAPH_SEQ_LENS):
                bucket = [desc for desc in full if desc.indexer_max_seq_len == capacity]
                if not bucket:
                    continue
                for builder in builders:
                    builder.dspark_capture_max_seq_len = capacity
                # Preserve capture order, the profiling limit and the graph keys.
                # Both warmup and capture must use the same projection shapes.
                for rows, group in groupby(bucket, key=self._ling_chunk_rows):
                    descriptors = list(group)
                    self._capture_descs = {CUDAGraphMode.FULL: descriptors}
                    if rows:
                        logger.info(
                            "Ling DSpark target BF16 linear chunking: rows=%d, graph sizes=%s",
                            rows,
                            [desc.num_tokens for desc in descriptors],
                        )
                    token = BF16_LINEAR_CHUNK_ROWS.set(rows)
                    try:
                        capture()
                    finally:
                        BF16_LINEAR_CHUNK_ROWS.reset(token)
        finally:
            self._capture_descs = plan
            for builder, previous in zip(builders, saved):
                builder.dspark_capture_max_seq_len = previous

    def set_ling_batch(self, batch_state) -> None:
        # The resident slot map also contains paused requests. Use only rows in
        # this step, before dispatch, and never add the batch total to a row.
        self._ling_required_len = None
        if batch_state is not None and batch_state.decode_graph_eligible:
            computed = self.model_runner.req_states.num_computed_tokens_np[batch_state.idx_mapping_np]
            self._ling_required_len = int((computed + batch_state.num_scheduled_tokens).max())

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        desc = super().dispatch(
            num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
        )
        if not self._ling_dspark_graph or desc.cg_mode == CUDAGraphMode.NONE:
            return desc

        # A dummy forward during warmup has no scheduler rows. The graph
        # input builder supplies its own placeholder block tables and lengths.
        required = self._ling_required_len
        if required is not None and (required <= 0 or not self._ling_dual_graph and os.path.isfile("force_eager.flag")):
            required = -1
        for variant in self._ling_variants.get(desc, ()):
            if (required is None or 0 < required <= variant.indexer_max_seq_len) and variant in self.graphs:
                return variant
        logger.warning("LING_GRAPH_FALLBACK requests=%d tokens=%d required_len=%s", num_reqs, num_tokens, required)
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=desc.num_active_loras,
            num_ubatches=num_ubatches,
        )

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
                output = self._updatable_graph_replay(desc, attn_metadata)
            else:
                # This will be removed once the refactoring is fully complete.
                output = self._graph_relay(attn_backend, desc, num_tokens, attn_metadata)
        finally:
            if metadata is not None:
                metadata.finish_replay()
        if isinstance(desc, _LingGraphDescriptor) and self._ling_required_len is not None:
            self._ling_replays += 1
            shape = (desc.num_reqs, desc.uniform_token_count)
            if shape not in self._ling_seen_shapes or self._ling_replays % 100 == 0:
                self._ling_seen_shapes.add(shape)
                logger.info(
                    "LING_TARGET_GRAPH_REPLAY replay=%d requests=%d tokens=%d required_len=%d capacity=%d",
                    self._ling_replays,
                    desc.num_reqs,
                    num_tokens,
                    self._ling_required_len,
                    desc.indexer_max_seq_len,
                )
        return output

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
        try:
            with communicator_switch():
                capture = partial(
                    super().capture,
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
                if self._ling_dspark_graph and self._ling_variants:
                    self._capture_ling_graphs(capture, attn_groups)
                    if self._ling_dual_graph and self._max_full_descs_to_capture is None:
                        plan = self._capture_descs[CUDAGraphMode.FULL]
                        if any(desc not in self.graphs for desc in plan):
                            raise RuntimeError("Ling DSpark did not capture every planned target graph")
                        logger.info(
                            "LING_TARGET_GRAPH_CAPTURE graphs=%d sizes=%s capacity=%s",
                            len(plan),
                            self.capture_sizes,
                            DSPARK_GRAPH_SEQ_LENS,
                        )
                else:
                    capture()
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
            # Warmup and actual capture receive separate prepare_attn calls.
            # Retire each submission, including unused producers, after its
            # consumers; do not wait for metadata at graph entry.
            if self.device_metadata is not None:
                self.device_metadata.finish()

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

    def map_draft_to_target(self, draft_ids: torch.Tensor):
        return self.original_model.map_draft_to_target(draft_ids)

    def embed_input_ids(self, *args, **kwargs):
        return self.original_model.embed_input_ids(*args, **kwargs)

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor):
        return self.original_model.compute_confidence(head_hidden, markov_embed)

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
