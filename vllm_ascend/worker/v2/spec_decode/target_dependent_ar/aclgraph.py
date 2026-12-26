# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
    prepare_inputs_to_capture,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import SpeculatorCudaGraphManager
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import (
    MoECommType,
    get_mrv2_draft_routing_config,
    select_draft_moe_comm_routes,
)
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.utils import is_drafter_moe_model
from vllm_ascend.worker.v2.aclgraph_utils import (
    AscendGraphManagerMixin,
    model_capture_wrapper,
)
from vllm_ascend.worker.v2.utils import communicator_switch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.pcp_manager import PCPManager


def _uses_glm_loop_mtp(vllm_config: VllmConfig) -> bool:
    spec = vllm_config.speculative_config
    if spec is None or getattr(spec, "method", None) != "mtp" or spec.draft_model_config is None:
        return False

    from vllm_ascend.models.glm54.config import GLM54_MTP_TYPE

    return spec.draft_model_config.hf_config.model_type == GLM54_MTP_TYPE


def get_draft_prefill_cudagraph_mode(vllm_config: VllmConfig, cudagraph_mode: CUDAGraphMode) -> CUDAGraphMode:
    """Only GLM Loop MTP can replay the PCP-local forward as a single graph."""
    if vllm_config.parallel_config.prefill_context_parallel_size <= 1:
        return cudagraph_mode
    if cudagraph_mode.decode_mode() == CUDAGraphMode.FULL and _uses_glm_loop_mtp(vllm_config):
        return (
            CUDAGraphMode.FULL_AND_PIECEWISE
            if cudagraph_mode.has_piecewise_cudagraphs()
            else CUDAGraphMode.FULL_DECODE_ONLY
        )
    return CUDAGraphMode.PIECEWISE if cudagraph_mode.has_piecewise_cudagraphs() else CUDAGraphMode.NONE


class AutoRegressiveAclGraphManager(AscendGraphManagerMixin, SpeculatorCudaGraphManager):
    """ACL graph manager for autoregressive speculative decoding."""

    pcp_model_only = False
    model_replay_desc: BatchExecutionDescriptor | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        lora_capture_cases: list[int] | None = None,
        varlen_decode: bool = False,
        *,
        is_draft_model_prefill: bool,
        decode_request_sizes: Sequence[int] | None = None,
    ):
        # Draft prefill also has query length one when the target skips verification.
        self.is_draft_model_prefill = is_draft_model_prefill
        if self.is_draft_model_prefill:
            cudagraph_mode = get_draft_prefill_cudagraph_mode(vllm_config, cudagraph_mode)
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            lora_capture_cases=lora_capture_cases,
            varlen_decode=varlen_decode,
            decode_request_sizes=decode_request_sizes,
        )

        self._exclude_alltoall_full_graphs(vllm_config)

        # Upstream constructs graph managers without a speculator reference.
        # AscendTargetDependentARSpeculator attaches it after construction so replay
        # can rebuild draft metadata and update graph parameters.
        self.speculator: Any = None
        # PCP restoration has a runtime-dependent gather layout. Capture only
        # the rank-local model; upstream _prefill still restores and samples.
        self.pcp_model_only = (
            is_draft_model_prefill
            and vllm_config.parallel_config.prefill_context_parallel_size > 1
            and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        )
        self.model_graph_outputs: dict[BatchExecutionDescriptor, tuple[torch.Tensor, torch.Tensor]] = {}

    def _exclude_alltoall_full_graphs(self, vllm_config: VllmConfig) -> None:
        full_mode = CUDAGraphMode.FULL
        full_descs = self._capture_descs.get(full_mode, [])
        if not full_descs or not is_drafter_moe_model(vllm_config):
            return
        draft_config = get_mrv2_draft_routing_config() or vllm_config
        # Prefill descriptors can contain several tokens per request.
        # AllToAll synchronizes on the host and cannot run in FULL graphs.
        rejected = set()
        for num_tokens in {desc.num_tokens for desc in full_descs}:
            default_route, layer_routes = select_draft_moe_comm_routes(num_tokens, draft_config, full_mode)
            routes = layer_routes.values() if layer_routes else (default_route,)
            if MoECommType.ALLTOALL in routes:
                rejected.add(num_tokens)
        if not rejected:
            return
        eligible = [desc for desc in full_descs if desc.num_tokens not in rejected]
        if eligible:
            self._capture_descs[full_mode] = eligible
        else:
            del self._capture_descs[full_mode]

        # The uniform tables are indexed by request count. Truncate at the
        # first AllToAll descriptor so lookup indices stay valid.
        for table in self._decode_descs.values():
            for index, desc in enumerate(table):
                if desc.cg_mode == full_mode and desc.num_tokens in rejected:
                    del table[index:]
                    break

        for candidates in self._candidates.values():
            candidates[:] = [
                desc for desc in candidates if desc.cg_mode != full_mode or desc.num_tokens not in rejected
            ]

    def capture(
        self,
        forward_fn: Callable,
        model_state: ModelState,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        progress_bar_desc: str = "Capturing CUDA graphs",
        pcp_manager: "PCPManager | None" = None,
    ) -> None:
        """Capture ACL graphs for autoregressive speculative decoding.

        Draft prefill reuses the target's PCP-local metadata at runtime, so
        its capture stages the dummy through ``pcp_manager`` like the target
        capture does. TODO: drop once upstream SpeculatorCudaGraphManager
        forwards ``pcp_manager`` to ``prepare_inputs_to_capture``.
        """

        with communicator_switch(), model_capture_wrapper(self.speculator, self.is_draft_model_prefill):
            if not self.is_draft_model_prefill and self.speculator.supports_decode_metadata_update:
                super().capture(
                    forward_fn,
                    model_state,
                    input_buffers,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    progress_bar_desc=progress_bar_desc,
                    specialize_spec_tokens=self.speculator.speculative_config.uses_dynamic_speculative_decoding(),
                )
                return

            def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool = False):
                num_tokens = desc.num_tokens
                num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
                num_tokens_across_dp = (
                    torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                    if self.dp_size > 1
                    else None
                )
                attn_metadata, slot_mappings = prepare_inputs_to_capture(
                    num_reqs,
                    num_tokens,
                    model_state,
                    input_buffers,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    full_cudagraph=(desc.cg_mode == CUDAGraphMode.FULL),
                    # vLLM #58275 makes mixed FULL graphs capture prefill kernels
                    # by bounding the dummy query length to the capture
                    # descriptor.
                    max_query_len=desc.max_query_len or desc.uniform_token_count,
                    pcp_manager=pcp_manager,
                )
                if self.is_draft_model_prefill:
                    if desc.cg_mode == CUDAGraphMode.FULL and self.pcp_model_only:
                        assert pcp_manager is not None
                        # Ascend stages PCP rows in the speculator's buffers.
                        # Keep that staging and its restoration state outside
                        # the graph, as well as the rank-dependent MoE mask.
                        draft_buffers = self.speculator.input_buffers
                        InputBatch.make_dummy(
                            num_reqs,
                            num_tokens,
                            draft_buffers,
                            max_query_len=desc.max_query_len or desc.uniform_token_count,
                        )
                        graph_inputs = (
                            draft_buffers,
                            pcp_manager.moe_is_padding(draft_buffers.is_padding[:num_tokens]),
                        )

                        def model_forward(cg_mode):
                            previous = getattr(pcp_manager, "draft_model_graph_inputs", None)
                            pcp_manager.draft_model_graph_inputs = graph_inputs
                            try:
                                outputs = self.speculator._run_model(
                                    num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cg_mode
                                )
                                if cg_mode == CUDAGraphMode.FULL:
                                    # Upstream's speculator graph manager only
                                    # replays; retain the model outputs ourselves.
                                    self.model_graph_outputs[desc] = outputs
                                return outputs
                            finally:
                                pcp_manager.draft_model_graph_inputs = previous

                        return model_forward
                    return lambda cg_mode: forward_fn(
                        num_reqs, num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cg_mode
                    )
                seq_lens_cpu_upper_bound = input_buffers.seq_lens_cpu[:num_reqs]
                # The parent now passes FULL while recording a full graph.
                # Record the draft steps directly; FULL on this descriptor
                # would make _multi_step_decode replay the unfinished graph.
                return lambda cg_mode: forward_fn(
                    num_reqs,
                    cg_mode == CUDAGraphMode.PIECEWISE,
                    BatchExecutionDescriptor(
                        cg_mode=CUDAGraphMode.NONE if cg_mode == CUDAGraphMode.FULL else cg_mode,
                        num_tokens=num_tokens,
                        num_reqs=num_reqs,
                    ),
                    num_tokens_across_dp,
                    seq_lens_cpu_upper_bound,
                    # vLLM #60335 added `num_speculative_steps` on main.
                    *(self.speculator.num_speculative_steps,),
                )

            CudaGraphManager.capture(self, create_forward_fn, progress_bar_desc=progress_bar_desc)

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        if self.pcp_model_only:
            # Upstream retains the global request count for sampling but passes
            # this rank's padded token count. Even an empty owner needs a graph
            # matching the other owners. Use the target's agreed decode width
            # instead of inferring it again from a single rank after DP sync.
            self.model_replay_desc = None
            pcp = self.speculator.pcp_manager
            if pcp.draft_prefill_batch is not None:
                uniform_token_count = pcp.target_uniform_token_count
            elif self.dp_size > 1:
                # Idle DP ranks bypass partition_batch and have no fresh target
                # descriptor. Vote eager before DP synchronizes the draft.
                return BatchExecutionDescriptor(CUDAGraphMode.NONE, num_tokens, num_reqs)
            if uniform_token_count is not None and uniform_token_count == max_query_len:
                num_reqs = (num_tokens + uniform_token_count - 1) // uniform_token_count
            else:
                uniform_token_count = None

        desc = super().dispatch(
            num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
        )
        # FULL would bypass upstream _prefill, including PCP restore and the
        # per-step sampling decision. PIECEWISE invokes run_pw_graph at exactly
        # the model boundary. Only that forward is a captured FULL ACL graph.
        if self.pcp_model_only and desc.cg_mode == CUDAGraphMode.FULL:
            self.model_replay_desc = desc
            return replace(desc, cg_mode=CUDAGraphMode.PIECEWISE, num_reqs=None)
        return desc

    def run_pw_graph(self, model: torch.nn.Module, model_inputs: dict[str, Any]) -> Any:
        desc = self.model_replay_desc
        if desc is None:
            return super().run_pw_graph(model, model_inputs)

        self.model_replay_desc = None
        try:
            return self.run_fullgraph(desc)
        except Exception:
            # _prefill will not reach restore_draft_prefill on a failed replay.
            # Only undo local staging here, never start an AllGather on error.
            self.speculator.pcp_manager.abort_draft_prefill()
            raise

    def release_graphs(self) -> None:
        self.model_replay_desc = None
        self.model_graph_outputs.clear()
        super().release_graphs()

    def run_fullgraph(
        self, desc: BatchExecutionDescriptor
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | list[torch.Tensor]] | None:
        """Replay the draft ACL graph and update its attention parameters."""
        logger.info_once(
            "ACL graph replay is active for the V2 draft model (%s, logged once per phase).",
            "prefill" if self.is_draft_model_prefill else "decode",
        )
        if not self.is_draft_model_prefill and self.speculator.supports_decode_metadata_update:
            return super().run_fullgraph(desc)
        assert self.update_stream is not None
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            desc.num_tokens,
            self.is_draft_model_prefill,
        )
        if self.graphs[desc].tasks:
            result = self._updatable_graph_replay(desc, draft_attn_metadatas)
        else:
            result = super().run_fullgraph(desc)
        return self.model_graph_outputs[desc] if self.pcp_model_only else result

    def _updatable_graph_replay(self, desc, draft_attn_metadatas):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        source = self.speculator.build_param_source(
            desc.num_reqs,
            draft_attn_metadatas[0],
            self.is_draft_model_prefill,
            num_tokens=desc.num_tokens,
        )
        resolved_tasks = graph.resolve_tasks(source)
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret
