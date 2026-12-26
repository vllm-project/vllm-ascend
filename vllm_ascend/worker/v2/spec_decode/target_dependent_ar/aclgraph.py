# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from collections.abc import Callable, Mapping, Sequence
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
from vllm.v1.worker.gpu.input_batch import InputBuffers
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


def get_draft_prefill_cudagraph_mode(vllm_config: VllmConfig, cudagraph_mode: CUDAGraphMode) -> CUDAGraphMode:
    """Keep PCP-sharded draft prefill out of FULL graphs.

    An autoregressive draft keeping the target's PCP size shards its prefill
    through the upstream PCP hooks. Their rank-local input staging and the
    all-gather in ``restore_draft_prefill`` run outside the model forward,
    which a FULL graph would skip on replay.
    """
    if vllm_config.parallel_config.prefill_context_parallel_size <= 1:
        return cudagraph_mode
    return CUDAGraphMode.PIECEWISE if cudagraph_mode.has_piecewise_cudagraphs() else CUDAGraphMode.NONE


class AutoRegressiveAclGraphManager(AscendGraphManagerMixin, SpeculatorCudaGraphManager):
    """ACL graph manager for autoregressive speculative decoding."""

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

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Replay the draft ACL graph and update its attention parameters."""
        logger.info_once(
            "ACL graph replay is active for the V2 draft model (%s, logged once per phase).",
            "prefill" if self.is_draft_model_prefill else "decode",
        )
        early_exit = getattr(self.speculator, "early_exit", None)
        if early_exit is not None and not self.is_draft_model_prefill:
            return self._run_early_exit_fullgraph(desc)
        if not self.is_draft_model_prefill and self.speculator.supports_decode_metadata_update:
            return super().run_fullgraph(desc)
        assert self.update_stream is not None
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            desc.num_tokens,
            self.is_draft_model_prefill,
        )
        if not self.graphs[desc].tasks:
            return super().run_fullgraph(desc)
        return self._updatable_graph_replay(desc, draft_attn_metadatas)

    def _run_early_exit_fullgraph(self, desc):
        assert self.update_stream is not None
        graph = self.graphs[desc]
        num_steps = self.speculator.num_speculative_steps
        if not graph.tasks:
            ret = None
            for _ in range(1, num_steps):
                ret = super().run_fullgraph(desc)
            return ret
        assert isinstance(graph, UpdatableGraph)
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            desc.num_tokens,
            self.is_draft_model_prefill,
        )
        ret = None
        for step in range(1, num_steps):
            source = self.speculator.build_param_source(
                desc.num_reqs,
                draft_attn_metadatas[step - 1],
                self.is_draft_model_prefill,
                num_tokens=desc.num_tokens,
                step=step,
            )
            resolved_tasks = graph.resolve_tasks(source)
            # The update stream must wait for the previous replay before it
            # rewrites the graph-task parameters for the next draft step.
            self.update_stream.wait_stream(torch.npu.current_stream())
            graph.update(self.update_stream, resolved_tasks)
            ret = super().run_fullgraph(desc)
        return ret

    def collapse_decode_graphs_to_largest(self) -> None:
        """Serve all uniform draft decode batches with the largest captured graph.

        torch_npu currently does not reuse conditional-branch allocations
        across captured graphs (the torch_npu counterpart of upstream
        torch#192098), so every captured request-size shape adds the full
        conditional body's graph memory.  Early-exit draft decode captures only
        the largest full graph and pads smaller batches to it.
        """
        full_mode = CUDAGraphMode.FULL
        full_descs = self._capture_descs.get(full_mode, [])
        if not full_descs or not self._decode_descs:
            return
        largest_for_group = {}
        decode_descs = set()
        for key, table in self._decode_descs.items():
            unique = list(dict.fromkeys(table))
            if not unique:
                continue
            largest = max(unique, key=lambda desc: desc.num_tokens)
            largest_for_group[key] = largest
            decode_descs.update(unique)
            self._decode_descs[key] = [largest] * (self.max_num_reqs + 1)
        if not largest_for_group:
            return
        largest_set = set(largest_for_group.values())
        kept = [desc for desc in full_descs if desc not in decode_descs or desc in largest_set]
        for desc in largest_set:
            if desc not in kept:
                kept.append(desc)
        self._capture_descs[full_mode] = kept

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
