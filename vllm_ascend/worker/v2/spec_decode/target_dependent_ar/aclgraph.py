# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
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
    _EXTRA_CTX,
    MoECommType,
    get_mrv2_draft_routing_config,
    mrv2_draft_routing_context,
    select_draft_moe_comm_routes,
)
from vllm_ascend.compilation.acl_graph import (
    set_draft_graph_params,
    set_draft_graph_prefill_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.utils import is_drafter_moe_model, use_updatable_graph
from vllm_ascend.worker.v2.aclgraph_utils import (
    AscendGraphManagerMixin,
    collect_sorted_captured_token_sizes,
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


@dataclass(frozen=True)
class _ResidentDraftDescriptor(BatchExecutionDescriptor):
    """Select a paged draft graph without replacing the resolver graph."""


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
        decode_request_sizes: Sequence[int] | None = None,
    ):
        # Upstream uses num_speculative_steps + 1 as the draft-prefill query
        # length and 1 for draft decode.
        # vLLM #63406 keys uniform decode graphs by request count.
        decode_query_len = max(decode_query_lens)
        if decode_query_len > 1:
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
        # The attention backend keys its per-size graph params by the actual
        # captured token counts (rounded up to decode_query_len when using
        # speculative decoding), so derive them from the capture descriptors
        # instead of the raw config sizes.
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        # Upstream uses num_speculative_steps + 1 as the draft-prefill query
        # length and 1 for draft decode.
        self.is_draft_model_prefill = decode_query_len > 1
        if super().needs_capture():
            if self.is_draft_model_prefill:
                set_draft_graph_prefill_params(self.capture_sizes)
            else:
                set_draft_graph_params(self.capture_sizes)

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
            default_route, layer_routes = select_draft_moe_comm_routes(num_tokens, draft_config)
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

            def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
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

            # Record an additional variant for exact small-batch shapes. The
            # normal graph remains addressable for cold and page-crossing batches.
            if not getattr(self.speculator, "_enable_hisparse_draft_paged", False):
                CudaGraphManager.capture(self, create_forward_fn, progress_bar_desc=progress_bar_desc)
                return

            base_descs = self._capture_descs
            full_descs = base_descs.get(CUDAGraphMode.FULL, [])
            resident_caches = self.speculator._hisparse_draft_caches()
            query_len = self.decode_query_len

            def create_variant(desc, warmup):
                forward = create_forward_fn(desc, warmup)
                if not isinstance(desc, _ResidentDraftDescriptor):
                    return forward

                def forward_resident(cg_mode):
                    with self.speculator._resident_draft_graph(resident_caches, capture=True):
                        return forward(cg_mode)

                return forward_resident

            if resident_caches and full_descs:
                variants = [
                    _ResidentDraftDescriptor(**vars(desc))
                    for desc in full_descs
                    if desc.num_reqs is not None
                    and desc.num_reqs <= 8
                    and desc.num_tokens == desc.num_reqs * query_len
                    and not desc.num_active_loras
                ]
                self._capture_descs = {
                    **base_descs,
                    CUDAGraphMode.FULL: sorted(
                        [*full_descs, *variants], key=lambda desc: desc.num_tokens, reverse=True
                    ),
                }
            try:
                CudaGraphManager.capture(self, create_variant, progress_bar_desc=progress_bar_desc)
            finally:
                self._capture_descs = base_descs

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Replay the draft ACL graph and update its attention parameters."""
        if (
            getattr(self.speculator, "_resident_draft_graph_active", False)
            and desc.num_reqs == self.speculator.input_batch.num_reqs
        ):
            resident = _ResidentDraftDescriptor(**vars(desc))
            if resident in self.graphs:
                desc = resident
        num_tokens = desc.num_tokens
        logger.info_once(
            "ACL graph replay is active for the V2 draft model (%s, logged once per phase).",
            "prefill" if self.is_draft_model_prefill else "decode",
        )
        assert self.update_stream is not None

        attn_backend = self.speculator.attn_backend
        draft_vllm_config = self.speculator.draft_vllm_config
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            desc.num_tokens,
            self.is_draft_model_prefill,
        )
        if use_updatable_graph(attn_backend):
            return self._updatable_graph_replay(desc, draft_attn_metadatas)
        else:
            # This will be removed once the refactoring is fully complete.
            return self._graph_replay(desc, attn_backend, num_tokens, draft_vllm_config, draft_attn_metadatas)

    def _graph_replay(self, desc, attn_backend, num_tokens, draft_vllm_config, draft_attn_metadatas):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        # Mirror vLLM's DP graph-replay token-count metadata.
        num_tokens_across_dp = torch.full([self.speculator.dp_size], num_tokens)
        attn_metadata = self.speculator.model_state.attn_metadata
        # Attention graph updates must see the draft ModelConfig.
        # set_forward_context() does not update the current VllmConfig.
        # TODO: Remove this explicit current-config scope once ACL graph replay
        # passes VllmConfig directly through the graph-update interfaces.
        with (
            set_current_vllm_config(draft_vllm_config),
            mrv2_draft_routing_context(draft_vllm_config),
            set_forward_context(
                attn_metadata,
                draft_vllm_config,
                num_tokens=num_tokens,
                cudagraph_runtime_mode=desc.cg_mode,
                num_tokens_across_dp=num_tokens_across_dp,
                batch_descriptor=None,  # Full graph model don't need batch_descriptor
                slot_mapping=None,
            ),
        ):
            # Select the draft prefill/decode graph-parameter pool.
            _EXTRA_CTX.is_draft_model = True
            _EXTRA_CTX.is_draft_model_prefill = self.is_draft_model_prefill

            forward_context = get_forward_context()
            assert attn_backend is not None, "Speculator attention backend is not initialized"
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                draft_vllm_config,
                self.speculator.speculative_config,
                draft_attn_metadatas=draft_attn_metadatas,
            )
        return ret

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
