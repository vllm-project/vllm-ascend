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
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorBatchDescriptor,
    SpeculatorCudaGraphManager,
)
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

try:
    from vllm.config.speculative import build_dynamic_sd_schedule_lookup
except ImportError:
    from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup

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

    def _should_specialize_spec_tokens(self) -> bool:
        spec_cfg = getattr(self.speculator, "speculative_config", None)
        if spec_cfg is None:
            spec_cfg = getattr(getattr(self, "vllm_config", None), "speculative_config", None)
        uses_dynamic = getattr(spec_cfg, "uses_dynamic_speculative_decoding", None)
        return (uses_dynamic() is True) if callable(uses_dynamic) else False

    def _prune_unreachable_dynamic_k_capture_descs(self, *, specialize_width: bool = True) -> None:
        """Prune unreachable dynamic-K decode graph descriptors (vLLM #74881).

        When ``specialize_width`` is True (merged multi-step UpdatableGraph
        capture), expand each reachable ``FULL`` descriptor to only the
        ``(desc, k)`` widths reachable under ``dense_schedule`` with ``k > 1``.
        When False (310P per-step decode capture), keep only ``FULL``
        descriptors reachable for at least one ``k > 1`` batch size.
        """
        speculative_config = getattr(self.speculator, "speculative_config", None)
        if speculative_config is None:
            speculative_config = self.vllm_config.speculative_config
        assert speculative_config is not None
        max_num_spec_tokens = getattr(
            self.vllm_config,
            "num_speculative_tokens",
            getattr(speculative_config, "num_speculative_tokens", None),
        )
        assert max_num_spec_tokens is not None
        dense_schedule = build_dynamic_sd_schedule_lookup(
            speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=self.max_num_reqs,
            vllm_num_speculative_tokens=max_num_spec_tokens,
        )
        # K follows the unpadded scheduled request count, so one padded graph
        # size can need several widths while batches with k <= 1 need none.
        reachable = {
            (desc, k) for table in self._decode_descs.values() for desc, k in zip(table, dense_schedule) if k > 1
        }
        widths = sorted(set(dense_schedule), reverse=True)
        reachable_descs = {desc for desc, _ in reachable}
        base_capture_descs = getattr(self, "_base_capture_descs", None)
        if base_capture_descs is None:
            # Snapshot the original unspecialized descriptors so repeated
            # capture passes (e.g. after release_graphs()) stay idempotent
            # instead of matching SpeculatorBatchDescriptor against base
            # BatchExecutionDescriptor entries in self._decode_descs.
            base_capture_descs = {mode: list(descs) for mode, descs in self._capture_descs.items()}
            self._base_capture_descs = base_capture_descs
        pruned: dict[CUDAGraphMode, list[BatchExecutionDescriptor]] = {}
        for mode, descs in base_capture_descs.items():
            if mode != CUDAGraphMode.FULL:
                pruned[mode] = list(descs)
            elif specialize_width:
                pruned[mode] = [
                    SpeculatorBatchDescriptor(
                        **{field: val for field, val in vars(desc).items() if field != "num_speculative_tokens"},
                        num_speculative_tokens=k,
                    )
                    for desc in descs
                    for k in widths
                    if (desc, k) in reachable
                ]
            else:
                pruned[mode] = [desc for desc in descs if desc in reachable_descs]
        self._capture_descs.clear()
        self._capture_descs.update(pruned)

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

            if not self.is_draft_model_prefill and self._should_specialize_spec_tokens():
                self._prune_unreachable_dynamic_k_capture_descs(specialize_width=True)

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
                num_speculative_steps = (
                    desc.num_speculative_tokens
                    if isinstance(desc, SpeculatorBatchDescriptor)
                    else self.speculator.num_speculative_steps
                )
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
                    *(num_speculative_steps,),
                )

            CudaGraphManager.capture(self, create_forward_fn, progress_bar_desc=progress_bar_desc)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Replay the draft ACL graph and update its attention parameters."""
        logger.info_once(
            "ACL graph replay is active for the V2 draft model (%s, logged once per phase).",
            "prefill" if self.is_draft_model_prefill else "decode",
        )
        if not self.is_draft_model_prefill and self.speculator.supports_decode_metadata_update:
            return super().run_fullgraph(desc)
        assert self.update_stream is not None
        spec_steps_kwargs = (
            {"num_speculative_steps": desc.num_speculative_tokens}
            if isinstance(desc, SpeculatorBatchDescriptor)
            else {}
        )
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            desc.num_tokens,
            self.is_draft_model_prefill,
            **spec_steps_kwargs,
        )
        if not self.graphs[desc].tasks or not draft_attn_metadatas:
            return super().run_fullgraph(desc)
        return self._updatable_graph_replay(desc, draft_attn_metadatas)

    def _updatable_graph_replay(self, desc, draft_attn_metadatas):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        spec_steps_kwargs = (
            {"num_speculative_steps": desc.num_speculative_tokens}
            if isinstance(desc, SpeculatorBatchDescriptor)
            else {}
        )
        source = self.speculator.build_param_source(
            desc.num_reqs,
            draft_attn_metadatas[0],
            self.is_draft_model_prefill,
            num_tokens=desc.num_tokens,
            **spec_steps_kwargs,
        )
        resolved_tasks = graph.resolve_tasks(source)
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret
