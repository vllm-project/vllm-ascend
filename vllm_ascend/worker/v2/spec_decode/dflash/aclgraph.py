from collections.abc import Callable, Mapping
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (  # type: ignore[import-not-found]
    BatchExecutionDescriptor,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.worker.v2.aclgraph_utils import (
    AscendGraphManagerMixin,
    model_capture_wrapper,
)
from vllm_ascend.worker.v2.spec_decode.dflash.packed_fia import PackedFIAReplay, supports_packed_replay
from vllm_ascend.worker.v2.utils import communicator_switch


class DFlashAclGraphManager(AscendGraphManagerMixin, DFlashCudaGraphManager):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        speculator: Any = None,
    ):
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
        )

        # It is set by AscendDFlashSpeculator.init_cudagraph_manager after creation,
        # because upstream's init_cudagraph_manager creates the manager without it.
        self.speculator = speculator
        self._packed_plans: dict[BatchExecutionDescriptor, PackedFIAReplay | None] = {}
        self._prepared_plan: PackedFIAReplay | None = None

    def capture(
        self,
        forward_fn: Callable,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        causal: bool | Mapping[int, bool] = False,
        precompute_context_kv: Callable[[int], None] | None = None,
        prepare_forward: Callable[[int, dict[str, Any] | None], None] | None = None,
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
        """Capture ACL graphs for DFlash.

        vLLM #60692 renamed ``precompute_context_kv(num_reqs)`` to
        ``prepare_forward(num_reqs, attn_metadata)``; accept both and forward the
        one the installed vLLM expects.
        """
        prepare_kwargs: dict[str, Any] = {"prepare_forward": prepare_forward}
        with communicator_switch(), model_capture_wrapper(self.speculator, False):
            super().capture(
                forward_fn,
                input_buffers,
                block_tables,
                attn_groups,
                kv_cache_config,
                max_model_len,
                causal=causal,
                progress_bar_desc=progress_bar_desc,
                **prepare_kwargs,
            )

    def prepare_packed(self, desc: BatchExecutionDescriptor, num_reqs: int) -> bool:
        """Prepare live inputs before replay. Only verified plans skip the builder."""
        self._prepared_plan = None
        graph = self.graphs.get(desc)
        if not supports_packed_replay(self.speculator, desc, graph, num_reqs):
            return False
        if desc in self._packed_plans:
            plan = self._packed_plans[desc]
            if plan is None:
                return False
            if plan.graph is graph:
                plan.prepare(self.speculator)
                self._prepared_plan = plan
                return True
            del self._packed_plans[desc]

        groups = self.speculator.attn_groups
        layers = {name for row in groups for group in row for name in group.layer_names}
        if any(provider.layer_name not in layers for provider in graph.provider_sizes):
            return False
        plan = PackedFIAReplay(self.speculator, desc, graph)
        plan.prepare(self.speculator)
        self._prepared_plan = plan
        return False

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        if all(backend is AscendFlashAttentionBackend for backend in self.speculator.attn_backends.values()):
            # Length preparation and FlashAttn tiling run inside the graph,
            # reading the draft's persistent device buffers on every replay.
            return super().run_fullgraph(desc)
        plan, self._prepared_plan = self._prepared_plan, None
        if plan is not None and plan.graph is self.graphs[desc]:
            if self._packed_plans.get(desc) is plan:
                # Enqueue replay before waiting for the single D2H copy. The
                # captured update tasks wait for their parameter bindings.
                self.update_stream.wait_stream(torch.npu.current_stream())
                result = super().run_fullgraph(desc)
                plan.finish()
                plan.graph.update(self.update_stream, plan.graph.resolve_tasks(plan))
                return result
            reference = self.speculator.draft_graph_replay_metadata
            self._packed_plans[desc] = plan if reference is not None and plan.matches(reference) else None
        if self.graphs[desc].tasks:
            metadata = self.speculator.draft_graph_replay_metadata
            assert metadata is not None, "FIA graph replay requires attention metadata from the draft builder."
            return self._updatable_graph_replay(desc, metadata)
        return super().run_fullgraph(desc)

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(attn_metadata))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret
