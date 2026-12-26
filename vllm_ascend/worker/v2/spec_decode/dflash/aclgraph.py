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

    def _capture_stream(self, desc):
        stream = super()._capture_stream(desc)
        shape = getattr(self.speculator, "tree_shape", None)
        if shape is not None:
            from vllm_ascend import envs
            from vllm_ascend.ops.triton.spec_decode.tree.topk_lse_v2 import (
                _split_geometry,
                reserve_candidates,
            )

            # The upstream manager can skip eager warmup for some descriptors.
            builder = getattr(self.speculator, "tree_builder", None)
            best_first = getattr(builder, "builder_mode", None) == "best-first"
            fused = envs.VLLM_ASCEND_TREE_FUSED_TOPK_LSE
            if fused or best_first:
                rows = desc.num_reqs or min(desc.num_tokens, self.max_num_reqs)
                v = self.vllm_config.model_config.get_vocab_size()
                k = min(shape.topk, shape.budget, v)
                if best_first:
                    from vllm_ascend.worker.v2.spec_decode.tree.scoring import best_first_capacities

                    capacities = best_first_capacities(shape.budget, k, builder.max_depth or shape.depth)
                    # Markov scores the root and the previous level's parents.
                    # BS=2 needs M=40/54 for B23/B31 even during cold capture.
                    sizes = {rows * p for p in (1, *capacities)}
                    if not getattr(self.speculator, "markov", False):
                        sizes.add(rows * shape.depth)
                else:
                    # Legacy Markov and independent depth scoring.
                    sizes = {rows, rows * k, rows * shape.depth}
                with torch.npu.stream(stream):
                    for m in sorted(sizes):
                        geometry = _split_geometry(m, v, k) if fused else None
                        if geometry:
                            if reserve_candidates(self.device, m, k, geometry[0]) is None:
                                raise RuntimeError(f"Missing draft TopK/LSE capture workspace for M={m}, K={k}")
                        elif m > 0 and v >= 4096:
                            # Large frontiers and K > 8 use stock TopK plus
                            # the same stream-keyed standalone FP32 reduction.
                            from vllm_ascend.ops.triton.spec_decode.tree.topk_lse_v2 import (
                                _choose_splits_block,
                                _get_lse_workspace,
                            )

                            splits, _ = _choose_splits_block(m, v)
                            _get_lse_workspace(self.device, m, splits)
        return stream

    def release_graphs(self) -> None:
        super().release_graphs()
        if self.speculator is not None:
            self.speculator.draft_graph_replay_metadata = None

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

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        if all(backend is AscendFlashAttentionBackend for backend in self.speculator.attn_backends.values()):
            # Length preparation and FlashAttn tiling run inside the graph,
            # reading the draft's persistent device buffers on every replay.
            return super().run_fullgraph(desc)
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
