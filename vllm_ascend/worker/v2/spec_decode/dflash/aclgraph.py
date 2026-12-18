import copy
from collections.abc import Callable, Mapping
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import (
    CUDAGraphMode,
    decode_cudagraph_capture_shapes,
)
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


def _align_dflash_cudagraph_config(
    vllm_config: VllmConfig,
    cudagraph_mode: CUDAGraphMode,
    decode_query_lens: Mapping[int, int],
) -> VllmConfig:
    """Keep DFlash FULL ACLGraph capture aligned with multi-token query widths.

    Compatibility shim for vLLM pins predating vllm-project/vllm#75580: when a
    DFlash/DFlash2 drafter's ``decode_query_lens`` extends past the target's
    recorded ``max_cudagraph_capture_size``, shallow-copy the config and lift
    the draft's capture cap within the configured decode token budget without
    mutating the target model's ``CompilationConfig``.
    """
    if cudagraph_mode.decode_mode() != CUDAGraphMode.FULL or not decode_query_lens:
        return vllm_config
    cc = vllm_config.compilation_config
    decode_sizes = cc.decode_cudagraph_capture_request_sizes
    if not decode_sizes:
        return vllm_config
    max_batched = vllm_config.scheduler_config.max_num_batched_tokens
    decode_budget = min(
        max_batched,
        cc.max_decode_cudagraph_capture_tokens or max_batched,
    )
    draft_shapes = decode_cudagraph_capture_shapes(
        decode_sizes,
        decode_query_lens,
        decode_budget,
    )
    draft_token_sizes = {n * q for n, q in draft_shapes}
    draft_max = max(draft_token_sizes, default=0)
    if draft_max <= (cc.max_cudagraph_capture_size or 0):
        return vllm_config
    cfg = copy.copy(vllm_config)
    draft_cc = copy.copy(cc)
    draft_cc.cudagraph_capture_sizes = sorted(set(cc.cudagraph_capture_sizes or ()) | draft_token_sizes)
    draft_cc.max_cudagraph_capture_size = draft_max
    cfg.compilation_config = draft_cc
    return cfg


class DFlashAclGraphManager(AscendGraphManagerMixin, DFlashCudaGraphManager):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        speculator: Any = None,
    ):
        vllm_config = _align_dflash_cudagraph_config(
            vllm_config,
            cudagraph_mode,
            decode_query_lens,
        )
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
        )

        # It is set by AscendDFlashSpeculator.init_cudagraph_manager after creation,
        # because upstream's init_cudagraph_manager creates the manager without it.
        self.speculator = speculator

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
