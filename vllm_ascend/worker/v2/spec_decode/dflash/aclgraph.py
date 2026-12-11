from collections.abc import Callable, Mapping
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (  # type: ignore[import-not-found]
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
    DFlashCudaGraphManager,
    _prepare_dflash_inputs_to_capture,
)
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.compilation.acl_graph import (
    set_draft_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.aclgraph_utils import (
    AscendGraphManagerMixin,
    collect_sorted_captured_token_sizes,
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
        # The attention backend keys its per-size graph params by the actual
        # captured token counts (rounded up to decode_query_len when using
        # speculative decoding), so derive them from the capture descriptors
        # instead of the raw config sizes.
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        # DFlash's parallel drafting forward has its own dedicated draft graph
        # path, independent of Eagle's prefill/decode split, so it always uses
        # the default draft params bucket (is_draft_model_prefill stays False in
        # both capture and replay to keep them consistent).
        if super().needs_capture():
            set_draft_graph_params(self.capture_sizes)

    def _needs_width_scoped_capture(self) -> bool:
        speculator = getattr(self, "speculator", None)
        if speculator is None or not hasattr(speculator, "_draft_block_width_for_query_len"):
            return False
        decode_max_reqs = getattr(self, "decode_max_reqs", None)
        if not decode_max_reqs:
            return False
        return len(decode_max_reqs) > 1 or any(q != speculator.num_query_per_req for q in decode_max_reqs)

    def _capture_width_scoped(
        self,
        forward_fn: Callable,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        causal: bool | Mapping[int, bool],
        prepare_forward: Callable[[int, dict[str, Any] | None], None] | None,
        progress_bar_desc: str,
    ) -> None:
        # vLLM 0.34 passes warmup. Main prepares the same inputs without it.
        def create_forward_fn(
            desc: BatchExecutionDescriptor,
            warmup: bool = False,
        ) -> Callable[[CUDAGraphMode], None]:
            num_tokens = desc.num_tokens
            num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
            query_len = desc.uniform_token_count or (num_tokens // num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu") if self.dp_size > 1 else None
            )
            with self.speculator._draft_block_width_for_query_len(query_len):
                attn_state = _prepare_dflash_inputs_to_capture(
                    num_reqs,
                    num_tokens,
                    input_buffers,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    max_model_len,
                    skip_attn=(desc.cg_mode == CUDAGraphMode.PIECEWISE),
                    causal=causal,
                )
            attn_metadata, slot_mappings = attn_state

            def forward(cg_mode: CUDAGraphMode) -> None:
                with self.speculator._draft_block_width_for_query_len(query_len):
                    if prepare_forward is not None:
                        prepare_forward(num_reqs, attn_metadata)
                    forward_fn(
                        num_reqs,
                        num_tokens,
                        attn_metadata,
                        slot_mappings,
                        num_tokens_across_dp,
                        cg_mode,
                    )

            return forward

        CudaGraphManager.capture(self, create_forward_fn, progress_bar_desc)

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

        When dynamic speculative decoding configures multiple draft widths,
        each descriptor is prepared and captured under its own query width.
        """
        with communicator_switch(), model_capture_wrapper(self.speculator, False):
            if self._needs_width_scoped_capture():
                self._capture_width_scoped(
                    forward_fn,
                    input_buffers,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    max_model_len,
                    causal=causal,
                    prepare_forward=prepare_forward,
                    progress_bar_desc=progress_bar_desc,
                )
                return
            prepare_kwargs: dict[str, Any] = {"prepare_forward": prepare_forward}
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
        num_tokens = desc.num_tokens
        attn_backend = list(self.speculator.attn_backends.values())[0]
        if all(backend is AscendFlashAttentionBackend for backend in self.speculator.attn_backends.values()):
            # Length preparation and FlashAttn tiling run inside the graph,
            # reading the draft's persistent device buffers on every replay.
            return super().run_fullgraph(desc)
        uniform_token_count = getattr(desc, "uniform_token_count", None)
        width_ctx = (
            self.speculator._draft_block_width_for_query_len(uniform_token_count)
            if uniform_token_count is not None and hasattr(self.speculator, "_draft_block_width_for_query_len")
            else None
        )
        if width_ctx is not None:
            with width_ctx:
                draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
                    desc.num_reqs,
                    self.speculator.input_batch.seq_lens_cpu_upper_bound,
                )
        else:
            draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
                desc.num_reqs,
                self.speculator.input_batch.seq_lens_cpu_upper_bound,
            )
        if use_updatable_graph(attn_backend):
            return self._updatable_graph_replay(desc, draft_attn_metadatas)
        else:
            # This will be removed once the refactoring is fully complete.
            return self._graph_replay(desc, attn_backend, num_tokens, draft_attn_metadatas)

    def _graph_replay(self, desc, attn_backend, num_tokens, draft_attn_metadatas):
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        # refer to vllm.v1.worker.gpu.dp_utils.sync_cudagraph_and_dp_padding to
        # calculate num_tokens_across_dp.
        num_tokens_across_dp = torch.full([self.speculator.dp_size], num_tokens)

        with set_forward_context(
            self.speculator.model_state.attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=desc.cg_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            batch_descriptor=None,  # Full graph model don't need batch_descriptor
            slot_mapping=None,
        ):
            _EXTRA_CTX.is_draft_model = True
            _EXTRA_CTX.is_draft_model_prefill = False
            forward_context = get_forward_context()
            update_full_graph_params(
                # FIXME(Ronald1995): support hybrid attn backend
                attn_backend,
                self.update_stream,
                forward_context,
                num_tokens,
                self.vllm_config,
                self.speculator.speculative_config,
                draft_attn_metadatas=draft_attn_metadatas,
            )
        return ret

    def _updatable_graph_replay(self, desc, draft_attn_metadatas):
        graph = self.graphs[desc]
        assert isinstance(graph, UpdatableGraph)
        resolved_tasks = graph.resolve_tasks(ContextSource(draft_attn_metadatas[0]))
        self.update_stream.wait_stream(torch.npu.current_stream())
        ret = super().run_fullgraph(desc)
        graph.update(self.update_stream, resolved_tasks)
        return ret
