from collections.abc import Callable, Mapping
from copy import copy
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import (  # type: ignore[import-not-found]
    BatchExecutionDescriptor,
)
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.compilation.acl_graph import (
    get_draft_graph_params,
    set_draft_graph_params,
    update_full_graph_params,
)
from vllm_ascend.compilation.updatable_graph import (
    ContextSource,
    UpdatableGraph,
)
from vllm_ascend.utils import use_updatable_graph
from vllm_ascend.worker.v2.aclgraph_utils import collect_sorted_captured_token_sizes, model_capture_wrapper
from vllm_ascend.worker.v2.utils import communicator_switch


def _ling_draft_graph_config(config: VllmConfig, query_len: int) -> VllmConfig:
    """Give anchor-sampled drafts their own exact K-row graph per batch."""
    draft = copy(config)
    draft.compilation_config = copy(config.compilation_config)
    sizes = [query_len * batch for batch in range(1, config.scheduler_config.max_num_seqs + 1)]
    draft.compilation_config.cudagraph_capture_sizes = sizes
    draft.compilation_config.max_cudagraph_capture_size = sizes[-1]
    return draft


class DFlashAclGraphManager(DFlashCudaGraphManager):
    _ling_draft_graph = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_len: int,
        speculator: Any = None,
    ):
        spec = getattr(vllm_config, "speculative_config", None)
        draft = getattr(spec, "draft_model_config", None)
        self._ling_draft_graph = (
            "LingV3ForCausalLMDSparkMLA" in (getattr(draft, "architectures", None) or ())
            and not spec.enforce_eager
            and not vllm_config.model_config.enforce_eager
        )
        if self._ling_draft_graph:
            if cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY or decode_query_len != spec.num_speculative_tokens:
                raise RuntimeError("Ling DSpark draft requires a FULL decode graph with K queries per request")
            vllm_config = _ling_draft_graph_config(vllm_config, decode_query_len)
            self.ling_draft_replays = 0
            self._ling_seen_sizes: set[int] = set()
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_len,
        )

        # It is set by AscendDFlashSpeculator.init_cudagraph_manager after creation,
        # because upstream's init_cudagraph_manager creates the manager without it.
        self.speculator = speculator
        # The attention backend keys its per-size graph params by the actual
        # captured token counts (rounded up to decode_query_len when using
        # speculative decoding), so derive them from the capture descriptors
        # instead of the raw config sizes.
        self.capture_sizes = collect_sorted_captured_token_sizes(self._capture_descs)
        if self._ling_draft_graph and self.capture_sizes != vllm_config.compilation_config.cudagraph_capture_sizes:
            raise RuntimeError(f"Incomplete Ling DSpark draft graph plan: {self.capture_sizes}")
        # DFlash's parallel drafting forward has its own dedicated draft graph
        # path, independent of Eagle's prefill/decode split, so it always uses
        # the default draft params bucket (is_draft_model_prefill stays False in
        # both capture and replay to keep them consistent).
        if super().needs_capture():
            set_draft_graph_params(self.capture_sizes)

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
        if self._ling_draft_graph and self._max_full_descs_to_capture is None:
            captured = sorted(desc.num_tokens for desc in self.graphs if desc.cg_mode == CUDAGraphMode.FULL)
            if captured != self.capture_sizes:
                raise RuntimeError(f"Incomplete Ling DSpark draft graph capture: {captured}")
            logger.info("LING_DRAFT_GRAPH_CAPTURE sizes=%s", captured)

    def run_fullgraph(self, desc: BatchExecutionDescriptor) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Override run_fullgraph to update full graph params in run_fullgraph."""
        num_tokens = desc.num_tokens
        attn_backend = list(self.speculator.attn_backends.values())[0]
        if all(backend is AscendFlashAttentionBackend for backend in self.speculator.attn_backends.values()):
            # Length preparation and FlashAttn tiling run inside the graph,
            # reading the draft's persistent device buffers on every replay.
            return super().run_fullgraph(desc)
        draft_attn_metadatas = self.speculator.build_draft_attn_metadatas(
            desc.num_reqs,
            self.speculator.input_batch.seq_lens_cpu_upper_bound,
        )
        if self._ling_draft_graph:
            if desc.num_reqs != self.speculator.input_batch.num_reqs:
                raise RuntimeError("Ling DSpark draft graph requires an exact batch match")
            # A missing FIA update would leave an external event waiting
            # forever. Check the registration before submitting graph tasks.
            params = get_draft_graph_params()
            layers = len(self.speculator.attn_backends)
            metadata = draft_attn_metadatas[0]
            device_tiling = self.speculator._ling_device_tiling
            if len(metadata) != layers or not all(
                getattr(m.decode, "graph_window_size", None)
                and (getattr(m.decode, "sparse_indices", None) is not None) == device_tiling
                for m in metadata.values()
            ):
                raise RuntimeError(f"Ling DSpark draft attention metadata mismatch for {num_tokens} tokens")
            expected_fia_tasks = 0 if device_tiling else layers
            if params is None or any(
                len(items[num_tokens]) != expected_fia_tasks
                for items in (params.attn_params, params.handles, params.events)
            ):
                raise RuntimeError(f"Ling DSpark draft FIA registration mismatch for {num_tokens} tokens")
            if device_tiling:
                result = super().run_fullgraph(desc)
            else:
                result = self._graph_replay(desc, attn_backend, num_tokens, draft_attn_metadatas)
            if not self.speculator._ling_replay_required:
                return result  # Warmups do not count as live requests.
            self.ling_draft_replays += 1
            if (
                self.ling_draft_replays <= 3
                or num_tokens not in self._ling_seen_sizes
                or self.ling_draft_replays % 100 == 0
            ):
                self._ling_seen_sizes.add(num_tokens)
                logger.info(
                    "LING_DRAFT_GRAPH_REPLAY replay=%d requests=%d tokens=%d",
                    self.ling_draft_replays,
                    desc.num_reqs,
                    num_tokens,
                )
            return result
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
