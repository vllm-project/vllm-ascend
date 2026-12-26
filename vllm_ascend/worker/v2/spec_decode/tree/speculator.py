# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.logger import logger
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

from vllm_ascend.attention.tree_attention.common_tree import TreeShape, get_tree_spec_config
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeProposal

if TYPE_CHECKING:
    from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM


class AscendDFlash2TreeSpeculator(AscendDFlashSpeculator):
    """Run one DFlash2 draft forward and publish a MegaTree proposal."""

    _speculator_name = "DFlash2Tree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device, request_draft_tokens: torch.Tensor):
        super().__init__(vllm_config, device)
        if self.use_local_argmax_reduction:
            raise ValueError("MegaTree requires use_local_argmax_reduction=False")

        tree_cfg = get_tree_spec_config(vllm_config)
        assert tree_cfg is not None
        self.tree_shape = TreeShape(self.num_speculative_steps, tree_cfg.budget)
        self.candidate_size = tree_cfg.candidate_size
        budget = self.tree_shape.draft_node_budget
        self.tree_graph_stats = TreeGraphStats()
        self.tree_builder: DFlash2MegaTreeBuilder
        # Persistent so FULL replay can update hidden without re-entering Python.
        self._draft_hidden_buf = torch.empty(
            self.max_num_reqs * self.tree_shape.draft_query_width,
            self.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # The draft workspace is in batch order. Request slots must survive
        # the next graph replay, which overwrites that workspace.
        if self.draft_tokens.shape[1] != budget:
            self.draft_tokens = self.draft_tokens.new_zeros((self.max_num_reqs, budget))
        self.tree = TreeProposal.for_tokens(self.draft_tokens)
        self.spec_tree_parents = torch.full_like(request_draft_tokens, -1, dtype=torch.int32)
        self.spec_tree_num_nodes = request_draft_tokens.new_zeros((request_draft_tokens.shape[0],), dtype=torch.int32)
        logger.info(
            "MegaTree enabled: depth=%d candidates=%d budget=%d",
            self.tree_shape.draft_depth,
            self.candidate_size,
            budget,
        )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self.spec_tree_parents[req_index].fill_(-1)
        self.spec_tree_num_nodes[req_index] = 0

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        # The fixed-width draft is captured directly. Keep the native model
        # loader and sharing hooks while avoiding a separate RoPE trace.
        config = self.vllm_config
        self.vllm_config = copy.copy(config)
        self.vllm_config.compilation_config = copy.copy(config.compilation_config)
        self.vllm_config.compilation_config.mode = CompilationMode.NONE
        try:
            return super().load_draft_model(target_model, target_attn_layer_names)
        finally:
            self.vllm_config = config

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        self.tree_builder = DFlash2MegaTreeBuilder(self.model)

    def set_attn(
        self,
        model_state: Any,
        kv_cache_config: Any,
        block_tables: Any,
        target_input_buffers: Any,
        target_attn_groups: Any,
        kernel_block_sizes: list[int] | None = None,
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes=kernel_block_sizes,
        )
        self._target_model_state = model_state
        # DFlash.propose builds the active graph's FA3 tiling once after context preparation.
        self.supports_decode_metadata_update = False

    def commit_spec_tree(self, input_batch, num_sampled: torch.Tensor) -> None:
        """Publish accepted target state before the next proposal reads it."""
        if input_batch.spec_tree_path is not None:
            self._target_model_state.commit_tree_step(input_batch, num_sampled)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        if num_speculative_tokens not in (None, 0, self.tree_shape.draft_depth):
            raise ValueError(
                "Tree speculation requires a fixed draft depth; dynamic speculative token counts are not supported."
            )
        self._draft_graph_used = False
        tokens = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        if num_speculative_tokens == 0:
            # Upstream skips proposals when the remaining output budget needs
            # no drafts. Its context-only pass still updates the drafter KV.
            if not dummy_run:
                self.spec_tree_num_nodes[input_batch.idx_mapping] = 0
            return tokens
        # The draft graph replays forward + tree build as one graph; the
        # eager path builds inside _generate_draft. The tree rows are ready
        # either way; slice the actual request count into the layout.
        if not dummy_run:
            self.tree_graph_stats.record_lookup("draft", self._draft_graph_used)
            if self._draft_graph_used:
                self.tree_graph_stats.record_replay("draft")
            proposal = self.tree[: input_batch.num_reqs]
            # The base runner publishes the returned tokens through req_states.draft_tokens.
            self.spec_tree_parents[input_batch.idx_mapping] = proposal.parents
            self.spec_tree_num_nodes[input_batch.idx_mapping] = proposal.num_nodes
            return proposal.tokens
        return tokens

    def _prepare_graph_replay(
        self,
        input_batch,
        num_graph_reqs,
        last_hidden_states,
        aux_hidden_states,
        num_rejected,
        dummy_run,
    ) -> None:
        self._draft_graph_used = True
        self._store_hidden_states(input_batch.num_tokens, last_hidden_states, aux_hidden_states)
        self.prepare_context_anchor(input_batch.num_reqs, input_batch.query_start_loc, num_rejected)
        self._precompute_context_kv(0, input_batch.num_tokens, dummy_run)

    def capture(self) -> None:
        logger.info("Capturing model for %s speculator...", self._speculator_name)
        self.sample_indices.zero_()
        self.sample_pos.zero_()
        self.sample_idx_mapping.fill_(-1)
        existing_draft_graphs = set(self.query_cudagraph_manager.graphs)
        self.query_cudagraph_manager.capture(
            self._generate_draft,
            self.input_buffers,
            self.block_tables,
            self.attn_groups,
            self.kv_cache_config,
            self.max_model_len,
            causal=self._group_causal,
            # Tree stages context eagerly in _prepare_graph_replay; the draft
            # graph captures the query forward plus the fused tree build.
            prepare_forward=lambda num_reqs, attn_metadata: None,
            progress_bar_desc=f"Capturing {self._speculator_name.lower()} CUDA graphs",
        )
        for _ in self.query_cudagraph_manager.graphs.keys() - existing_draft_graphs:
            self.tree_graph_stats.record_capture("draft")
        self.tree_graph_stats.set_workspace_bytes(
            "draft", "hidden", self.tree_graph_stats.tensor_bytes((self._draft_hidden_buf,))
        )

    def _build_tree_from_draft_hidden_states(self, num_reqs: int) -> None:
        """Project the DFlash2 candidate lattice and build the next tree."""
        depth = self.tree_shape.draft_depth
        num_sample = num_reqs * depth
        hidden = self._draft_hidden_buf[self.sample_indices[:num_sample]]
        candidate_ids, logits = self.model.compute_candidates(hidden, top_k=self.candidate_size)
        lattice_shape = (num_reqs, depth, self.candidate_size)
        query_ids = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req]
        root_token_ids = query_ids.view(num_reqs, self.num_query_per_req)[:, 0]
        self.tree_builder.build(
            candidate_ids.view(lattice_shape),
            logits.view(lattice_shape),
            hidden.view(num_reqs, depth, -1),
            root_token_ids,
            self.tree[:num_reqs],
        )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        """Draft forward plus tree build, captured as one FULL graph.

        The captured graph builds the tree on its padded request count; the
        build is per-request independent, so rows past the batch are inert
        and propose slices the actual count into the layout.
        """
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        self._draft_hidden_buf[:num_tokens_padded].copy_(hidden)
        self._build_tree_from_draft_hidden_states(num_reqs)


class DFlash2MegaTreeBuilder:
    """Project the DFlash2 hidden states and construct a tree on device."""

    def __init__(self, model: "DFlash2Qwen3ForCausalLM") -> None:
        selector = model.model.candidate_selector
        self.predecessor_codebook = selector.predecessor_codebook
        self.successor_codebook = selector.successor_codebook
        self.hidden_projection = selector.hidden_projection
        for book in (self.predecessor_codebook, self.successor_codebook):
            if (
                book.device.type != "npu"
                or book.ndim != 2
                or book.shape[-1] != 256
                or book.dtype != torch.bfloat16
                or not book.is_contiguous()
            ):
                raise ValueError("MegaTree requires contiguous rank-256 BF16 codebooks on Ascend")

    def build(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        draft_hidden: torch.Tensor,
        root_token_ids: torch.Tensor,
        out: TreeProposal,
    ) -> TreeProposal:
        from vllm_ascend.ops.triton.spec_decode.tree.mega_tree import build_dflash2_tree

        # Ascend's unquantized GEMM expects a matrix during graph capture.
        projected = self.hidden_projection(draft_hidden.flatten(0, 1)).view(*draft_hidden.shape[:-1], -1)
        return build_dflash2_tree(
            candidate_ids.contiguous(),
            unary_logits.contiguous(),
            projected.contiguous(),
            root_token_ids.contiguous(),
            self.predecessor_codebook,
            self.successor_codebook,
            out,
        )


class TreeDraftTokensHandler(DraftTokensHandler):
    """Publish the full tree budget from device request state."""

    def __init__(self, device: torch.device, draft_tokens: torch.Tensor) -> None:
        super().__init__(device)
        self.draft_tokens = draft_tokens

    def set_draft_tokens(self, input_batch: InputBatch, draft_tokens: torch.Tensor) -> None:
        if draft_tokens.shape[1] == 0:
            # Preserve the upstream skip_drafts contract instead of publishing
            # the previous tree's selected nodes at the output-length boundary.
            super().set_draft_tokens(input_batch, draft_tokens)
            return
        # MRV2 passes only K columns after #57053. The completed tree proposal
        # is already in request state, where storage retains its B-column width.
        tokens = self.draft_tokens[input_batch.idx_mapping]
        super().set_draft_tokens(input_batch, tokens)


@dataclass
class _GraphPhaseStats:
    captures: int = 0
    replays: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    workspaces: dict[Hashable, int] = field(default_factory=dict)


class TreeGraphStats:
    """One runner-owned counter set, updated only outside graph execution.

    Callers use a fixed phase name and one workspace key per retained gear.
    No per-step samples or tensor values are retained. Workspace bytes describe
    explicitly owned tensor storage, not allocator peaks or graph-pool usage.
    Capture/replay counts record successful submissions, not synchronized
    device completions. Performance timing belongs to an external profiler.
    """

    def __init__(self) -> None:
        self._phases: dict[str, _GraphPhaseStats] = defaultdict(_GraphPhaseStats)

    def record_lookup(self, phase: str, hit: bool) -> None:
        stats = self._phases[phase]
        if hit:
            stats.cache_hits += 1
        else:
            stats.cache_misses += 1

    def record_capture(self, phase: str) -> None:
        self._phases[phase].captures += 1

    def record_replay(self, phase: str) -> None:
        self._phases[phase].replays += 1

    def set_workspace_bytes(self, phase: str, key: Hashable, nbytes: int) -> None:
        """Replace one gear's retained-storage accounting using host metadata."""
        if nbytes < 0:
            raise ValueError("Workspace size cannot be negative")
        self._phases[phase].workspaces[key] = nbytes

    @staticmethod
    def tensor_bytes(tensors: "Iterable[torch.Tensor]") -> int:
        """Count allocated storage once for explicitly provided tensor aliases."""
        storage_bytes = {}
        for tensor in tensors:
            storage = tensor.untyped_storage()
            key = (str(tensor.device), storage.data_ptr())
            storage_bytes[key] = storage.nbytes()
        return sum(storage_bytes.values())

    def snapshot(self) -> dict[str, dict[str, int]]:
        """Return host counters and aggregate retained bytes, without graph keys."""
        result = {}
        for phase, stats in self._phases.items():
            result[phase] = {
                "captures": stats.captures,
                "replays": stats.replays,
                "cache_hits": stats.cache_hits,
                "cache_misses": stats.cache_misses,
                "workspace_gears": len(stats.workspaces),
                "workspace_bytes": sum(stats.workspaces.values()),
            }
        return result
