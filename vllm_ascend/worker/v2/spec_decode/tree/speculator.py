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
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.utils import DraftTokensHandler

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout
from vllm_ascend.attention.tree_attention.common_tree import TreeShape

if TYPE_CHECKING:
    from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
    from vllm_ascend.worker.v2.states import AscendRequestState

logger = init_logger("vllm." + __name__)


class AscendDFlash2TreeSpeculator(AscendDFlashSpeculator):
    """Run one DFlash2 draft forward and publish a MegaTree proposal."""

    _speculator_name = "DFlash2Tree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if self.use_local_argmax_reduction:
            raise ValueError("MegaTree requires use_local_argmax_reduction=False")

        tree_cfg = get_ascend_config().tree_spec_config
        assert tree_cfg is not None
        self.budget = tree_cfg.budget
        self.candidate_size = tree_cfg.candidate_size
        self.tree_shape = TreeShape(self.num_speculative_steps, self.budget)
        self.tree_graph_stats = TreeGraphStats()
        self.tree_builder: DFlash2MegaTreeBuilder
        # Persistent so FULL replay can update hidden without re-entering Python.
        self._draft_hidden_buf = torch.empty(
            self.max_num_reqs * self.num_query_per_req,
            self.hidden_size,
            dtype=self.dtype,
            device=device,
        )
        # The draft forward still projects every depth. Its published tokens
        # have exactly B columns, including when B is smaller than that depth.
        if self.budget != self.draft_tokens.shape[1]:
            self.draft_tokens = torch.zeros(
                self.max_num_reqs,
                self.budget,
                dtype=self.draft_tokens.dtype,
                device=device,
            )
        self.tree_parents = torch.full(
            (self.max_num_reqs, self.budget),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.tree_depths = torch.zeros(
            (self.max_num_reqs, self.budget),
            dtype=torch.int32,
            device=device,
        )
        self.tree_num_nodes = torch.zeros(
            self.max_num_reqs,
            dtype=torch.int32,
            device=device,
        )
        self.tree_visibility = torch.zeros(
            (self.max_num_reqs, self.budget, self.budget),
            dtype=torch.bool,
            device=device,
        )
        self.tree_first_child = torch.full(
            (self.max_num_reqs, self.budget + 1),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.tree_next_sibling = torch.full(
            (self.max_num_reqs, self.budget + 1),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.tree = self._view_tree_layout(self.max_num_reqs)
        logger.info(
            "MegaTree enabled: depth=%d candidates=%d budget=%d",
            self.num_speculative_steps,
            self.candidate_size,
            self.budget,
        )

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
        self.supports_decode_metadata_update = False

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
        if num_speculative_tokens not in (None, 0, self.num_speculative_steps):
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
            return tokens
        # The draft graph replays forward + tree build as one graph; the
        # eager path builds inside _generate_draft. The tree rows are ready
        # either way; slice the actual request count into the layout.
        if not dummy_run:
            self.tree_graph_stats.record_lookup("draft", self._draft_graph_used)
            if self._draft_graph_used:
                self.tree_graph_stats.record_replay("draft")
            self.tree = self._view_tree_layout(input_batch.num_reqs)
            return self.tree.tokens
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
        # FA3 reprovisions the graph's scheduler tiling from the lengths
        # that prepare_dflash_inputs wrote into the persistent draft buffers.
        for groups in self.attn_groups:
            for group in groups:
                if group.supports_draft_decode_metadata_update:
                    group.get_metadata_builder().update_draft_decode_metadata()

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
        num_sample = num_reqs * self.num_speculative_steps
        hidden = self._draft_hidden_buf[self.sample_indices[:num_sample]]
        candidate_ids, logits = self.model.compute_candidates(hidden, top_k=self.candidate_size)
        lattice_shape = (num_reqs, self.num_speculative_steps, self.candidate_size)
        query_ids = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req]
        root_token_ids = query_ids.view(num_reqs, self.num_query_per_req)[:, 0]
        self.tree = self.tree_builder.build(
            candidate_ids.view(lattice_shape),
            logits.view(lattice_shape),
            hidden.view(num_reqs, self.num_speculative_steps, -1),
            root_token_ids,
            self._view_tree_layout(num_reqs),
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

    def _view_tree_layout(self, num_reqs: int) -> TreeLayout:
        """Views into persistent buffers."""
        budget = self.budget
        return TreeLayout(
            tokens=self.draft_tokens[:num_reqs, :budget],
            depths=self.tree_depths[:num_reqs, :budget],
            parents=self.tree_parents[:num_reqs, :budget],
            num_nodes=self.tree_num_nodes[:num_reqs],
            visibility=self.tree_visibility[:num_reqs, :budget, :budget],
            first_child=self.tree_first_child[:num_reqs, : budget + 1],
            next_sibling=self.tree_next_sibling[:num_reqs, : budget + 1],
        )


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
        out: TreeLayout,
    ) -> TreeLayout:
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

    def __init__(self, device: torch.device, req_states: "AscendRequestState") -> None:
        super().__init__(device)
        self.req_states = req_states

    def set_draft_tokens(self, input_batch: InputBatch, draft_tokens: torch.Tensor) -> None:
        if draft_tokens.shape[1] == 0:
            # Preserve the upstream skip_drafts contract instead of publishing
            # the previous tree's selected nodes at the output-length boundary.
            super().set_draft_tokens(input_batch, draft_tokens)
            return
        # MRV2 passes only K columns after #57053. The completed tree proposal
        # is already in request state, where storage retains its B-column width.
        tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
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


# ---- merged from gdn_ssm_speculator.py ----


class AscendGdnSsmTreeSpeculator(AscendDFlash2TreeSpeculator):
    """Explicit GDN/SSM tree interface backed by the existing tree host.

    Enabling ``use_replayssm`` with ``tree_spec_config`` selects this class,
    whose verification step composes GDN states from per-node replay records
    instead of materializing per-node state pages.  The target-side GDN
    metadata and Triton recurrent operator are owned by the Mamba hybrid
    model state and are not duplicated here.
    """

    _speculator_name = "DFlashGdnSsmTree"
    gdn_ssm_tree_enabled = True

    def __init__(self, vllm_config: VllmConfig, device):
        super().__init__(vllm_config, device)
        self.gdn_ssm_tree_interface = "gdn_ssm_tree_v1"

    def get_gdn_ssm_tree_interface(self) -> str:
        """Return the stable interface name for diagnostics and profiling."""
        return self.gdn_ssm_tree_interface

    def get_gdn_ssm_tree_capabilities(self) -> dict[str, Any]:
        """Describe the target-side path without changing the base tree API."""
        return {
            "interface": self.gdn_ssm_tree_interface,
            "tree_host": type(self).__mro__[1].__name__,
            "gdn_metadata": "SharedGDNTreeMetadata",
            "state_rollback": "tree_verify_plan",
            "recurrent_kernel": "gdn_tree_op_or_triton_fallback",
            "budget": int(getattr(self, "budget", 0)),
            "topk": int(getattr(self, "topk", 0)),
        }
