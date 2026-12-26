# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Tree verification state shared by the hybrid attention metadata builders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.worker.v2.spec_decode.tree.commit import AscendKeyValueCommit, AscendMambaCommit
from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
    GDNTreeStep,
    SharedGDNTreeMetadata,
    tree_state_slot_count,
)

if TYPE_CHECKING:
    from vllm_ascend.attention.tree_attention.gdn_tree import AscendGdnTreeHostMetadataBuilder
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendSpecTreeInputs
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState as _TreeVerifyBase
else:
    _TreeVerifyBase = object


def _pad_batch_rows(table: torch.Tensor, num_reqs: int) -> torch.Tensor:
    """Extend a per-request draft-tree table to the padded batch size.

    The runner builds the tree tables for the requests it verified, while the
    attention metadata carries the padded batch and the builder selects table
    rows by batch row (FULL cudagraph replay). Zero is the neutral filler: a
    padded row reads as a linear row (``tree_num_nodes == 0``) and owns no
    verified token, so its entries never become a node of a draft tree.
    """
    if table.shape[0] >= num_reqs:
        return table[:num_reqs]
    filler = table.new_zeros((num_reqs - table.shape[0], *table.shape[1:]))
    return torch.cat((table, filler), dim=0)


def _tree_decode_rows(
    input_batch: AscendInputBatch, is_prefilling: np.ndarray, num_reqs: int, tree_slots: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return GDN draft counts for the padded batch and FA3 verification flags for real rows."""
    real = input_batch.num_reqs
    counts = np.full(num_reqs, -1, dtype=np.int32)
    scheduled = input_batch.num_scheduled_tokens[:real]
    drafts = input_batch.num_draft_tokens_per_req
    if drafts is None:
        # The scheduler omits the draft array when the entire batch has no drafts.
        drafts = np.zeros(real, dtype=np.int32)
    else:
        drafts = drafts[:real]
    # A root-only decode still resumes the accepted GDN page and convolution
    # history. Only rows with actual children need a tree attention mask.
    decode = ~is_prefilling & (scheduled == drafts + 1) & (scheduled <= tree_slots)
    verify = decode & (drafts > 0)
    if input_batch.prefill_runs_as_decode_np is not None:
        # A one-token prompt extension can be dispatched as a decode. It has
        # no accepted branch to restore when it carries no placeholder drafts.
        decode &= verify | ~input_batch.prefill_runs_as_decode_np[:real]
    counts[:real] = np.where(decode, drafts, -1)
    if num_reqs > real > 0 and verify.all():
        padding_widths = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])[real:]
        if np.all(padding_widths == tree_slots):
            counts[real:] = tree_slots - 1
    return torch.from_numpy(counts), torch.from_numpy(verify)


@dataclass
class AscendTreeMambaHybridAttnMetadata(MambaHybridAttnMetadata):
    """Mamba metadata that also carries the draft-tree layout.

    ``AscendGDNAttentionMetadataBuilder`` needs the tree parent ids to point each
    node's recurrent state init at its parent's slot; every other builder ignores
    them.
    """

    tree_parents: torch.Tensor | None = None
    tree_num_nodes: torch.Tensor | None = None
    # Previous step's accepted nodes and sampled count; the short conv
    # rebuilds its history from the sampler-accepted node.  None keeps the
    # history the previous op left behind.

    tree_prev_path: torch.Tensor | None = None
    tree_prev_num_sampled: torch.Tensor | None = None
    tree_verify_mask_cpu: torch.Tensor | None = None
    shared_gdn_tree: SharedGDNTreeMetadata | None = None
    tree_step: GDNTreeStep = field(default_factory=GDNTreeStep)

    def get_extra_common_attn_kwargs(self, kv_cache_group_id: int, num_reqs: int) -> dict[str, Any]:
        kwargs = super().get_extra_common_attn_kwargs(kv_cache_group_id, num_reqs)
        if self.tree_verify_mask_cpu is not None:
            kwargs["spec_tree_parents"] = self.tree_parents
            kwargs["tree_verify_mask_cpu"] = self.tree_verify_mask_cpu[:num_reqs]
        return kwargs

    def get_extra_attn_kwargs(
        self,
        attn_metadata_builder: Any,
        num_reqs: int,
    ) -> dict[str, Any]:
        kwargs = super().get_extra_attn_kwargs(attn_metadata_builder, num_reqs)
        if not kwargs:
            return kwargs
        # Lazy import to avoid a model-state <-> attention-builder cycle.
        from vllm_ascend.attention.tree_attention.gdn_tree import AscendGdnTreeMetadataBuilder

        if not isinstance(attn_metadata_builder, AscendGdnTreeMetadataBuilder):
            return kwargs
        if self.shared_gdn_tree is None:
            kwargs["tree_step"] = self.tree_step
        if self.tree_parents is None:
            return kwargs
        # Tables cover the padded batch a FULL graph replays with; padded
        # rows read as linear rows and are never used as tree nodes.
        kwargs["tree_parents"] = _pad_batch_rows(self.tree_parents, num_reqs)
        if self.tree_num_nodes is not None:
            kwargs["tree_num_nodes"] = _pad_batch_rows(self.tree_num_nodes, num_reqs)
        if self.tree_prev_path is not None and self.tree_prev_num_sampled is not None:
            kwargs["prev_path_node_ids"] = self.tree_prev_path[:num_reqs]
            kwargs["prev_num_sampled"] = self.tree_prev_num_sampled[:num_reqs]
        tree = self.shared_gdn_tree
        if (
            tree is not None
            and attn_metadata_builder.spec_tree_slots == tree.slots
            and attn_metadata_builder.spec_conv_width == tree.conv_width
        ):
            kwargs["shared_gdn_tree"] = tree
        return kwargs


class AscendTreeState:
    """Hold request history and graph buffers across verification steps."""

    def __init__(self, config, cursor: torch.Tensor):
        slots = tree_state_slot_count(config)
        assert slots is not None
        self.vllm_config = config
        self._tree_slots = slots
        self.mamba = AscendMambaCommit(cursor, max(slots - 1, config.num_speculative_tokens))
        self.kv: AscendKeyValueCommit | None = None
        self.graph_mode = CUDAGraphMode.NONE
        self._gdn_tree_graph_groups: (
            tuple[list[list[AttentionGroup]], bool, dict[int, AscendGdnTreeHostMetadataBuilder]] | None
        ) = None
        self._gdn_tree_graph_pools: dict = {}

    def _select_gdn_tree_graph_inputs(
        self, attn_groups: list[list[AttentionGroup]], full_row: bool, tree_slots: int
    ) -> dict[int, AscendGdnTreeHostMetadataBuilder]:
        previous = self._gdn_tree_graph_groups
        if previous is not None and previous[0] is attn_groups and previous[1] == full_row:
            return previous[2]
        from vllm_ascend.attention.tree_attention.gdn_tree import AscendGdnTreeHostMetadataBuilder

        refresh_builders = {}
        for index, groups in enumerate(attn_groups):
            for group in groups:
                builder = group.get_metadata_builder(0)
                if isinstance(builder, AscendGdnTreeHostMetadataBuilder):
                    use_full_tree_inputs = full_row and builder.spec_tree_slots == tree_slots
                    builder.select_full_tree_inputs(use_full_tree_inputs, self._gdn_tree_graph_pools)
                    if use_full_tree_inputs and len(groups) == 1:
                        refresh_builders[index] = builder
        self._gdn_tree_graph_groups = (attn_groups, full_row, refresh_builders)
        return refresh_builders

    def prepare_step(
        self, input_batch, cudagraph_mode, attn_groups, for_capture, is_prefilling, num_accepted_tokens, max_query_len
    ):
        """Share request order, history and uniform GDN topology across cache groups."""
        num_reqs = is_prefilling.numel()
        num_tokens = (
            input_batch.num_tokens_after_padding if cudagraph_mode == CUDAGraphMode.FULL else input_batch.num_tokens
        )
        if not input_batch.is_dummy:
            self.graph_mode = cudagraph_mode
            self.mamba.committed = None
        tree_slots = self._tree_slots
        refresh_builders = None
        if (
            self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and self.vllm_config.scheduler_config.max_num_seqs == 1
            and not self.vllm_config.scheduler_config.async_scheduling
        ):
            full_row = (
                (for_capture or cudagraph_mode == CUDAGraphMode.FULL)
                and input_batch.num_reqs_after_padding == 1
                and input_batch.num_tokens_after_padding == tree_slots
                and (input_batch.num_reqs == 0 or (input_batch.num_reqs == 1 and input_batch.num_tokens == tree_slots))
            )
            refresh_builders = self._select_gdn_tree_graph_inputs(attn_groups, full_row, tree_slots)
        is_prefilling_np = is_prefilling[: input_batch.num_reqs].numpy()
        num_decode_draft_tokens_cpu = tree_verify_mask_cpu = None
        if not for_capture and input_batch.spec_tree_parents is not None:
            num_decode_draft_tokens_cpu, tree_verify_mask_cpu = _tree_decode_rows(
                input_batch, is_prefilling_np, num_reqs, tree_slots
            )

        path_buffer, num_sampled_buffer = self.mamba.prev_path, self.mamba.prev_sampled
        tree_prev_path = path_buffer.new_zeros((num_reqs, path_buffer.shape[1]))
        tree_prev_path[: input_batch.num_reqs] = path_buffer[input_batch.idx_mapping]
        tree_prev_num_sampled = num_sampled_buffer.new_zeros((num_reqs,))
        tree_prev_num_sampled[: input_batch.num_reqs] = num_sampled_buffer[input_batch.idx_mapping]

        model_specific_metadata = AscendTreeMambaHybridAttnMetadata(
            is_prefilling=is_prefilling,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            tree_verify_mask_cpu=tree_verify_mask_cpu,
            tree_parents=input_batch.spec_tree_parents,
            tree_num_nodes=input_batch.spec_tree_num_nodes,
            tree_prev_path=tree_prev_path,
            tree_prev_num_sampled=tree_prev_num_sampled,
            tree_step=GDNTreeStep(
                depths=_pad_batch_rows(input_batch.spec_tree_depths, num_reqs)
                if input_batch.spec_tree_depths is not None
                else None
            ),
        )
        # Uniform real-only FULL batches already have token-major Tree rows.
        # Keep mixed, truncated and padded batches on the generic metadata path.
        if (
            not for_capture
            and not input_batch.is_dummy
            and cudagraph_mode == CUDAGraphMode.FULL
            and input_batch.num_reqs == num_reqs > 0
            and (num_reqs == 1 or not self.vllm_config.scheduler_config.async_scheduling)
            and input_batch.num_tokens == num_tokens == num_reqs * tree_slots
            and num_decode_draft_tokens_cpu is not None
            and (num_decode_draft_tokens_cpu.numpy() == tree_slots - 1).all()
            and not is_prefilling_np.any()
            and input_batch.query_start_loc_np.shape == (num_reqs + 1,)
            and input_batch.query_start_loc_np[0] == 0
            and (np.diff(input_batch.query_start_loc_np) == tree_slots).all()
        ):
            req_ids = input_batch.req_ids
            req_key = req_ids[0] if num_reqs == 1 else tuple(req_ids[:num_reqs])
            self._prepare_shared_gdn_tree(model_specific_metadata, attn_groups, req_key)
        # Validate the shared row once. Only groups with a warm descriptor for
        # this same request can bypass common metadata construction below.
        tree = model_specific_metadata.shared_gdn_tree
        refresh_group = None
        if (
            refresh_builders
            and tree is not None
            and tree.request_id is not None
            and num_tokens == max_query_len == tree.slots
            and input_batch.query_start_loc_np.shape == (2,)
            and tuple(input_batch.query_start_loc_np) == (0, tree.slots)
            and num_accepted_tokens is not None
            and num_accepted_tokens.shape == (1,)
        ):
            row_seq_lens = input_batch.seq_lens[:num_reqs]

            def refresh_group(index, block_table):
                builder = refresh_builders.get(index)
                if builder is not None:
                    return builder.try_refresh_tree_group(block_table, row_seq_lens, tree, num_accepted_tokens)
                return None

        return model_specific_metadata, refresh_group

    def _prepare_shared_gdn_tree(
        self,
        metadata: AscendTreeMambaHybridAttnMetadata,
        attn_groups,
        request_id: str | tuple[str, ...],
    ) -> None:
        """Create the shared draft-tree geometry before the layer loop.

        Enqueue the topology work before building the leading FIA groups so
        the device can run it while the host builds attention metadata.
        """
        if (
            metadata.tree_parents is None
            or metadata.tree_num_nodes is None
            or metadata.tree_step.depths is None
            or metadata.tree_prev_path is None
            or metadata.tree_prev_num_sampled is None
            or metadata.num_accepted_tokens is None
        ):
            return
        # Lazy imports to keep the model-state <-> attention-builder cycle
        # out of the module level (same reason as get_extra_attn_kwargs).
        from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionMetadataBuilder

        conv_width = None
        for cache_group in attn_groups:
            for attn_group in cache_group:
                builder = attn_group.get_metadata_builder(0)
                if (
                    isinstance(builder, AscendGDNAttentionMetadataBuilder)
                    and builder.spec_tree_slots == metadata.tree_parents.shape[1] + 1
                    and builder.spec_conv_width is not None
                ):
                    conv_width = builder.spec_conv_width
                    break
            if conv_width is not None:
                break
        if conv_width is None:
            return
        metadata.shared_gdn_tree = SharedGDNTreeMetadata.create(
            metadata.tree_parents,
            metadata.tree_num_nodes,
            metadata.tree_step.depths,
            metadata.num_accepted_tokens,
            metadata.tree_prev_path,
            metadata.tree_prev_num_sampled,
            conv_width,
            request_id=request_id,
            use_fused_topology=not self.vllm_config.scheduler_config.async_scheduling,
        )


class AscendTreeVerifyMixin(_TreeVerifyBase):
    """Add tree verification at the hybrid model state's metadata and sampling boundaries."""

    spec_tree: AscendSpecTreeInputs | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tree_state = AscendTreeState(self.vllm_config, self.num_accepted_tokens_gpu)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self.tree_state.mamba.reset(req_index)

    def record_tree_step(self, input_batch: AscendInputBatch, *args):
        # Older runners reach the metadata builder after mapping the linear KV
        # slots. Newer runners may already have applied the topology themselves.
        if self.spec_tree is not None and input_batch.spec_tree_parents is None:
            self.spec_tree.apply(input_batch, input_batch.is_dummy)
        return self.tree_state.prepare_step(input_batch, *args)

    def commit_tree_step(self, input_batch: AscendInputBatch, num_sampled: torch.Tensor) -> None:
        tree = self.tree_state
        if input_batch.spec_tree_path is None:
            return
        assert tree.kv is not None
        tree.kv.commit(input_batch, num_sampled, tree.graph_mode, tree.mamba)
        # The sampler can overwrite its path scratch on the next call.
        input_batch.spec_tree_path = None
        input_batch.spec_tree_hidden_states = ()

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        if not self.tree_state.mamba.postprocess(idx_mapping):
            super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
