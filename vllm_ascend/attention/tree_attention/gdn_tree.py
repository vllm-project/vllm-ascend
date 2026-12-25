# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tree-specific GDN state, convolution and verification.

The common GDN forward owns batch splitting, gating, prefill and output merging.
Only tree rows receive GdnTreeSpecDecodeMetadata. The tree builders retain
the per-group graph buffers and refresh them for each new topology.
"""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM, l2norm_fwd
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionMetadataBuilder,
    AscendGDNFusedAttentionBackend,
    AscendGDNHostMetadataBuilder,
    GDNSpecDecodeMetadata,
    _build_actual_seq_lengths,
)
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    TreeRecoverPool,
    TreeRecoverWorkspace,
    _tree_visit_order_kernel,
    tree_recoverssm_verify,
    tree_snapshot_branches,
)
from vllm_ascend.utils import get_mamba_cache_mode
from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
    GDNTreeStep,
    TreeRecoverBuffers,
    TreeRecoverTables,
)

if TYPE_CHECKING:
    from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
        SharedGDNTreeMetadata,
        TreeVerifyPlan,
        TreeVerifyPlanBuffers,
    )

    _GraphInputLayout = tuple[torch.Tensor, torch.Tensor, torch.Tensor, TreeVerifyPlanBuffers]


def _get_shared_spec_setup(
    query_start_loc_cpu: torch.Tensor,
    num_decode_draft_tokens_cpu: torch.Tensor,
    num_reqs: int,
    step: GDNTreeStep | None = None,
) -> dict:
    """All groups with the same padded batch share one CPU split per step."""
    if step is not None and num_reqs in step.spec_setups:
        return step.spec_setups[num_reqs]
    qsl_np = query_start_loc_cpu.numpy()
    draft_np = num_decode_draft_tokens_cpu.numpy()
    # Zero denotes a root-only decode that resumes the previous accepted node,
    # including when every request is at its last available token.
    mask_np = draft_np >= 0
    num_spec_decodes = int(mask_np.sum())
    query_lens_np = np.diff(qsl_np)
    non_spec_lens_np = query_lens_np[~mask_np]
    setup = {
        "mask_np": mask_np,
        "num_spec_decodes": num_spec_decodes,
        "num_zero_len": int((non_spec_lens_np == 0).sum()),
        "spec_indices_np": np.nonzero(mask_np)[0].astype(np.int64) if num_spec_decodes else None,
        "non_spec_indices_np": np.nonzero(~mask_np)[0].astype(np.int64) if num_spec_decodes else None,
    }
    if step is not None:
        step.spec_setups[num_reqs] = setup
    return setup


def _tree_conv_width(kv_cache_spec: AttentionSpec, mamba_type, state_columns: int) -> int | None:
    """Short-conv kernel width of a GDN state spec (``None`` when not GDN).

    ``state_columns`` is the number of speculative state columns the conv-state
    shape carries: ``num_speculative_tokens`` while the spec still has the
    linear-chain layout, ``slots`` once ``attn_utils`` widened it to the
    draft-tree width.
    """
    shapes = getattr(kv_cache_spec, "shapes", None)
    if not shapes:
        return None
    # Lazy import: the tree spec-decode package imports this module.
    from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import tree_conv_width

    return tree_conv_width(mamba_type, tuple(shapes[0]), state_columns)


def _pack_tree_rows_to_tokens(
    table: torch.Tensor,
    row_widths: torch.Tensor,
    slots: int,
) -> torch.Tensor:
    """Pack a ``[rows, slots]`` tree table into token-major order.

    The recurrent kernel reads ``ssm_state_indices`` and ``init_state_indices``
    by global token offset (``ssmStateIndicesGm_.GetValue(seq_i)`` in
    ``csrc/attention/recurrent_gated_delta_rule``), while the tree tables are
    indexed as ``[row, node]``. Every row normally verifies the full
    ``1 + budget = slots`` tokens, but the scheduler truncates the draft of a
    request near ``max_model_len`` and the tree search can run out of candidates,
    so the rows have to be laid out back to back: token ``p`` of the step takes
    node ``p - start(row)`` of its row. The result keeps the ``[rows, slots]``
    shape because the op receives ``reshape(-1)``, and only the slots past the
    packed tokens hold ``NULL_BLOCK_ID`` -- the kernel never reaches them.
    """
    rows = table.shape[0]
    widths = row_widths.to(device=table.device, dtype=torch.long).reshape(-1)
    if widths.numel() != rows:
        raise ValueError(f"got {widths.numel()} row widths for {rows} tree rows.")
    starts = torch.cumsum(widths, dim=0) - widths
    ends = starts + widths
    positions = torch.arange(rows * slots, device=table.device)
    token_rows = (positions.unsqueeze(1) >= ends.unsqueeze(0)).sum(dim=1).clamp(max=rows - 1)
    token_cols = (positions - starts[token_rows]).clamp(max=slots - 1)
    packed = table.reshape(-1).index_select(0, token_rows * slots + token_cols)
    packed = packed.masked_fill(positions >= ends[-1], NULL_BLOCK_ID)
    return packed.view(rows, slots)


@dataclass
class GdnTreeSpecDecodeMetadata(GDNSpecDecodeMetadata):
    """Speculative rows whose recurrent states follow tree parents."""

    # Draft-tree only: per-token state page the recurrent kernel loads its
    # initial state from, see spec_decode/tree/state_rollback.py. ``None``
    # keeps the linear-chain behaviour of the kernel.
    init_state_indices: torch.Tensor | None = None
    # Draft-tree only: conv tap rows and committed-history source columns.
    conv_window_rows: torch.Tensor | None = None
    conv_prefix_src: torch.Tensor | None = None
    # Draft-tree only: indexed verification over fixed-width token rows.
    verify_plan: "TreeVerifyPlan | None" = None
    # Draft-tree only: opt-in RecoverSSM record-based verification.
    tree_recoverssm: bool = False
    # RecoverSSM: graph-stable per-step tree tables (pages, local parent
    # slots, accepted-cursor root pages, live rows) and the cumulative query
    # offsets consumed by the verify kernel.
    tree_state_pages: torch.Tensor | None = None
    tree_root_state_indices: torch.Tensor | None = None
    tree_parent_slots: torch.Tensor | None = None
    # RecoverSSM: parent-grouped slot visitation order for the verify scan.
    tree_visit_order: torch.Tensor | None = None
    # RecoverSSM: compact branch-point table (slot -> snapshot rank, -1 = none)
    # refreshed by the same visit-order launch; consumed by the verify
    # kernel's branch-snapshot jumps.
    tree_branch_index: torch.Tensor | None = None
    tree_query_start_loc: torch.Tensor | None = None
    tree_row_mask: torch.Tensor | None = None
    tree_recover_workspace: TreeRecoverWorkspace | None = None

    def convolve(self, layer: "AscendGatedDeltaNetAttention", qkv: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Use the ancestor window and committed prefix for each node."""
        from vllm_ascend.ops.triton.spec_decode.tree.tree_conv import tree_causal_conv1d_triton

        assert self.conv_window_rows is not None and self.conv_prefix_src is not None
        conv = self.spec_causal_conv1d
        return tree_causal_conv1d_triton(
            qkv,
            weights.transpose(0, 1),
            layer.kv_cache[0],
            conv.cache_indices,
            conv.query_start_loc,
            self.conv_window_rows[: qkv.shape[0]],
            self.conv_prefix_src,
            layer.conv1d.bias,
            layer.activation,
        )

    def verify(
        self,
        layer: "AscendGatedDeltaNetAttention",
        qkv: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state_indices: torch.Tensor,
        num_actual_tokens: int,
    ) -> torch.Tensor:
        """Prepare tree Q/K once and verify the speculative rows in packed token order."""
        # The common attention module imports this metadata type for dispatch.
        from vllm_ascend.attention.gdn import _flatten_recurrent_state_indices, _rearrange_decode_qkv

        state = layer.kv_cache[1]
        key_dim, value_dim = layer.key_dim // layer.tp_size, layer.value_dim // layer.tp_size
        normalized = qkv.dtype == torch.bfloat16 and qkv.device.type == "npu" and not USE_DEFAULT_FLA_NORM
        if normalized:
            from vllm_ascend.ops.triton.mamba.gdn_tree_qkv import prepare_tree_qkv

            query, key, value = prepare_tree_qkv(
                qkv, key_dim // layer.head_k_dim, value_dim // layer.head_v_dim, layer.head_k_dim, layer.head_v_dim
            )
        else:
            query, key, value = _rearrange_decode_qkv(
                qkv, key_dim, value_dim, layer.head_k_dim, layer.head_v_dim, allow_strided=False
            )

        scale = key.shape[-1] ** -0.5
        if self.tree_recoverssm:
            # Recovery records use the original Q/K when normalizing inside the kernel.
            workspace = self.tree_recover_workspace
            assert workspace is not None and self.tree_state_pages is not None
            rows = self.tree_state_pages.shape[0]
            return tree_recoverssm_verify(
                g,
                beta,
                query.squeeze(0),
                key.squeeze(0),
                value.squeeze(0),
                checkpoint_state=state,
                replay_cache=workspace.replays[layer.prefix][:rows],
                query_start_loc=self.tree_query_start_loc,
                root_state_indices=self.tree_root_state_indices,
                parent_slots=self.tree_parent_slots,
                visit_order=self.tree_visit_order,
                branch_index=self.tree_branch_index,
                snapshot_state=workspace.snapshots[:rows],
                chain_scratch=workspace.chain[:rows],
                scale=scale,
                use_qk_l2norm_in_kernel=not normalized,
            )
        if not normalized:
            query, key = l2norm_fwd(query), l2norm_fwd(key)
        if self.verify_plan is not None:
            return _verify_gdn_tree_indexed(
                query,
                key,
                value,
                g,
                beta,
                state,
                state_indices,
                scale=scale,
                plan=self.verify_plan,
                num_actual_tokens=num_actual_tokens,
            )

        from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton

        assert self.init_state_indices is not None and self.actual_seq_lengths is not None
        return npu_recurrent_gated_delta_rule_tree_triton(
            query=query.squeeze(0),
            key=key.squeeze(0),
            value=value.squeeze(0),
            state=state,
            g=g.squeeze(0),
            beta=beta.squeeze(0),
            scale=scale,
            actual_seq_lengths=self.actual_seq_lengths,
            ssm_state_indices=_flatten_recurrent_state_indices(
                state_indices,
                query.shape[1],
                self.spec_causal_conv1d.query_start_loc,
            ),
            init_state_indices=self.init_state_indices.reshape(-1),
        )


def _verify_gdn_tree_indexed(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
    plan: "TreeVerifyPlan",
    num_actual_tokens: int,
) -> torch.Tensor:
    """Verify a draft tree through one whole-tree indexed Triton call.

    The plan supplies node, parent-state and output mappings over fixed-width
    rows. Zero-length graph padding is skipped via ``actual_seq_lengths``.

    The kernel indexes packed q/k/v/g/beta and outputs directly, without
    materializing the padded grid.

    Args:
        query: ``[1, tokens, nk, dk]`` in the packed token order of the step (the
            same for ``key``), ``value`` ``[1, tokens, nv, dv]``, ``g``/``beta``
            ``[1, tokens, nv]``.
        state_indices: ``[rows, slots]`` packed ssm state table of this step,
            used to check that ``plan`` belongs to this step.
        num_actual_tokens: first scratch row in the output after the real tokens.

    Returns:
        ``[tokens, nv, dv]``, in the packed token order of ``query``.
    """
    from vllm_ascend.ops.gdn_tree_triton import npu_recurrent_gated_delta_rule_tree_triton

    if state_indices.shape[0] != plan.rows:
        raise RuntimeError(
            f"the indexed plan was built for {plan.rows} rows but this step has "
            f"{state_indices.shape[0]} speculative rows; the plan has to be "
            "rebuilt on every step."
        )
    tokens = query.shape[1]
    # The padding cells point past the layer's real tokens, so the
    # undefined output of a skipped row can never reach a verified token: the
    # plan is built with ``scratch_base == num_actual_tokens``, so this buffer
    # spans every row its ``out_indices`` names.
    out = torch.empty(
        (num_actual_tokens + plan.rows * plan.slots, *value.shape[2:]),
        dtype=value.dtype,
        device=value.device,
    )
    verify_out = npu_recurrent_gated_delta_rule_tree_triton(
        query=query.squeeze(0),
        key=key.squeeze(0),
        value=value.squeeze(0),
        g=g.squeeze(0),
        beta=beta.squeeze(0),
        state=ssm_state,
        scale=scale,
        actual_seq_lengths=plan.actual_seq_lengths,
        metadata_row_stride=plan.slots,
        ssm_state_indices=plan.state_indices,
        init_state_indices=plan.init_state_indices,
        token_indices=plan.token_indices,
        out_indices=plan.out_indices,
        out=out,
    )
    return verify_out[:tokens]


class AscendGdnTreeMetadataBuilder(AscendGDNAttentionMetadataBuilder):
    """Add tree verification inputs and persistent graph buffers to the common builder."""

    # The upstream builder initializes both before the tree buffers are resized.
    if TYPE_CHECKING:
        num_spec: int
        decode_cudagraph_max_bs: int

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Draft-tree state layout, filled in by _resize_spec_buffers_for_tree;
        # ``None`` means the linear MTP chain (default).
        self.spec_tree_slots: int | None = None
        self.spec_init_state_indices: torch.Tensor | None = None
        self.spec_conv_width: int | None = None
        self.spec_conv_window_rows: torch.Tensor | None = None
        self.spec_conv_prefix_src: torch.Tensor | None = None
        # Stable tensors for the indexed Tree verifier under FULL replay.
        self.spec_verify_plan_buffers: TreeVerifyPlanBuffers | None = None
        self._spec_verify_plan_views: TreeVerifyPlan | None = None
        # Opt-in tree RecoverSSM record-based verification path; the baseline
        # MegaTree verify path is untouched when the flag is off.
        from vllm_ascend.attention.tree_attention.common_tree import gdn_tree_recoverssm_enabled

        self.tree_recover_buffers: TreeRecoverBuffers | None = None
        self.tree_recoverssm = gdn_tree_recoverssm_enabled(vllm_config)
        self.tree_recover_workspace: TreeRecoverWorkspace | None = None
        # Upper bound (exclusive) of rows that may hold True in the row
        # mask; lets the FULL refresh clear stale tails lazily.
        self._tree_row_mask_true_extent = 0
        self._resize_spec_buffers_for_tree(device)

    @classmethod
    def _supports_block_table_update(cls) -> bool:
        return True

    def _reset_spec_decode_graph_inputs(self, graph_batch_size: int) -> None:
        super()._reset_spec_decode_graph_inputs(graph_batch_size)
        if self.spec_init_state_indices is not None:
            self.spec_init_state_indices[:graph_batch_size].fill_(NULL_BLOCK_ID)
        if self.tree_recover_buffers is not None:
            buffers = self.tree_recover_buffers
            buffers.state_pages[:graph_batch_size].zero_()
            buffers.parent_slots[:graph_batch_size].fill_(-1)
            slots = buffers.visit_order.shape[1]
            buffers.visit_order[:graph_batch_size].copy_(
                torch.arange(slots, dtype=torch.int32, device=buffers.visit_order.device)
            )
            buffers.root_state_indices[:graph_batch_size].zero_()
            buffers.row_mask[:graph_batch_size].zero_()
        if self.spec_verify_plan_buffers is not None:
            self.spec_verify_plan_buffers.zero_lengths()

    def _resize_spec_buffers_for_tree(self, device: torch.device) -> None:
        """Follow the draft-tree state width in the spec-sized buffers.

        ``GDNAttentionMetadataBuilder.__init__`` sizes every spec-sized buffer
        with ``1 + num_speculative_tokens``, the number of queries of a linear
        draft chain, but a draft tree verifies ``1 + budget`` tokens per request
        and caches one state per node. ``MambaSpec`` is widened as needed by
        ``attn_utils.get_kv_cache_spec``. The tensors allocated below mirror the
        upstream constructor and have to stay in sync with it.
        """
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            tree_state_slot_count,
            validate_tree_state_slots,
        )

        slots = tree_state_slot_count(self.vllm_config)
        if slots is None:
            return
        mamba_type = getattr(self.kv_cache_spec, "mamba_type", None)
        if mamba_type is not None:
            validate_tree_state_slots(slots, mamba_type)
        self.spec_tree_slots = slots
        self.spec_init_state_indices = torch.empty(
            (self.decode_cudagraph_max_bs, slots), dtype=torch.int32, device=device
        )
        # ``attn_utils.get_kv_cache_spec`` widens the conv-state shape from the
        # linear-chain ``num_spec`` state columns to the tree's ``slots`` ones as
        # soon as the tree is wider than the chain, so the kernel width has to be
        # recovered with the column count the shape actually carries.
        state_columns = max(self.num_spec, slots)
        conv_width = _tree_conv_width(self.kv_cache_spec, mamba_type, state_columns)
        self.spec_conv_width = conv_width
        if conv_width is not None:
            # Row tables of the tree short conv, indexed by the spec-sized batch
            # and, for the windows, by its tokens; see _build_tree_conv_rows.
            self.spec_conv_window_rows = torch.empty(
                (self.decode_cudagraph_max_bs * slots, conv_width), dtype=torch.int32, device=device
            )
            self.spec_conv_prefix_src = torch.empty(
                (self.decode_cudagraph_max_bs, conv_width - 1), dtype=torch.int32, device=device
            )
        if slots == self.num_spec + 1:
            # The tree is exactly as wide as the draft chain, so the buffers the
            # upstream constructor allocated already carry its width. The verify
            # may still outgrow one op call, hence the chunk buffers first.
            self._allocate_tree_verify_plan_buffers(device, slots)
            self._allocate_tree_recover_buffers(device, slots)
            return

        self.num_spec = slots - 1
        self.decode_cudagraph_max_bs = self.vllm_config.scheduler_config.max_num_seqs * slots
        max_capture_size = self.compilation_config.max_cudagraph_capture_size
        if max_capture_size is not None:
            self.decode_cudagraph_max_bs = min(self.decode_cudagraph_max_bs, max_capture_size)

        max_bs = self.decode_cudagraph_max_bs
        self.spec_state_indices_tensor = torch.empty((max_bs, slots), dtype=torch.int32, device=device)
        self.non_spec_state_indices_tensor = torch.empty((max_bs,), dtype=torch.int32, device=device)
        self.spec_token_indx = torch.empty((max_bs * slots,), dtype=torch.int32, device=device)
        self.non_spec_token_indx = torch.empty((max_bs * slots,), dtype=torch.int32, device=device)
        self.spec_query_start_loc = torch.empty((max_bs + 1,), dtype=torch.int32, device=device)
        self.non_spec_query_start_loc = torch.empty((max_bs + 1,), dtype=torch.int32, device=device)
        self.num_accepted_tokens = torch.empty((max_bs,), dtype=torch.int32, device=device)
        if self.use_spec_decode and self.reorder_batch_threshold != 1:
            # The threshold counts the queries of one verification batch, and a
            # tree verification always runs the root plus every node.
            self.reorder_batch_threshold = slots

        self._allocate_tree_verify_plan_buffers(device, slots)
        self._allocate_tree_recover_buffers(device, slots)

    def _allocate_tree_recover_buffers(self, device: torch.device, slots: int) -> None:
        """Allocate graph-stable RecoverSSM metadata buffers.

        Tree rows are padded to the captured graph batch size.  The actual
        state-page and parent values are copied into the leading rows before
        each replay, while inactive rows retain safe no-op values.
        """
        if not self.tree_recoverssm:
            return

        capacity = max(
            self.decode_cudagraph_max_bs,
            self.vllm_config.scheduler_config.max_num_seqs,
            1,
        )
        self.tree_recover_buffers = TreeRecoverBuffers(
            state_pages=torch.zeros((capacity, slots), dtype=torch.int32, device=device),
            parent_slots=torch.full((capacity, slots), -1, dtype=torch.int32, device=device),
            # Visitation order for the record kernel's slot scan: rows start
            # as the identity permutation; padded/-1 parent rows fold back to
            # identity inside the order kernel.
            visit_order=torch.arange(slots, dtype=torch.int32, device=device).repeat(capacity, 1),
            # Scratch for the visit-order kernel: the first_child/next_sibling
            # tables it rebuilds each refresh, one [slots] block each per row.
            visit_scratch=torch.empty((capacity, 2 * slots), dtype=torch.int32, device=device),
            # Compact branch-point table (same launch as the visit order):
            # slot id -> snapshot rank for nodes with >=2 live children, -1
            # otherwise.
            branch_index=torch.full((capacity, slots), -1, dtype=torch.int32, device=device),
            root_state_indices=torch.zeros((capacity,), dtype=torch.int32, device=device),
            row_mask=torch.zeros((capacity,), dtype=torch.bool, device=device),
        )

    def bind_tree_recover_workspace(self, pool: TreeRecoverPool, layer_names: list[str]) -> None:
        """Reserve per-request storage using the TP-local recurrent checkpoint shape."""
        buffers = self.tree_recover_buffers
        if buffers is None:
            return
        self.tree_recover_workspace = pool.reserve(
            layer_names,
            self.vllm_config.scheduler_config.max_num_seqs,
            buffers.state_pages.shape[1],
            self.kv_cache_spec.shapes[1],
            buffers.state_pages.device,
        )

    def _allocate_tree_verify_plan_buffers(self, device: torch.device, slots: int) -> None:
        """Allocate stable indexed-plan tensors for wide-tree graph replay.

        Graphs retain these addresses while each step updates their values.
        Eager verification can allocate a fresh plan instead.
        """
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            GDN_TREE_DIRECT_VERIFY_MAX_SLOTS,
            allocate_tree_verify_plan_buffers,
        )

        if slots <= GDN_TREE_DIRECT_VERIFY_MAX_SLOTS or not self.use_full_cuda_graph:
            return
        self.spec_verify_plan_buffers = allocate_tree_verify_plan_buffers(slots, self.decode_cudagraph_max_bs, device)

    def _build_tree_verify_plan(
        self,
        row_widths: torch.Tensor,
        state_indices: torch.Tensor,
        init_state_indices: torch.Tensor | None,
        scratch_base: int,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
    ) -> "TreeVerifyPlan | None":
        """Build the indexed plan for trees above the direct-path threshold.

        ``None`` keeps direct verification for small trees. Wider trees use one
        whole-tree Triton call with token indirection and stable state tables.

        A full graph reads its plan tensors by address, so the live data is
        copied into the builder's stable buffers before replay.
        ``row_widths`` has one entry per op row, i.e. including the padded rows of
        a graph batch (they have length 0 and the kernel skips them).

        Both tables have to be in the packed token-major order of the step
        (``_pack_tree_rows_to_tokens``), where ``table.reshape(-1)[p]`` is token
        ``p`` of the step; the caller only builds a plan when that packing ran.
        """
        if init_state_indices is None or self.spec_tree_slots is None:
            return None
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            GDN_TREE_DIRECT_VERIFY_MAX_SLOTS,
            compute_tree_verify_plan,
        )

        if state_indices.shape[1] <= GDN_TREE_DIRECT_VERIFY_MAX_SLOTS:
            return None
        plan = (
            shared_gdn_tree.bind_plan(state_indices, init_state_indices)
            if shared_gdn_tree is not None
            else compute_tree_verify_plan(row_widths, state_indices, init_state_indices, scratch_base)
        )
        if not self.use_full_cuda_graph:
            return plan
        if self.spec_verify_plan_buffers is None:
            raise RuntimeError("FULL graph replay requires stable buffers for indexed GDN Tree verification.")

        graph_plan = self._spec_verify_plan_views
        if graph_plan is None or (graph_plan.rows, graph_plan.slots) != (plan.rows, plan.slots):
            graph_plan = self.spec_verify_plan_buffers.views(plan.rows, plan.slots)
            self._spec_verify_plan_views = graph_plan
        plan.copy_into(graph_plan)
        return graph_plan

    def _build_tree_init_state_indices(
        self,
        state_indices: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor,
        query_lens_cpu: torch.Tensor,
        spec_sequence_masks_cpu: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor,
    ) -> torch.Tensor | None:
        """Per-token state page each draft-tree node starts from.

        The result keeps the ``[rows, slots]`` shape but is packed token-major,
        because the recurrent kernel indexes the table by global token offset.
        Returns ``None`` for the linear MTP chain, where the recurrent kernel
        carries the state of the previous token in registers.
        """
        if self.spec_tree_slots is None or state_indices is None:
            return None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError(
                "draft-tree GDN state rollback needs the tree layout; "
                "tree_parents/tree_num_nodes were not passed to build()."
            )
        slots = self.spec_tree_slots
        # A row may verify fewer than ``1 + budget`` tokens: the scheduler
        # truncates the draft of a request near ``max_model_len`` and the tree
        # search can run out of candidates. The tables are packed token-major
        # below, so only the per-row bounds matter here.
        spec_query_lens_cpu = query_lens_cpu[spec_sequence_masks_cpu]
        if bool(((spec_query_lens_cpu < 1) | (spec_query_lens_cpu > slots)).any()):
            raise ValueError(
                "draft-tree GDN state rollback needs 1 <= verified tokens <= "
                f"1 + budget = {slots} per speculative request, got "
                f"{spec_query_lens_cpu.tolist()}."
            )
        # Lazy import: the tree spec-decode package imports this module.
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            compute_tree_init_state_indices,
        )

        init_state_indices = compute_tree_init_state_indices(
            state_indices,
            num_accepted_tokens,
            torch.index_select(tree_parents, 0, spec_sequence_indices),
            torch.index_select(tree_num_nodes, 0, spec_sequence_indices),
        )
        return _pack_tree_rows_to_tokens(init_state_indices, spec_query_lens_cpu, slots)

    def _map_state_page_columns(self, table: torch.Tensor) -> torch.Tensor:
        """Map mamba block-table columns onto the RecoverSSM state ring.

        The record path allocates a small ring of state blocks per request
        (``RECOVERSSM_STATE_RING_BLOCKS`` in ``state_rollback``) while the
        kernels keep the wide ``[rows, slots]`` page-table shape.  Expand the
        row-selected mamba block table back to that shape by repeating the
        ring cyclically: kernel column ``j`` addresses block ``j % ring``.
        The mechanism's page invariants survive the mapping — verify reads
        only the previous commit's destination column (``cursor - 1``) and
        commit writes only this step's destination column, and those are the
        same column one step apart, so a committed state is always reunited
        with its next-step reader.  Column 0 stays block 0, which the tree
        conv kernel reads as the row's whole conv page; the SSM and conv
        caches are separate tensors, so the SSM rotation never disturbs it.
        The baseline path keeps one block per node and returns ``table``
        unchanged.
        """
        if not self.tree_recoverssm or self.spec_tree_slots is None:
            return table
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            RECOVERSSM_STATE_RING_BLOCKS,
        )

        ring = min(RECOVERSSM_STATE_RING_BLOCKS, table.shape[1])
        repeats = -(-self.spec_tree_slots // ring)
        return table[:, :ring].repeat(1, repeats)[:, : self.spec_tree_slots].contiguous()

    def _build_tree_conv_rows(
        self,
        num_accepted_tokens: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        spec_sequence_indices: torch.Tensor,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        row_widths: torch.Tensor | None = None,
        conv_op_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
        """Conv tap table of every draft-tree node and the committed history.

        ``window_rows`` indexes ``cat([committed history, this step's
        activations])`` and ``prefix_src`` names the conv-state columns of the
        history the next step resumes from, both consumed by
        ``tree_causal_conv1d_triton``. ``(None, None)`` keeps the
        sliding-window custom operator of the linear MTP chain.

        ``conv_op_rows`` is the number of speculative rows the conv operator
        will run with, which is the logical batch unless a FULL graph replay
        pads it. The kernel reserves ``conv_op_rows * (width - 1)`` committed
        history rows ahead of the activations, so the table has to be anchored
        on that same count; anchoring it on the logical row count makes every
        tap of a padded replay resolve to the wrong source row.
        """
        if self.spec_tree_slots is None or self.spec_conv_window_rows is None:
            return None, None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError(
                "draft-tree GDN state rollback needs the tree layout; "
                "tree_parents/tree_num_nodes were not passed to build()."
            )
        if prev_path_node_ids is None or prev_num_sampled is None:
            raise RuntimeError(
                "draft-tree GDN short conv needs the accepted path of the previous step; it was not passed to build()."
            )
        rows = num_accepted_tokens.shape[0]
        assert self.spec_conv_width is not None
        # Lazy import: the tree spec-decode package imports this module.
        from vllm_ascend.worker.v2.spec_decode.tree.state_rollback import (
            compute_tree_conv_rows,
            compute_tree_prefix_source,
        )

        window_rows = compute_tree_conv_rows(
            torch.index_select(tree_parents, 0, spec_sequence_indices),
            torch.index_select(tree_num_nodes, 0, spec_sequence_indices),
            self.spec_conv_width,
            # The committed history comes first, then this step's
            # request-major activations; ``conv_op_rows`` includes the graph
            # padding rows the kernel reserves history for.
            (conv_op_rows if conv_op_rows is not None else rows) * (self.spec_conv_width - 1),
            row_widths=row_widths,
        )
        prefix_src = compute_tree_prefix_source(
            torch.index_select(prev_path_node_ids, 0, spec_sequence_indices),
            torch.index_select(prev_num_sampled, 0, spec_sequence_indices),
            self.spec_conv_width,
        )
        return window_rows, prefix_src

    def _materialize_tree_recover_buffers(
        self,
        tree_state_pages: torch.Tensor | None,
        tree_parent_slots: torch.Tensor | None,
        tree_root_state_indices: torch.Tensor | None,
        tree_row_mask: torch.Tensor | None,
        row_count: int,
        step: GDNTreeStep | None = None,
    ) -> TreeRecoverTables | None:
        """Copy dynamic tree metadata into graph-stable tensors.

        ``row_count`` is taken from the final speculative query offsets, so it
        includes graph padding when a full decode graph is being replayed.
        Padded rows use a valid root page and an empty query span, and the row
        mask prevents the commit kernel from touching them.
        """
        if self.tree_recover_buffers is None:
            return None
        if row_count < 0 or row_count > self.tree_recover_buffers.state_pages.shape[0]:
            raise ValueError(
                f"tree metadata rows ({row_count}) exceed graph buffer capacity "
                f"({self.tree_recover_buffers.state_pages.shape[0]})"
            )

        buffers = self.tree_recover_buffers
        buffers.state_pages[:row_count].zero_()
        buffers.parent_slots[:row_count].fill_(-1)
        buffers.root_state_indices[:row_count].zero_()
        buffers.row_mask[:row_count].zero_()

        if tree_state_pages is None:
            # The zeroed prefix cannot hold True; only an older, wider build's
            # rows beyond row_count survive.
            extent = self._tree_row_mask_true_extent
            self._tree_row_mask_true_extent = extent if extent > row_count else 0
            return None
        if tree_parent_slots is None or tree_root_state_indices is None or tree_row_mask is None:
            raise RuntimeError("RecoverSSM tree metadata must provide all state and row tensors")
        actual_rows = tree_state_pages.shape[0]
        if actual_rows > row_count:
            raise ValueError(f"tree metadata rows ({actual_rows}) exceed query rows ({row_count})")
        if (
            tree_state_pages.ndim != 2
            or tree_parent_slots.shape != tree_state_pages.shape
            or tree_root_state_indices.shape != (actual_rows,)
            or tree_row_mask.shape != (actual_rows,)
        ):
            raise ValueError("RecoverSSM tree metadata shapes do not agree")

        buffers.state_pages[:actual_rows].copy_(tree_state_pages, non_blocking=True)
        buffers.parent_slots[:actual_rows].copy_(tree_parent_slots, non_blocking=True)
        buffers.root_state_indices[:actual_rows].copy_(tree_root_state_indices, non_blocking=True)
        buffers.row_mask[:actual_rows].copy_(tree_row_mask, non_blocking=True)
        extent = self._tree_row_mask_true_extent
        self._tree_row_mask_true_extent = max(actual_rows, extent if extent > row_count else 0)
        visit_order = self._refresh_tree_visit_order(row_count, step)
        return TreeRecoverTables(
            state_pages=buffers.state_pages[:row_count],
            parent_slots=buffers.parent_slots[:row_count],
            visit_order=visit_order,
            branch_index=buffers.branch_index[:row_count],
            root_state_indices=buffers.root_state_indices[:row_count],
            row_mask=buffers.row_mask[:row_count],
        )

    def _refresh_tree_visit_order(self, row_count: int, step: GDNTreeStep | None = None) -> torch.Tensor:
        """Compute preorder DFS once per step and copy it into each group's graph inputs."""
        buffers = self.tree_recover_buffers
        assert buffers is not None
        parents = buffers.parent_slots
        slots = parents.shape[1]
        key = (parents.device, row_count, slots)
        order = buffers.visit_order[:row_count]
        branches = buffers.branch_index[:row_count]
        if step is not None and key in step.visit_orders:
            source_order, source_branches = step.visit_orders[key]
            order.copy_(source_order)
            branches.copy_(source_branches)
            return order
        _tree_visit_order_kernel[(row_count,)](
            parents,
            order,
            branches,
            buffers.visit_scratch,
            parents.stride(0),
            order.stride(0),
            branches.stride(0),
            buffers.visit_scratch.stride(0),
            tree_snapshot_branches(),
            S=slots,
            BS=1 << max(0, (slots - 1).bit_length()),
            num_warps=1,
        )
        if step is not None:
            step.visit_orders[key] = (order, branches)
        return order

    def _build_tree_recovery(
        self,
        pages: torch.Tensor,
        accepted: torch.Tensor,
        spec_rows: torch.Tensor,
        tree_parents: torch.Tensor | None,
        tree_num_nodes: torch.Tensor | None,
        row_count: int,
        step: GDNTreeStep | None,
    ) -> TreeRecoverTables | None:
        """Bind the unpacked state pages and the previous accepted cursor to each tree."""
        if not self.tree_recoverssm:
            return None
        if tree_parents is None or tree_num_nodes is None:
            raise RuntimeError("RecoverSSM needs tree_parents and tree_num_nodes")
        assert self.spec_tree_slots is not None
        parents = tree_parents.to(spec_rows.device, non_blocking=True).index_select(0, spec_rows)
        nodes = tree_num_nodes.to(spec_rows.device, non_blocking=True).index_select(0, spec_rows)
        slots = self.spec_tree_slots
        parent_slots = torch.full((parents.shape[0], slots), -1, dtype=torch.int32, device=parents.device)
        chain = torch.arange(slots - 1, device=parents.device, dtype=torch.int32)
        parent_slots[:, 1:] = torch.where(nodes[:, None] > 0, parents[:, : slots - 1].to(torch.int32), chain)
        cursor = (accepted - 1).clamp_min(0).to(torch.long).unsqueeze(1)
        roots = pages.gather(1, cursor).squeeze(1).contiguous()
        return self._materialize_tree_recover_buffers(pages, parent_slots, roots, nodes > 0, row_count, step)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_step: GDNTreeStep | None = None,
        *,
        tree: "GdnTreeBatch | None" = None,
    ) -> GDNAttentionMetadata:
        if tree is None and self.spec_tree_slots is not None:
            tree = GdnTreeBatch(
                self,
                tree_parents,
                tree_num_nodes,
                prev_path_node_ids,
                prev_num_sampled,
                shared_gdn_tree,
                shared_gdn_tree.step if shared_gdn_tree is not None else tree_step,
            )
        return super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
            tree=tree,
        )

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata: CommonAttentionMetadata,
    ) -> GDNAttentionMetadata:
        if self.spec_tree_slots is None:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        m = common_attn_metadata
        device = m.query_start_loc.device
        tree_parents = torch.zeros((m.num_reqs, self.spec_tree_slots - 1), dtype=torch.int32, device=device)
        tree_num_nodes = torch.zeros((m.num_reqs,), dtype=torch.int32, device=device)
        prev_path_node_ids = torch.zeros_like(tree_parents)
        prev_num_sampled = torch.zeros((m.num_reqs,), dtype=torch.int32, device=device)
        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = (num_accepted_tokens - 1).cpu()
        return self.build(
            0,
            m,
            num_accepted_tokens,
            num_decode_draft_tokens_cpu,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            prev_path_node_ids=prev_path_node_ids,
            prev_num_sampled=prev_num_sampled,
        )


@dataclass
class GdnTreeBatch:
    """Per-build tree inputs. Only the builder's graph buffers survive this batch."""

    builder: "AscendGdnTreeMetadataBuilder"
    parents: torch.Tensor | None
    num_nodes: torch.Tensor | None
    prev_path: torch.Tensor | None
    prev_num_sampled: torch.Tensor | None
    shared: "SharedGDNTreeMetadata | None"
    step: GDNTreeStep | None
    setup: dict = field(init=False)
    init_state_indices: torch.Tensor = field(init=False)
    conv_window_rows: torch.Tensor | None = field(init=False)
    conv_prefix_src: torch.Tensor | None = field(init=False)
    recover: TreeRecoverTables | None = field(init=False)

    def split(self, common: CommonAttentionMetadata, drafts: torch.Tensor) -> tuple[torch.Tensor | None, int]:
        """Share the CPU row split across cache groups, including root-only rows."""
        n = common.num_reqs
        self.setup = _get_shared_spec_setup(common.query_start_loc_cpu, drafts, n, self.step)
        count = self.setup["num_spec_decodes"]
        if not count:
            return None, 0
        mask = self.builder.spec_sequence_masks_cpu[:n]
        mask.numpy()[:] = self.setup["mask_np"]
        return mask, count

    @property
    def has_empty_rows(self) -> bool:
        return self.setup["num_zero_len"] > 0

    def sequence_indices(self) -> tuple[torch.Tensor, torch.Tensor]:
        def copy_indices(indices: np.ndarray, cpu: torch.Tensor, device: torch.Tensor) -> torch.Tensor:
            n = len(indices)
            cpu[:n].numpy()[:] = indices
            return device[:n].copy_(cpu[:n], non_blocking=True)

        b = self.builder
        return (
            copy_indices(self.setup["spec_indices_np"], b.spec_sequence_indices_cpu, b.spec_sequence_indices),
            copy_indices(
                self.setup["non_spec_indices_np"], b.non_spec_sequence_indices_cpu, b.non_spec_sequence_indices
            ),
        )

    def token_indices(self, size: int, device: torch.device) -> torch.Tensor:
        """Share token ranges only for groups with the same width and device."""
        key = (self.builder.num_spec, device)
        ranges = self.setup.setdefault("spec_token_aranges", {})
        if key not in ranges:
            capacity = self.setup["num_spec_decodes"] * (self.builder.num_spec + 1)
            ranges[key] = torch.arange(capacity, dtype=torch.int32, device=device)
        return ranges[key][:size]

    def prepare_states(
        self,
        metadata: GDNAttentionMetadata,
        query_start_loc_cpu: torch.Tensor,
        mask_cpu: torch.Tensor,
        spec_rows: torch.Tensor,
        graph_request_count: int,
        pad: bool,
    ) -> None:
        """Bind per-request state before packing it in verification token order."""
        builder = self.builder
        slots = builder.spec_tree_slots
        assert slots is not None
        assert metadata.num_accepted_tokens is not None and metadata.spec_state_indices_tensor is not None
        accepted = metadata.num_accepted_tokens
        pages = builder._map_state_page_columns(metadata.spec_state_indices_tensor)
        rows = metadata.num_spec_decodes
        op_rows = graph_request_count if pad else rows
        self.recover = builder._build_tree_recovery(
            pages, accepted, spec_rows, self.parents, self.num_nodes, op_rows, self.step
        )
        query_lens_cpu = query_start_loc_cpu.diff()
        widths = query_lens_cpu[mask_cpu]
        shared = self.shared
        if shared is not None:
            if (
                slots != shared.slots
                or builder.spec_conv_width != shared.conv_width
                or graph_request_count != shared.rows
                or rows != shared.rows
                or metadata.num_prefills != 0
                or metadata.num_decodes != 0
                or not (widths.numpy() == shared.slots).all()
            ):
                raise ValueError("shared GDN tree metadata requires complete speculative tree rows")
            init = shared.bind_init_state_indices(pages)
            windows, prefix = shared.conv_window_rows, shared.conv_prefix_src
        else:
            init = builder._build_tree_init_state_indices(
                pages, accepted, query_lens_cpu, mask_cpu, self.parents, self.num_nodes, spec_rows
            )
            windows, prefix = builder._build_tree_conv_rows(
                accepted,
                self.parents,
                self.num_nodes,
                spec_rows,
                self.prev_path,
                self.prev_num_sampled,
                row_widths=widths,
                conv_op_rows=op_rows,
            )
            if windows is not None:
                pages = _pack_tree_rows_to_tokens(pages, widths, pages.shape[1])
        metadata.spec_state_indices_tensor = pages
        assert init is not None
        if pad:
            # A captured graph reads the same addresses even if the topology changes.
            assert builder.spec_init_state_indices is not None
            builder.spec_init_state_indices[:rows].copy_(init, non_blocking=True)
            init = builder.spec_init_state_indices[:op_rows]
            init[rows:].fill_(NULL_BLOCK_ID)
            if windows is not None:
                assert prefix is not None
                assert builder.spec_conv_window_rows is not None and builder.spec_conv_prefix_src is not None
                builder.spec_conv_window_rows[: windows.size(0)].copy_(windows, non_blocking=True)
                builder.spec_conv_prefix_src[: prefix.size(0)].copy_(prefix, non_blocking=True)
                windows = builder.spec_conv_window_rows[: op_rows * slots]
                prefix = builder.spec_conv_prefix_src[:op_rows]
        self.init_state_indices = init
        self.conv_window_rows, self.conv_prefix_src = windows, prefix

    def attach(self, attn_metadata: GDNAttentionMetadata) -> None:
        """Extend the common convolution and recurrent descriptors after graph padding."""
        builder = self.builder
        starts = attn_metadata.spec_query_start_loc
        assert starts is not None and attn_metadata.spec_state_indices_tensor is not None
        rows = starts.size(0) - 1
        # BS1 already has the [base, length] layout in a graph-stable tensor.
        lengths = starts if builder.tree_recoverssm and rows == 1 else None
        builder._attach_spec_decode_metadata(attn_metadata, actual_seq_lengths=lengths)
        base = attn_metadata.spec_decode_metadata
        assert base is not None
        # The upstream recurrent fallback skips lengths, but tree verification needs them.
        if base.actual_seq_lengths is not None:
            lengths = base.actual_seq_lengths
        elif lengths is None:
            buffer = (
                builder.spec_actual_seq_lengths
                if builder.use_full_cuda_graph and not attn_metadata.num_prefills
                else None
            )
            lengths = _build_actual_seq_lengths(starts, rows, buffer)

        verify_plan = None
        if self.conv_window_rows is not None:
            assert lengths is not None
            verify_plan = builder._build_tree_verify_plan(
                lengths[1:],
                attn_metadata.spec_state_indices_tensor[:rows],
                self.init_state_indices[:rows],
                attn_metadata.num_actual_tokens,
                self.shared,
            )
        tree_recover = self.recover
        attn_metadata.spec_decode_metadata = GdnTreeSpecDecodeMetadata(
            spec_causal_conv1d=base.spec_causal_conv1d,
            use_upstream_recurrent=base.use_upstream_recurrent,
            use_native_2d_state_indices=base.use_native_2d_state_indices,
            use_upstream_conv=base.use_upstream_conv,
            actual_seq_lengths=lengths,
            init_state_indices=self.init_state_indices,
            conv_window_rows=self.conv_window_rows,
            conv_prefix_src=self.conv_prefix_src,
            verify_plan=verify_plan,
            tree_recoverssm=tree_recover is not None,
            tree_state_pages=None if tree_recover is None else tree_recover.state_pages,
            tree_parent_slots=None if tree_recover is None else tree_recover.parent_slots,
            tree_visit_order=None if tree_recover is None else tree_recover.visit_order,
            tree_branch_index=None if tree_recover is None else tree_recover.branch_index,
            tree_root_state_indices=(None if tree_recover is None else tree_recover.root_state_indices),
            tree_row_mask=None if tree_recover is None else tree_recover.row_mask,
            tree_query_start_loc=starts if tree_recover is not None else None,
            tree_recover_workspace=builder.tree_recover_workspace if tree_recover is not None else None,
        )


class AscendGdnTreeHostMetadataBuilder(AscendGdnTreeMetadataBuilder, AscendGDNHostMetadataBuilder):
    """Reuse complete tree layouts while retaining the common host buffer bindings."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._full_tree_metadata: GDNAttentionMetadata | None = None
        self._full_tree_request_id: str | tuple[str, ...] | None = None
        self._using_full_tree_inputs = False
        self._tree_input_layouts: tuple[_GraphInputLayout, _GraphInputLayout] | None = None

    def _can_reuse_full_tree_metadata(
        self,
        common: CommonAttentionMetadata,
        tree: "SharedGDNTreeMetadata",
        num_accepted_tokens: torch.Tensor | None,
        draft_widths_cpu: torch.Tensor | None,
        num_actual_reqs: int | None,
    ) -> bool:
        # The producer supplies shared topology only for complete uniform FULL
        # decode. Other users of build(), including capture, may call it directly.
        return (
            self.use_full_cuda_graph
            and self.use_spec_decode
            and self.vllm_config.parallel_config.pipeline_parallel_size == 1
            and (not self.vllm_config.scheduler_config.async_scheduling or tree.request_id is not None)
            and not getattr(self.speculative_config, "enable_adaptive_verification", False)
            and not getattr(common, "for_cudagraph_capture", False)
            and getattr(common, "pcp_context", None) is None
            and self.spec_tree_slots == tree.slots
            and self.spec_conv_width == tree.conv_width
            and num_actual_reqs == common.num_reqs == tree.rows
            and common.num_actual_tokens == tree.rows * tree.slots
            and common.max_query_len == tree.slots
            and common.query_start_loc_cpu.shape == (tree.rows + 1,)
            and common.query_start_loc_cpu.numpy()[0] == 0
            and (np.diff(common.query_start_loc_cpu.numpy()) == tree.slots).all()
            and draft_widths_cpu is not None
            and draft_widths_cpu.device.type == "cpu"
            and draft_widths_cpu.shape == (tree.rows,)
            and (draft_widths_cpu.numpy() == tree.slots - 1).all()
            and num_accepted_tokens is not None
            and num_accepted_tokens.shape == (tree.rows,)
            and common.block_table_tensor.shape[0] == common.seq_lens.shape[0] == tree.rows
        )

    def select_full_tree_inputs(self, active: bool, common_buffers: dict) -> None:
        """Bind stable destinations before capture or replay of the uniform BS1 descriptor."""
        if self._using_full_tree_inputs == active or self.spec_verify_plan_buffers is None:
            return
        if self._tree_input_layouts is None:
            if (
                self.num_accepted_tokens is None
                or self.spec_conv_prefix_src is None
                or self.spec_conv_window_rows is None
                or self.spec_init_state_indices is None
            ):
                return
            original = (
                self.num_accepted_tokens,
                self.spec_conv_prefix_src,
                self.spec_conv_window_rows,
                self.spec_verify_plan_buffers,
            )
            key = (
                self.spec_tree_slots,
                self.spec_conv_width,
                tuple((t.shape, t.stride(), t.device, t.dtype) for t in original[:3]),
            )
            if key not in common_buffers:
                common_buffers[key] = tuple(torch.empty_like(t) for t in original[:3])
            # One complete row already has the plan's exact packed token order.
            # Every group keeps its own two physical page tables.
            plan = replace(
                self.spec_verify_plan_buffers,
                state_indices=self.spec_state_indices_tensor[0],
                init_state_indices=self.spec_init_state_indices[0],
            )
            accepted, prefix, windows = common_buffers[key]
            self._tree_input_layouts = original, (accepted, prefix, windows, plan)
        (
            self.num_accepted_tokens,
            self.spec_conv_prefix_src,
            self.spec_conv_window_rows,
            self.spec_verify_plan_buffers,
        ) = self._tree_input_layouts[int(active)]
        self._using_full_tree_inputs = active
        self._spec_verify_plan_views = None
        self._full_tree_metadata = None

    def try_refresh_tree_group(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tree: "SharedGDNTreeMetadata",
        accepted: torch.Tensor,
    ) -> GDNAttentionMetadata | None:
        """Refresh this group's warm descriptor for a prevalidated full row."""
        if (
            self._full_tree_metadata is None
            or not self._using_full_tree_inputs
            or self._full_tree_request_id != tree.request_id
            or self.spec_tree_slots != tree.slots
            or self.spec_conv_width != tree.conv_width
            or block_table.shape[0] != 1
            or seq_lens.shape[0] != 1
        ):
            return None
        return self._refresh_full_tree_metadata(self._full_tree_metadata, block_table, seq_lens, tree, accepted)

    def _refresh_full_tree_metadata(
        self,
        metadata: GDNAttentionMetadata,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        tree: "SharedGDNTreeMetadata",
        accepted: torch.Tensor,
    ) -> GDNAttentionMetadata:
        # All shape-only fields are still valid in the builder's capture
        # buffers. Refresh every data-dependent field from this group's pages.
        spec = metadata.spec_decode_metadata
        table = self._get_mamba_block_table(
            block_table,
            seq_lens,
            get_mamba_cache_mode(self.vllm_config.cache_config),
        )
        # The ring shrink leaves this path's block table ``ring`` blocks wide,
        # while every consumer below slices ``slots`` columns.  Expand it the
        # same way the generic build path does through
        # ``_select_spec_state_indices``.
        table = self._map_state_page_columns(table)
        pool = id(self.num_accepted_tokens)
        if not self._using_full_tree_inputs or pool not in tree._written_graph_inputs:
            metadata.num_accepted_tokens.copy_(accepted)
            spec.conv_window_rows.copy_(tree.conv_window_rows)
            spec.conv_prefix_src.copy_(tree.conv_prefix_src)
            if self._using_full_tree_inputs:
                tree._written_graph_inputs.add(pool)
        spec.spec_causal_conv1d.cache_indices = metadata.spec_state_indices_tensor
        buffers = self.tree_recover_buffers if self.tree_recoverssm else None
        if (
            buffers is not None
            and buffers.state_pages is not None
            and tree.rows <= buffers.state_pages.shape[0]
            and tree.slots == buffers.state_pages.shape[1]
        ):
            # Captured kernels read the graph-stable tree buffers, so every
            # replay rebinds the page table, root column and row mask before
            # the graph runs (same discipline as the generic build path).
            recover_pages = table[: tree.rows, : tree.slots]
            columns = tree.init_state_columns
            buffers.state_pages[: tree.rows].copy_(recover_pages)
            buffers.root_state_indices[: tree.rows].copy_(recover_pages.gather(1, columns[:, :1]).reshape(-1))
            recover_parent_slots = buffers.parent_slots[: tree.rows]
            recover_parent_slots[:, 0].fill_(-1)
            recover_parent_slots[:, 1:].copy_(columns[:, 1:])
            self._refresh_tree_visit_order(tree.rows, tree.step)
            if tree.row_mask is not None:
                buffers.row_mask[: tree.rows].copy_(tree.row_mask)
            # The commit kernel's only padded-row guard is the row mask;
            # the extent tracks the highest row that may hold True, so the
            # clear fires only when the live row count shrank.
            extent = self._tree_row_mask_true_extent
            if tree.rows < extent:
                buffers.row_mask[tree.rows : extent].fill_(False)
            self._tree_row_mask_true_extent = tree.rows
        if (
            self._using_full_tree_inputs
            and tree.page_batch is not None
            and tree.page_batch.add(tree.init_state_columns, table, self, metadata)
        ):
            return metadata
        pages = table[: tree.rows, : tree.slots]
        init_pages = tree.bind_init_state_indices(pages)
        metadata.spec_state_indices_tensor.copy_(pages)
        spec.init_state_indices.copy_(init_pages)
        if not self._using_full_tree_inputs:
            page_grid = spec.verify_plan.state_indices.view(tree.rows, tree.slots)
            page_grid.copy_(pages)
            spec.verify_plan.init_state_indices.copy_(init_pages.reshape(-1))
        return self._finalize_metadata(metadata)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
        num_actual_reqs: int | None = None,
        tree_parents: torch.Tensor | None = None,
        tree_num_nodes: torch.Tensor | None = None,
        prev_path_node_ids: torch.Tensor | None = None,
        prev_num_sampled: torch.Tensor | None = None,
        shared_gdn_tree: "SharedGDNTreeMetadata | None" = None,
        tree_step: GDNTreeStep | None = None,
        *,
        tree: GdnTreeBatch | None = None,
    ) -> GDNAttentionMetadata:
        if tree is not None:
            shared_gdn_tree = tree.shared
        reusable_tree = None
        if (
            common_prefix_len == 0
            and shared_gdn_tree is not None
            and self._can_reuse_full_tree_metadata(
                common_attn_metadata, shared_gdn_tree, num_accepted_tokens, num_decode_draft_tokens_cpu, num_actual_reqs
            )
        ):
            reusable_tree = shared_gdn_tree
            # Publication and the graph input refresh are ordered on the compute stream.
            if self._full_tree_metadata is not None and self._full_tree_request_id == shared_gdn_tree.request_id:
                assert num_accepted_tokens is not None
                return self._refresh_full_tree_metadata(
                    self._full_tree_metadata,
                    common_attn_metadata.block_table_tensor,
                    common_attn_metadata.seq_lens,
                    shared_gdn_tree,
                    num_accepted_tokens,
                )
        if self._full_tree_metadata is not None:
            # Other graph shapes can overwrite the stable Tree buffers.
            self._full_tree_metadata = None
        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            fast_build=fast_build,
            num_actual_reqs=num_actual_reqs,
            tree_parents=tree_parents,
            tree_num_nodes=tree_num_nodes,
            prev_path_node_ids=prev_path_node_ids,
            prev_num_sampled=prev_num_sampled,
            shared_gdn_tree=shared_gdn_tree,
            tree_step=tree_step,
            tree=tree,
        )
        if reusable_tree is not None and metadata.spec_decode_metadata is not None:
            spec = metadata.spec_decode_metadata
            plan = spec.verify_plan
            if (
                metadata.num_spec_decodes == reusable_tree.rows
                and metadata.num_prefills == metadata.num_decodes == 0
                and metadata.spec_state_indices_tensor.shape == (reusable_tree.rows, reusable_tree.slots)
                and spec.init_state_indices is not None
                and spec.conv_window_rows is not None
                and spec.conv_prefix_src is not None
                and plan is not None
                and plan.rows == reusable_tree.rows
                and plan.slots == reusable_tree.slots
            ):
                self._full_tree_metadata = metadata
                self._full_tree_request_id = reusable_tree.request_id
        return metadata


class AscendGdnTreeFusedAttentionBackend(AscendGDNFusedAttentionBackend):
    """Fused GDN backend returning the tree metadata builders."""

    @staticmethod
    def get_builder_cls() -> type[AscendGDNAttentionMetadataBuilder]:
        # Reuse the parent's probe (PCP world size + host-metadata prefill)
        # and map its answer to the tree subclass, so selection follows the
        # stock conditions instead of restating them.
        stock = AscendGDNFusedAttentionBackend.get_builder_cls()
        if stock is AscendGDNHostMetadataBuilder:
            return AscendGdnTreeHostMetadataBuilder
        return AscendGdnTreeMetadataBuilder
