# SPDX-License-Identifier: Apache-2.0
"""Tree-aware GDN RecoverSSM kernels.

During verification the committed checkpoint page stays read-only: every tree
node writes one compact FP32 record, and the state a node needs is composed
on the fly from the records on its ancestor chain.  At commit time only the
accepted root-to-leaf path is reconstructed into the checkpoint page, so no
per-node state page is materialized.

Layouts
--------
* q/k: ``[T, HK, K]``; v: ``[T, HV, V]``; output: ``[T, HV, V]``
* checkpoint_state: ``[P, HV, V, K]`` (BF16 or FP32)
* replay_cache: ``[P, HV, S, V + K + 1]`` (FP32)
* query_start_loc: cumulative offsets ``[R + 1]``
* root_state_indices: checkpoint page for each request ``[R]``
* parent_slots: local parent slot table ``[R, S]``; root is ``-1`` and every
  non-root parent is smaller than its child slot
* visit_order (optional): ``[R, S]`` slot visitation permutation.  Any
  topological permutation is accepted; the recommended one groups slots by
  parent value (``argsort`` of ``(parent + 1) * S + slot``), which keeps
  every parent before its children while placing siblings back to back so
  the kernel's sibling state cache hits and ancestor walks stay shallow.

The tree builder may retain its existing ``[base, len_0, ...]`` convention;
convert it to cumulative offsets before calling this module. Tree node ids are
1-based (slot 0 is the root). ``num_sampled`` is the number of recurrent
records to compose: root-only acceptance is 1, and the sampler's trailing
bonus token is not an additional recurrent record. Pass that count as
``accepted_records = clamp(num_sampled, 1, S)``.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.mamba.gdn_tree_qkv import TREE_QK_NORM_EPS


def verify_block_v(dv: int) -> int:
    """Largest power-of-two value-tile width (capped at 64) that divides ``dv``;
    the chain-scratch allocation must use the same rule."""
    bv = min(64, triton.next_power_of_2(dv))
    while dv % bv:
        bv //= 2
    return bv


# A slot with multiple children keeps a post-recurrence snapshot. Branches
# beyond this per-row cap fall back to an ancestor walk.
SNAPSHOT_BRANCHES = 8


def tree_snapshot_branches() -> int:
    """Compact branch-point capacity per tree row (the snapshot pool's B)."""
    return SNAPSHOT_BRANCHES


class TreeRecoverWorkspace:
    """Graph-stable buffers for one runner, device and local checkpoint layout.

    GDN layers run serially on the model stream. A verify launch consumes its
    own scratch and snapshots, but every layer's records must survive until
    the single commit launch after sampling.
    """

    def __init__(self, rows: int, slots: int, hv: int, dv: int, dk: int, device: torch.device):
        self.snapshots = torch.empty((rows, SNAPSHOT_BRANCHES, hv, dv, dk), dtype=torch.float32, device=device)
        self.chain = torch.empty((rows, hv, dv // verify_block_v(dv), slots), dtype=torch.int32, device=device)
        self._replay_shape = (rows, hv, slots, dv + dk + 1)
        self.replays: dict[str, torch.Tensor] = {}

    def reserve_layers(self, layer_names: list[str]) -> None:
        for name in layer_names:
            if name not in self.replays:
                self.replays[name] = self.snapshots.new_empty(self._replay_shape)


class TreeRecoverPool:
    """Reserve once before capture. Never resize buffers referenced by a graph."""

    def __init__(self) -> None:
        self._workspaces: dict[tuple, TreeRecoverWorkspace] = {}

    def reserve(
        self, layer_names: list[str], rows: int, slots: int, shape: tuple[int, int, int], device: torch.device
    ) -> TreeRecoverWorkspace:
        key = (device, rows, slots, *shape)
        if key not in self._workspaces:
            self._workspaces[key] = TreeRecoverWorkspace(rows, slots, *shape, device)
        workspace = self._workspaces[key]
        workspace.reserve_layers(layer_names)
        return workspace


@triton.jit
def _tree_recover_verify_kernel(
    g_ptr,
    beta_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    checkpoint_ptr,
    replay_ptr,
    query_start_ptr,
    root_index_ptr,
    parent_ptr,
    branch_index_ptr,
    snapshot_pool_ptr,
    order_ptr,
    chain_scratch_ptr,
    out_ptr,
    scale,
    stride_g_token: tl.constexpr,
    stride_g_head: tl.constexpr,
    stride_beta_token: tl.constexpr,
    stride_beta_head: tl.constexpr,
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_k_token: tl.constexpr,
    stride_k_head: tl.constexpr,
    stride_v_token: tl.constexpr,
    stride_v_head: tl.constexpr,
    stride_checkpoint_page: tl.constexpr,
    stride_checkpoint_head: tl.constexpr,
    stride_checkpoint_v: tl.constexpr,
    stride_checkpoint_k: tl.constexpr,
    stride_replay_page: tl.constexpr,
    stride_replay_head: tl.constexpr,
    stride_replay_slot: tl.constexpr,
    stride_replay_dim: tl.constexpr,
    stride_out_token: tl.constexpr,
    stride_out_head: tl.constexpr,
    stride_parent_row: tl.constexpr,
    stride_order_row: tl.constexpr,
    stride_chain_row: tl.constexpr,
    stride_chain_head: tl.constexpr,
    stride_chain_split: tl.constexpr,
    branches: tl.constexpr,
    num_key_heads: tl.constexpr,
    num_value_heads: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAX_S: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HAS_ORDER: tl.constexpr,
    HAS_SNAP: tl.constexpr,
):
    """Verify one request and emit records indexed by local tree slot."""
    pid_v = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    start = tl.load(query_start_ptr + row)
    end = tl.load(query_start_ptr + row + 1)
    root_page = tl.load(root_index_ptr + row).to(tl.int64)

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    page_base = checkpoint_ptr + root_page * stride_checkpoint_page + head * stride_checkpoint_head
    # Lazy root: load the checkpoint tile only where an arm consumes it —
    # a persistent third [BV, BK] tile would overflow the UB budget.
    state = tl.load(
        page_base + offs_v[:, None] * stride_checkpoint_v + offs_k[None, :] * stride_checkpoint_k,
    ).to(tl.float32)
    prev_slot = tl.full((), -1, tl.int32)
    # Consecutive siblings share a parent: cache the last walk's composed
    # parent state so a sibling group pays the ancestor walk once.
    last_walk_parent = tl.full((), -2, tl.int32)
    last_walk_state = tl.zeros([BV, BK], tl.float32)
    key_head = head // (num_value_heads // num_key_heads)

    # A scheduler-clipped row retains the full topology. Its DFS order may
    # visit a clipped child before a live sibling, so only slot order has a
    # contiguous live prefix. Zero-width graph padding needs no visits.
    active = end - start
    visits = tl.where(active > 0, MAX_S, 0) if HAS_ORDER else active
    for visit in range(0, visits):
        if HAS_ORDER:
            # Parent-grouped visitation: children come after their parent and
            # siblings sit back to back, so the sibling state cache hits and
            # ancestor walks start from shallow parents.
            local_slot = tl.load(order_ptr + row * stride_order_row + visit).to(tl.int32)
        else:
            local_slot = visit
        live = local_slot < active
        token_cell = start + local_slot
        src = token_cell.to(tl.int64)
        dst = src
        parent = tl.load(parent_ptr + row * stride_parent_row + local_slot).to(tl.int32)

        # A continuation keeps the previous state; consecutive siblings
        # reuse the last walk's composed parent state.  Anything else
        # reconstructs from the root checkpoint and the ancestor records.
        if live & (parent != prev_slot):
            if parent != last_walk_parent:
                if HAS_SNAP:
                    # Snapshot short-circuit: masked ops with clamped indexes
                    # (a runtime ``if`` around the load faults the vector core);
                    # a hit skips the walk by zeroing its bound.
                    snap_index = tl.load(
                        branch_index_ptr + row * MAX_S + tl.maximum(parent, 0),
                        mask=parent >= 0,
                        other=-1,
                    ).to(tl.int32)
                    snap_hit = snap_index >= 0
                    safe_snap = tl.maximum(snap_index, 0)
                    snap_head_stride = V * K
                    snap_row_stride = branches * (num_value_heads * snap_head_stride)
                    chain_base = (
                        chain_scratch_ptr
                        + row.to(tl.int64) * stride_chain_row
                        + head.to(tl.int64) * stride_chain_head
                        + pid_v.to(tl.int64) * stride_chain_split
                    )
                    depth = 0
                    cursor = parent
                    collect_bound = tl.where(snap_hit, 0, parent + 1)
                    for _ in range(0, collect_bound):
                        has_ancestor = cursor >= 0
                        safe_cursor = tl.maximum(cursor, 0)
                        tl.store(chain_base + depth, safe_cursor)
                        depth += has_ancestor.to(tl.int32)
                        next_cursor = tl.load(
                            parent_ptr + row * stride_parent_row + safe_cursor,
                            mask=has_ancestor,
                            other=-1,
                        )
                        cursor = tl.where(has_ancestor, next_cursor, -1)
                    state = tl.load(
                        page_base + offs_v[:, None] * stride_checkpoint_v + offs_k[None, :] * stride_checkpoint_k,
                    ).to(tl.float32)
                    for j in range(0, depth):
                        ancestor = tl.load(chain_base + (depth - 1 - j)).to(tl.int64)
                        record = (
                            replay_ptr
                            + row * stride_replay_page
                            + head * stride_replay_head
                            + ancestor * stride_replay_slot
                        )
                        ancestor_correction = tl.load(
                            record + offs_v * stride_replay_dim,
                        ).to(tl.float32)
                        if not USE_QK_L2NORM:
                            # Original BF16 K upcasts to exactly the FP32 bits previously
                            # round-tripped through replay.
                            ancestor_key = tl.load(
                                k_ptr
                                + (start + ancestor).to(tl.int64) * stride_k_token
                                + key_head * stride_k_head
                                + offs_k,
                            ).to(tl.float32)
                        else:
                            ancestor_key = tl.load(
                                record + (V + offs_k) * stride_replay_dim,
                            ).to(tl.float32)
                        ancestor_decay = tl.load(
                            record + (V + K) * stride_replay_dim,
                        ).to(tl.float32)
                        state = state * ancestor_decay + ancestor_correction[:, None] * ancestor_key[None, :]
                    # Compose to the checkpoint's BF16 boundary like the
                    # baseline; snapshots keep exact FP32 bits, so they are
                    # selected after the cast, never through it.
                    state = state.to(checkpoint_ptr.dtype.element_ty).to(tl.float32)
                    # Load the snapshot only here: issuing it before the
                    # walk keeps one extra live tile and overflows UB.
                    snap_state = tl.load(
                        snapshot_pool_ptr
                        + row.to(tl.int64) * snap_row_stride
                        + safe_snap.to(tl.int64) * (num_value_heads * snap_head_stride)
                        + head.to(tl.int64) * snap_head_stride
                        + offs_v[:, None] * K
                        + offs_k[None, :],
                        mask=snap_hit,
                        other=0.0,
                    )
                    state = tl.where(snap_hit, snap_state, state)
                    last_walk_parent = parent
                    last_walk_state = state
                else:
                    # Forward walk (root -> parent): collect the chain
                    # into the program-private scratch, apply the records
                    # in order — one live tile.  The (row, head, tile)
                    # slice stays private: sharing cells would race.
                    chain_base = (
                        chain_scratch_ptr
                        + row.to(tl.int64) * stride_chain_row
                        + head.to(tl.int64) * stride_chain_head
                        + pid_v.to(tl.int64) * stride_chain_split
                    )
                    depth = 0
                    cursor = parent
                    for _ in range(0, parent + 1):
                        has_ancestor = cursor >= 0
                        safe_cursor = tl.maximum(cursor, 0)
                        tl.store(chain_base + depth, safe_cursor)
                        depth += has_ancestor.to(tl.int32)
                        next_cursor = tl.load(
                            parent_ptr + row * stride_parent_row + safe_cursor,
                            mask=has_ancestor,
                            other=-1,
                        )
                        cursor = tl.where(has_ancestor, next_cursor, -1)
                    state = tl.load(
                        page_base + offs_v[:, None] * stride_checkpoint_v + offs_k[None, :] * stride_checkpoint_k,
                    ).to(tl.float32)
                    for j in range(0, depth):
                        ancestor = tl.load(chain_base + (depth - 1 - j)).to(tl.int64)
                        record = (
                            replay_ptr
                            + row * stride_replay_page
                            + head * stride_replay_head
                            + ancestor * stride_replay_slot
                        )
                        ancestor_correction = tl.load(
                            record + offs_v * stride_replay_dim,
                        ).to(tl.float32)
                        if not USE_QK_L2NORM:
                            # Original BF16 K upcasts to exactly the FP32 bits previously
                            # round-tripped through replay.
                            ancestor_key = tl.load(
                                k_ptr
                                + (start + ancestor).to(tl.int64) * stride_k_token
                                + key_head * stride_k_head
                                + offs_k,
                            ).to(tl.float32)
                        else:
                            ancestor_key = tl.load(
                                record + (V + offs_k) * stride_replay_dim,
                            ).to(tl.float32)
                        ancestor_decay = tl.load(
                            record + (V + K) * stride_replay_dim,
                        ).to(tl.float32)
                        state = state * ancestor_decay + ancestor_correction[:, None] * ancestor_key[None, :]
                    # The baseline sibling path reloads the parent's checkpoint
                    # page, which stores BF16; compose to the same boundary
                    # precision so node logits match the state-page trajectory.
                    state = state.to(checkpoint_ptr.dtype.element_ty).to(tl.float32)
                    last_walk_parent = parent
                    last_walk_state = state
            else:
                state = last_walk_state

        q = tl.load(
            q_ptr + src * stride_q_token + key_head * stride_q_head + offs_k,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            k_ptr + src * stride_k_token + key_head * stride_k_head + offs_k,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_ptr + src * stride_v_token + head * stride_v_head + offs_v,
            mask=live,
            other=0.0,
        ).to(tl.float32)
        if USE_QK_L2NORM:
            # Round to the input (BF16) dtype like l2norm_fwd: FP32 values
            # here change sibling logits and lower tree acceptance.
            q = (q * tl.rsqrt(tl.sum(q * q, axis=0) + NORM_EPS)).to(q_ptr.dtype.element_ty).to(tl.float32)
            k = (k * tl.rsqrt(tl.sum(k * k, axis=0) + NORM_EPS)).to(k_ptr.dtype.element_ty).to(tl.float32)
        # Consume the fused gating outputs (FP32 g, BF16 beta) exactly as
        # the baseline does; in-kernel softplus/sigmoid rounds differently.
        decay = tl.exp(
            tl.load(
                g_ptr + src * stride_g_token + head * stride_g_head,
                mask=live,
                other=0.0,
            ).to(tl.float32)
        )
        beta = tl.load(
            beta_ptr + src * stride_beta_token + head * stride_beta_head,
            mask=live,
            other=1.0,
        ).to(tl.float32)
        decayed_state = state * decay
        correction = (v - tl.sum(decayed_state * k[None, :], axis=1)) * beta
        state = decayed_state + correction[:, None] * k[None, :]
        output = tl.sum(state * (q * scale)[None, :], axis=1)
        tl.store(
            out_ptr + dst * stride_out_token + head * stride_out_head + offs_v,
            output,
            mask=live,
        )
        record = replay_ptr + row * stride_replay_page + head * stride_replay_head + local_slot * stride_replay_slot
        tl.store(record + offs_v * stride_replay_dim, correction, mask=live)
        # Replay-K writer count is specialization-dependent. Decay retains
        # the original all-tile self-visibility rule in either case.
        if not USE_QK_L2NORM:
            # Verify walks consume original K, so one value tile can write the
            # commit copy; commit is stream-ordered after this verify launch.
            tl.store(
                record + (V + offs_k) * stride_replay_dim,
                k,
                mask=live & (pid_v == 0),
            )
        else:
            # Indexed/normalized walks still consume replay K and require the
            # original self-visibility discipline.
            tl.store(record + (V + offs_k) * stride_replay_dim, k, mask=live)
        # Decay remains self-written by every tile: ancestor walks still read it.
        tl.store(record + (V + K) * stride_replay_dim, decay, mask=live)
        if HAS_SNAP:
            # Materialize the branch point: the carry after this node's
            # recurrence is what later jumps need; the masked store stays
            # unconditional (a runtime ``if`` would fault the vector core).
            self_index = tl.load(
                branch_index_ptr + row * MAX_S + local_slot,
                mask=live,
                other=-1,
            ).to(tl.int32)
            safe_self = tl.maximum(self_index, 0)
            snap_head_stride = V * K
            snap_row_stride = branches * (num_value_heads * snap_head_stride)
            tl.store(
                snapshot_pool_ptr
                + row.to(tl.int64) * snap_row_stride
                + safe_self.to(tl.int64) * (num_value_heads * snap_head_stride)
                + head.to(tl.int64) * snap_head_stride
                + offs_v[:, None] * K
                + offs_k[None, :],
                state,
                mask=live & (self_index >= 0),
            )
        prev_slot = tl.where(live, local_slot, prev_slot)


@triton.jit(do_not_specialize=["num_layers"])
def _tree_recover_commit_kernel(
    checkpoint_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    replay_ptr,
    replay_base_addrs_ptr,
    state_page_base_addrs_ptr,
    root_index_base_addrs_ptr,
    tree_row_base_addrs_ptr,
    state_page_ptr,
    path_ptr,
    accepted_ptr,
    tree_row_ptr,
    root_index_ptr,
    stride_state_head,
    stride_state_v,
    stride_state_k,
    stride_replay_page,
    stride_replay_head,
    stride_replay_slot,
    stride_replay_dim,
    stride_state_page_table,
    stride_path_row,
    stride_root_index,
    num_layers,
    num_value_heads: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    MAX_S: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Compose records on the accepted path and write every layer's page.

    One launch folds all GDN layers: the checkpoint pages and replay records
    live in per-layer buffers owned by the KV cache and the model runner,
    so their base addresses (and the padded checkpoint block strides) are
    gathered per layer from int64 tables instead of requiring a stacked copy.
    Explicit one-dimensional indexing keeps request rows outermost across
    Ascend Triton backends with different 3-D grid flattening orders (the
    chain commit's discipline).
    """
    pid = tl.program_id(0)
    value_tiles = tl.cdiv(V, BV)
    pid_v = pid % value_tiles
    pid_lhr = pid // value_tiles
    layer_head_tiles = num_layers * num_value_heads
    row = pid_lhr // layer_head_tiles
    pid_lhr %= layer_head_tiles
    layer = pid_lhr // num_value_heads
    head = pid_lhr % num_value_heads

    tree_row_base_addr = tl.load(tree_row_base_addrs_ptr + layer)
    tree_row_base = tree_row_base_addr.to(tl.pointer_type(tree_row_ptr.dtype.element_ty))
    if tl.load(tree_row_base + row) == 0:
        return
    accepted = tl.minimum(tl.maximum(tl.load(accepted_ptr + row), 1), MAX_S)
    # The destination root slot (state_pages[:, 0]) is not necessarily the
    # committed checkpoint after the previous tree accepted a deeper node.
    # Use the accepted-cursor page captured by the layer's own cache group.
    root_index_base_addr = tl.load(root_index_base_addrs_ptr + layer)
    root_index_base = root_index_base_addr.to(tl.pointer_type(root_index_ptr.dtype.element_ty))
    root_page = tl.load(root_index_base + row * stride_root_index).to(tl.int64)

    state_base_addr = tl.load(state_base_addrs_ptr + layer)
    state_block_stride = tl.load(state_block_strides_ptr + layer)
    state_ptr = state_base_addr.to(tl.pointer_type(checkpoint_ptr.dtype.element_ty))
    root_base = state_ptr + root_page * state_block_stride + head * stride_state_head
    replay_base_addr = tl.load(replay_base_addrs_ptr + layer)
    replay_ptr_base = replay_base_addr.to(tl.pointer_type(replay_ptr.dtype.element_ty))

    offs_k = tl.arange(0, BK)
    offs_v = pid_v * BV + tl.arange(0, BV)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_state = mask_v[:, None] & mask_k[None, :]
    initial = tl.load(
        root_base + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k,
        mask=mask_state,
        other=0.0,
    ).to(tl.float32)
    decay_product = tl.full([BK], 1.0, tl.float32)
    correction_sum = tl.zeros([BV, BK], tl.float32)

    # ``accepted`` includes the root record; path_ptr holds 1-based child
    # ids.  The runtime bound skips dead tail iterations every step.
    for reverse_offset in range(0, accepted):
        live = reverse_offset < accepted
        record_index = accepted - 1 - reverse_offset
        path_pos = record_index - 1
        safe_path_pos = tl.maximum(path_pos, 0)
        child_slot = tl.load(path_ptr + row * stride_path_row + safe_path_pos).to(tl.int64)
        slot = tl.where(record_index == 0, 0, child_slot)
        record = replay_ptr_base + row * stride_replay_page + head * stride_replay_head + slot * stride_replay_slot
        correction = tl.load(
            record + offs_v * stride_replay_dim,
            mask=mask_v & live,
            other=0.0,
        ).to(tl.float32)
        key = tl.load(
            record + (V + offs_k) * stride_replay_dim,
            mask=mask_k & live,
            other=0.0,
        ).to(tl.float32)
        decay = tl.load(record + (V + K) * stride_replay_dim, mask=live, other=1.0).to(tl.float32)
        correction_sum += correction[:, None] * (key * decay_product)[None, :]
        decay_product *= tl.where(live, decay, 1.0)

    safe_last = tl.maximum(accepted - 2, 0)
    final_slot = tl.where(
        accepted > 1,
        tl.load(path_ptr + row * stride_path_row + safe_last),
        0,
    )
    state_page_base_addr = tl.load(state_page_base_addrs_ptr + layer)
    state_page_base = state_page_base_addr.to(tl.pointer_type(state_page_ptr.dtype.element_ty))
    dst_page = tl.load(state_page_base + row * stride_state_page_table + final_slot).to(tl.int64)
    dst = state_ptr + dst_page * state_block_stride + head * stride_state_head
    state = initial * decay_product[None, :] + correction_sum
    tl.store(
        dst + offs_v[:, None] * stride_state_v + offs_k[None, :] * stride_state_k,
        state,
        mask=mask_state,
    )


def tree_recoverssm_verify(
    g: torch.Tensor,
    beta: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    root_state_indices: torch.Tensor,
    parent_slots: torch.Tensor,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    visit_order: torch.Tensor | None = None,
    chain_scratch: torch.Tensor | None = None,
    branch_index: torch.Tensor | None = None,
    snapshot_state: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify packed rows using read-only checkpoints and per-slot records.

    A visit order covers the full slot table in parent-before-child order.
    Only slots below each row's query width write outputs and replay records.
    """
    if q.ndim != 3 or k.shape != q.shape or v.ndim != 3:
        raise ValueError("q/k/v must be [T,HK,K], [T,HK,K], [T,HV,V]")
    tokens, hk, dk = q.shape
    _, hv, dv = v.shape
    rows, max_s = parent_slots.shape
    if query_start_loc.shape != (rows + 1,) or root_state_indices.numel() != rows:
        raise ValueError("tree row metadata has incompatible shape")
    if replay_cache.shape != (rows, hv, max_s, dv + dk + 1):
        raise ValueError("replay_cache must be [R,HV,S,V+K+1]")
    if checkpoint_state.shape[1:] != (hv, dv, dk):
        raise ValueError("checkpoint_state must be [P,HV,V,K]")
    if scale is None:
        scale = dk**-0.5
    if out is None:
        out = torch.empty((tokens, hv, dv), dtype=v.dtype, device=v.device)
    has_order = visit_order is not None
    if has_order:
        if visit_order.shape != (rows, max_s) or visit_order.dtype not in (torch.int32, torch.int64):
            raise ValueError("visit_order must be an integer [R,S] slot permutation")
        if visit_order.device != parent_slots.device:
            raise ValueError("visit_order must live on the parent_slots device")
    # Value-tile width: the forward chain walk keeps one live [BV, BK] tile,
    # so the widest dividing tile wins (fewer programs, one K-side load per
    # tile instead of per program).
    block_v = verify_block_v(dv)
    v_tiles = triton.cdiv(dv, block_v)
    has_snap = branch_index is not None or snapshot_state is not None
    if has_snap and (branch_index is None or snapshot_state is None):
        raise ValueError("branch_index and snapshot_state must be provided together")
    if has_snap:
        if branch_index.shape != (rows, max_s) or branch_index.dtype not in (torch.int32, torch.int64):
            raise ValueError("branch_index must be an integer [R,S] compact snapshot table")
        if branch_index.device != parent_slots.device:
            raise ValueError("branch_index must live on the parent_slots device")
        if (
            snapshot_state.ndim != 5
            or snapshot_state.shape[0] < rows
            or snapshot_state.shape[2:] != (hv, dv, dk)
            or snapshot_state.dtype != torch.float32
        ):
            raise ValueError("snapshot_state must be an FP32 [>=R, B, HV, V, K] branch-state pool")
        if snapshot_state.device != parent_slots.device:
            raise ValueError("snapshot_state must live on the parent_slots device")
        if not snapshot_state.is_contiguous():
            raise ValueError("snapshot_state must be contiguous (in-kernel derived strides)")
        if branch_index.stride(0) != max_s or not branch_index.is_contiguous():
            raise ValueError("branch_index must be a contiguous [R,S] table")
    if chain_scratch is None:
        raise ValueError("chain_scratch is required (the forward walk's per-program scratch)")
    if (
        chain_scratch.ndim != 4
        or tuple(chain_scratch.shape) != (rows, hv, v_tiles, max_s)
        or chain_scratch.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("chain_scratch must be an int32 [R, HV, V_TILES, S] per-program scratch")
    if chain_scratch.device != parent_slots.device:
        raise ValueError("chain_scratch must live on the parent_slots device")
    grid = (v_tiles, hv, rows)
    dummy = query_start_loc
    if dk != triton.next_power_of_2(dk):
        raise ValueError(f"RecoverSSM verify requires a power-of-two key head dim, got {dk}")
    _tree_recover_verify_kernel[grid](
        g.reshape(tokens, hv),
        beta.reshape(tokens, hv),
        q,
        k,
        v,
        checkpoint_state,
        replay_cache,
        query_start_loc,
        root_state_indices,
        parent_slots,
        branch_index if has_snap else dummy,
        snapshot_state if has_snap else replay_cache,
        visit_order if has_order else dummy,
        chain_scratch,
        out,
        float(scale),
        g.stride(-2),
        g.stride(-1),
        beta.stride(-2),
        beta.stride(-1),
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        checkpoint_state.stride(0),
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        replay_cache.stride(0),
        replay_cache.stride(1),
        replay_cache.stride(2),
        replay_cache.stride(3),
        out.stride(0),
        out.stride(1),
        parent_slots.stride(0),
        visit_order.stride(0) if has_order else 1,
        chain_scratch.stride(0),
        chain_scratch.stride(1),
        chain_scratch.stride(2),
        snapshot_state.shape[1] if has_snap else 1,
        num_key_heads=hk,
        num_value_heads=hv,
        K=dk,
        V=dv,
        MAX_S=max_s,
        BK=triton.next_power_of_2(dk),
        BV=block_v,
        USE_QK_L2NORM=use_qk_l2norm_in_kernel,
        NORM_EPS=TREE_QK_NORM_EPS,
        HAS_ORDER=has_order,
        HAS_SNAP=has_snap,
        num_warps=4,
    )
    return out


def _int64_address_table(tensors: list[torch.Tensor], stride0: bool = False) -> torch.Tensor:
    """Pack per-layer base addresses (or block strides) into an int64 table.

    The checkpoint pages and replay records live in per-layer buffers owned by
    the KV cache and the runner respectively, so a single commit
    launch gathers their addresses from these tables instead of stacking them
    (which would copy every layer's state every step).
    """
    if not tensors:
        raise ValueError("address table needs at least one layer")
    device = tensors[0].device
    values = [t.stride(0) if stride0 else t.data_ptr() for t in tensors]
    return torch.tensor(values, dtype=torch.int64, device=device)


class TreeCommitAddressCache:
    """Keep the last commit's device tables while all source addresses remain valid."""

    def __init__(self) -> None:
        self._key: tuple | None = None
        self._tables: dict[str, torch.Tensor] = {}

    def get(
        self,
        layer_names: list[str],
        checkpoints: list[torch.Tensor],
        replays: list[torch.Tensor],
        group_indices: list[int],
        group_tables: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        # Views can change size across graph batches without changing addresses.
        # Reading device, pointer and strides only inspects host metadata.
        key = (
            tuple(layer_names),
            tuple(group_indices),
            tuple((t.device, t.data_ptr(), t.stride()) for t in checkpoints),
            tuple((t.device, t.data_ptr(), t.stride()) for t in replays),
            tuple((t.device, t.data_ptr(), t.stride()) for group in group_tables for t in group),
        )
        if key != self._key:
            # Expand shared group metadata only when rebuilding the device tables.
            pages = [group_tables[i][0] for i in group_indices]
            roots = [group_tables[i][1] for i in group_indices]
            masks = [group_tables[i][2] for i in group_indices]
            self._tables = {
                "state_base_addrs": _int64_address_table(checkpoints),
                "state_block_strides": _int64_address_table(checkpoints, stride0=True),
                "replay_base_addrs": _int64_address_table(replays),
                "state_page_base_addrs": _int64_address_table(pages),
                "root_index_base_addrs": _int64_address_table(roots),
                "tree_row_base_addrs": _int64_address_table(masks),
            }
            self._key = key
        return self._tables


def tree_recoverssm_commit(
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    state_pages: torch.Tensor,
    root_state_indices: torch.Tensor,
    path_node_ids: torch.Tensor,
    accepted_records: torch.Tensor,
    tree_rows: torch.Tensor,
    state_base_addrs: torch.Tensor,
    state_block_strides: torch.Tensor,
    replay_base_addrs: torch.Tensor,
    state_page_base_addrs: torch.Tensor,
    root_index_base_addrs: torch.Tensor,
    tree_row_base_addrs: torch.Tensor,
) -> None:
    """Commit an accepted path into every layer's destination page table.

    ``path_node_ids`` contains 1-based child node ids; the state table is
    ``[R,S]`` and therefore destination slot is the node id itself.
    ``accepted_records`` includes the root record (root-only is 1) and excludes
    the sampler's trailing bonus record. ``root_state_indices`` identifies the
    committed checkpoint page selected by the previous accepted cursor.
    ``checkpoint_state``/``replay_cache`` are reference tensors that only
    provide dtype and non-block strides; ``state_base_addrs`` and
    ``replay_base_addrs`` select each layer's storage, and
    ``state_block_strides`` carries each layer's (padded) page stride.
    Cache groups own different tree tables, so the state-page, accepted-root
    and live-row addresses are also selected per layer.  Their shapes and
    strides match the reference tensors, while their contents need not.
    """
    rows = state_pages.shape[0]
    if root_state_indices.ndim != 1 or root_state_indices.shape[0] != rows:
        raise ValueError("root_state_indices must have one page index per tree row")
    _, hv, dv, dk = checkpoint_state.shape
    num_layers = state_base_addrs.shape[0]
    address_tables = (
        state_base_addrs,
        state_block_strides,
        replay_base_addrs,
        state_page_base_addrs,
        root_index_base_addrs,
        tree_row_base_addrs,
    )
    if any(table.shape != (num_layers,) or table.dtype != torch.int64 for table in address_tables):
        raise ValueError("state/replay/tree address tables must be int64 [L] tensors")
    max_s = replay_cache.shape[2]
    block_v = min(triton.next_power_of_2(dv), 32)
    value_tiles = triton.cdiv(dv, block_v)
    grid = (value_tiles * num_layers * hv * rows,)
    _tree_recover_commit_kernel[grid](
        checkpoint_state,
        state_base_addrs,
        state_block_strides,
        replay_cache,
        replay_base_addrs,
        state_page_base_addrs,
        root_index_base_addrs,
        tree_row_base_addrs,
        state_pages,
        path_node_ids,
        accepted_records,
        tree_rows,
        root_state_indices,
        checkpoint_state.stride(1),
        checkpoint_state.stride(2),
        checkpoint_state.stride(3),
        replay_cache.stride(0),
        replay_cache.stride(1),
        replay_cache.stride(2),
        replay_cache.stride(3),
        state_pages.stride(0),
        path_node_ids.stride(0),
        root_state_indices.stride(0),
        num_layers,
        num_value_heads=hv,
        K=dk,
        V=dv,
        MAX_S=max_s,
        BK=triton.next_power_of_2(dk),
        BV=block_v,
        num_warps=4,
    )


# Chain-first (preorder DFS) slot visitation order for RecoverSSM verify.
#
# The record kernel's slot scan pays a walk whenever the next slot's parent is
# neither the previous slot (register carry) nor the cached walk parent.  A
# preorder DFS order maximizes carries: it follows parent-child chains to the
# leaf before moving to the next sibling subtree, so the few remaining jumps
# land on shallow branch points.
#
# Everything derives from the ``[R, S]`` parent-slot table alone, in one launch
# per step (grid = one program per row, one warp):
#
# * ``first_child``/``next_sibling`` are rebuilt with two ``[BS, BS]`` masked
#   min-reductions over the parent table (children ranked by slot id, matching
#   the host reference);
# * the preorder sequence is then chased scalar-style (``[1]``-shaped tiles):
#   descend to the first child, else take the next sibling, else climb
#   ancestors until one has a next sibling.  The traversal uses scalar-indexed
#   loads in static loops and touches memory only O(S) times;
# * slots unreachable from the root (second roots in padded tables) are
#   appended at the tail, where the verify kernel's live mask ignores them.


@triton.jit
def _tree_visit_order_kernel(
    parent_ptr,
    order_ptr,
    branch_ptr,
    scratch_ptr,
    stride_parent_row,
    stride_order_row,
    stride_branch_row,
    stride_scratch_row,
    branches_cap,
    S: tl.constexpr,
    BS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BS)
    live = offs < S
    par = tl.load(parent_ptr + row * stride_parent_row + offs, mask=live, other=-1).to(tl.int32)

    # first_child[p] = smallest slot c>0 with parent[c] == p; scratch[:S]
    # holds first_child, scratch[S:2S] holds next_sibling.
    is_child = (par[None, :] == offs[:, None]) & live[None, :] & (offs[None, :] > 0)
    first_child = tl.min(tl.where(is_child, offs[None, :], BS), axis=1)
    # Sibling matching compares parent VALUES, so nodes without a parent
    # (the root and unreachable second roots) must be excluded explicitly or
    # they pair up as phantom siblings.
    same_parent = (
        (par[None, :] == par[:, None])
        & (par[:, None] >= 0)
        & (offs[None, :] > offs[:, None])
        & live[None, :]
        & live[:, None]
    )
    next_sibling = tl.min(tl.where(same_parent, offs[None, :], BS), axis=1)
    fc_base = scratch_ptr + row * stride_scratch_row
    tl.store(fc_base + offs, first_child, mask=live)
    tl.store(fc_base + S + offs, next_sibling, mask=live)

    # Branch-point table: slots with >=2 live children get a compact
    # snapshot rank (capped at ``branches_cap``); overflow keeps -1.  One
    # masked reduction over the materialized ``is_child`` — no extra launch.
    child_count = tl.sum(tl.where(is_child, 1, 0), axis=1)
    is_branch = (child_count >= 2) & live
    below = (offs[None, :] < offs[:, None]) & is_branch[None, :]
    branch_rank = tl.sum(tl.where(below, 1, 0), axis=1)
    branch_index = tl.where(is_branch & (branch_rank < branches_cap), branch_rank, -1)
    tl.store(branch_ptr + row * stride_branch_row + offs, branch_index, mask=live)

    # Scalar preorder chase in [1]-shaped tiles (vector gathers in loops do
    # not lower on this frontend; scalar loads in static loops do).
    # "None" sentinels: -1 in registers, BS in the stored fc/ns tables.
    lane1 = tl.arange(0, 1)
    par_row = parent_ptr + row * stride_parent_row
    ns_base = fc_base + S
    visited = offs[None, :] == 0
    tl.store(order_ptr + row * stride_order_row + lane1, tl.full([1], 0, tl.int32))
    current = tl.zeros([1], tl.int32)
    chase_ok = tl.full([1], 1, tl.int1)
    for position in range(1, S):
        fc_cur = tl.load(fc_base + current).to(tl.int32)
        ns_cur = tl.load(ns_base + current).to(tl.int32)
        nxt = tl.where(fc_cur < S, fc_cur, tl.where(ns_cur < S, ns_cur, -1))
        # Climb ancestors until one has a next sibling; parents sit at
        # smaller slot ids, so current+1 steps bound the loop.

        climb = (fc_cur >= S) & (ns_cur >= S)
        cursor = tl.load(par_row + current, mask=climb, other=-1).to(tl.int32)
        # 0-d scalar loop bound (the frontend only accepts scalar range
        # bounds; a [1]-tile bound trips an MLIR assertion).
        climb_bound = tl.sum(current) + 1
        for _ in range(0, climb_bound):
            # Both bounds: parents are slot ids in [-1, S), so a corrupt
            # out-of-range entry must fail to step rather than read OOB
            # (mirrors the fc/ns < S sentinels below).
            stepping = climb & (cursor >= 0) & (cursor < S)
            ns_up = tl.load(ns_base + cursor, mask=stepping, other=-1).to(tl.int32)
            resolved = stepping & (ns_up < S) & (ns_up >= 0)
            nxt = tl.where(resolved, ns_up, nxt)
            climb = stepping & (~resolved)
            cursor = tl.load(par_row + cursor, mask=climb, other=-1).to(tl.int32)
        # Tail fallback for slots unreachable from the root; once the chase
        # ends it stays ended, so later positions only fall back.
        nxt = tl.where(chase_ok, nxt, tl.full([1], -1, tl.int32))
        take_chase = nxt >= 0
        fallback = tl.min(tl.where(~visited, offs[None, :], BS), axis=1)
        slot = tl.where(take_chase, nxt, fallback)
        slot = tl.minimum(slot, S - 1)
        tl.store(order_ptr + row * stride_order_row + position + lane1, slot)
        visited = visited | (offs[None, :] == slot)
        chase_ok = chase_ok & take_chase
        current = tl.where(take_chase, slot, current)


def build_tree_visit_order(
    parent_slots: torch.Tensor,
    branch_idx: torch.Tensor | None = None,
    branches_cap: int = 8,
) -> torch.Tensor:
    """Compute the chain-first visitation order for ``[R, S]`` parent slots.

    Returns an int32 ``[R, S]`` tensor whose rows list the slots in preorder.
    When ``branch_idx`` is given (an int32 ``[R, S]`` out tensor), the same
    launch also fills the compact branch-point table consumed by the verify
    kernel's snapshot path.  Production wiring should launch the kernel
    directly against graph-stable order/scratch buffers; this helper
    allocates fresh tensors for tests and benchmarks.
    """
    if parent_slots.ndim != 2:
        raise ValueError("parent_slots must be [R, S]")
    rows, slots = parent_slots.shape
    device = parent_slots.device
    order = torch.empty((rows, slots), dtype=torch.int32, device=device)
    scratch = torch.empty((rows, 2 * slots), dtype=torch.int32, device=device)
    if branch_idx is None:
        branch_idx = torch.empty((rows, slots), dtype=torch.int32, device=device)
    _tree_visit_order_kernel[(rows,)](
        parent_slots,
        order,
        branch_idx,
        scratch,
        parent_slots.stride(0),
        order.stride(0),
        branch_idx.stride(0),
        scratch.stride(0),
        branches_cap,
        S=slots,
        BS=triton.next_power_of_2(slots),
        num_warps=1,
    )
    return order
