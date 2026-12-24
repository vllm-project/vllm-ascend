# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch

from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    TreeRecoverWorkspace,
    build_tree_visit_order,
    tree_recoverssm_verify,
    verify_block_v,
)


def reference_records(pool, q, k, v, g, beta, parent_slots, roots, query_start_loc, widths, scale):
    """Compute each live state directly from its parent's FP64 host state."""
    tokens, hk, dk = q.shape
    _, hv, dv = v.shape
    rows, slots = parent_slots.shape
    pool, q, k, v, g, beta = (x.cpu().double() for x in (pool, q, k, v, g, beta))
    heads = torch.arange(hv) * hk // hv
    out = torch.zeros((tokens, hv, dv), dtype=torch.float64)
    records = torch.zeros((rows, hv, slots, dv + dk + 1), dtype=torch.float64)
    starts = query_start_loc.cpu().tolist()
    parents = parent_slots.cpu().tolist()
    root_pages = roots.cpu().tolist()
    for row, width in enumerate(widths):
        states = []
        for slot in range(width):
            cell = starts[row] + slot
            parent = parents[row][slot]
            state = pool[root_pages[row]] if parent < 0 else states[parent]
            decay = g[cell].exp()
            decayed = state * decay[:, None, None]
            key = k[cell, heads]
            prediction = torch.einsum("hvk,hk->hv", decayed, key)
            correction = (v[cell] - prediction) * beta[cell, :, None]
            state = decayed + correction[:, :, None] * key[:, None, :]
            states.append(state)
            out[cell] = torch.einsum("hvk,hk->hv", state, q[cell, heads] * scale)
            records[row, :, slot] = torch.cat((correction, key, decay[:, None]), dim=1)
    return out, records


def ragged_verification():
    """Create a clipped tree whose last live sibling follows two dead DFS slots."""
    device = torch.device("npu")
    slots = 12
    active = [12, 8, 5, 3, 0]
    rows = len(active)

    tables = []
    for width in active:
        # Scheduler clipping shortens the query offsets but keeps the full
        # parent table. Other ragged rows model explicitly disconnected tails.
        table = [-1] + [(slot - 1) // 2 if slot < 6 else slot - 1 for slot in range(1, slots)]
        if width != 3:
            table[width:] = [-1] * (slots - width)
        tables.append(table)
    parent_slots = torch.tensor(tables, dtype=torch.int32, device=device)
    branch_dev = torch.empty_like(parent_slots)
    orders = build_tree_visit_order(parent_slots, branch_idx=branch_dev)
    hk = hv = 2
    dk, dv = 16, 32
    scale = dk**-0.5
    offsets = [0]
    for width in active:
        offsets.append(offsets[-1] + width)
    tokens = offsets[-1]
    qsl_partial = torch.tensor(offsets, dtype=torch.int32, device=device)
    roots = torch.arange(rows, dtype=torch.int32, device=device)
    torch.manual_seed(20261204)
    pool = torch.randn(rows + 4, hv, dv, dk, device=device)
    v_tiles = (dv + verify_block_v(dv) - 1) // verify_block_v(dv)
    chain_scratch = torch.zeros((rows, hv, v_tiles, slots), dtype=torch.int32, device=device)
    snapshot = TreeRecoverWorkspace(rows, slots, hv, dv, dk, device).snapshots

    q = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    k = (torch.randn(tokens, hk, dk, device=device) * scale).to(torch.bfloat16)
    v = torch.randn(tokens, hv, dv, device=device).to(torch.bfloat16)
    g = -torch.rand(tokens, hv, device=device).float() * 0.4
    beta = torch.rand(tokens, hv, device=device).to(torch.bfloat16)

    def run(*, snapshots):
        replay = torch.full((rows, hv, slots, dv + dk + 1), 7.0, dtype=torch.float32, device=device)
        out = tree_recoverssm_verify(
            g,
            beta,
            q,
            k,
            v,
            checkpoint_state=pool,
            replay_cache=replay,
            query_start_loc=qsl_partial,
            root_state_indices=roots,
            parent_slots=parent_slots,
            scale=scale,
            use_qk_l2norm_in_kernel=False,
            visit_order=orders,
            chain_scratch=chain_scratch,
            branch_index=branch_dev if snapshots else None,
            snapshot_state=snapshot if snapshots else None,
        )
        torch.npu.synchronize()
        return out, replay

    # The independent reference scans live slot ids in increasing order.
    expected_out, records = reference_records(pool, q, k, v, g, beta, parent_slots, roots, qsl_partial, active, scale)
    return SimpleNamespace(
        pool=pool,
        roots=roots,
        widths=active,
        orders=orders,
        expected_out=expected_out,
        records=records,
        run=run,
    )
