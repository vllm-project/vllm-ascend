# SPDX-License-Identifier: Apache-2.0
"""RecoverSSM record-based tree verification coverage.

Three checks for MegaTree with ``use_replayssm`` enabled:

1. the Triton verifier matches a host reference of the gated-delta-rule tree
   recurrence, writes one compact FP32 record per node (correction / key /
   decay) and leaves the committed checkpoint pages bit-for-bit untouched;
2. the commit kernel composes only the accepted root-to-leaf path into the
   destination checkpoint page, with the memory footprint of records instead
   of per-node full state pages;
3. the GDN metadata builder routes the flag (``tree_recoverssm`` tables,
   local parent slots, accepted-cursor root pages, per-layer replay storage) without
   touching the baseline verify plan, and BS1 tree replay reuses the
   graph-stable ``[base, length]`` view instead of issuing a device copy.
"""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.attention.tree_attention.gdn_tree import AscendGdnTreeMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    TreeCommitAddressCache,
    TreeRecoverPool,
    TreeRecoverWorkspace,
    _int64_address_table,
    build_tree_visit_order,
    tree_recoverssm_commit,
    tree_recoverssm_verify,
    verify_block_v,
)
from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState

_DRAFT_DEPTH = 15
_TREE_WIDTH = 4  # Root and three sibling candidates.
_CONV_WIDTH = 2
_HEAD_DIM = 64
_SENTINEL = 777.0


def _reference_records(pool, q, k, v, g, beta, parent_slots, roots, query_start_loc, widths, scale):
    """Host mirror of ``_tree_recover_verify_kernel`` in float64.

    Returns the per-slot records ``(correction, key, decay)`` and outputs.
    ``records`` mirrors the ``[R, HV, S, V + K + 1]`` replay cache layout.
    """
    tokens, hk, dk = q.shape
    _, hv, dv = v.shape
    slots = parent_slots.shape[1]
    pool = pool.cpu().double()
    q, k, v = q.cpu().double(), k.cpu().double(), v.cpu().double()
    # Mirror the production gating contract: FP32 log-decay g from the fused
    # host op and its sigmoid beta output, consumed verbatim by the kernel.
    g = g.cpu().double()
    beta = beta.cpu().double()
    out = torch.zeros((tokens, hv, dv), dtype=torch.float64)
    records = torch.zeros((parent_slots.shape[0], hv, slots, dv + dk + 1), dtype=torch.float64)
    qsl = query_start_loc.cpu().tolist()
    parents = parent_slots.cpu().tolist()
    for row, width in enumerate(widths):
        root_state = pool[roots[row].item()].double()  # [HV, V, K]
        state = root_state.clone()
        prev_slot = -1
        for slot in range(slots):
            live = slot < width
            parent = parents[row][slot]
            if live and parent != prev_slot:
                # Reconstruct from the immutable root and the ancestor chain.
                decay_product = torch.ones(hv, dk, dtype=torch.float64)
                correction_sum = torch.zeros((hv, dv, dk), dtype=torch.float64)
                cursor = parent
                while cursor >= 0:
                    record = records[row, :, cursor]
                    correction_sum += record[:, :dv, None] * (record[:, dv : dv + dk] * decay_product)[:, None, :]
                    decay_product = decay_product * record[:, dv + dk, None]
                    cursor = parents[row][cursor]
                state = root_state * decay_product[:, None, :] + correction_sum
            if live:
                cell = qsl[row] + slot
                for head in range(hv):
                    key_head = head * hk // hv
                    decay = torch.exp(g[cell, head])
                    beta_h = beta[cell, head]
                    s = state[head]  # [V, K]
                    qh = q[cell, key_head].double()
                    kh = k[cell, key_head].double()
                    vh = v[cell, head].double()
                    decayed = s * float(decay)
                    correction = (vh - decayed @ kh) * float(beta_h)
                    s = decayed + correction[:, None] * kh[None, :]
                    out[cell, head] = s @ (qh * scale)
                    records[row, head, slot, :dv] = correction
                    records[row, head, slot, dv : dv + dk] = kh
                    records[row, head, slot, dv + dk] = float(decay)
                    state[head] = s
            prev_slot = slot if live else prev_slot
    return out, records


def _reference_commit(pool, records, state_pages, roots, path_node_ids, accepted, row):
    """Host mirror of ``_tree_recover_commit_kernel`` for one row."""
    _, hv, slots, tail = records.shape
    # The record tail is V + K + 1; V and K come from the state pool shape.
    pool = pool.cpu().double()
    records = records.cpu().double()
    dk = pool.shape[-1]
    dv = pool.shape[-2]
    root_state = pool[roots[row].item()].double()
    decay_product = torch.ones(hv, dk, dtype=torch.float64)
    correction_sum = torch.zeros((hv, dv, dk), dtype=torch.float64)
    for reverse_offset in range(slots):
        record_index = accepted - 1 - reverse_offset
        if record_index < 0:
            break
        slot = 0 if record_index == 0 else int(path_node_ids[row, record_index - 1])
        record = records[row, :, slot]
        correction_sum += record[:, :dv, None] * (record[:, dv : dv + dk] * decay_product)[:, None, :]
        decay_product = decay_product * record[:, dv + dk, None]
    final_slot = int(path_node_ids[row, accepted - 2]) if accepted > 1 else 0
    dst_page = int(state_pages[row, final_slot])
    return (root_state * decay_product[:, None, :] + correction_sum), dst_page


def _commit_single_layer(pool, replay_cache, state_pages, roots, path_node_ids, accepted, tree_rows):
    tree_recoverssm_commit(
        checkpoint_state=pool,
        replay_cache=replay_cache,
        state_pages=state_pages,
        root_state_indices=roots,
        path_node_ids=path_node_ids,
        accepted_records=accepted,
        tree_rows=tree_rows,
        state_base_addrs=_int64_address_table([pool]),
        state_block_strides=_int64_address_table([pool], stride0=True),
        replay_base_addrs=_int64_address_table([replay_cache]),
        state_page_base_addrs=_int64_address_table([state_pages]),
        root_index_base_addrs=_int64_address_table([roots]),
        tree_row_base_addrs=_int64_address_table([tree_rows]),
    )
    torch.npu.synchronize()


@pytest.mark.e2e_coverage(
    arch="mamba_ssm", feature="spec_decode", parallel="", deploy="", hardware="A2", quantization="BF16"
)
@pytest.mark.parametrize("prefill_first", [False, True])
def test_recoverssm_model_commit_preserves_each_layers_records(prefill_first):
    device = torch.device("npu")
    workspace = TreeRecoverPool().reserve(["a", "b"], 1, 3, (1, 32, 16), device)
    state = AscendTreeMambaHybridModelState.__new__(AscendTreeMambaHybridModelState)
    state._tree_commit_addresses = TreeCommitAddressCache()
    layers = {}
    state.attn_metadata = {}
    for i, name in enumerate(("a", "b")):
        checkpoint = torch.zeros(5, 1, 32, 16, device=device)
        checkpoint[i].fill_(i + 1)
        layers[name] = SimpleNamespace(kv_cache=(None, checkpoint))
        spec = SimpleNamespace(
            tree_recoverssm=True,
            tree_recover_workspace=workspace,
            tree_state_pages=torch.tensor([[2, 1, 3 + i]], dtype=torch.int32, device=device),
            tree_root_state_indices=torch.tensor([i], dtype=torch.int32, device=device),
            tree_row_mask=torch.ones(1, dtype=torch.bool, device=device),
        )
        state.attn_metadata[name] = SimpleNamespace(
            spec_decode_metadata=spec,
            spec_sequence_indices=torch.tensor([int(prefill_first)], dtype=torch.long, device=device),
        )
        # Unit decay and unit key. Only the root and the second child are accepted.
        replay = workspace.replays[name].fill_(1)
        replay[:, :, 0, :32].fill_(i + 1)
        replay[:, :, 1, :32].fill_(99)
        replay[:, :, 2, :32].fill_(i + 2)

    state.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))
    acceptance = SimpleNamespace(
        path_node_ids=torch.tensor(
            [[-1, -1], [2, -1]] if prefill_first else [[2, -1]], dtype=torch.long, device=device
        ),
        num_sampled=torch.tensor([0, 2] if prefill_first else [2], dtype=torch.int32, device=device),
    )
    state.commit_tree_recoverssm(acceptance)
    for i, name in enumerate(("a", "b")):
        expected = torch.zeros(5, 1, 32, 16)
        expected[i].fill_(i + 1)
        expected[3 + i].fill_(3 * i + 4)
        torch.testing.assert_close(layers[name].kv_cache[1].cpu(), expected, rtol=0, atol=0)


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_recoverssm_records_match_reference_and_checkpoint_stays_read_only():
    device = torch.device("npu")
    torch.manual_seed(20261128)
    rows, slots = 2, _TREE_WIDTH
    widths = [4, 3]  # Row 1 is ragged: the kernel's live mask skips its tail.
    tokens = sum(widths)
    hk = hv = 2
    dk, dv = 16, 32
    scale = dk**-0.5

    # Page map: 20/21 are read-only checkpoints; destinations 22..25 and 0..4
    # stay sentinel until the commit kernel writes exactly one of them.
    num_pages = 26
    pool = torch.full((num_pages, hv, dv, dk), _SENTINEL, dtype=torch.float32, device=device)
    checkpoint = {
        page: torch.arange(hv * dv * dk, dtype=torch.float32).view(hv, dv, dk) / 128.0 + page for page in (20, 21)
    }
    for page, state in checkpoint.items():
        pool[page].copy_(state)

    # Local parent SLOT ids (root -1): row 0 has a sibling reload, row 1
    # reloads from the root twice; the tail of row 1 is dead.
    parent_slots = torch.tensor([[-1, 0, 0, 1], [-1, 0, 0, -1]], dtype=torch.int32, device=device)
    roots = torch.tensor([20, 21], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 4, 7], dtype=torch.int32, device=device)
    state_pages = torch.tensor([[22, 0, 1, 2], [23, 3, 4, 5]], dtype=torch.int32, device=device)

    q = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    k = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    v = torch.randn(tokens, hv, dv, device=device).to(torch.bfloat16)
    a = (torch.randn(tokens, hv, device=device) * 0.3).float()
    b = (torch.randn(tokens, hv, device=device) * 0.5).float()
    a_log = torch.randn(hv, device=device) * 0.1 - 1.0
    dt_bias = torch.randn(hv, device=device) * 0.1

    # Host-side fused gating, as DeviceOperator.fused_gdn_gating produces:
    # g in FP32, beta = sigmoid(b) stored in b's dtype.
    x = a.double() + dt_bias.double()
    softplus = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
    g = (-a_log.double().exp() * softplus).float()
    beta = torch.sigmoid(b.double()).to(b.dtype)

    ref_out, ref_records = _reference_records(
        pool.clone(), q, k, v, g, beta, parent_slots, roots, query_start_loc, widths, scale
    )

    v_tiles = (dv + verify_block_v(dv) - 1) // verify_block_v(dv)

    cs = torch.zeros((rows, hv, v_tiles, slots), dtype=torch.int32, device=device)

    replay_cache = torch.zeros((rows, hv, slots, dv + dk + 1), dtype=torch.float32, device=device)
    out = tree_recoverssm_verify(
        g,
        beta,
        q,
        k,
        v,
        checkpoint_state=pool,
        replay_cache=replay_cache,
        query_start_loc=query_start_loc,
        root_state_indices=roots,
        parent_slots=parent_slots,
        chain_scratch=cs,
        scale=scale,
        use_qk_l2norm_in_kernel=False,
    )
    torch.npu.synchronize()

    # The verify pass writes records and outputs only: the checkpoint stays
    # bit-for-bit read-only and no state page is materialized yet.
    torch.testing.assert_close(out.cpu().double(), ref_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(replay_cache.cpu().double(), ref_records, rtol=1e-3, atol=1e-3)

    # The forward chain walk (per-program scratch, root->parent record
    # order) composes the same states with one live tile; outputs and
    # records stay within the reference tolerance of the backward form.
    chain_scratch = torch.zeros((rows, hv, 1, slots), dtype=torch.int32, device=device)
    forward_cache = torch.zeros_like(replay_cache)
    forward_out = tree_recoverssm_verify(
        g,
        beta,
        q,
        k,
        v,
        checkpoint_state=pool,
        replay_cache=forward_cache,
        query_start_loc=query_start_loc,
        root_state_indices=roots,
        parent_slots=parent_slots,
        scale=scale,
        use_qk_l2norm_in_kernel=False,
        chain_scratch=chain_scratch,
    )
    torch.npu.synchronize()
    torch.testing.assert_close(forward_out.cpu().double(), ref_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(forward_cache.cpu().double(), ref_records, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(forward_out.cpu().double(), out.cpu().double(), rtol=1e-3, atol=1e-3)

    for page in (20, 21):
        assert torch.equal(pool[page].cpu(), checkpoint[page]), f"checkpoint page {page} was modified"
    for page in range(num_pages):
        if page in (20, 21):
            continue
        assert (pool[page] == _SENTINEL).all(), f"page {page} was written during verification"

    # Accept 3 records on row 0 (root -> slot 1 -> slot 3) and 2 on row 1.
    path_node_ids = torch.tensor([[1, 3, 0, 0], [1, 0, 0, 0]], dtype=torch.int32, device=device)
    accepted = torch.tensor([3, 2], dtype=torch.int32, device=device)
    tree_rows = torch.tensor([True, True], dtype=torch.bool, device=device)
    ref_state_0, dst_0 = _reference_commit(pool, ref_records, state_pages, roots, path_node_ids, 3, 0)
    ref_state_1, dst_1 = _reference_commit(pool, ref_records, state_pages, roots, path_node_ids, 2, 1)
    _commit_single_layer(pool, replay_cache, state_pages, roots, path_node_ids, accepted, tree_rows)
    torch.testing.assert_close(pool[dst_0].cpu().double(), ref_state_0, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(pool[dst_1].cpu().double(), ref_state_1, rtol=1e-3, atol=1e-3)
    for page in range(num_pages):
        if page in (20, 21, dst_0, dst_1):
            continue
        assert (pool[page] == _SENTINEL).all(), f"page {page} was written during commit"

    # The single-launch form folds layers from distinct cache groups.  Give
    # the second layer different state-page and root tables: sharing the
    # first group's tables (the production regression this covers) would
    # read the wrong checkpoint and write the wrong destination pages.
    pool_b = pool.clone()
    for page in range(num_pages):
        if page not in (20, 21):
            pool_b[page].fill_(_SENTINEL)
    replay_b = replay_cache.clone()
    state_pages_b = torch.tensor([[24, 6, 7, 8], [25, 9, 10, 11]], dtype=torch.int32, device=device)
    roots_b = torch.tensor([21, 20], dtype=torch.int32, device=device)
    ref_state_b0, dst_b0 = _reference_commit(pool_b, ref_records, state_pages_b, roots_b, path_node_ids, 3, 0)
    ref_state_b1, dst_b1 = _reference_commit(pool_b, ref_records, state_pages_b, roots_b, path_node_ids, 2, 1)
    tree_recoverssm_commit(
        checkpoint_state=pool,
        replay_cache=replay_cache,
        state_pages=state_pages,
        root_state_indices=roots,
        path_node_ids=path_node_ids,
        accepted_records=accepted,
        tree_rows=tree_rows,
        state_base_addrs=_int64_address_table([pool, pool_b]),
        state_block_strides=_int64_address_table([pool, pool_b], stride0=True),
        replay_base_addrs=_int64_address_table([replay_cache, replay_b]),
        state_page_base_addrs=_int64_address_table([state_pages, state_pages_b]),
        root_index_base_addrs=_int64_address_table([roots, roots_b]),
        tree_row_base_addrs=_int64_address_table([tree_rows, tree_rows]),
    )
    torch.npu.synchronize()
    torch.testing.assert_close(pool[dst_0].cpu().double(), ref_state_0, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(pool[dst_1].cpu().double(), ref_state_1, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(pool_b[dst_b0].cpu().double(), ref_state_b0, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(pool_b[dst_b1].cpu().double(), ref_state_b1, rtol=1e-3, atol=1e-3)


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_recoverssm_parent_grouped_visit_order_matches_reference():
    """A parent-grouped (topological) visitation order preserves the records.

    The verify scan may visit slots in any parent-before-child permutation;
    grouping by parent keeps siblings adjacent so the sibling state cache
    hits and ancestor walks stay shallow.  Outputs and records must stay
    within the same tolerance band as the slot-order scan.
    """
    device = torch.device("npu")
    torch.manual_seed(20261129)
    rows, slots = 1, 6
    tokens = slots
    hk = hv = 2
    dk, dv = 16, 32
    scale = dk**-0.5
    pool = torch.randn(8, hv, dv, dk, device=device)
    roots = torch.tensor([3], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    # slot4 is a second child of slot0 and slot5 a child of slot2, so the
    # parent-grouped order [0, 1, 2, 4, 3, 5] is a non-identity permutation.
    parent_slots = torch.tensor([[-1, 0, 0, 1, 0, 2]], dtype=torch.int32, device=device)
    key = (parent_slots + 1).to(torch.float32) * slots + torch.arange(slots, device=device, dtype=torch.float32)
    visit_order = torch.argsort(key, dim=1).to(torch.int32)
    assert visit_order.cpu().tolist() == [[0, 1, 2, 4, 3, 5]]

    q = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    k = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    v = torch.randn(tokens, hv, dv, device=device).to(torch.bfloat16)
    g = -torch.rand(tokens, hv, device=device).float() * 0.4
    beta = torch.rand(tokens, hv, device=device).to(torch.bfloat16)

    ref_out, ref_records = _reference_records(
        pool.clone(), q, k, v, g, beta, parent_slots, roots, query_start_loc, [slots], scale
    )

    outs = {}
    for tag, order in (("slot", None), ("parent", visit_order)):
        v_tiles = (dv + verify_block_v(dv) - 1) // verify_block_v(dv)
        cs = torch.zeros((rows, hv, v_tiles, slots), dtype=torch.int32, device=device)
        replay = torch.zeros((rows, hv, slots, dv + dk + 1), dtype=torch.float32, device=device)
        outs[tag] = (
            tree_recoverssm_verify(
                g,
                beta,
                q,
                k,
                v,
                checkpoint_state=pool,
                replay_cache=replay,
                query_start_loc=query_start_loc,
                root_state_indices=roots,
                parent_slots=parent_slots,
                chain_scratch=cs,
                scale=scale,
                use_qk_l2norm_in_kernel=False,
                visit_order=order,
            ),
            replay,
        )
        torch.npu.synchronize()
        torch.testing.assert_close(outs[tag][0].cpu().double(), ref_out, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(outs[tag][1].cpu().double(), ref_records, rtol=1e-3, atol=1e-3)

    # The permutation only reshuffles carry/walk/cache mixing, so both scans
    # stay close to each other as well.
    torch.testing.assert_close(outs["parent"][0].cpu().double(), outs["slot"][0].cpu().double(), rtol=1e-2, atol=1e-2)

    with pytest.raises(ValueError):
        tree_recoverssm_verify(
            g,
            beta,
            q,
            k,
            v,
            checkpoint_state=pool,
            replay_cache=torch.zeros((rows, hv, slots, dv + dk + 1), dtype=torch.float32, device=device),
            query_start_loc=query_start_loc,
            root_state_indices=roots,
            parent_slots=parent_slots,
            visit_order=visit_order[:, :4],
            chain_scratch=cs,
        )
    with pytest.raises(ValueError):
        tree_recoverssm_verify(
            g,
            beta,
            q,
            k,
            v,
            checkpoint_state=pool,
            replay_cache=torch.zeros((rows, hv, slots, dv + dk + 1), dtype=torch.float32, device=device),
            query_start_loc=query_start_loc,
            root_state_indices=roots,
            parent_slots=parent_slots,
            visit_order=visit_order.to(torch.float32),
            chain_scratch=cs,
        )


def _host_preorder(parents):
    """Chain-first preorder DFS reference: subtree of slot 0 first, then any
    slots unreachable from the root appended in slot order (the kernel's tail
    fallback, which the verify kernel's live mask ignores)."""
    slots = len(parents)
    children: dict = {}
    for slot in range(1, slots):
        parent = parents[slot]
        if 0 <= parent < slots:
            children.setdefault(parent, []).append(slot)
    order, stack = [0], list(reversed(children.get(0, [])))
    while stack:
        node = stack.pop()
        order.append(node)
        stack.extend(reversed(children.get(node, [])))
    if len(order) < slots:
        seen = set(order)
        order.extend(slot for slot in range(slots) if slot not in seen)
    return order


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_recoverssm_chain_dfs_visit_order_matches_reference():
    """The chain-first (preorder DFS) visitation order preserves the records.

    ``build_tree_visit_order`` is the device-side producer behind the
    builder's visit-order refresh: it must reproduce a host
    preorder DFS on arbitrary forests (including unreachable second roots
    and all-dead padded rows) and feed the verify kernel a permutation whose
    records stay in the same tolerance band as the slot-order scan.
    """
    device = torch.device("npu")

    # Fixed shapes: branching, a mid-row second root (breakpoint forest) and
    # an all-dead padded row that must fold back to the identity order.
    fixed = [
        [-1, 0, 0, 1, 0, 2],
        [-1, 0, -1, 2, 2, 1],
        [-1] * 6,
    ]
    table = torch.tensor(fixed, dtype=torch.int32, device=device)
    orders = build_tree_visit_order(table)
    assert orders.cpu().tolist() == [_host_preorder(row) for row in fixed]
    assert orders[2].cpu().tolist() == list(range(6))

    # Random forests: parents strictly below the slot id (the numbering
    # invariant), with dead slots and second roots sprinkled in.
    torch.manual_seed(20261129)
    for _ in range(8):
        slots = int(torch.randint(2, 33, (1,)).item())
        parents = [-1] + [int(torch.randint(-1, slot, (1,)).item()) for slot in range(1, slots)]
        got = build_tree_visit_order(torch.tensor([parents], dtype=torch.int32, device=device))
        assert got[0].cpu().tolist() == _host_preorder(parents), parents

    # The order is a permutation the verify kernel consumes like any other:
    # outputs and per-slot records match the slot-order host reference.
    torch.manual_seed(20261130)
    rows, slots = 1, 6
    tokens = slots
    hk = hv = 2
    dk, dv = 16, 32
    scale = dk**-0.5
    pool = torch.randn(8, hv, dv, dk, device=device)
    roots = torch.tensor([3], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    parent_slots = torch.tensor([fixed[0]], dtype=torch.int32, device=device)
    visit_order = build_tree_visit_order(parent_slots)
    assert visit_order.cpu().tolist() == [[0, 1, 3, 2, 5, 4]]

    q = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    k = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    v = torch.randn(tokens, hv, dv, device=device).to(torch.bfloat16)
    g = -torch.rand(tokens, hv, device=device).float() * 0.4
    beta = torch.rand(tokens, hv, device=device).to(torch.bfloat16)

    ref_out, ref_records = _reference_records(
        pool.clone(), q, k, v, g, beta, parent_slots, roots, query_start_loc, [slots], scale
    )

    outs = {}
    for tag, order in (("slot", None), ("dfs", visit_order)):
        v_tiles = (dv + verify_block_v(dv) - 1) // verify_block_v(dv)
        cs = torch.zeros((rows, hv, v_tiles, slots), dtype=torch.int32, device=device)
        replay = torch.zeros((rows, hv, slots, dv + dk + 1), dtype=torch.float32, device=device)
        outs[tag] = (
            tree_recoverssm_verify(
                g,
                beta,
                q,
                k,
                v,
                checkpoint_state=pool,
                replay_cache=replay,
                query_start_loc=query_start_loc,
                root_state_indices=roots,
                parent_slots=parent_slots,
                chain_scratch=cs,
                scale=scale,
                use_qk_l2norm_in_kernel=False,
                visit_order=order,
            ),
            replay,
        )
        torch.npu.synchronize()
        torch.testing.assert_close(outs[tag][0].cpu().double(), ref_out, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(outs[tag][1].cpu().double(), ref_records, rtol=1e-3, atol=1e-3)

    torch.testing.assert_close(outs["dfs"][0].cpu().double(), outs["slot"][0].cpu().double(), rtol=1e-2, atol=1e-2)


def _make_builder(use_replayssm, device):
    config = SimpleNamespace(
        additional_config={"tree_spec_config": {"budget": _TREE_WIDTH - 1}},
        # The platform validator preserves tree replay and disables upstream linear replay.
        cache_config=SimpleNamespace(
            enable_prefix_caching=False, use_replayssm=False, _ascend_tree_recoverssm=use_replayssm
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            max_cudagraph_capture_size=3 * _TREE_WIDTH,
        ),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(), enforce_eager=False),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1, tensor_parallel_size=1
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=3, max_num_batched_tokens=64),
        speculative_config=SimpleNamespace(
            method="dflash",
            num_speculative_tokens=_DRAFT_DEPTH,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
            enable_adaptive_verification=False,
            enforce_eager=False,
            use_eagle_block_drop=lambda: False,
        ),
        num_speculative_tokens=_DRAFT_DEPTH,
        num_spec_tokens_for_verification=_DRAFT_DEPTH,
        num_scheduled_spec_tokens=_DRAFT_DEPTH,
        use_replayssm_trackers=False,
        num_hash_lookahead_tokens=0,
        use_v2_model_runner=True,
    )
    conv_columns = _DRAFT_DEPTH + _CONV_WIDTH - 1
    conv_shape = (_HEAD_DIM, conv_columns) if is_conv_state_dim_first() else (conv_columns, _HEAD_DIM)
    cache_spec = MambaSpec(
        block_size=16,
        shapes=(conv_shape, (1, _HEAD_DIM, _HEAD_DIM)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    builder = AscendGdnTreeMetadataBuilder(cache_spec, ["gdn"], config, device)

    builder.bind_tree_recover_workspace(TreeRecoverPool(), ["gdn"])
    # Provide the persistent buffers normally initialized by the full model runner.
    model_state = AscendTreeMambaHybridModelState.__new__(AscendTreeMambaHybridModelState)
    model_state.vllm_config = config
    model_state._tree_slots = _TREE_WIDTH
    model_state._align_mode = False
    model_state._use_replayssm_trackers = False
    model_state.recoverssm = None
    return builder, model_state


def _spec_metadata(builder, model_state, live_rows, graph_rows, prefix):
    device = torch.device("npu")
    width = _TREE_WIDTH
    widths = [width] * live_rows + [0] * (graph_rows - live_rows)
    starts = [0]
    for w in widths:
        starts.append(starts[-1] + w)
    starts_t = torch.tensor(starts, dtype=torch.int32)
    seq_lens = torch.tensor([prefix + width] * live_rows + [0] * (graph_rows - live_rows), dtype=torch.int32)
    computed = torch.tensor([prefix] * live_rows + [0] * (graph_rows - live_rows), dtype=torch.int32)
    state_pages = torch.zeros((graph_rows, width), dtype=torch.int32, device=device)
    model_state.num_accepted_tokens_gpu = torch.ones(graph_rows, dtype=torch.int32, device=device)
    common = AscendCommonAttentionMetadata(
        query_start_loc=starts_t.to(device),
        query_start_loc_cpu=starts_t,
        seq_lens=seq_lens.to(device),
        _seq_lens_cpu=seq_lens,
        seq_lens_cpu=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        _num_computed_tokens_cpu=computed,
        num_computed_tokens_cpu=computed,
        num_reqs=graph_rows,
        num_actual_tokens=live_rows * width,
        max_query_len=width,
        max_seq_len=prefix + width,
        block_table_tensor=state_pages,
        slot_mapping=torch.zeros(live_rows * width, dtype=torch.long, device=device),
        causal=True,
        is_prefilling=torch.zeros(graph_rows, dtype=torch.bool),
    )
    prev_path, prev_sampled = model_state._tree_buffers(device)
    return builder.build(
        0,
        common,
        num_actual_reqs=live_rows,
        num_accepted_tokens=model_state.num_accepted_tokens_gpu,
        num_decode_draft_tokens_cpu=torch.tensor([width - 1] * live_rows + [-1] * (graph_rows - live_rows)),
        tree_parents=torch.zeros((graph_rows, width - 1), dtype=torch.int32, device=device),
        tree_num_nodes=torch.tensor(
            [width - 1] * live_rows + [0] * (graph_rows - live_rows), dtype=torch.int32, device=device
        ),
        prev_path_node_ids=prev_path,
        prev_num_sampled=prev_sampled,
    )


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode,aclgraph",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_recoverssm_flag_routes_metadata_and_keeps_baseline_plan():
    device = torch.device("npu")
    width = _TREE_WIDTH

    builder_on, model_state_on = _make_builder(True, device)
    assert builder_on.tree_recoverssm is True
    assert builder_on.tree_recover_buffers is not None
    metadata = _spec_metadata(builder_on, model_state_on, live_rows=2, graph_rows=3, prefix=2)
    spec_on = metadata.spec_decode_metadata
    assert spec_on.tree_recoverssm is True
    assert spec_on.tree_state_pages is not None
    assert spec_on.tree_state_pages.shape == (3, width)
    assert spec_on.tree_state_pages.data_ptr() == builder_on.tree_recover_buffers.state_pages.data_ptr()
    # Local slot ids: root -1, parents from the (zero) tree topology.
    assert spec_on.tree_parent_slots[:2].cpu().tolist() == [[-1, 0, 0, 0]] * 2
    # Padded graph row keeps the safe no-op table.
    assert spec_on.tree_parent_slots[2].cpu().tolist() == [-1, -1, -1, -1]
    # The chain-first visitation order rides the same stable buffer: the
    # zero tree's DFS order is identity, padded rows keep identity.
    assert spec_on.tree_visit_order is not None
    assert spec_on.tree_visit_order.data_ptr() == builder_on.tree_recover_buffers.visit_order.data_ptr()
    assert spec_on.tree_visit_order.cpu().tolist() == [[0, 1, 2, 3]] * 3
    assert spec_on.tree_row_mask.cpu().tolist() == [True, True, False]
    assert spec_on.tree_query_start_loc is metadata.spec_query_start_loc
    assert spec_on.tree_recover_workspace is builder_on.tree_recover_workspace
    assert set(spec_on.tree_recover_workspace.replays) == {"gdn"}
    # The baseline verify inputs are untouched: the same indexed plan presence
    # (None here: the tree is narrower than the chunking threshold) and the
    # packed init-state table keep the flag-off replay path selectable.
    assert spec_on.verify_plan is None and spec_on.init_state_indices is not None
    # actual_seq_lengths keeps the baseline layout: a leading zero followed by
    # one per-row query length, so padded graph rows carry length 0.
    assert spec_on.actual_seq_lengths.cpu().tolist() == [0, width, width, 0]

    builder_off, model_state_off = _make_builder(False, device)
    assert builder_off.tree_recoverssm is False
    assert builder_off.tree_recover_buffers is None  # covers every table
    metadata_off = _spec_metadata(builder_off, model_state_off, live_rows=2, graph_rows=3, prefix=2)
    spec_off = metadata_off.spec_decode_metadata
    assert spec_off.tree_recoverssm is False
    assert spec_off.tree_state_pages is None
    assert spec_off.tree_visit_order is None
    assert spec_off.tree_recover_workspace is None
    assert spec_off.verify_plan is None and spec_off.init_state_indices is not None
    assert spec_off.actual_seq_lengths.cpu().tolist() == [0, width, width, 0]

    # BS1: the RecoverSSM path reuses the graph-stable [base, length] view
    # instead of building actual_seq_lengths with a device copy.
    metadata_bs1 = _spec_metadata(builder_on, model_state_on, live_rows=1, graph_rows=1, prefix=2)
    spec_bs1 = metadata_bs1.spec_decode_metadata
    assert spec_bs1.tree_recoverssm is True
    assert spec_bs1.actual_seq_lengths.cpu().tolist() == [0, width]
    assert spec_bs1.actual_seq_lengths.data_ptr() == metadata_bs1.spec_query_start_loc.data_ptr()

    metadata_bs1_off = _spec_metadata(builder_off, model_state_off, live_rows=1, graph_rows=1, prefix=2)
    assert metadata_bs1_off.spec_decode_metadata.actual_seq_lengths.cpu().tolist() == [0, width]


def _host_branch_table(parents, cap):
    """Compact branch table: slot -> rank among >=2-children slots, else -1."""
    slots = len(parents)
    counts = {}
    for c in range(1, slots):
        p = parents[c]
        if p >= 0:
            counts[p] = counts.get(p, 0) + 1
    out, rank = [-1] * slots, 0
    for s in range(slots):
        if counts.get(s, 0) >= 2:
            if rank < cap:
                out[s] = rank
            rank += 1
    return out


def test_recoverssm_branch_snapshots_bitwise_match_walks():
    """Branch-point snapshots short-circuit walks without changing any bit.

    ``build_tree_visit_order(branch_idx=...)`` folds the compact branch table
    into the same launch the builder refreshes; the verify kernel then seeds
    sibling jumps from FP32 snapshot slots instead of recomposing ancestor
    chains.  Because a snapshot stores exactly the register bits the scan
    carried past that node, outputs and records must stay BITWISE identical
    to the plain walk path — on branchy forests, under the rank cap (extra
    branch points fall back to walks), and on chains (no branch points at
    all, snapshot args still passed).
    """
    device = torch.device("npu")
    cap = 2  # exercise the overflow fallback inside the same test

    # Branchy fixed forest: every row has >= cap+1 branch points.
    fixed = [
        [-1, 0, 0, 0, 1, 1, 2, 2],
        [-1, 0, 0, 1, 1, 3, 3, 4],
        [-1, 0, 1, 2, 3, 4, 5, 6],  # pure chain: zero branch points
    ]

    def check_snapshots(parents):
        rows, slots = len(parents), len(parents[0])
        tokens = rows * slots
        table = torch.tensor(parents, dtype=torch.int32, device=device)
        branch_idx = torch.empty_like(table)
        orders = build_tree_visit_order(table, branch_idx=branch_idx, branches_cap=cap)
        assert branch_idx.cpu().tolist() == [_host_branch_table(row, cap) for row in parents]

        heads, dk, dv = 2, 16, 32
        pool = torch.randn(rows + 4, heads, dv, dk, device=device)
        roots = torch.arange(rows, dtype=torch.int32, device=device)
        query_start_loc = torch.arange(0, tokens + 1, slots, dtype=torch.int32, device=device)
        scratch = torch.zeros((rows, heads, dv // verify_block_v(dv), slots), dtype=torch.int32, device=device)
        snapshots = TreeRecoverWorkspace(rows, slots, heads, dv, dk, device).snapshots
        q = torch.randn(tokens, heads, dk, device=device).to(torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn(tokens, heads, dv, device=device).to(torch.bfloat16)
        g = -torch.rand(tokens, heads, device=device) * 0.4
        beta = torch.rand(tokens, heads, device=device).to(torch.bfloat16)

        def run(snap):
            replay = torch.zeros((rows, heads, slots, dv + dk + 1), dtype=torch.float32, device=device)
            out = tree_recoverssm_verify(
                g,
                beta,
                q,
                k,
                v,
                checkpoint_state=pool,
                replay_cache=replay,
                query_start_loc=query_start_loc,
                root_state_indices=roots,
                parent_slots=table,
                use_qk_l2norm_in_kernel=False,
                visit_order=orders,
                chain_scratch=scratch,
                branch_index=branch_idx if snap else None,
                snapshot_state=snapshots if snap else None,
            )
            return out, replay

        ref_out, ref_replay = run(False)
        snap_out, snap_replay = run(True)
        assert torch.equal(snap_out, ref_out), parents
        assert torch.equal(snap_replay, ref_replay), parents

    torch.manual_seed(20261202)
    check_snapshots(fixed)
    # Include disconnected tails and second roots as well as the connected tree.
    torch.manual_seed(20261203)
    for _ in range(6):
        rows = int(torch.randint(1, 5, (1,)).item())
        slots = int(torch.randint(3, 17, (1,)).item())
        check_snapshots(
            [[-1] + [int(torch.randint(-1, slot, (1,)).item()) for slot in range(1, slots)] for _ in range(rows)]
        )


@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="spec_decode",
    parallel="",
    deploy="",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@torch.inference_mode()
def test_recoverssm_ragged_rows_skip_dead_tail_records():
    """Clipped trees retain valid sibling records even behind dead DFS descendants."""
    device = torch.device("npu")
    slots = 12
    active = [12, 8, 5, 3, 0]
    clipped = active.index(3)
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
    torch.npu.synchronize()
    assert branch_dev.cpu().tolist() == [_host_branch_table(row, 8) for row in tables]
    assert orders[clipped, :5].tolist() == [0, 1, 3, 4, 2]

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

    def run(form):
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
            branch_index=branch_dev if form == "snapshot" else None,
            snapshot_state=snapshot if form == "snapshot" else None,
        )
        torch.npu.synchronize()
        return out, replay

    # The independent reference scans live slot ids in increasing order.
    expected_out, records = _reference_records(pool, q, k, v, g, beta, parent_slots, roots, qsl_partial, active, scale)
    ref_out, ref_replay = run("forward")
    snap_out, snap_replay = run("snapshot")
    assert torch.equal(snap_out, ref_out)
    assert torch.equal(snap_replay, ref_replay)
    torch.testing.assert_close(ref_out.cpu().double(), expected_out, rtol=1e-2, atol=1e-2)

    for label, replay in (("forward", ref_replay), ("snapshot", snap_replay)):
        for row, width in enumerate(active):
            torch.testing.assert_close(
                replay[row, :, :width].cpu().double(), records[row, :, :width], rtol=1e-3, atol=1e-3
            )
            assert (replay[row, :, width:] == 7.0).all(), f"{label}: dead tail written on row {row}"

    # Accept the sibling at slot 2. A skipped record would commit the sentinel.
    pages = roots[:, None].repeat(1, slots)
    pages[clipped, 2] = rows
    paths = torch.zeros((rows, slots - 1), dtype=torch.int32, device=device)
    paths[clipped, 0] = 2
    accepted = torch.ones_like(roots)
    accepted[clipped] = 2
    tree_rows = roots == clipped
    expected_state, dst = _reference_commit(pool, records, pages, roots, paths, 2, clipped)
    _commit_single_layer(pool, snap_replay, pages, roots, paths, accepted, tree_rows)
    torch.testing.assert_close(pool[dst].cpu().double(), expected_state, rtol=1e-3, atol=1e-3)
