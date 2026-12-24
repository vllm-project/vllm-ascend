# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.tree_recoverssm_test_utils import (
    ragged_verification,
    reference_records,
)
from vllm_ascend.attention.tree_attention.gdn_tree import AscendGdnTreeMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.ops.triton.spec_decode.tree.recover_ssm import (
    TreeRecoverPool,
    TreeRecoverWorkspace,
    build_tree_visit_order,
    tree_recoverssm_verify,
    verify_block_v,
)
from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState

_DRAFT_DEPTH = 15
_TREE_WIDTH = 4  # Root and three sibling candidates.
_CONV_WIDTH = 2
_HEAD_DIM = 64
_SENTINEL = 777.0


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

    # Only pages 20 and 21 hold initial states. All remaining pages stay at the sentinel.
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
    q = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    k = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    v = torch.randn(tokens, hv, dv, device=device).to(torch.bfloat16)
    a = (torch.randn(tokens, hv, device=device) * 0.3).float()
    b = (torch.randn(tokens, hv, device=device) * 0.5).float()
    a_log = torch.randn(hv, device=device) * 0.1 - 1.0
    dt_bias = torch.randn(hv, device=device) * 0.1

    x = a.cpu().double() + dt_bias.cpu().double()
    softplus = torch.where(x <= 20.0, torch.log1p(torch.exp(x)), x)
    g = (-a_log.cpu().double().exp() * softplus).float().to(device)
    beta = torch.sigmoid(b.cpu().double()).to(dtype=b.dtype, device=device)

    ref_out, ref_records = reference_records(
        pool, q, k, v, g, beta, parent_slots, roots, query_start_loc, widths, scale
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

    for page in (20, 21):
        assert torch.equal(pool[page].cpu(), checkpoint[page]), f"checkpoint page {page} was modified"
    for page in range(num_pages):
        if page in (20, 21):
            continue
        assert (pool[page] == _SENTINEL).all(), f"page {page} was written during verification"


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

    ref_out, ref_records = reference_records(
        pool, q, k, v, g, beta, parent_slots, roots, query_start_loc, [slots], scale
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
    """Verify that DFS produces records indexed by original slot, even on a sibling jump."""
    device = torch.device("npu")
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
    parent_slots = torch.tensor([[-1, 0, 0, 1, 0, 2]], dtype=torch.int32, device=device)
    visit_order = build_tree_visit_order(parent_slots)
    assert visit_order.cpu().tolist() == [[0, 1, 3, 2, 5, 4]]

    q = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    k = torch.randn(tokens, hk, dk, device=device).to(torch.bfloat16)
    v = torch.randn(tokens, hv, dv, device=device).to(torch.bfloat16)
    g = -torch.rand(tokens, hv, device=device).float() * 0.4
    beta = torch.rand(tokens, hv, device=device).to(torch.bfloat16)

    ref_out, ref_records = reference_records(
        pool, q, k, v, g, beta, parent_slots, roots, query_start_loc, [slots], scale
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

    # Branchy fixed forest: the first two rows exceed the snapshot capacity.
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
    case = ragged_verification()
    assert case.orders[case.widths.index(3), :5].tolist() == [0, 1, 3, 4, 2]
    ref_out, ref_replay = case.run(snapshots=False)
    snap_out, snap_replay = case.run(snapshots=True)
    assert torch.equal(snap_out, ref_out)
    assert torch.equal(snap_replay, ref_replay)
    torch.testing.assert_close(ref_out.cpu().double(), case.expected_out, rtol=1e-2, atol=1e-2)
    for row, width in enumerate(case.widths):
        torch.testing.assert_close(
            ref_replay[row, :, :width].cpu().double(), case.records[row, :, :width], rtol=1e-3, atol=1e-3
        )
        assert (ref_replay[row, :, width:] == 7.0).all(), f"dead tail written on row {row}"
