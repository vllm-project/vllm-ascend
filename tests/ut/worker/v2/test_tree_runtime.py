# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for TreeSpecDecodeConfig and TreeVerifyRuntime."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ascend_config import TreeSpecDecodeConfig
from vllm_ascend.worker.v2.spec_decode.tree import (
    D_MAX,
    T_MAX,
    TreeVerifyRuntime,
    chain,
    comb_tree,
    draft_split_kv_local_merge,
    get_active_tree_runtime,
    plan_batch_trees,
    reset_active_tree_runtime,
    set_active_tree_runtime,
)


def test_tree_spec_decode_config_defaults_and_validation():
    default_cfg = TreeSpecDecodeConfig()
    assert default_cfg.mode == "off"
    assert not default_cfg.enabled
    assert not default_cfg.effective_hybrid_attn

    chain_cfg = TreeSpecDecodeConfig(mode="chain")
    assert chain_cfg.enabled
    assert not chain_cfg.effective_hybrid_attn

    comb_cfg = TreeSpecDecodeConfig(mode="comb")
    assert comb_cfg.enabled
    assert comb_cfg.effective_hybrid_attn
    assert not TreeSpecDecodeConfig(mode="comb", hybrid_attn=False).effective_hybrid_attn

    with pytest.raises(ValueError, match="tile_budget_override"):
        TreeSpecDecodeConfig(mode="comb", tile_budget_override=0)

    with pytest.raises(ValueError):
        TreeSpecDecodeConfig(mode="invalid")  # type: ignore[arg-type]


def test_active_tree_runtime_lifecycle_and_zero_leak():
    reset_active_tree_runtime()
    assert get_active_tree_runtime() is None

    rt = TreeVerifyRuntime(torch.device("cpu"), config=TreeSpecDecodeConfig(mode="chain"), max_reqs=8, max_tokens=64)
    set_active_tree_runtime(rt)
    assert get_active_tree_runtime() is rt
    reset_active_tree_runtime()
    assert get_active_tree_runtime() is None


def test_runtime_pending_plan_handoff_and_positions():
    cfg = TreeSpecDecodeConfig(mode="comb")
    rt = TreeVerifyRuntime(torch.device("cpu"), config=cfg, max_reqs=8, max_tokens=64)

    # Plan req-a as branched, req-b as plain chain; req-c arrives unplanned (falls back to chain).
    cands_a = [(0.6, 11, 1, 0), (0.5, 12, 2, 1), (0.45, 21, 3, 0), (0.4, 22, 4, 3)]
    cands_b = [(0.9, 31, 1, 0), (0.8, 32, 2, 1)]
    plan = plan_batch_trees([100, 200], [cands_a, cands_b], m_budget=8)
    rt.set_pending_plans(["req-a", "req-b"], plan)

    req_ids = ["req-b", "req-a", "req-c"]  # reordered + newly admitted request
    num_drafts = np.array([5, 5, 5], dtype=np.int32)
    num_sched = np.array([6, 6, 6], dtype=np.int32)
    draft_buf = torch.full((4, 15), -1, dtype=torch.int32)
    idx_map = torch.tensor([2, 0, 3], dtype=torch.long)

    new_d, new_s, total_d, parents_per_req, is_branched = rt.apply_pending_plans(
        req_ids, num_drafts, num_sched, draft_buf, idx_map, num_bonus_tokens=1, fallback_chain_k=3
    )
    assert new_d.tolist() == [2, 4, 3]
    assert new_s.tolist() == [3, 5, 4]
    assert total_d == 9
    assert is_branched == [False, True, False]
    assert draft_buf[2, :2].tolist() == [31, 32]
    assert draft_buf[0, :4].tolist() == [11, 12, 21, 22]

    qsl_cpu = torch.tensor([0, 3, 8, 12], dtype=torch.int32)
    ok = rt.prepare_comb_step(parents_per_req, qsl_cpu, [50, 80, 10], is_branched, req_ids=req_ids)
    assert ok and rt.active and rt.any_branched
    assert not rt.should_use_stock_fia_for_step()

    # Verify 1D and 3D M-RoPE position rewriting on the branched request (req-a at tokens 3..7).
    pos_1d = torch.tensor([50, 51, 52, 80, 81, 82, 83, 84, 10, 11, 12, 13], dtype=torch.int64)
    rt.apply_tree_positions_1d(pos_1d)
    assert pos_1d[3:8].tolist() == [80, 81, 82, 81, 82]
    assert pos_1d[:3].tolist() == [50, 51, 52]

    pos_3d = torch.stack([pos_1d.clone(), pos_1d.clone() + 100, pos_1d.clone() + 200], dim=0)
    pos_3d[:, 3:8] = torch.tensor([[80, 81, 82, 83, 84], [180, 181, 182, 183, 184], [280, 281, 282, 283, 284]])
    rt.apply_tree_positions_mrope(pos_3d)
    assert pos_3d[0, 3:8].tolist() == [80, 81, 82, 81, 82]
    assert pos_3d[1, 3:8].tolist() == [180, 181, 182, 181, 182]
    assert pos_3d[2, 3:8].tolist() == [280, 281, 282, 281, 282]


def test_runtime_accept_tree_logits_and_graph_prefix_lens():
    cfg = TreeSpecDecodeConfig(mode="comb")
    rt = TreeVerifyRuntime(torch.device("cpu"), config=cfg, max_reqs=8, max_tokens=64)

    c16 = comb_tree(5, (3, 3, 2, 2))
    parents_per_req = [c16, chain(4)]
    qsl_cpu = torch.tensor([0, 16, 20], dtype=torch.int32)
    assert rt.prepare_comb_step(parents_per_req, qsl_cpu, [120, 40], [True, False])

    # Craft logits where req 0 accepts depth-1 side branch (0 -> 1 -> 9 -> 10 -> 11) + bonus 77,
    # and req 1 accepts chain tokens 0 -> 1 -> 2 + bonus 88.
    vocab = 100
    input_ids = torch.arange(20, dtype=torch.int64) + 10  # token ids 10..29
    logits = torch.full((20, vocab), -10.0)
    # Req 0: root(0)->1(11), 1->9(19), 9->10(20), 10->11(21), 11->bonus(77)
    logits[0, int(input_ids[1])] = 10.0
    logits[1, int(input_ids[9])] = 10.0
    logits[9, int(input_ids[10])] = 10.0
    logits[10, int(input_ids[11])] = 10.0
    logits[11, 77] = 10.0
    # Req 1: root(16)->17(27), 17->18(28), 18->bonus(88)
    logits[16, int(input_ids[17])] = 10.0
    logits[17, int(input_ids[18])] = 10.0
    logits[18, 88] = 10.0

    sampled, num_sampled, num_rejected = rt.accept_tree_logits(input_ids, logits, max_sampled_cols=6)
    assert num_sampled.tolist() == [5, 3]
    assert num_rejected.tolist() == [11, 1]
    assert sampled[0].tolist() == [int(input_ids[1]), int(input_ids[9]), int(input_ids[10]), int(input_ids[11]), 77, -1]
    assert sampled[1].tolist() == [int(input_ids[17]), int(input_ids[18]), 88, -1, -1, -1]
    assert rt.last_step_was_tree and rt.last_accepted_pos is not None
    assert rt.last_accepted_pos[0, :5].tolist() == [0, 1, 9, 10, 11]

    # Graph prefix length computation handles padded trailing 0s cleanly.
    pref = TreeVerifyRuntime.compute_graph_prefix_lens([6, 12, 12], [100, 50, 0])
    assert pref == [94, 44, 0]


def test_runtime_conv_compacted_stock_transition_and_draft_split_kv_merge():
    cfg = TreeSpecDecodeConfig(mode="chain")
    rt = TreeVerifyRuntime(torch.device("cpu"), config=cfg, max_reqs=8, max_tokens=64)
    rt.register_gdn_layer("layer0", torch.zeros(16, 18, 32), torch.zeros(16, 4, 8, 8))

    assert rt._conv_compacted is not None
    rt._conv_compacted[3] = True
    c_idx = torch.tensor([3, 5], dtype=torch.int32)
    n_acc = torch.tensor([4, 4], dtype=torch.int32)
    eff = rt.get_stock_conv_num_accepted(c_idx, n_acc)
    assert eff.tolist() == [1, 4]  # compacted slot 3 resets to 1; uncompacted slot 5 stays 4
    rt.finish_non_tree_step()
    assert not bool(rt._conv_compacted[3])

    # Verify draft_split_kv_local_merge matches full FP32 attention over prefix + ancestors.
    g = torch.Generator().manual_seed(7)
    n_cur, num_heads, num_kv_heads, head_dim, pref_len, k_anc_len = 3, 12, 2, 32, 16, 4
    scale = head_dim**-0.5
    q = torch.randn(n_cur, num_heads, head_dim, generator=g)
    k_pref = torch.randn(n_cur, pref_len, num_kv_heads, head_dim, generator=g)
    v_pref = torch.randn(n_cur, pref_len, num_kv_heads, head_dim, generator=g)
    k_anc = torch.randn(n_cur, k_anc_len, num_kv_heads, head_dim, generator=g)
    v_anc = torch.randn(n_cur, k_anc_len, num_kv_heads, head_dim, generator=g)

    gqa = num_heads // num_kv_heads
    kp_exp = k_pref.repeat_interleave(gqa, dim=2)
    vp_exp = v_pref.repeat_interleave(gqa, dim=2)
    scores_p = torch.einsum("nhd,nphd->nhp", q, kp_exp) * scale
    lse_p = torch.logsumexp(scores_p, dim=-1)
    out_p = torch.einsum("nhp,nphd->nhd", F.softmax(scores_p, dim=-1), vp_exp)

    merged = draft_split_kv_local_merge(q, k_anc, v_anc, out_p, lse_p, scale)

    k_all = torch.cat([k_pref, k_anc], dim=1).repeat_interleave(gqa, dim=2)
    v_all = torch.cat([v_pref, v_anc], dim=1).repeat_interleave(gqa, dim=2)
    scores_all = torch.einsum("nhd,nkhd->nhk", q, k_all) * scale
    ref = torch.einsum("nhk,nkhd->nhd", F.softmax(scores_all, dim=-1), v_all)
    torch.testing.assert_close(merged, ref, atol=1e-5, rtol=1e-5)

    # Empty / oversized / invalid prefix_len guard returns False cleanly.
    assert not rt.prepare_chain_step(torch.tensor([0, 4], dtype=torch.int32), [0])
    assert not rt.prepare_chain_step(torch.tensor([0, T_MAX + 1], dtype=torch.int32), [10])
    assert D_MAX == 6
