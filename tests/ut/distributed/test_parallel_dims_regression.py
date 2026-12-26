# CPU-only regression tests for issues #26575 and #26576.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Regression tests for parallel-dimension mix-ups.

#26575: ``get_local_remote_block_port_mappings`` computed ``block_idx`` with
``pcp_rank * pcp_size`` instead of ``pcp_rank * dcp_size``, yielding negative
indices that silently swap remote KV blocks when ``pcp_size != dcp_size``.

#26576: ``init_ascend_model_parallel._create_or_get_group`` reshaped ranks as
``(PP, DP, TP)``, swapping the PP/DP axes of the global
``(ExternalDP, DP, PP, PCP, TP)`` layout and dropping PCP/ExternalDP.

Both tests run on CPU: the mapping math is pure Python and the group test
mocks process-group creation while keeping the real torch reshape logic.
"""

import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.utils.utils import (
    get_local_remote_block_port_mappings,
    get_transfer_mappings,
    parallel_info,
)


def _req_meta(local_blocks, remote_blocks, remote_cache_tokens=0):
    return SimpleNamespace(
        remote_cache_tokens=remote_cache_tokens,
        local_block_ids=[local_blocks],
        remote_block_ids=[remote_blocks],
    )


def _map(info, to_trans_idx, req_meta, selected_p, selected_d, prompt_len=64, block_size=16):
    return get_local_remote_block_port_mappings(
        to_trans_idx=to_trans_idx,
        p_parallel_info=info,
        d_parallel_info=info,
        d_hosts=["10.0.0.1"],
        d_port=9000,
        selected_p_cp_group=selected_p,
        selected_d_cp_group=selected_d,
        prompt_len=prompt_len,
        block_size=block_size,
        req_meta=req_meta,
        total_num_kv_heads=1,
        req_id="test",
    )


@pytest.mark.parametrize(
    "pcp,dcp,to_trans_idx,prompt_len",
    [
        (2, 2, 8, 128),  # square CP control from the issue
        (2, 1, 4, 64),  # non-square: pcp > dcp (the reported failure)
        (1, 2, 4, 64),  # non-square: dcp > pcp
        (4, 1, 8, 128),  # larger pcp
        (2, 4, 16, 256),  # dcp > pcp, more blocks
        (1, 1, 4, 64),  # no CP
    ],
)
def test_block_idx_follows_cp_layout(pcp, dcp, to_trans_idx, prompt_len):
    """block_idx must equal logic_block_idx // (pcp*dcp) for every CP shape."""
    info = parallel_info(tp_size=2 * dcp, pcp_size=pcp, dcp_size=dcp, use_mla=True, pd_head_ratio=1)
    head_groups = list(range(info.tp_size // dcp))
    _, d_map, _, _ = _map(
        info,
        to_trans_idx,
        _req_meta([10, 11], [100, 101]),
        selected_p=head_groups,
        selected_d=head_groups,
        prompt_len=prompt_len,
    )
    for logic_idx in range(to_trans_idx):
        expected_block_idx = logic_idx // (pcp * dcp)
        expected_pcp_rank = (logic_idx // dcp) % pcp
        expected_dcp_rank = logic_idx % dcp
        for head_group in head_groups:
            entry = d_map[logic_idx][head_group]
            assert entry["block_idx"] == expected_block_idx, (pcp, dcp, logic_idx)
            assert entry["block_idx"] >= 0, "negative index silently swaps remote blocks"
            assert entry["pcp_rank"] == expected_pcp_rank
            assert entry["dcp_rank"] == expected_dcp_rank


def test_non_square_cp_remote_blocks_not_swapped():
    """End-to-end: d_pcp=2, d_dcp=1 must map local [10,11] -> remote [100,101].

    With the old ``pcp_rank * pcp_size`` term the second block resolved to
    index -1, silently transferring remote block 101 first and 100 second.
    """
    info = parallel_info(tp_size=2, pcp_size=2, dcp_size=1, use_mla=True, pd_head_ratio=1)
    req_meta = _req_meta([10, 11], [100, 101])
    p_map, d_map, pd_head_map, trans_count = _map(info, 4, req_meta, selected_p=[0], selected_d=[0])
    mappings = get_transfer_mappings(
        p_map,
        d_map,
        pd_head_map,
        trans_count,
        req_meta,
        block_group_idx=0,
        p_parallel_info=info,
        req_id="test",
        transed_idx=0,
        to_trans_idx=4,
        tp_rank=0,
        pcp_rank=1,
        dcp_rank=0,
    )
    assert mappings, "pcp_rank=1 must produce transfer tasks"
    for block_dict in mappings.values():
        assert block_dict["remote_block_ids"] == [100, 101]
        assert block_dict["local_block_ids"] == [10, 11]


# ---------------------------------------------------------------------------
# #26576: fine-grained TP groups must stay inside one PP stage / PCP slice.
# ---------------------------------------------------------------------------
def _expected_finegrained_groups(ext_dp, dp, pp, pcp, tp, group_size):
    all_ranks = torch.arange(ext_dp * dp * pp * pcp * tp).reshape(ext_dp, dp, pp, pcp, tp)
    expected = []
    for ext, pp_i, pcp_i in itertools.product(range(ext_dp), range(pp), range(pcp)):
        stage = all_ranks[ext, :, pp_i, pcp_i, :]
        for chunk in range(dp // group_size):
            for tp_i in range(tp):
                expected.append(stage[chunk * group_size : (chunk + 1) * group_size, tp_i].tolist())
    return expected


def _run_init_capture_groups(ext_dp, dp, pp, pcp, tp, group_size):
    from vllm_ascend.distributed import parallel_state as ps

    world_size = ext_dp * dp * pp * pcp * tp
    config = SimpleNamespace(
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
    )
    ascend_config = MagicMock()
    ascend_config.kvpp_config.size = 1
    ascend_config.pd_tp_ratio = 1
    ascend_config.pd_head_ratio = 1
    ascend_config.eplb_config.dynamic_eplb = False
    ascend_config.finegrained_tp_config.oproj_tensor_parallel_size = group_size
    ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.embedding_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.mlp_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.shared_expert_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.qkv_iproj_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.gproj_tensor_parallel_size = 0
    captured = {}

    def fake_init_group(group_ranks, local_rank, backend, group_name=None, **kwargs):
        captured.setdefault(group_name, group_ranks)
        return MagicMock()

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_backend", return_value="gloo"),
        patch.object(ps, "model_parallel_initialized", return_value=False),
        patch.object(ps, "get_world_group") as world_group,
        patch.object(ps, "init_model_parallel_group", side_effect=fake_init_group),
        patch.object(ps, "get_ascend_config", return_value=ascend_config),
    ):
        world_group.return_value.local_rank = 0
        world_group.return_value.device_group = MagicMock()
        ps._MC2 = None
        ps._OTP = None
        try:
            ps.init_ascend_model_parallel(config)
        finally:
            ps._MC2 = None
            ps._OTP = None
    return captured


def test_equal_sized_knobs_share_one_group_coordinator():
    """_group_cache keys by size: equal-sized knobs must reuse one group.

    The rank lists depend only on group_size, so sharing the coordinator
    across e.g. otp and mlptp with the same size is correct; assert the
    initializer creates it once and hands the same object to both knobs.
    """
    from vllm_ascend.distributed import parallel_state as ps

    world_size = 8  # DP=4, PP=1, PCP=1, TP=2
    config = SimpleNamespace(
        tensor_parallel_size=2,
        data_parallel_size=4,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    ascend_config = MagicMock()
    ascend_config.kvpp_config.size = 1
    ascend_config.pd_tp_ratio = 1
    ascend_config.pd_head_ratio = 1
    ascend_config.eplb_config.dynamic_eplb = False
    ascend_config.finegrained_tp_config.oproj_tensor_parallel_size = 2
    ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.embedding_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.mlp_tensor_parallel_size = 2
    ascend_config.finegrained_tp_config.shared_expert_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.qkv_iproj_tensor_parallel_size = 0
    ascend_config.finegrained_tp_config.gproj_tensor_parallel_size = 0
    created = []

    def fake_init_group(group_ranks, local_rank, backend, group_name=None, **kwargs):
        group = MagicMock(name=f"group:{group_name}")
        created.append((group_name, group_ranks, group))
        return group

    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_backend", return_value="gloo"),
        patch.object(ps, "model_parallel_initialized", return_value=False),
        patch.object(ps, "get_world_group") as world_group,
        patch.object(ps, "init_model_parallel_group", side_effect=fake_init_group),
        patch.object(ps, "get_ascend_config", return_value=ascend_config),
    ):
        world_group.return_value.local_rank = 0
        world_group.return_value.device_group = MagicMock()
        ps._MC2 = None
        ps._OTP = None
        ps._MLP_TP = None
        try:
            ps.init_ascend_model_parallel(config)
            otp_calls = [c for c in created if c[0] == "otp"]
            assert len(otp_calls) == 1, "same-size knobs must not create a second group"
            assert ps._OTP is ps._MLP_TP is otp_calls[0][2]
        finally:
            ps._MC2 = None
            ps._OTP = None
            ps._MLP_TP = None


@pytest.mark.parametrize(
    "ext_dp,dp,pp,pcp,tp,group_size",
    [
        (1, 2, 2, 1, 2, 2),  # minimal repro from the issue
        (1, 4, 2, 1, 2, 2),  # multiple DP chunks per stage
        (1, 2, 2, 2, 2, 2),  # PCP > 1 used to crash the reshape
        (2, 2, 1, 1, 2, 2),  # ExternalDP > 1 used to crash the reshape
        (1, 2, 1, 1, 4, 2),  # PP=1 sanity: old code was correct here
    ],
)
def test_finegrained_tp_groups_match_global_layout(ext_dp, dp, pp, pcp, tp, group_size):
    captured = _run_init_capture_groups(ext_dp, dp, pp, pcp, tp, group_size)
    assert "otp" in captured, "otp group was not created"
    expected = _expected_finegrained_groups(ext_dp, dp, pp, pcp, tp, group_size)
    assert captured["otp"] == expected
    # Every group must live inside a single PP stage: with the old code,
    # ranks 0 and 2 (different stages) shared a group.
    all_ranks = torch.arange(ext_dp * dp * pp * pcp * tp).reshape(ext_dp, dp, pp, pcp, tp)
    for group in captured["otp"]:
        coords = {tuple((all_ranks == r).nonzero()[0][[0, 2, 3]].tolist()) for r in group}
        assert len(coords) == 1, f"group {group} spans multiple PP/PCP/ExternalDP slices"
