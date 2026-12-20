"""Tests for the pure transfer port/topology helpers of the pull connector.

Expected plans and error messages come from the legacy implementation.
"""

from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import ANY, Mock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.metadata import GroupPull
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.transfer_plan import (
    context_parallel_parameters_check,
    cp_group_meta,
    dcp_shard_pulls,
    group_kernel_params,
    group_pulls_metadata,
    hybrid_remote_rank_group_pulls,
    kernel_block_scale,
    kv_head_groups,
    local_remote_block_port_mappings,
    local_remote_cp_params,
    remote_host_info_by_port,
    remote_port_send_num,
    remote_ranks_for_req,
    set_hma_shared_port,
    sfa_replicate_k_block_ids,
)


@pytest.mark.parametrize(
    "num_key_value_heads,use_mla,use_sparse,tp_size,expected",
    [
        (8, True, False, 4, [(0,)]),
        (8, False, True, 4, [(0,)]),
        (8, False, False, 2, [(0, 1, 2, 3), (4, 5, 6, 7)]),
        (2, False, False, 4, [(0,), (1,)]),
        (4, False, False, 4, [(0,), (1,), (2,), (3,)]),
        (1, False, False, 8, [(0,)]),
        # Integer division drops remainder heads in the legacy implementation.
        (5, False, False, 2, [(0, 1), (2, 3)]),
        # Neither legacy partition rule covers two heads across three ranks.
        (2, False, False, 3, None),
    ],
)
def test_kv_head_groups(num_key_value_heads, use_mla, use_sparse, tp_size, expected):
    groups = kv_head_groups(
        num_key_value_heads=num_key_value_heads,
        use_mla=use_mla,
        use_sparse=use_sparse,
        tp_size=tp_size,
    )
    assert groups == expected


def test_kv_head_groups_is_keyword_only():
    with pytest.raises(TypeError):
        kv_head_groups(8, False, False, 2)  # type: ignore[misc]


@pytest.mark.parametrize(
    "remote_cp_size,local_cp_size,use_mla,use_sparse",
    [
        (1, 1, True, False),
        (2, 1, True, False),
        (1, 2, True, False),
        (2, 2, True, False),
        (4, 2, True, False),
        (2, 4, True, False),
        (2, 2, False, True),
    ],
    ids=["1-1", "2-1", "1-2", "2-2", "4-2", "2-4", "sparse-2-2"],
)
def test_context_parallel_parameters_check_accepts_divisible_cp(remote_cp_size, local_cp_size, use_mla, use_sparse):
    # Both MLA and sparse attention bypass the incompatible head partition.
    context_parallel_parameters_check(
        remote_cp_size=remote_cp_size,
        local_cp_size=local_cp_size,
        use_mla=use_mla,
        use_sparse=use_sparse,
        num_key_value_heads=8,
        prefill_tp_size=2,
        decode_tp_size=4,
    )


@pytest.mark.parametrize(
    "remote_cp_size,decode_tp_size,error",
    [
        (3, 2, "P/D CP sizes must be divisible in either direction, got P=3, D=2."),
        (2, 4, None),  # Two decode heads per rank cannot cover four prefill heads.
    ],
    ids=["indivisible_cp", "incompatible_head_partition"],
)
def test_context_parallel_parameters_check_rejects_incompatible_layout(remote_cp_size, decode_tp_size, error):
    with pytest.raises(AssertionError) as excinfo:
        context_parallel_parameters_check(
            remote_cp_size=remote_cp_size,
            local_cp_size=2,
            use_mla=False,
            use_sparse=False,
            num_key_value_heads=8,
            prefill_tp_size=2,
            decode_tp_size=decode_tp_size,
        )
    if error is not None:
        assert str(excinfo.value) == error


# Expected CP groups by head, with ports relative to each side's base.
_MLA_SINGLE_CP = {(0,): [[0], [1]]}
_MLA_DCP_TWO = {(0,): [[0, 1], [2, 3]]}
_FOUR_HEADS = {(0,): [[0]], (1,): [[1]], (2,): [[2]], (3,): [[3]]}
_MERGED_HEADS = {(0, 1): [[0]], (2, 3): [[1]]}


def _expected_cp_meta(base, groups):
    return {
        key: {"cp_groups": [[base + rank for rank in ranks] for ranks in rows], "select_cp_groups_id": 0}
        for key, rows in groups.items()
    }


@pytest.mark.parametrize(
    "heads,use_mla,tp_size,pcp_size,dcp_size,port_base,groups_by_head",
    [
        (8, True, 2, 1, 1, 30000, _MLA_SINGLE_CP),
        (8, True, 4, 1, 2, 30000, _MLA_DCP_TWO),
        # PCP varies first within a DCP group.
        (8, True, 4, 2, 2, 32000, {(0,): [[0, 4], [1, 5], [2, 6], [3, 7]]}),
        (4, False, 4, 1, 1, 30000, _FOUR_HEADS),
        (4, False, 4, 2, 1, 30000, {(0,): [[0], [4]], (1,): [[1], [5]], (2,): [[2], [6]], (3,): [[3], [7]]}),
        (2, False, 4, 1, 1, 31000, {(0,): [[0], [1]], (1,): [[2], [3]]}),
    ],
    ids=[
        "mla_single_pcp_single_dcp",
        "mla_dcp_two",
        "mla_two_pcp_ranks_dcp_two",
        "non_mla_one_head_per_rank",
        "non_mla_two_pcp_ranks",
        "non_mla_two_head_groups",
    ],
)
def test_cp_group_meta(heads, use_mla, tp_size, pcp_size, dcp_size, port_base, groups_by_head):
    result = cp_group_meta(
        num_key_value_heads=heads,
        use_mla=use_mla,
        use_sparse=False,
        tp_size=tp_size,
        pcp_size=pcp_size,
        dcp_size=dcp_size,
        port_base=port_base,
    )
    assert result == _expected_cp_meta(port_base, groups_by_head)


_TWO_PER_BLOCK = {31000: [[30000, 30001]], 31001: [[]], 31002: [[30002, 30003]], 31003: [[]]}
_ONE_TO_ONE = {31000: [[30000]], 31001: [[30001]], 31002: [[30002]], 31003: [[30003]]}


@pytest.mark.parametrize(
    "heads,use_mla,p_tp,d_tp,dcp,r_blk,p_groups,d_groups,expected",
    [
        (8, True, 2, 2, 1, 1, _MLA_SINGLE_CP, _MLA_SINGLE_CP, {31000: [[30000]], 31001: [[30001]]}),
        (8, True, 4, 4, 2, 1, _MLA_DCP_TWO, _MLA_DCP_TWO, _ONE_TO_ONE),
        (4, False, 4, 4, 1, 1, _FOUR_HEADS, _FOUR_HEADS, _ONE_TO_ONE),
        # A double-sized decode block takes both prefill ranks. Odd decode ranks get no ports.
        (8, True, 4, 4, 2, 2, _MLA_DCP_TWO, _MLA_DCP_TWO, _TWO_PER_BLOCK),
        # Each merged head keeps a separate list of prefill ports.
        (4, False, 4, 2, 1, 1, _FOUR_HEADS, _MERGED_HEADS, {31000: [[30000], [30001]], 31001: [[30002], [30003]]}),
    ],
    ids=["mla_single_cp", "mla_dcp_two", "one_head_per_rank", "block_size_ratio_two", "merged_heads"],
)
def test_local_remote_block_port_mappings(heads, use_mla, p_tp, d_tp, dcp, r_blk, p_groups, d_groups, expected):
    p_meta, d_meta, mappings = local_remote_block_port_mappings(
        num_key_value_heads=heads,
        use_mla=use_mla,
        use_sparse=False,
        prefill_tp_size=p_tp,
        remote_cp_size=1,
        local_cp_size=1,
        remote_pcp_size=1,
        remote_dcp_size=dcp,
        remote_port=30000,
        decode_tp_size=d_tp,
        decode_pcp_size=1,
        decode_dcp_size=dcp,
        decode_side_channel_port=31000,
        r_blk=r_blk,
    )
    assert p_meta == _expected_cp_meta(30000, p_groups)
    assert d_meta == _expected_cp_meta(31000, d_groups)
    assert all(any(set(pk).issubset(dk) for dk in d_meta) for pk in p_meta)
    assert mappings == expected
    for d_port, p_port_lists in mappings.items():
        assert isinstance(d_port, int) and 31000 <= d_port < 31000 + d_tp
        assert isinstance(p_port_lists, list)
        for p_ports in p_port_lists:
            assert isinstance(p_ports, list)
            assert all(30000 <= port < 30000 + p_tp for port in p_ports)


@pytest.mark.parametrize(
    "overrides,expected",
    [
        pytest.param(dict(is_hma_required=False), [[30000, 30001]], id="noop_when_not_hma"),
        pytest.param(dict(use_mla=True), [[30000, 30001]], id="skips_mla"),
        pytest.param(dict(use_sparse=True), [[30000, 30001]], id="skips_sparse"),
        # Replica 1 moves both attention ports by two before adding the Mamba ports.
        pytest.param({}, [[30002, 30003, 30000, 30001]], id="replaces_replicas_and_appends_mamba_ports"),
        pytest.param(
            dict(num_key_value_heads=4, remote_dcp_size=1, decode_tp_rank=1, chosen_tp_list=[0]),
            [[30000, 30001, 30002, 30003]],
            id="single_replica_only_appends_mamba_ports",
        ),
        pytest.param(
            dict(remote_dcp_size=1, chosen_tp_list=[0, 1]), [[30000, 30001]], id="skips_duplicate_mamba_ports"
        ),
    ],
)
def test_set_hma_shared_port(overrides, expected):
    port_list = [[30000, 30001]]
    params: dict[str, Any] = dict(
        is_hma_required=True,
        use_mla=False,
        use_sparse=False,
        num_key_value_heads=1,
        prefill_tp_size=4,
        remote_port=30000,
        remote_dcp_size=2,
        decode_tp_size=2,
        decode_tp_rank=0,
        chosen_tp_list=[2, 3],
    )
    params.update(overrides)
    result = set_hma_shared_port(remote_handshake_port_list=port_list, **params)
    assert result is port_list
    assert result == expected


@pytest.mark.parametrize(
    "mapping,expected",
    [
        (None, ("host-0", "engine-0")),
        ({"20000": {"host": "host-kv", "engine_id": "engine-kv"}}, ("host-kv", "engine-kv")),
        ({"0": {"host": "host-base"}}, ("host-base", "engine-0")),
        ({"9": {"host": "host-other"}}, ("host-0", "engine-0")),
        ({"20000": {"engine_id": "engine-kv"}}, ("host-0", "engine-kv")),
    ],
    ids=["mapping-none", "kv-port-hit", "base-port-fallback", "no-hit", "engine-only-override"],
)
def test_remote_host_info_by_port(mapping, expected):
    result = remote_host_info_by_port(
        base_port=30000,
        remote_handshake_port=30000,
        remote_host="host-0",
        remote_engine_id="engine-0",
        remote_multi_nodes_meta_mapping=mapping,
        kv_port=10000,
    )
    assert result == expected


@pytest.mark.parametrize(
    "prefill_tp_size,nodes,mappings,expected",
    [
        (2, {}, {}, {30000: (0, "host-0"), 30001: (0, "host-0")}),
        (2, {}, {30000: [[30000], [30001]], 30001: [[30001]]}, {30000: (1, "host-0"), 30001: (2, "host-0")}),
        (
            1,
            {"1": {"handshake_port": 30002}, "2": {}},
            {},
            {30000: (0, "host-0"), 30002: (0, "host-0"), 10002: (0, "host-0")},
        ),
        (
            2,
            {"20000": {"handshake_port": 30000, "host": "host-9"}},
            {},
            {30000: (0, "host-9"), 30001: (0, "host-0")},
        ),
    ],
    ids=["base_range", "counts_duplicates", "adds_multi_node_ports", "resolves_multi_node_host"],
)
def test_remote_port_send_num(prefill_tp_size, nodes, mappings, expected):
    result = remote_port_send_num(
        remote_port=30000,
        remote_pcp_size=1,
        prefill_tp_size=prefill_tp_size,
        kv_port=10000,
        remote_multi_nodes_meta_mapping=nodes,
        remote_host="host-0",
        remote_engine_id="engine-0",
        local_remote_block_port_mappings=mappings,
    )
    assert result == {port: {"num": count, "host": host} for port, (count, host) in expected.items()}


@pytest.mark.parametrize(
    "remote_block_size,dcp_rank,dcp_size,remote_dcp_size,expected",
    [
        (16, 1, 2, 2, (16, 1, 2, 2, 1)),
        (None, 0, 1, 1, (16, 0, 1, 1, 1)),
        (32, 0, 1, 1, (32, 0, 1, 1, 1)),
        (8, 0, 1, 1, (8, 0, 1, 1, 2)),
        (8, 1, 2, 4, (8, 1, 2, 4, 2)),
    ],
    ids=["equal", "none-uses-block-size", "p-block-larger", "d-block-larger", "d-block-larger-dcp"],
)
def test_local_remote_cp_params(remote_block_size, dcp_rank, dcp_size, remote_dcp_size, expected):
    result = local_remote_cp_params(
        remote_block_size=remote_block_size,
        block_size=16,
        dcp_rank=dcp_rank,
        dcp_size=dcp_size,
        remote_dcp_size=remote_dcp_size,
    )
    assert result == expected


@pytest.mark.parametrize(
    "remote_size,dcp,error",
    [
        (24, 1, "Block sizes of P (24) and D (16) must be divisible by each other."),
        (32, 2, "D node DCP not support P node block_size(32) > D block_size(16)"),
        (8, 2, "remote_cp_size(2) must be an integer multiple of r(2) * local_cp_size(2)"),
    ],
)
def test_local_remote_cp_params_rejects_incompatible_blocks(remote_size, dcp, error):
    with pytest.raises(AssertionError) as excinfo:
        local_remote_cp_params(
            remote_block_size=remote_size, block_size=16, dcp_rank=0, dcp_size=dcp, remote_dcp_size=dcp
        )
    assert str(excinfo.value) == error


@pytest.mark.parametrize(
    "layer_indices,block_size_scale,expected",
    [
        ([], [[4]], 1),
        ([0], [[4]], 4),
        ([2], [[1], [2], [3]], 3),
        ([5], [[1]], 1),
        ([0], [[]], 1),
        ([1], [[4], []], 1),
    ],
)
def test_kernel_block_scale(layer_indices, block_size_scale, expected):
    assert kernel_block_scale(layer_indices=layer_indices, block_size_scale=block_size_scale) == expected


_ATTN = {"kv_cache_spec_type": "FullAttentionSpec"}
_MAMBA = {"kv_cache_spec_type": "MambaSpec"}
_ATTN_GROUPS = {0: (_ATTN, [0])}
_HYBRID_GROUPS = {**_ATTN_GROUPS, 1: (_MAMBA, [1])}


def test_group_kernel_params_skips_mamba_and_computes_scales():
    kv_group2layeridx = {
        **_HYBRID_GROUPS,
        2: ({"kv_cache_spec_type": "MLAAttentionSpec"}, [2]),
    }
    result = group_kernel_params(
        kv_group2layeridx=kv_group2layeridx,
        block_size=16,
        block_size_scale=[[2], [1], []],
        remote_block_size=32,
    )
    assert result == {0: (2, 4, 8), 2: (1, 2, 16)}


def test_group_kernel_params_rejects_indivisible_remote_block_size():
    with pytest.raises(AssertionError) as excinfo:
        group_kernel_params(
            kv_group2layeridx=_ATTN_GROUPS,
            block_size=16,
            block_size_scale=[[3]],
            remote_block_size=16,
        )
    assert str(excinfo.value) == "remote_block_size(16) not divisible by kernel_size(5)"


# Common expectations for replicated and split pulls.
_SINGLE_PULL = GroupPull(0, 0, 1, is_group_transfer_end=True)
_GROUP_ONE_PULL = GroupPull(1, 0, 1, is_group_transfer_end=True)
_SECOND_STAGE_PULL = GroupPull(0, 0, 1, prefill_pp_rank=1, is_group_transfer_end=True)
_FIRST_PULL = GroupPull(0, 0, 2)
_LAST_PULL = GroupPull(0, 1, 2, is_group_transfer_end=True)


@pytest.mark.parametrize(
    "ports,prefill_tp_size,tp_rank,groups,attn_num,expected",
    [
        ([[]], 2, 0, {}, 2, [[]]),
        ([[30000, 30001]], 2, 0, _ATTN_GROUPS, 2, [[[_FIRST_PULL], [_LAST_PULL]]]),
        ([[30000], [30001]], 2, 0, _ATTN_GROUPS, 1, [[[_SINGLE_PULL]], [[_SINGLE_PULL]]]),
        ([[30000, 30001]], 2, 0, _HYBRID_GROUPS, 1, [[[_SINGLE_PULL, _GROUP_ONE_PULL], []]]),
        # Only the final DCP shard carries Mamba state.
        (
            [[30000, 30001], [30002, 30003]],
            2,
            0,
            _HYBRID_GROUPS,
            1,
            [
                [[_SINGLE_PULL], []],
                [[_SECOND_STAGE_PULL, GroupPull(1, 0, 1, prefill_pp_rank=1, is_group_transfer_end=True)], []],
            ],
        ),
        ([[30002]], 2, 0, _ATTN_GROUPS, 1, [[[_SECOND_STAGE_PULL]]]),
        (
            [[30006, 30007]],
            4,
            1,
            {1: (_MAMBA, [1])},
            1,
            [
                [
                    [GroupPull(1, 0, 2, prefill_pp_rank=1)],
                    [GroupPull(1, 1, 2, prefill_pp_rank=1, is_group_transfer_end=True)],
                ]
            ],
        ),
    ],
    ids=["empty", "two_pulls", "two_shards", "shared_port", "final_shard", "pp_from_port", "mamba_tp_offsets"],
)
def test_dcp_shard_pulls_cases(ports, prefill_tp_size, tp_rank, groups, attn_num, expected):
    result = dcp_shard_pulls(
        remote_handshake_port_list=ports,
        prefill_tp_size=prefill_tp_size,
        remote_base_port=30000,
        remote_pcp_size=1,
        tp_size=2,
        tp_rank=tp_rank,
        kv_group2layeridx=groups,
        get_tp_num_need_pulls=lambda _tp: attn_num,
        get_attention_group_num_need_pulls=lambda _spec, _tp: 1,
        get_attention_group_remote_rank=lambda _req_id, _spec, _tp: [],
    )
    assert result == expected


@pytest.fixture
def plan_group_pulls():
    return partial(
        group_pulls_metadata,
        req_id="req",
        prefill_tp_size=2,
        remote_base_port=30000,
        is_hma_required=False,
        prefill_pp_size=1,
        kv_group2layeridx=_ATTN_GROUPS,
        get_tp_num_need_pulls=lambda _tp: 1,
        get_selected_pcp_rank=lambda _req, _pcp: 0,
        get_hybrid_remote_rank_group_pulls=lambda *_a, **_k: ([], {}),
        get_dcp_shard_pulls=lambda *_a, **_k: [],
    )


@pytest.mark.parametrize(
    "groups,hma,pcp_size,pcp_rank,port",
    [
        ({0: ({**_ATTN, "dcp_sharded": False}, [0])}, False, 1, 0, 30001),
        (_ATTN_GROUPS, True, 2, 1, 30003),
    ],
    ids=["replicated_attention_without_hma", "hma_with_pcp_offset"],
)
def test_group_pulls_metadata_maps_hybrid_port_to_rank_one(plan_group_pulls, groups, hma, pcp_size, pcp_rank, port):
    hybrid = Mock(return_value=([1], {1: [_SINGLE_PULL]}))
    result = plan_group_pulls(
        remote_handshake_port_list=[[port]],
        kv_group2layeridx=groups,
        is_hma_required=hma,
        remote_pcp_size=pcp_size,
        remote_dcp_size=1,
        get_selected_pcp_rank=lambda _req, _pcp: pcp_rank,
        get_hybrid_remote_rank_group_pulls=hybrid,
    )
    hybrid.assert_called_once_with("req", 2)
    assert result == [[[_SINGLE_PULL]]]


@pytest.mark.parametrize(
    "ports,prefill_tp_size,prefill_pp_size,groups,expected",
    [
        # A single port per shard makes the TP offset follow the shard index.
        (
            [[30001], [30000]],
            2,
            1,
            {0: (_ATTN, [0]), 1: (_ATTN, [1])},
            [
                [[_FIRST_PULL, GroupPull(1, 0, 2)]],
                [[_LAST_PULL, GroupPull(1, 1, 2, is_group_transfer_end=True)]],
            ],
        ),
        (
            [[30000, 30001, 30002, 30003]],
            4,
            1,
            _ATTN_GROUPS,
            [[[_FIRST_PULL], [_LAST_PULL], [_FIRST_PULL], [_LAST_PULL]]],
        ),
        ([[30000]], 2, 1, {}, [[[]]]),
        ([[30002]], 2, 2, _ATTN_GROUPS, [[[GroupPull(0, 0, 2, prefill_pp_rank=1)]]]),
    ],
    ids=["shard_offset", "cyclic_port_offsets", "no_layers", "pp_from_port"],
)
def test_group_pulls_metadata_non_hma_cases(
    plan_group_pulls, ports, prefill_tp_size, prefill_pp_size, groups, expected
):
    result = plan_group_pulls(
        remote_handshake_port_list=ports,
        prefill_tp_size=prefill_tp_size,
        prefill_pp_size=prefill_pp_size,
        kv_group2layeridx=groups,
        get_tp_num_need_pulls=lambda _tp: 2,
    )
    assert result == expected


def test_group_pulls_metadata_hma_dcp_two_delegates_selected_shards(plan_group_pulls):
    dcp = Mock(return_value=[[[_SINGLE_PULL]]])
    result = plan_group_pulls(
        remote_handshake_port_list=[[30000]],
        is_hma_required=True,
        get_dcp_shard_pulls=dcp,
        remote_pcp_size=1,
        remote_dcp_size=2,
    )
    assert result is dcp.return_value
    dcp.assert_called_once_with([[30000]], 2, 30000, 1, req_id="req")


def test_group_pulls_metadata_rejects_port_count_not_divisible_by_tp_pulls(plan_group_pulls):
    with pytest.raises(AssertionError) as excinfo:
        plan_group_pulls(
            remote_handshake_port_list=[[30000, 30001, 30002]],
            prefill_tp_size=3,
            get_tp_num_need_pulls=lambda _tp: 2,
        )
    assert str(excinfo.value) == "tp_num_need_pulls: 2, remote_ports: [30000, 30001, 30002]"


def _hybrid_pulls(groups, ranks, *, prefill_tp_size=4, tp_rank=0, pp_size=1, num_pulls=1, num_heads=1):
    return hybrid_remote_rank_group_pulls(
        req_id="req",
        prefill_tp_size=prefill_tp_size,
        tp_rank=tp_rank,
        default_tp_rank=0,
        tp_size=2,
        prefill_pp_size=pp_size,
        kv_group2layeridx=groups,
        get_attention_group_num_need_pulls=lambda _spec, _tp: num_pulls,
        get_attention_group_num_key_value_heads=lambda _spec: num_heads,
        get_attention_group_remote_rank=lambda *_a, **_k: ranks,
    )


@pytest.mark.parametrize(
    "groups,ranks,options,expected",
    [
        (_ATTN_GROUPS, [5, 6], dict(num_pulls=2, num_heads=4), {5: [_FIRST_PULL], 6: [_LAST_PULL]}),
        (_ATTN_GROUPS, [0, 1], dict(pp_size=2, num_heads=4), {0: [_SINGLE_PULL], 1: [_SECOND_STAGE_PULL]}),
        ({0: (_MAMBA, [0])}, [], dict(tp_rank=1), {2: [_FIRST_PULL], 3: [_LAST_PULL]}),
        (
            {0: (_MAMBA, [0]), 1: (_ATTN, [1])},
            [7],
            dict(num_heads=2),
            {0: [_FIRST_PULL], 1: [_LAST_PULL], 7: [_GROUP_ONE_PULL]},
        ),
        ({0: (_ATTN, [])}, [], dict(prefill_tp_size=2), {}),
    ],
    ids=["two_ranks", "two_pp_stages", "mamba", "mamba_before_attention", "empty_layers"],
)
def test_hybrid_remote_rank_group_pulls_cases(groups, ranks, options, expected):
    # Rank selection preserves insertion order, including Mamba owners before attention.
    assert _hybrid_pulls(groups, ranks, **options) == (list(expected), expected)


def test_hybrid_remote_rank_group_pulls_rejects_indivisible_mamba_tp():
    with pytest.raises(ValueError) as excinfo:
        _hybrid_pulls({0: (_MAMBA, [0])}, [], prefill_tp_size=3)
    assert str(excinfo.value) == "Hybrid Mamba prefill tp size(3) must be divisible by decode tp size(2)."


def test_hybrid_remote_rank_group_pulls_rejects_wrong_rank_count():
    with pytest.raises(AssertionError) as excinfo:
        _hybrid_pulls(_ATTN_GROUPS, [1], num_pulls=2, num_heads=4)
    assert str(excinfo.value) == "chosen_rank_list([1]) does not match num_group_pulls(2) and prefill pp size(1)."


def _replicate_k(*, use_sfa_sparse=True, dcp_size=2, remote_dcp_size=2, **metadata):
    meta: Any = SimpleNamespace(remote_dcp_size=remote_dcp_size, **metadata)
    return sfa_replicate_k_block_ids(
        meta=meta,
        use_sfa_sparse=use_sfa_sparse,
        enable_sfa_dcp_replicated_indexer=False,
        dcp_size=dcp_size,
        block_size=16,
    )


@pytest.mark.parametrize(
    "options",
    [
        dict(use_sfa_sparse=False),
        dict(num_external_tokens=4, remote_block_ids=(), local_block_ids=()),
        dict(num_external_tokens=0, remote_block_ids=[[1]], local_block_ids=[[2]]),
    ],
    ids=["disabled", "empty_groups", "no_external_tokens"],
)
def test_sfa_replicate_k_block_ids_skips_transfer(options):
    assert _replicate_k(**options) == ((), ())


@pytest.mark.parametrize(
    "dcp,external,computed,prompt_blocks,remote,local,full,expected",
    [
        (2, 32, 32, 4, [10, 11], [20, 21], [[20, 21]], (([42, 43],), ([22, 23],))),
        (1, 64, 0, 4, [10, 11], [20, 21], [[20, 21, 22, 23]], (([20, 21, 22, 23],), ([20, 21, 22, 23],))),
        (2, 16, 0, 2, [7, 8], [7, 8], None, (([14, 15],), ([14, 15],))),
    ],
    ids=["equal_cp_with_prefix", "expand_remote_cp_two", "prefix_free"],
)
def test_sfa_replicate_k_block_ids(dcp, external, computed, prompt_blocks, remote, local, full, expected):
    result = _replicate_k(
        dcp_size=dcp,
        num_external_tokens=external,
        num_computed_tokens=computed,
        num_prompt_blocks=prompt_blocks,
        remote_block_ids=[remote],
        local_block_ids=[local],
        local_full_block_ids=full,
    )
    assert result == expected


@pytest.mark.parametrize(
    "options,error",
    [
        (
            dict(remote_block_ids=[[1], [2]], local_block_ids=[[3], [4]]),
            "SFA replicate-K currently expects exactly one KV cache group. Got remote groups=2, local groups=2.",
        ),
        (
            dict(remote_dcp_size=3),
            "SFA replicate-K requires positive P/D CP sizes with one divisible by the other, got P CP=3, D CP=2.",
        ),
        (
            dict(num_computed_tokens=16, num_prompt_blocks=4, local_full_block_ids=None),
            "SFA replicate-K requires full local block ids when prefix cache is used.",
        ),
        (
            dict(num_external_tokens=48, num_computed_tokens=32, num_prompt_blocks=4, local_full_block_ids=[[2]]),
            "num_external_blocks(2) derived from num_computed_tokens must cover num_external_blocks_from_tokens(3).",
        ),
    ],
    ids=["multiple_groups", "indivisible_cp", "missing_prefix_blocks", "uncovered_external_blocks"],
)
def test_sfa_replicate_k_block_ids_rejects_invalid_metadata(options, error):
    metadata = dict(num_external_tokens=16, remote_block_ids=[[1]], local_block_ids=[[2]])
    with pytest.raises(AssertionError) as excinfo:
        _replicate_k(**(metadata | options))
    assert str(excinfo.value) == error


@pytest.fixture
def plan_ranks():
    return partial(
        remote_ranks_for_req,
        req_id="req",
        default_prefill_tp_size=4,
        decode_tp_size=2,
        prefill_pp_size=1,
        default_num_key_value_heads=2,
        use_sparse=False,
        model_is_deepseek_mla=False,
        get_tp_num_need_pulls=lambda _tp: 2,
    )


@pytest.mark.parametrize(
    "tp_size,pp_size,expected",
    [
        (2, 2, [[0, 2], [1, 3]]),
        (4, 1, [[0], [1], [2], [3]]),
        (1, 3, [[0, 1, 2]]),
    ],
)
def test_remote_ranks_for_req_equal_tp(plan_ranks, tp_size, pp_size, expected):
    split = Mock()
    result = plan_ranks(
        default_prefill_tp_size=tp_size,
        decode_tp_size=tp_size,
        prefill_pp_size=pp_size,
        get_tp_num_need_pulls=lambda _tp: 1,
        get_remote_tp_ranks=split,
    )
    assert result == expected
    split.assert_not_called()


@pytest.mark.parametrize(
    "options,default_pulls,expected,split_args",
    [
        ({}, 2, [[10], [11]], (2, 4, 2, 2, False)),
        (
            dict(use_sparse=True, prefill_tp_size=None, num_key_value_heads=None, tp_num_need_pulls=None, use_mla=None),
            3,
            [[9]],
            (4, 4, 1, 3, False),
        ),
        (
            dict(prefill_tp_size=4, num_key_value_heads=2, tp_num_need_pulls=3, use_mla=True),
            1,
            [[7], [8]],
            (2, 4, 2, 3, True),
        ),
    ],
    ids=["unequal_tp", "sparse_defaults", "explicit_pulls_and_mla"],
)
def test_remote_ranks_for_req_unequal_tp(plan_ranks, options, default_pulls, expected, split_args):
    tp_pulls = Mock(return_value=default_pulls)
    split = Mock(return_value=[ranks.copy() for ranks in expected])
    result = plan_ranks(get_tp_num_need_pulls=tp_pulls, get_remote_tp_ranks=split, **options)
    assert result == expected
    split.assert_called_once_with(ANY, ANY, *split_args)
    if options.get("tp_num_need_pulls") is not None:
        tp_pulls.assert_not_called()
    else:
        tp_pulls.assert_called_once_with(4)


def test_remote_ranks_for_req_unequal_tp_concatenates_pp_stages(plan_ranks):
    split = Mock(side_effect=[[[1], [2]], [[3], [4]]])
    result = plan_ranks(prefill_pp_size=2, get_remote_tp_ranks=split)
    assert result == [[1, 3], [2, 4]]
    assert [call.args[0].tolist() for call in split.call_args_list] == [[0, 1, 2, 3], [4, 5, 6, 7]]
    # Both pipeline stages must use the same one of two KV replicas.
    groups = [list(call.args[1]) for call in split.call_args_list]
    assert groups[0] in ([0], [1])
    assert groups[0] == groups[1]
    assert all(call.args[2:] == (2, 4, 2, 2, False) for call in split.call_args_list)
