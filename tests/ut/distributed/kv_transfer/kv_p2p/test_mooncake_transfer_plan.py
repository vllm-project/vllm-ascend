# SPDX-License-Identifier: Apache-2.0
"""Pull transfer plans for heterogeneous P/D layouts."""

from types import SimpleNamespace
from typing import Any

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.metadata import GroupPull, ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.transfer_plan import (
    context_parallel_parameters_check,
    cp_group_meta,
    dcp_shard_pulls,
    group_kernel_params,
    group_pulls_metadata,
    hybrid_remote_rank_group_pulls,
    kv_head_groups,
    local_remote_block_port_mappings,
    local_remote_cp_params,
    remote_host_info_by_port,
    remote_port_send_num,
    sfa_replicate_k_block_ids,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker import MooncakeConnectorWorker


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
    assert (
        kv_head_groups(num_key_value_heads=num_key_value_heads, use_mla=use_mla, use_sparse=use_sparse, tp_size=tp_size)
        == expected
    )


@pytest.mark.parametrize("remote,local,mla,sparse", [(4, 2, True, False), (2, 4, True, False), (2, 2, False, True)])
def test_replicated_attention_allows_incompatible_head_partitions(remote, local, mla, sparse):
    context_parallel_parameters_check(
        remote_cp_size=remote,
        local_cp_size=local,
        use_mla=mla,
        use_sparse=sparse,
        num_key_value_heads=8,
        prefill_tp_size=2,
        decode_tp_size=4,
    )


@pytest.mark.parametrize("remote,decode_tp", [(3, 2), (2, 4)], ids=["indivisible_cp", "incompatible_heads"])
def test_incompatible_context_parallel_layout(remote, decode_tp):
    with pytest.raises(AssertionError):
        context_parallel_parameters_check(
            remote_cp_size=remote,
            local_cp_size=2,
            use_mla=False,
            use_sparse=False,
            num_key_value_heads=8,
            prefill_tp_size=2,
            decode_tp_size=decode_tp,
        )


@pytest.mark.parametrize(
    "heads,mla,pcp,dcp,expected",
    [
        # PCP varies first within a DCP group.
        (8, True, 2, 2, {(0,): [[0, 4], [1, 5], [2, 6], [3, 7]]}),
        (4, False, 2, 1, {(0,): [[0], [4]], (1,): [[1], [5]], (2,): [[2], [6]], (3,): [[3], [7]]}),
        (2, False, 1, 1, {(0,): [[0], [1]], (1,): [[2], [3]]}),
    ],
)
def test_cp_group_ports_by_head(heads, mla, pcp, dcp, expected):
    groups = cp_group_meta(
        num_key_value_heads=heads,
        use_mla=mla,
        use_sparse=False,
        tp_size=4,
        pcp_size=pcp,
        dcp_size=dcp,
        port_base=0,
    )
    assert {head: group["cp_groups"] for head, group in groups.items()} == expected


_TWO_PER_BLOCK = {31000: [[30000, 30001]], 31001: [[]], 31002: [[30002, 30003]], 31003: [[]]}
_ONE_TO_ONE = {31000: [[30000]], 31001: [[30001]], 31002: [[30002]], 31003: [[30003]]}


@pytest.mark.parametrize(
    "heads,mla,p_tp,d_tp,dcp,ratio,expected",
    [
        (8, True, 2, 2, 1, 1, {31000: [[30000]], 31001: [[30001]]}),
        (8, True, 4, 4, 2, 1, _ONE_TO_ONE),
        (4, False, 4, 4, 1, 1, _ONE_TO_ONE),
        (8, True, 4, 4, 2, 2, _TWO_PER_BLOCK),
        # Each merged head keeps a separate list of prefill ports.
        (4, False, 4, 2, 1, 1, {31000: [[30000], [30001]], 31001: [[30002], [30003]]}),
    ],
)
def test_local_remote_block_port_mappings(heads, mla, p_tp, d_tp, dcp, ratio, expected):
    _, _, mappings = local_remote_block_port_mappings(
        num_key_value_heads=heads,
        use_mla=mla,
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
        r_blk=ratio,
    )
    assert mappings == expected


def _port_meta(mapping):
    return ReqMeta(
        local_block_ids=(),
        remote_block_ids=(),
        num_external_tokens=0,
        num_computed_tokens=0,
        remote_host="host-0",
        remote_port=30000,
        remote_engine_id="engine-0",
        remote_request_id="req",
        remote_pcp_size=1,
        remote_dcp_size=1,
        remote_ptp_size=2,
        remote_multi_nodes_meta_mapping=mapping,
        num_prompt_blocks=0,
        remote_block_size=16,
    )


@pytest.mark.parametrize(
    "mapping,expected",
    [
        (None, ("host-0", "engine-0")),
        (
            {"0": {"host": "host-base"}, "20000": {"host": "host-kv", "engine_id": "engine-kv"}},
            ("host-kv", "engine-kv"),
        ),
        ({"0": {"host": "host-base"}}, ("host-base", "engine-0")),
        ({"9": {"host": "host-other"}}, ("host-0", "engine-0")),
        ({"20000": {"engine_id": "engine-kv"}}, ("host-0", "engine-kv")),
    ],
    ids=["mapping-none", "kv-port-hit", "base-port-fallback", "no-hit", "engine-only-override"],
)
def test_remote_host_info_by_port(mapping, expected):
    assert remote_host_info_by_port(_port_meta(mapping), 30000, kv_port=10000) == expected


def test_remote_port_send_counts_include_idle_and_multinode_ports():
    counts = remote_port_send_num(
        meta=_port_meta({"1": {"handshake_port": 30002}, "2": {}, "20000": {"host": "host-9"}}),
        prefill_tp_size=2,
        kv_port=10000,
        local_remote_block_port_mappings={31000: [[30000], [30001]], 31001: [[30001, 30003]]},
    )
    assert counts == {
        30000: {"num": 1, "host": "host-9"},
        30001: {"num": 2, "host": "host-0"},
        30002: {"num": 0, "host": "host-0"},
        30003: {"num": 1, "host": "host-0"},
        10002: {"num": 0, "host": "host-0"},
    }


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


_ATTN = {"kv_cache_spec_type": "FullAttentionSpec"}
_MAMBA = {"kv_cache_spec_type": "MambaSpec"}
_ATTN_GROUPS = {0: (_ATTN, [0])}
_HYBRID_GROUPS = {**_ATTN_GROUPS, 1: (_MAMBA, [1])}


def test_group_kernel_params_skips_mamba_and_computes_scales():
    groups = {**_HYBRID_GROUPS, 2: (_ATTN, [2]), 3: (_ATTN, []), 4: (_ATTN, [5])}
    params = group_kernel_params(
        kv_group2layeridx=groups,
        block_size=16,
        block_size_scale=[[2], [1], []],
        remote_block_size=32,
    )
    # Empty, missing and out-of-range layer scales default to one.
    assert params == {0: (2, 4, 8), 2: (1, 2, 16), 3: (1, 2, 16), 4: (1, 2, 16)}


def test_group_kernel_params_rejects_indivisible_remote_block_size():
    with pytest.raises(AssertionError, match="not divisible"):
        group_kernel_params(kv_group2layeridx=_ATTN_GROUPS, block_size=16, block_size_scale=[[3]], remote_block_size=16)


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


@pytest.mark.parametrize(
    "groups,hma,pcp_size,pcp_rank,port",
    [
        ({0: ({**_ATTN, "dcp_sharded": False}, [0])}, False, 1, 0, 30001),
        (_ATTN_GROUPS, True, 2, 1, 30003),
    ],
    ids=["replicated_attention_without_hma", "hma_with_pcp_offset"],
)
def test_group_pulls_metadata_maps_hybrid_port_to_rank_one(groups, hma, pcp_size, pcp_rank, port):
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.kv_group2layeridx = groups
    worker.dcp_size = 1
    worker.block_size_scale = [[1]]
    worker._is_hma_required = hma
    worker._get_selected_pcp_rank = lambda *_: pcp_rank
    worker._get_hybrid_remote_rank_group_pulls = lambda *_: ([1], {1: [_SINGLE_PULL]})
    meta = _port_meta({})
    meta.remote_pcp_size = pcp_size
    ports, _, _, pulls = worker._get_kv_split_metadata("req", meta)
    assert ports == [[port]]
    assert pulls == [[[_SINGLE_PULL]]]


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
def test_group_pulls_metadata_non_hma_cases(ports, prefill_tp_size, prefill_pp_size, groups, expected):
    result = group_pulls_metadata(
        remote_base_port=30000,
        remote_handshake_port_list=ports,
        prefill_tp_size=prefill_tp_size,
        prefill_pp_size=prefill_pp_size,
        kv_group2layeridx=groups,
        tp_num_need_pulls=2,
    )
    assert result == expected


def test_group_pulls_metadata_rejects_port_count_not_divisible_by_tp_pulls():
    with pytest.raises(AssertionError) as excinfo:
        group_pulls_metadata(
            remote_base_port=30000,
            prefill_pp_size=1,
            kv_group2layeridx=_ATTN_GROUPS,
            remote_handshake_port_list=[[30000, 30001, 30002]],
            prefill_tp_size=3,
            tp_num_need_pulls=2,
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


@pytest.mark.parametrize(
    "groups,ranks,options,error,reason",
    [
        ({0: (_MAMBA, [0])}, [], dict(prefill_tp_size=3), ValueError, "must be divisible"),
        (_ATTN_GROUPS, [1], dict(num_pulls=2, num_heads=4), AssertionError, "does not match"),
    ],
)
def test_invalid_hybrid_sources(groups, ranks, options, error, reason):
    with pytest.raises(error, match=reason):
        _hybrid_pulls(groups, ranks, **options)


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


def test_sfa_replicate_k_without_a_prefix_uses_the_regular_table():
    result = _replicate_k(
        num_external_tokens=16,
        num_computed_tokens=0,
        num_prompt_blocks=2,
        remote_block_ids=[[7, 8]],
        local_block_ids=[[9, 10]],
        local_full_block_ids=None,
    )
    assert result == (([18, 19],), ([14, 15],))


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(remote_block_ids=[[1], [2]], local_block_ids=[[3], [4]]), "exactly one KV cache group"),
        (dict(remote_dcp_size=3), "divisible"),
        (dict(num_external_tokens=48, num_computed_tokens=32, num_prompt_blocks=4), "must cover"),
    ],
)
def test_sfa_replicate_k_block_ids_rejects_invalid_metadata(options, reason):
    metadata = dict(num_external_tokens=16, remote_block_ids=[[1]], local_block_ids=[[2]])
    with pytest.raises(AssertionError, match=reason):
        _replicate_k(**(metadata | options))


@pytest.mark.parametrize("sparse", [False, True])
def test_remote_ranks_keep_the_same_replicas_across_pipeline_stages(sparse):
    # Use the worker's actual TP split so a misplaced PP offset changes the returned ranks.
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker._prefill_tp_size = 4
    worker._decode_tp_size = worker._prefill_pp_size = 2
    worker.num_key_value_heads = 2
    worker.use_sparse = sparse
    worker.tp_num_need_pulls = 1 if sparse else 2
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(is_deepseek_mla=False))

    ranks = worker._get_remote_ranks_for_req("req")
    if sparse:
        assert len(ranks) == 2
        assert len({group[0] for group in ranks}) == 2
        assert all(0 <= first < 4 and second == first + 4 for first, second in ranks)
    else:
        assert ranks in ([[0, 2, 4, 6]], [[1, 3, 5, 7]])
    # An explicit single pull overrides the default partition.
    split = worker._get_remote_ranks_for_req("req", num_key_value_heads=2, tp_num_need_pulls=1, use_mla=True)
    assert split in ([[0, 4], [2, 6]], [[1, 5], [3, 7]])
