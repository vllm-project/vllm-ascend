# SPDX-License-Identifier: Apache-2.0

import ctypes
import queue
import threading
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_interface import AscendGQADraftFullAttentionSpec, AscendGQADraftSlidingWindowSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, pull_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    POOL_LAYOUT_MISMATCH,
    POOL_LOCAL_IDS_V1,
    MooncakeConnectorMetadata,
    MooncakeTransferMetadataGroups,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    SizedDict,
    group_concurrent_contiguous,
)

from .helpers import (
    make_circular_spec,
    make_full_spec,
    make_kpool_tail_spec,
    make_mamba_spec,
    make_metadata_groups,
    make_pp_metadata,
    make_sfa_indexer_spec,
    make_sliding_spec,
    make_transfer_metadata,
)


def make_thread(**overrides: object) -> MooncakePullRecvingThread:
    thread = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    thread.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16))
    thread.tp_rank = 0
    thread.tp_size = 1
    thread.pcp_rank = 0
    thread.pcp_size = 1
    thread.dcp_rank = 0
    thread.dcp_size = 1
    thread.num_key_value_heads = 0
    thread.num_speculative_tokens = 0
    thread.layer_names = ["model.layers.0.self_attn"]
    thread.group_indices = [0]
    thread.spec_indices = [0]
    thread.layer_block_sizes = [16]
    thread.kv_cache_specs = [make_full_spec()]
    thread.local_metadata = make_transfer_metadata()
    thread.kv_caches_base_addr = [[1000]]
    thread.block_strides = [[128]]
    thread.block_lens = [[128]]
    thread.block_shapes = [[(1, 16, 4)]]
    thread.block_size_scales = [[1]]
    thread.can_report_invalid_block_ids = True
    thread.invalid_block_ids = set()
    thread.invalid_block_ids_lock = threading.Lock()
    thread.finished_requests = queue.SimpleQueue()
    thread.request_queue = queue.Queue()
    for name, value in overrides.items():
        setattr(thread, name, value)
    if "_kimi_c8_enabled" not in overrides:
        thread._kimi_c8_enabled = any(getattr(spec, "static_fp8_pa_nz", False) for spec in thread.kv_cache_specs)
    return thread


def make_req_meta(
    *,
    local: tuple[list[int], ...] = ([10, 11],),
    remote: tuple[list[int], ...] = ([20, 21],),
    engine_id: str = "engine-p",
    remote_request_id: str = "request-p",
) -> ReqMeta:
    return ReqMeta(
        local_block_ids=local,
        local_num_prompt_tokens=32,
        num_external_tokens=16,
        num_computed_tokens=0,
        remote_block_ids=remote,
        remote_host="10.0.0.1",
        remote_port=6000,
        remote_engine_id=engine_id,
        remote_request_id=remote_request_id,
        remote_num_prompt_tokens=32,
        local_full_block_ids=local,
    )


def test_remote_endpoint_requires_one_endpoint() -> None:
    assert MooncakePullRecvingThread._get_remote_endpoint({("host", 1)}) == ("host", 1)
    with pytest.raises(ValueError, match="must share one scheduler endpoint"):
        MooncakePullRecvingThread._get_remote_endpoint({("a", 1), ("b", 2)})


def test_result_queues_are_drained_atomically() -> None:
    thread = make_thread()
    thread.finished_requests.put(("request-a", False))
    thread.finished_requests.put(("request-b", True))
    thread.invalid_block_ids = {10, 11}

    assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults(
        finished_recving={"request-a", "request-b"}, failed_recving={"request-b"}
    )
    assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults()
    assert thread.get_and_clear_invalid_block_ids() == {10, 11}
    assert thread.get_and_clear_invalid_block_ids() == set()


def test_failed_request_marks_all_local_groups_for_non_hybrid_cache() -> None:
    thread = make_thread()
    request = make_req_meta(local=([10, 11], [20]))

    thread._mark_request_failed(request)

    assert thread.invalid_block_ids == {10, 11, 20}


def test_hybrid_cache_failure_is_not_reported_as_invalid_blocks() -> None:
    thread = make_thread(can_report_invalid_block_ids=False)

    thread._mark_request_failed(make_req_meta(local=([10], [20])))

    assert thread.invalid_block_ids == set()


def test_attention_tp_groups_cover_replication_split_and_dcp() -> None:
    replicated = make_thread(tp_size=4, tp_rank=1)
    assert replicated._get_attention_remote_tp_rank_groups(8, 1, 1, 1, 4) == [[2, 3]]

    split = make_thread(tp_size=2, tp_rank=0)
    assert split._get_attention_remote_tp_rank_groups(4, 1, 1, 1, 8) == [[0], [1]]

    mla_dcp = make_thread(tp_size=4, tp_rank=2, dcp_size=4, dcp_rank=2)
    assert mla_dcp._get_attention_remote_tp_rank_groups(8, 1, 4, 8, 1) == [list(range(8))]

    unequal_dcp = make_thread(tp_size=8, tp_rank=3, dcp_size=2, dcp_rank=1)
    assert unequal_dcp._get_attention_remote_tp_rank_groups(8, 1, 2, 4, 4) == [[0, 1, 2, 3]]


@pytest.mark.parametrize(
    ("total_heads", "remote_dcp_size", "expected_group"),
    [
        (1, 1, list(range(16))),
        (1, 2, list(range(16))),
        (1, 16, list(range(16))),
        (4, 1, [0, 1, 2, 3]),
        (4, 2, [0, 1, 2, 3]),
        (4, 4, [0, 1, 2, 3]),
    ],
)
def test_pcp2_tp8_remote_groups_cover_mla_and_gqa(
    total_heads: int,
    remote_dcp_size: int,
    expected_group: list[int],
) -> None:
    local_tp_size = total_heads
    thread = make_thread(tp_size=local_tp_size, tp_rank=0)

    assert thread._get_attention_remote_tp_rank_groups(
        remote_tp_size=8,
        remote_pcp_size=2,
        local_dcp_size=1,
        remote_dcp_size=remote_dcp_size,
        total_num_kv_heads=total_heads,
    ) == [expected_group]


def test_pcp_dcp_selects_one_complete_replica_group() -> None:
    thread = make_thread()

    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[0, 1, 2, 3]],
        remote_dcp_size=2,
        spec_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[20],
        local_num_prompt_tokens=32,
        remote_num_prompt_tokens=32,
        num_computed_tokens=0,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_full_spec(),
        selection_index=1,
        remote_interleave_size=16,
    )

    assert result == [(2, [10], [20]), (3, [11], [20])]


def test_pcp2_tp4_full_dcp_block_order_matches_vllm_rank_order() -> None:
    physical_ranks: list[int] = []
    for dcp_rank in range(8):
        thread = make_thread(
            tp_size=4,
            pcp_size=2,
            dcp_size=8,
            dcp_rank=dcp_rank,
        )
        result = thread._compute_group_block_ids(
            request_id="request",
            remote_tp_rank_groups=[list(range(8))],
            remote_dcp_size=8,
            spec_index=0,
            local_block_size=16,
            remote_block_size=16,
            local_group_block_ids=[10],
            local_full_group_block_ids=[10],
            remote_group_block_ids=[20],
            local_num_prompt_tokens=128,
            remote_num_prompt_tokens=128,
            num_computed_tokens=0,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=make_full_spec(),
            selection_index=0,
            remote_interleave_size=16,
        )

        assert result == [(dcp_rank, [10], [20])]
        tp_rank, pcp_rank = divmod(dcp_rank, 2)
        physical_ranks.append(pcp_rank * 4 + tp_rank)

    assert physical_ranks == [0, 4, 1, 5, 2, 6, 3, 7]


def test_shared_spec_layers_do_not_reuse_group_local_block_ids() -> None:
    thread = make_thread(
        layer_names=["model.layers.0.self_attn", "model.layers.1.self_attn"],
        group_indices=[0, 1],
        spec_indices=[0, 0],
        layer_block_sizes=[16, 16],
        kv_cache_specs=[make_full_spec()],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_size_scales=[[1], [1]],
    )
    thread._kimi_c8_enabled = True
    remote = make_pp_metadata(
        layer_names=["model.layers.0.self_attn", "model.layers.1.self_attn"],
    )
    remote = replace(remote, group_indices=[0, 1])
    requests = {"request": make_req_meta(local=([10], [11]), remote=([20], [21]))}
    buckets, _ = thread._build_transfer_block_buckets(
        remote,
        [(0, 0), (1, 1)],
        {(0, 0): [[0]], (1, 1): [[0]]},
        1,
        1,
        requests,
        {},
    )

    entries = buckets[(0, 0)][0]
    assert entries[(0, 0)][0][1:] == ([10], [20])
    assert entries[(1, 1)][0][1:] == ([11], [21])


def test_compute_aligned_mamba_state_uses_normalized_local_block() -> None:
    thread = make_thread(num_speculative_tokens=3)
    thread._kimi_c8_enabled = True
    spec = replace(make_mamba_spec(), mamba_cache_mode="align", num_speculative_blocks=3)

    result = thread._compute_group_block_ids(
        "aligned",
        [[0]],
        1,
        0,
        1536,
        1536,
        [77],
        [70, 77],
        [99],
        1537,
        1536,
        0,
        1,
        1,
        spec,
        0,
        remote_interleave_size=1536,
    )

    assert result == [(0, [77], [99])]


def test_dcp_unequal_page_sizes_include_partial_prompt_tail() -> None:
    """A 1537-token prompt must transfer its token-1536 kernel block."""
    thread = make_thread()
    thread._kimi_c8_enabled = True
    result = thread._compute_group_block_ids(
        request_id="tail",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        spec_index=0,
        local_block_size=768,
        remote_block_size=1536,
        local_group_block_ids=[10, 11, 12],
        local_full_group_block_ids=[10, 11, 12],
        remote_group_block_ids=[20, 21],
        local_num_prompt_tokens=1537,
        remote_num_prompt_tokens=1537,
        num_computed_tokens=0,
        local_block_size_scale=6,
        remote_block_size_scale=12,
        spec=make_full_spec(),
        selection_index=0,
        remote_interleave_size=1536,
    )

    assert result == [
        (0, list(range(60, 78)), list(range(240, 258))),
    ]


def test_mamba_tp_groups_follow_non_replicated_tp_ratio() -> None:
    local_smaller = make_thread(tp_size=2, tp_rank=1)
    assert local_smaller._get_mamba_remote_tp_rank_groups(1, 4) == [[2], [3]]

    local_larger = make_thread(tp_size=4, tp_rank=3)
    assert local_larger._get_mamba_remote_tp_rank_groups(1, 2) == [[1]]

    with pytest.raises(ValueError, match="integer ratio"):
        local_larger._get_mamba_remote_tp_rank_groups(1, 3)


def test_build_remote_layout_matches_layers_across_pp_ranks() -> None:
    thread = make_thread(
        layer_names=["layer.0", "layer.1"],
        spec_indices=[0, 0],
        kv_cache_specs=[make_full_spec()],
    )
    thread._get_layer_remote_tp_rank_groups = MagicMock(return_value=[[0]])  # type: ignore[method-assign]
    pp0 = make_pp_metadata(layer_names=["layer.0"])
    pp1 = make_pp_metadata(layer_names=["layer.1"], tp_base_addrs={0: [[6000]]})
    groups = make_metadata_groups()
    groups = SimpleNamespace(
        pcp_size=1,
        tp_size=1,
        dcp_size=1,
        use_kv_pp=False,
        metadata_by_pp_rank={0: pp0, 1: pp1},
    )

    rank_groups, pairs = thread._build_remote_transfer_layout(groups)  # type: ignore[arg-type]

    assert pairs == {0: [(0, 0)], 1: [(1, 0)]}
    assert rank_groups == {0: {(0, 0): [[0]]}, 1: {(1, 0): [[0]]}}
    assert thread._get_layer_remote_tp_rank_groups.call_count == 1


def test_kimi_k31_paired_handoff_handshake_validates_dtypes_and_inner_strides() -> None:
    geometry = [(("torch.bfloat16", (128, 1, 128), (128, 128, 1)),)]
    thread = make_thread()
    thread.local_metadata = replace(thread.local_metadata, kimi_k31_bf16_geometry=geometry)
    peer = replace(make_pp_metadata(), kimi_k31_bf16_geometry=geometry)
    groups = make_metadata_groups(pp_metadata=peer)
    assert thread._build_remote_transfer_layout(groups)[1] == {0: [(0, 0)]}

    for peer_geometry in (
        [],
        [(("torch.float16", (128, 1, 128), (128, 128, 1)),)],
        [(("torch.bfloat16", (128, 1, 128), (144, 128, 1)),)],
    ):
        incompatible = replace(peer, kimi_k31_bf16_geometry=peer_geometry)
        with pytest.raises(ValueError, match="Kimi K3.1 BF16 cache geometry mismatch"):
            thread._build_remote_transfer_layout(make_metadata_groups(pp_metadata=incompatible))


def test_build_remote_layout_filters_kv_parallel_owners_and_keeps_mtp_replicas() -> None:
    thread = make_thread(
        layer_names=["layer.0", "layer.1", "layer.2", "layer.3", "mtp.layer"],
        spec_indices=[0, 0, 0, 0, 0],
        kv_cache_specs=[make_full_spec()],
    )
    thread._get_layer_remote_tp_rank_groups = MagicMock(return_value=[[0, 1, 2, 3]])  # type: ignore[method-assign]
    pp_metadata = make_pp_metadata(
        layer_names=["layer.0", "layer.1", "layer.2", "layer.3", "mtp.layer"],
        pcp_tp_base_addrs={
            0: {
                0: [[5000], [], [], [], [9000]],
                1: [[], [6000], [], [], [9100]],
            },
            1: {
                0: [[], [], [7000], [], [9200]],
                1: [[], [], [], [8000], [9300]],
            },
        },
        pcp_tp_layer_indices={
            0: {0: [0, 4], 1: [1, 4]},
            1: {0: [2, 4], 1: [3, 4]},
        },
    )
    groups = make_metadata_groups(
        tp_size=2,
        pcp_size=2,
        use_kv_pp=True,
        pp_metadata=pp_metadata,
    )

    rank_groups, pairs = thread._build_remote_transfer_layout(groups)

    assert pairs == {0: [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]}
    assert rank_groups == {
        0: {
            (0, 0): [[0]],
            (1, 1): [[2]],
            (2, 2): [[1]],
            (3, 3): [[3]],
            (4, 4): [[0, 1, 2, 3]],
        }
    }
    assert thread._get_layer_remote_tp_rank_groups.call_count == 1


def test_build_remote_layout_allows_local_dcp_with_remote_kv_parallel() -> None:
    thread = make_thread(tp_size=2, dcp_size=2)
    thread._get_layer_remote_tp_rank_groups = MagicMock(return_value=[[0, 1]])  # type: ignore[method-assign]
    pp_metadata = make_pp_metadata(
        tp_base_addrs={0: [[5000]], 1: [[]]},
        tp_layer_indices={0: [0], 1: []},
    )
    groups = make_metadata_groups(tp_size=2, use_kv_pp=True, pp_metadata=pp_metadata)

    rank_groups, pairs = thread._build_remote_transfer_layout(groups)

    assert pairs == {0: [(0, 0)]}
    assert rank_groups == {0: {(0, 0): [[0]]}}


def test_build_remote_layout_rejects_remote_kv_parallel_with_remote_dcp() -> None:
    thread = make_thread()
    groups = replace(make_metadata_groups(use_kv_pp=True), dcp_size=2)

    with pytest.raises(ValueError, match="producer cannot enable KV parallel and DCP together"):
        thread._build_remote_transfer_layout(groups)


def test_build_remote_layout_rejects_missing_local_layer() -> None:
    thread = make_thread(layer_names=["layer.0", "missing"], spec_indices=[0, 0])
    thread._get_layer_remote_tp_rank_groups = MagicMock(return_value=[[0]])  # type: ignore[method-assign]
    groups = make_metadata_groups(pp_metadata=make_pp_metadata(layer_names=["layer.0"]))

    with pytest.raises(ValueError, match="missing layers.*missing"):
        thread._build_remote_transfer_layout(groups)


def test_expand_block_ids_and_round_robin_candidate_selection() -> None:
    assert MooncakePullRecvingThread._expand_block_ids([3, 5], 2) == [6, 7, 10, 11]
    assert MooncakePullRecvingThread._select_remote_tp_rank([2, 3, 4], 4) == 3


def test_compute_full_attention_blocks_skips_remote_prefix_and_balances_replica() -> None:
    thread = make_thread()

    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[2, 3]],
        remote_dcp_size=1,
        spec_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[20, 21, 22],
        local_num_prompt_tokens=32,
        remote_num_prompt_tokens=32,
        num_computed_tokens=16,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_full_spec(),
        selection_index=1,
        remote_interleave_size=16,
    )

    assert result == [(3, [10, 11], [21, 22])]


@pytest.mark.parametrize(
    ("remote_block_size", "remote_scale", "expected_remote_blocks"),
    [
        (32, 2, [42, 43, 44, 45]),
        (64, 4, [82, 83, 84, 85]),
    ],
)
def test_compute_sfa_indexer_blocks_uses_virtual_block_size_for_prefix(
    remote_block_size: int,
    remote_scale: int,
    expected_remote_blocks: list[int],
) -> None:
    thread = make_thread(dcp_size=2)

    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=remote_scale,
        spec_index=0,
        local_block_size=32,
        remote_block_size=remote_block_size,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[20, 21, 22],
        local_num_prompt_tokens=96,
        remote_num_prompt_tokens=96,
        num_computed_tokens=32,
        local_block_size_scale=2,
        remote_block_size_scale=remote_scale,
        spec=make_sfa_indexer_spec(replication_size=2),
        selection_index=0,
        remote_interleave_size=remote_block_size,
    )

    assert result == [(0, [20, 21, 22, 23], expected_remote_blocks)]


def test_compute_non_replicated_sfa_indexer_uses_dcp_sequence_shards() -> None:
    thread = make_thread(
        tp_size=4,
        pcp_size=2,
        dcp_size=8,
        dcp_rank=3,
    )

    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[list(range(8))],
        remote_dcp_size=8,
        spec_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10],
        local_full_group_block_ids=[10],
        remote_group_block_ids=[20],
        local_num_prompt_tokens=128,
        remote_num_prompt_tokens=128,
        num_computed_tokens=0,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_sfa_indexer_spec(replication_size=1),
        selection_index=0,
        remote_interleave_size=16,
    )

    assert result == [(3, [10], [20])]


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("computed", [0, 1536])
def test_dcp8_sharded_indexer_pd_uses_interleave_not_kernel_multiplier(rank, computed):
    thread = make_thread(tp_size=8, tp_rank=rank, dcp_size=8, dcp_rank=rank)
    thread.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=768))
    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        spec_index=0,
        local_block_size=1536,
        remote_block_size=1536,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=list(range(20, 28)),
        local_num_prompt_tokens=12289,
        remote_num_prompt_tokens=12288,
        num_computed_tokens=computed,
        local_block_size_scale=12,
        remote_block_size_scale=12,
        spec=make_sfa_indexer_spec(block_size=1536, replication_size=1),
        selection_index=0,
        remote_indexer_replication_size=1,
        remote_interleave_size=1536,
    )
    tokens = [t for t in range(computed, 12288, 128) if (t // 768) % 8 == rank]
    expected_local, expected_remote = [], []
    for token in tokens:
        local = (token // 6144) * 768 + token % 768
        expected_local.append(10 * 12 + local // 128)
        expected_remote.append((20 + token // 1536) * 12 + (token % 1536) // 128)
    assert result == ([(0, expected_local, expected_remote)] if tokens else [])


@pytest.mark.parametrize("remote_dcp", [1, 8])
@pytest.mark.parametrize("end", [768, 769, 6144, 6145])
def test_kimi_k31_paired_handoff_sparse_pages_follow_the_agreed_interval(remote_dcp: int, end: int) -> None:
    page_size = 768
    kernel_size = 128
    scale = page_size // kernel_size
    remote_table = list(range(100, 110))
    local_table = [10, 11]
    for rank in range(8):
        thread = make_thread(tp_size=8, tp_rank=rank, dcp_size=8, dcp_rank=rank, _kimi_k31_paired_handoff=True)
        thread.vllm_config.parallel_config.cp_kv_cache_interleave_size = page_size
        spec = make_sfa_indexer_spec(block_size=page_size, replication_size=1)
        rank_groups = thread._get_layer_remote_tp_rank_groups(0, 0, spec, make_pp_metadata(), 1, 8, remote_dcp)
        transfers = thread._compute_group_block_ids(
            "request",
            rank_groups,
            remote_dcp,
            0,
            page_size,
            page_size,
            local_table,
            local_table,
            remote_table,
            end + 1,
            end,
            0,
            scale,
            scale,
            spec,
            0,
            page_size,
            transfer_end=end,
        )
        tokens = [token for token in range(0, end, kernel_size) if token // page_size % 8 == rank]
        expected_local = [local_table[t // (8 * page_size)] * scale + t % page_size // kernel_size for t in tokens]
        expected_remote = [
            remote_table[t // (remote_dcp * page_size)] * scale + t % page_size // kernel_size for t in tokens
        ]
        assert transfers == ([(rank if remote_dcp == 8 else 0, expected_local, expected_remote)] if tokens else [])


def test_kimi_k31_paired_handoff_transfers_checkpoint_from_absolute_d_table() -> None:
    thread = make_thread(tp_size=8, tp_rank=3, dcp_size=8, dcp_rank=3)
    spec = replace(make_mamba_spec(768), mamba_cache_mode="align", num_speculative_blocks=2)
    assert thread._get_mamba_remote_tp_rank_groups(1, 8) == [[3]]
    result = thread._compute_group_block_ids(
        "request",
        [[3]],
        1,
        0,
        768,
        768,
        [11, 13, 14],
        [0, 11, 13, 14],
        [29],
        1537,
        1536,
        768,
        1,
        1,
        spec,
        0,
        768,
        transfer_end=1536,
    )
    assert result == [(3, [11], [29])]


@pytest.mark.parametrize("remote_dcp", [1, 8])
@pytest.mark.parametrize("fp8", [False, True])
def test_kimi_k31_paired_handoff_copies_sparse_and_recurrent_bytes(remote_dcp: int, fp8: bool) -> None:
    """Copy packed MLA, indexer keys and scales, and both KDA tensors into D pages."""
    page_size, rank = (1664 if fp8 else 768), 3
    scale = page_size // 128
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    mla_width = 656 if fp8 else 576
    shapes = [[(128 * mla_width,)], [(128, 1, 128)], [(3, 16), (2, 4, 4)]]
    element_size = 1 if fp8 else 2
    block_lens = [[128 * mla_width * element_size], [128 * 128 * element_size], [96, 128]]
    if fp8:
        shapes[1].append((128, 1, 1))
        block_lens[1].append(128 * 4)
    local_caches = [[torch.full((2 * scale, size), 255, dtype=torch.uint8) for size in layer] for layer in block_lens]
    remote_caches = [
        [
            torch.arange(6 * scale, dtype=torch.uint8).view(-1, 1).expand(-1, size)
            + 15 * layer_index
            + component
            for component, size in enumerate(layer)
        ]
        for layer_index, layer in enumerate(block_lens)
    ]
    local_bases = [[cache.data_ptr() for cache in layer] for layer in local_caches]
    remote_bases = [[cache.data_ptr() for cache in layer] for layer in remote_caches]
    spec_mla = MLAAttentionSpec(block_size=page_size, num_kv_heads=1, head_size=mla_width, dtype=dtype)
    spec_idx = replace(
        make_sfa_indexer_spec(block_size=page_size, replication_size=1),
        head_size=128,
        dtype=dtype,
        scale_dim=int(fp8),
        scale_dtype=torch.float32,
        cache_sparse_li_c8=fp8,
    )
    spec_kda = replace(make_mamba_spec(page_size), mamba_cache_mode="align", dtypes=(torch.bfloat16, torch.float32))
    geometry = dict(
        layer_names=["layer.0.mla", "layer.0.indexer", "layer.1.kda"],
        layer_block_sizes=[page_size] * 3,
        block_lens=block_lens,
        block_strides=block_lens,
        block_shapes=shapes,
        block_size_scales=[[scale], [scale] * len(shapes[1]), [1, 1]],
    )
    thread = make_thread(
        tp_size=8,
        tp_rank=rank,
        dcp_size=8,
        dcp_rank=rank,
        kv_cache_specs=[spec_mla, spec_idx, spec_kda],
        spec_indices=[0, 1, 2],
        group_indices=[0, 0, 1],
        kv_caches_base_addr=local_bases,
        local_metadata=make_transfer_metadata(base_addrs=local_bases, **geometry),
        _kimi_k31_paired_handoff=True,
        **geometry,
    )
    thread.vllm_config.parallel_config.cp_kv_cache_interleave_size = page_size
    peer = replace(
        make_pp_metadata(tp_base_addrs={tp: remote_bases for tp in range(8)}, **geometry),
        cp_kv_cache_interleave_size=page_size,
        group_indices=[0, 0, 1],
        indexer_replication_sizes=[0, 1, 0],
    )
    groups = replace(make_metadata_groups(tp_size=8, pp_metadata=peer), dcp_size=remote_dcp)
    ranks, layer_pairs = thread._build_remote_transfer_layout(groups)
    # Up to a half-page into rank 3, after a locally cached prefix.
    end = 3 * page_size + 256
    remote_table = [2, 3, 4, 5] if remote_dcp == 1 else [2]
    request = replace(
        make_req_meta(),
        local_block_ids=([1], [4, 5]),
        local_full_block_ids=([1], [0, 0, 0, 4, 5]),
        remote_block_ids=(remote_table, [3]),
        local_num_prompt_tokens=end + 1,
        remote_num_prompt_tokens=end,
        num_computed_tokens=page_size,
        num_external_tokens=end - page_size,
    )
    buckets, _ = thread._build_transfer_block_buckets(peer, layer_pairs[0], ranks[0], 1, remote_dcp, {"r": request}, {})

    def read(_session, destinations, sources, lengths):
        for dst, src, size in zip(destinations, sources, lengths):
            ctypes.memmove(dst, src, size)
        return 0

    thread.engine = MagicMock()
    thread.engine.batch_transfer_sync_read.side_effect = read
    for (pcp_rank, tp_rank), entries in buckets.items():
        thread._execute_tp_transfer_bucket(0, pcp_rank, tp_rank, 1, 8, remote_dcp, peer, entries)

    remote_sparse_page = remote_table[-1] * scale
    for local_layer, remote_layer in zip(local_caches[:2], remote_caches[:2]):
        for local, remote in zip(local_layer, remote_layer):
            torch.testing.assert_close(local[scale : scale + 2], remote[remote_sparse_page : remote_sparse_page + 2])
            assert local[scale + 2].eq(255).all()
    for local, remote in zip(local_caches[2], remote_caches[2]):
        torch.testing.assert_close(local[4], remote[3])
        assert local[5].eq(255).all()


def test_explicit_sharded_handshake_does_not_confuse_12_kernel_blocks_with_replicas():
    thread = make_thread(tp_size=8, tp_rank=3, dcp_size=8, dcp_rank=3)
    remote = replace(make_pp_metadata(block_size_scales=[[12]]), indexer_replication_sizes=[1])
    get_groups = MagicMock(return_value=[[0]])
    thread._get_attention_remote_tp_rank_groups = get_groups
    thread._get_layer_remote_tp_rank_groups(
        0, 0, make_sfa_indexer_spec(replication_size=1), remote, remote_pcp_size=1, remote_tp_size=8, remote_dcp_size=1
    )
    assert get_groups.call_args.kwargs["local_dcp_size"] == 8
    assert get_groups.call_args.kwargs["remote_dcp_size"] == 1


@pytest.mark.parametrize(
    (
        "local_dcp_size",
        "remote_dcp_size",
        "local_replication_size",
        "remote_replication_size",
        "expected_local_dcp_size",
        "expected_remote_dcp_size",
    ),
    [
        (8, 8, 1, 1, 8, 8),
        (8, 8, 8, 8, 1, 1),
        (1, 8, 1, 8, 1, 1),
    ],
)
def test_sfa_indexer_topology_uses_dcp_only_when_neither_side_replicates(
    local_dcp_size: int,
    remote_dcp_size: int,
    local_replication_size: int,
    remote_replication_size: int,
    expected_local_dcp_size: int,
    expected_remote_dcp_size: int,
) -> None:
    thread = make_thread(
        tp_size=4,
        pcp_size=2,
        dcp_size=local_dcp_size,
        block_size_scales=[[local_replication_size]],
    )
    remote = replace(
        make_pp_metadata(block_size_scales=[[remote_replication_size]]),
        indexer_replication_sizes=[remote_replication_size],
    )
    get_remote_groups = MagicMock(return_value=[list(range(8))])
    thread._get_attention_remote_tp_rank_groups = get_remote_groups  # type: ignore[method-assign]

    assert thread._get_layer_remote_tp_rank_groups(
        0,
        0,
        make_sfa_indexer_spec(replication_size=local_replication_size),
        remote,
        remote_pcp_size=2,
        remote_tp_size=4,
        remote_dcp_size=remote_dcp_size,
    ) == [list(range(8))]
    get_remote_groups.assert_called_once_with(
        remote_tp_size=4,
        remote_pcp_size=2,
        local_dcp_size=expected_local_dcp_size,
        remote_dcp_size=expected_remote_dcp_size,
        total_num_kv_heads=1,
    )


def test_transfer_bucket_accepts_sfa_indexer_virtual_block_sizes() -> None:
    spec = make_sfa_indexer_spec(replication_size=2)
    thread = make_thread(
        dcp_size=2,
        kv_cache_specs=[spec],
        layer_block_sizes=[32],
        block_size_scales=[[2]],
    )
    remote = replace(
        make_pp_metadata(layer_block_sizes=[64], block_size_scales=[[4]]),
        indexer_replication_sizes=[4],
    )

    buckets, request_ids = thread._build_transfer_block_buckets(
        remote_metadata=remote,
        layer_pairs=[(0, 0)],
        tp_rank_groups_by_layer={(0, 0): [[0]]},
        remote_pcp_size=1,
        remote_dcp_size=4,
        requests={"request": make_req_meta()},
        transfer_block_ids_by_spec={},
    )

    assert buckets[(0, 0)][0][(0, 0)] == [("request", [20, 21, 22, 23], [80, 81, 82, 83])]
    assert request_ids == {(0, 0): {"request"}}


def test_multi_head_fa_uses_tp_transfer_with_global_dcp() -> None:
    spec = make_full_spec(num_kv_heads=4)
    thread = make_thread(
        tp_size=2,
        tp_rank=1,
        dcp_size=2,
        dcp_rank=1,
        kv_cache_specs=[spec],
        block_shapes=[[(2, 16, 4)]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(2, 16, 4)]],
        tp_base_addrs={0: [[5000]], 1: [[6000]]},
    )
    groups = thread._get_layer_remote_tp_rank_groups(
        0, 0, spec, remote, remote_pcp_size=1, remote_tp_size=2, remote_dcp_size=2
    )
    assert groups == [[1]]

    buckets, _ = thread._build_transfer_block_buckets(
        remote_metadata=remote,
        layer_pairs=[(0, 0)],
        tp_rank_groups_by_layer={(0, 0): groups},
        remote_pcp_size=1,
        remote_dcp_size=2,
        requests={"request": make_req_meta()},
        transfer_block_ids_by_spec={},
    )
    entries = buckets[(0, 1)][0]
    assert entries[(0, 0)] == [("request", [10, 11], [20, 21])]

    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []
    thread._append_spec_transfer_addresses(
        0,
        remote_pcp_rank=0,
        remote_tp_rank=1,
        remote_pcp_size=1,
        remote_tp_size=2,
        remote_dcp_size=2,
        transfer_entries_by_layer=entries,
        remote_metadata=remote,
        src_list=src,
        dst_list=dst,
        length_list=lengths,
    )
    assert (src, dst, lengths) == ([2280], [8560], [256])


def test_compute_sliding_window_blocks_uses_unhashed_suffix() -> None:
    thread = make_thread()

    result = thread._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        16,
        16,
        [10, 11],
        [0, 0, 10, 11],
        [0, 0, 20, 21],
        64,
        64,
        32,
        1,
        1,
        make_sliding_spec(),
        0,
        remote_interleave_size=16,
    )

    assert result == [(0, [10, 11], [20, 21])]


@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("target_dcp", [1, 8])
def test_gqa_draft_pull_selects_pages_and_copies_both_hnd_planes(sliding: bool, target_dcp: int) -> None:
    name = "model.layers.93.self_attn.attn"
    kwargs = {"block_size": 256, "num_kv_heads": 1, "head_size": 8, "dtype": torch.bfloat16}
    spec = (
        AscendGQADraftSlidingWindowSpec(**kwargs, sliding_window=512)
        if sliding
        else AscendGQADraftFullAttentionSpec(**kwargs)
    )
    block_bytes = 2048
    local_bases = [100_000, 300_000]
    remote_bases = [500_000, 700_000]
    metadata_kwargs = dict(
        layer_names=[name],
        layer_block_sizes=[256],
        block_lens=[[block_bytes, block_bytes]],
        block_strides=[[block_bytes, block_bytes]],
        block_shapes=[[(1, 128, 8), (1, 128, 8)]],
        block_size_scales=[[2, 2]],
    )
    remote = make_pp_metadata(**metadata_kwargs, tp_base_addrs={3: [remote_bases]})
    thread = make_thread(
        tp_rank=3,
        tp_size=8,
        dcp_size=target_dcp,
        dcp_rank=3 if target_dcp > 1 else 0,
        kv_cache_specs=[spec],
        kv_caches_base_addr=[local_bases],
        **metadata_kwargs,
    )
    rank_groups = thread._get_layer_remote_tp_rank_groups(0, 0, spec, remote, 1, 8, target_dcp)
    assert rank_groups == [[3]]

    local_table = [0, 0, 11, 12] if sliding else [9, 10, 11, 12]
    local_blocks = local_table[2:] if sliding else local_table[1:]
    remote_table = [0, 0, 22, 23] if sliding else [20, 21, 22, 23]
    transfers = thread._compute_group_block_ids(
        "request",
        rank_groups,
        1,
        0,
        256,
        256,
        local_blocks,
        local_table,
        remote_table,
        1024,
        1023,
        512 if sliding else 256,
        2,
        2,
        spec,
        0,
        remote_interleave_size=128,
        local_dcp_size=1,
        transfer_end=1023 if target_dcp == 8 else None,
    )
    expected = (22, 44, 4) if sliding else (20, 42, 6)
    local_start, remote_start, count = expected
    ((rank, local_ids, remote_ids),) = transfers
    assert rank == 3
    assert local_ids == list(range(local_start, local_start + count))
    assert remote_ids == list(range(remote_start, remote_start + count))

    local_addresses: list[int] = []
    remote_addresses: list[int] = []
    lengths: list[int] = []
    thread._append_spec_transfer_addresses(
        0,
        0,
        rank,
        1,
        8,
        target_dcp,
        {(0, 0): [("request", local_ids, remote_ids)]},
        remote,
        local_addresses,
        remote_addresses,
        lengths,
    )
    assert local_addresses == [base + local_start * block_bytes for base in local_bases]
    assert remote_addresses == [base + remote_start * block_bytes for base in remote_bases]
    assert lengths == [count * block_bytes] * 2


@pytest.mark.parametrize("producer_page,consumer_page", [(128, 768), (768, 128)])
def test_gqa_draft_rejects_mixed_swa_manager_pages_at_handshake(producer_page, consumer_page):
    spec = AscendGQADraftSlidingWindowSpec(
        block_size=consumer_page, sliding_window=2048, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    thread = make_thread(layer_block_sizes=[consumer_page], kv_cache_specs=[spec])
    remote = make_metadata_groups(pp_metadata=make_pp_metadata(layer_block_sizes=[producer_page]))
    with pytest.raises(ValueError, match=f"producer={producer_page}, consumer={consumer_page}"):
        thread._build_remote_transfer_layout(remote)


@pytest.mark.parametrize("cached_tokens", [0, 1536])
def test_gqa_draft_coarse_swa_read_fills_cacheable_pages(cached_tokens):
    page, kernel, heads, dim = 768, 128, 2, 8
    spec = AscendGQADraftSlidingWindowSpec(
        block_size=page, sliding_window=2048, num_kv_heads=heads, head_size=dim, dtype=torch.bfloat16
    )
    scale = page // kernel
    # HND planes, fragmented manager IDs, and a partial final kernel block.
    local_table = [0, 5, 2, 3, 7]
    remote_table = [0, 3, 1, 4, 2]
    shape = (2, 8 * scale, heads, kernel, dim)
    producer = torch.arange(2 * 8 * scale * heads * kernel * dim, dtype=torch.int32).to(torch.int16).view(shape)
    consumer = torch.full_like(producer, -1)
    expected = consumer.clone()
    kernel_bytes = producer[0, 0].nbytes
    metadata = dict(
        layer_block_sizes=[page],
        block_lens=[[kernel_bytes] * 2],
        block_strides=[[kernel_bytes] * 2],
        block_shapes=[[(heads, kernel, dim)] * 2],
        block_size_scales=[[scale] * 2],
    )
    thread = make_thread(
        _kimi_k31_paired_handoff=True,
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[plane.data_ptr() for plane in consumer]],
        **metadata,
    )
    remote = make_pp_metadata(tp_base_addrs={0: [[plane.data_ptr() for plane in producer]]}, **metadata)
    request = make_req_meta(local=(local_table,), remote=(remote_table,))
    end = 3201
    request.num_computed_tokens = cached_tokens
    request.num_external_tokens = end - cached_tokens
    request.remote_num_prompt_tokens = end
    request.local_num_prompt_tokens = end + 1
    buckets, _ = thread._build_transfer_block_buckets(remote, [(0, 0)], {(0, 0): [[0]]}, 1, 1, {"req": request}, {})
    local, peer, lengths = [], [], []
    thread._append_spec_transfer_addresses(0, 0, 0, 1, 1, 1, buckets[0, 0][0], remote, local, peer, lengths)
    for dst, src, length in zip(local, peer, lengths, strict=True):
        ctypes.memmove(dst, src, length)
    # At 3201 tokens the live window starts at 1154. The page starting at
    # 768 can be hashed and reused by a shorter request needing its prefix.
    for start in range(max(page, cached_tokens), end, kernel):
        page_idx, within = divmod(start, page)
        dst = local_table[page_idx] * scale + within // kernel
        src = remote_table[page_idx] * scale + within // kernel
        expected[:, dst] = producer[:, src]
    assert torch.equal(consumer, expected)


@pytest.mark.parametrize("spec", [make_circular_spec(), make_kpool_tail_spec()])
def test_compute_circular_blocks_transfers_the_single_complete_page(spec: KVCacheSpec) -> None:
    thread = make_thread(num_speculative_tokens=3)

    result = thread._compute_group_block_ids(
        "request",
        [[0, 1, 2, 3]],
        4,
        0,
        16,
        16,
        [10],
        [1, 2, 10],
        [20],
        4096,
        4095,
        2048,
        1,
        1,
        spec,
        2,
        remote_interleave_size=16,
    )

    assert result == [(2, [10], [20])]


def test_compute_circular_blocks_rejects_partial_or_mismatched_pages() -> None:
    thread = make_thread()
    spec = make_circular_spec()

    with pytest.raises(ValueError, match="exactly one block"):
        thread._compute_group_block_ids(
            "request",
            [[0]],
            1,
            0,
            16,
            16,
            [10, 11],
            [10, 11],
            [20],
            32,
            32,
            0,
            1,
            1,
            spec,
            0,
            remote_interleave_size=16,
        )

    with pytest.raises(ValueError, match="equal P/D physical block counts"):
        thread._compute_group_block_ids(
            "request",
            [[0]],
            1,
            0,
            16,
            16,
            [10],
            [10],
            [20],
            32,
            32,
            0,
            2,
            1,
            spec,
            0,
            remote_interleave_size=16,
        )


def test_compute_mamba_state_selects_pre_speculative_local_block() -> None:
    thread = make_thread(num_speculative_tokens=2)

    result = thread._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        16,
        16,
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [8, 9, 10],
        32,
        31,
        0,
        1,
        1,
        replace(make_mamba_spec(), num_speculative_blocks=2),
        0,
        remote_interleave_size=16,
    )

    assert result == [(0, [2], [10])]


def test_compute_dcp_blocks_maps_local_shards_to_remote_dcp_ranks() -> None:
    thread = make_thread(tp_size=4, tp_rank=1, dcp_size=2, dcp_rank=1)

    result = thread._compute_group_block_ids(
        "request",
        [[0, 1, 2, 3]],
        4,
        0,
        16,
        16,
        [10, 11],
        [10, 11],
        [20, 21],
        64,
        64,
        0,
        1,
        1,
        make_full_spec(),
        0,
        remote_interleave_size=16,
    )

    assert result == [(1, [10], [20]), (3, [11], [20])]


def test_compute_dcp_blocks_supports_different_logical_block_sizes() -> None:
    thread = make_thread(dcp_size=2, dcp_rank=0)

    result = thread._compute_group_block_ids(
        "request",
        [[5]],
        1,
        0,
        16,
        32,
        [10, 11],
        [10, 11],
        [20, 21],
        65,
        64,
        0,
        1,
        2,
        make_full_spec(),
        0,
        remote_interleave_size=32,
    )

    assert result == [(5, [10, 11], [40, 42])]


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("computed", [0, 6144, 12345])
def test_hybrid_dcp_mapping_uses_token_interleave_before_scheduler_pages(rank, computed):
    thread = make_thread(dcp_size=8, dcp_rank=rank)
    thread.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=768))
    result = thread._compute_group_block_ids(
        "request",
        [[3]],
        1,
        0,
        101376,
        50688,
        [10],
        [10],
        [20, 21],
        65537,
        65536,
        computed,
        792,
        396,
        make_full_spec(),
        0,
        remote_interleave_size=50688,
    )
    pairs = dict(zip(result[0][1], result[0][2])) if result else {}
    # Independent per-token owner/address oracle, including the P page boundary.
    expected = {}
    for global_token in range((computed // 128) * 128, 65536, 128):
        stripe, offset = divmod(global_token, 768)
        if stripe % 8 != rank:
            continue
        local_token = (stripe // 8) * 768 + offset
        source_page = 20 if global_token < 50688 else 21
        expected[10 * 792 + local_token // 128] = source_page * 396 + (global_token % 50688) // 128
    assert pairs == expected


def test_pp_transfer_uses_producer_layer_group_and_separates_mapping_cache():
    thread = make_thread(
        layer_names=["layer.0", "layer.1"],
        group_indices=[0, 0],
        spec_indices=[0, 0],
        layer_block_sizes=[16, 16],
        block_size_scales=[[1], [1]],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
    )
    thread._compute_group_block_ids = MagicMock(return_value=[(0, [10], [20])])
    remote = replace(
        make_pp_metadata(layer_names=["layer.0", "layer.1"], layer_block_sizes=[16, 16]), group_indices=[1, 2]
    )
    request = make_req_meta(remote=([99], [20], [30]))
    thread._build_transfer_block_buckets(
        remote,
        [(0, 0), (1, 1)],
        {(0, 0): [[0]], (1, 1): [[0]]},
        1,
        1,
        {"request": request},
        {},
    )
    calls = thread._compute_group_block_ids.call_args_list
    assert len(calls) == 2
    assert calls[0].args[8] == [20]
    assert calls[1].args[8] == [30]


def test_transfer_bucket_reuses_block_mapping_for_layers_of_same_spec() -> None:
    thread = make_thread(
        layer_names=["layer.0", "layer.1"],
        group_indices=[0, 0],
        spec_indices=[0, 0],
        layer_block_sizes=[16, 16],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_size_scales=[[1], [1]],
        kv_caches_base_addr=[[1000], [2000]],
    )
    thread.local_metadata = make_transfer_metadata(
        layer_names=["layer.0", "layer.1"],
        layer_block_sizes=[16, 16],
    )
    thread._compute_group_block_ids = MagicMock(return_value=[(0, [10], [20])])  # type: ignore[method-assign]
    remote = make_pp_metadata(
        layer_names=["layer.0", "layer.1"],
        layer_block_sizes=[16, 16],
        tp_base_addrs={0: [[5000], [6000]]},
    )

    buckets, request_ids = thread._build_transfer_block_buckets(
        remote,
        [(0, 0), (1, 1)],
        {(0, 0): [[0]], (1, 1): [[0]]},
        1,
        1,
        {"request": make_req_meta()},
        {},
    )

    thread._compute_group_block_ids.assert_called_once()
    assert set(buckets[(0, 0)][0]) == {(0, 0), (1, 1)}
    assert request_ids == {(0, 0): {"request"}}


def test_transfer_bucket_separates_same_spec_layers_with_different_tp_owners() -> None:
    thread = make_thread(
        layer_names=["layer.0", "layer.1"],
        group_indices=[0, 0],
        spec_indices=[0, 0],
        layer_block_sizes=[16, 16],
        block_shapes=[[(1, 16, 4)], [(1, 16, 4)]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        block_size_scales=[[1], [1]],
        kv_caches_base_addr=[[1000], [2000]],
    )
    thread.local_metadata = make_transfer_metadata(
        layer_names=["layer.0", "layer.1"],
        layer_block_sizes=[16, 16],
    )

    def compute_block_ids(
        request_id: str,
        remote_tp_rank_groups: list[list[int]],
        *args: object,
        transfer_end: int | None = None,
    ) -> list[tuple[int, list[int], list[int]]]:
        del request_id, args, transfer_end
        return [(remote_tp_rank_groups[0][0], [10], [20])]

    thread._compute_group_block_ids = MagicMock(side_effect=compute_block_ids)  # type: ignore[method-assign]
    remote = make_pp_metadata(
        layer_names=["layer.0", "layer.1"],
        layer_block_sizes=[16, 16],
        tp_base_addrs={0: [[5000], []], 1: [[], [6000]]},
        tp_layer_indices={0: [0], 1: [1]},
    )

    buckets, request_ids = thread._build_transfer_block_buckets(
        remote,
        [(0, 0), (1, 1)],
        {(0, 0): [[0]], (1, 1): [[1]]},
        1,
        1,
        {"request": make_req_meta()},
        {},
    )

    assert set(buckets) == {(0, 0), (0, 1)}
    assert request_ids == {(0, 0): {"request"}, (0, 1): {"request"}}
    assert thread._compute_group_block_ids.call_count == 2


def test_transfer_bucket_routes_each_request_to_one_complete_pcp_replica() -> None:
    thread = make_thread()
    thread._compute_group_block_ids = MagicMock(  # type: ignore[method-assign]
        side_effect=[[(0, [10], [20])], [(1, [10], [20])]]
    )

    buckets, request_ids = thread._build_transfer_block_buckets(
        make_pp_metadata(
            pcp_tp_base_addrs={0: {0: [[5000]]}, 1: {0: [[7000]]}},
        ),
        [(0, 0)],
        {(0, 0): [[0]]},
        2,
        1,
        {
            "decode-a": make_req_meta(remote_request_id="prefill-a"),
            "decode-b": make_req_meta(remote_request_id="prefill-b"),
        },
        {},
    )

    assert set(buckets) == {(0, 0), (1, 0)}
    assert request_ids == {(0, 0): {"decode-a"}, (1, 0): {"decode-b"}}


def test_attention_address_generation_handles_partial_head_overlap() -> None:
    thread = make_thread(
        tp_size=1,
        tp_rank=0,
        # The model-level value may describe the main model while this cache
        # belongs to an MTP model. FA head topology must come from the
        # registered HND cache shapes instead.
        num_key_value_heads=64,
        kv_cache_specs=[make_full_spec(num_kv_heads=4)],
        block_shapes=[[(4, 16, 8)]],
        block_lens=[[128]],
        block_strides=[[128]],
        kv_caches_base_addr=[[1000]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(2, 16, 8)]],
        block_lens=[[64]],
        block_strides=[[64]],
        tp_base_addrs={0: [[5000]], 1: [[6000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_spec_transfer_addresses(
        0,
        remote_pcp_rank=0,
        remote_tp_rank=1,
        remote_pcp_size=1,
        remote_tp_size=2,
        remote_dcp_size=1,
        transfer_entries_by_layer={(0, 0): [("request", [1], [2])]},
        remote_metadata=remote,
        src_list=src,
        dst_list=dst,
        length_list=lengths,
    )

    assert src == [1000 + 128 + 64]
    assert dst == [6000 + 2 * 64]
    assert lengths == [64]


def test_mamba_equal_tp_address_generation_transfers_each_cache() -> None:
    thread = make_thread(
        kv_caches_base_addr=[[1000, 2000]],
        block_shapes=[[(3, 16), (2, 4, 4)]],
        block_strides=[[128, 256]],
        block_lens=[[96, 128]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(3, 16), (2, 4, 4)]],
        block_strides=[[128, 256]],
        block_lens=[[96, 128]],
        tp_base_addrs={0: [[5000, 6000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_mamba_transfer_addresses(
        make_mamba_spec(),
        0,
        0,
        1,
        {(0, 0): [("request", [1], [2])]},
        remote,
        src,
        dst,
        lengths,
    )

    assert src == [1128, 2256]
    assert dst == [5256, 6512]
    assert lengths == [96, 128]


def test_execute_bucket_calls_mooncake_and_raises_on_negative_return() -> None:
    thread = make_thread(engine=MagicMock())
    thread._append_spec_transfer_addresses = MagicMock(  # type: ignore[method-assign]
        side_effect=lambda **kwargs: (
            kwargs["src_list"].append(1000),
            kwargs["dst_list"].append(2000),
            kwargs["length_list"].append(128),
        )
    )
    remote = make_pp_metadata()
    entries = {0: {(0, 0): [("request", [1], [2])]}}

    thread.engine.batch_transfer_sync_read.return_value = 0
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, entries)
    thread.engine.batch_transfer_sync_read.assert_called_once_with("10.0.0.1:9000", [1000], [2000], [128])

    thread.engine.batch_transfer_sync_read.return_value = -1
    with pytest.raises(RuntimeError, match="transfer failed"):
        thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, entries)


def test_execute_bucket_uses_selected_pcp_endpoint_and_addresses() -> None:
    thread = make_thread(engine=MagicMock())
    remote = make_pp_metadata(
        pcp_tp_base_addrs={0: {0: [[5000]]}, 1: {0: [[7000]]}},
    )
    entries = {0: {(0, 0): [("request", [1], [2])]}}
    thread.engine.batch_transfer_sync_read.return_value = 0

    thread._execute_tp_transfer_bucket(0, 1, 0, 2, 1, 1, remote, entries)

    thread.engine.batch_transfer_sync_read.assert_called_once_with(
        "10.1.0.1:9100",
        [1128],
        [7256],
        [128],
    )


@pytest.mark.parametrize("can_report", [True, False])
@pytest.mark.parametrize("submission_error", [False, True])
def test_handle_requests_attributes_failed_tp_to_affected_requests(
    can_report: bool,
    submission_error: bool,
) -> None:
    thread = make_thread(can_report_invalid_block_ids=can_report)
    remote_pp = make_pp_metadata(tp_base_addrs={0: [[5000]], 1: [[6000]]})
    remote_groups = make_metadata_groups(tp_size=2, pp_metadata=remote_pp)
    thread._get_remote_metadata = MagicMock(return_value=remote_groups)  # type: ignore[method-assign]
    thread.remote_tp_rank_groups = {"engine-p": {0: {(0, 0): [[0], [1]]}}}
    thread.remote_layer_index_pairs = {"engine-p": {0: [(0, 0)]}}
    thread._build_transfer_block_buckets = MagicMock(  # type: ignore[method-assign]
        return_value=(
            {
                (0, 0): {0: {(0, 0): [("request-a", [1], [2])]}},
                (0, 1): {0: {(0, 0): [("request-b", [3], [4])]}},
            },
            {(0, 0): {"request-a"}, (0, 1): {"request-b"}},
        )
    )

    completed_future: Future[None] = Future()
    completed_future.set_result(None)
    completed_result = MagicMock(wraps=completed_future.result)
    completed_future.result = completed_result  # type: ignore[method-assign]

    def submit(_func: object, _pp: int, _pcp: int, tp_rank: int, *_args: object) -> Future[None]:
        if tp_rank == 0:
            return completed_future
        if submission_error:
            raise RuntimeError("submit failed")
        future: Future[None] = Future()
        if tp_rank == 1:
            future.set_exception(RuntimeError("remote TP failed"))
        else:
            future.set_result(None)
        return future

    thread.executor = MagicMock()
    thread.executor.submit.side_effect = submit
    requests = {"request-a": make_req_meta(), "request-b": make_req_meta()}

    if submission_error:
        with pytest.raises(RuntimeError, match="submit failed"):
            thread._handle_requests("engine-p", "10.0.0.1", 6000, requests)
    else:
        assert thread._handle_requests("engine-p", "10.0.0.1", 6000, requests) == {"request-b"}
    completed_result.assert_called_once_with()


def test_connector_worker_groups_start_load_by_remote_engine() -> None:
    worker = MooncakePullConnectorWorker.__new__(MooncakePullConnectorWorker)
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=True)
    worker._recving_thread = MagicMock()
    metadata = MooncakeConnectorMetadata()
    metadata.requests = {
        "a": make_req_meta(engine_id="engine-1"),
        "b": make_req_meta(engine_id="engine-2"),
        "c": make_req_meta(engine_id="engine-1"),
    }

    worker.start_load_kv(metadata)

    calls = worker._recving_thread.add_requests.call_args_list
    assert len(calls) == 2
    grouped = {call.args[0]: set(call.args[1]) for call in calls}
    assert grouped == {"engine-1": {"a", "c"}, "engine-2": {"b"}}


def test_connector_worker_exposes_finished_and_invalid_blocks() -> None:
    worker = MooncakePullConnectorWorker.__new__(MooncakePullConnectorWorker)
    worker._recving_thread = make_thread()
    worker._recving_thread.finished_requests.put(("request", True))
    worker._recving_thread.invalid_block_ids = {10, 11}

    assert worker.get_transfer_results() == KVConnectorTransferResults(
        finished_recving={"request"}, failed_recving={"request"}
    )
    assert worker.get_transfer_results() == KVConnectorTransferResults()
    assert worker.get_block_ids_with_load_errors() == {10, 11}
    worker._recving_thread.finished_requests.put(("legacy", False))
    assert worker.get_finished() == (set(), {"legacy"})
    worker._recving_thread = None
    assert worker.get_transfer_results() == KVConnectorTransferResults()


class _StopWorkerLoop(BaseException):
    """Stop the worker's unbounded queue loop after one test iteration."""


@pytest.mark.parametrize("split", [False, True])
def test_get_remote_metadata_fetches_once_and_populates_layout_cache(
    monkeypatch: pytest.MonkeyPatch,
    split: bool,
) -> None:
    thread = make_thread()
    if split:
        thread.local_metadata = replace(thread.local_metadata, block_pool_ids=(0, 1), num_blocks_per_group=(32, 8))
    thread.encoder = msgspec.msgpack.Encoder()
    thread.decoder = msgspec.msgpack.Decoder(MooncakeTransferMetadataGroups)
    thread.remote_metadata = SizedDict()
    thread.remote_tp_rank_groups = SizedDict()
    thread.remote_layer_index_pairs = SizedDict()
    expected = make_metadata_groups()
    socket = MagicMock()
    context = MagicMock()
    context.__enter__.return_value = socket
    send = MagicMock()
    recv = MagicMock(return_value=msgspec.msgpack.encode(expected))
    thread._build_remote_transfer_layout = MagicMock(  # type: ignore[method-assign]
        return_value=({0: {(0, 0): [[0]]}}, {0: [(0, 0)]})
    )
    monkeypatch.setattr(
        pull_worker,
        "zmq_ctx",
        MagicMock(return_value=context),
    )
    monkeypatch.setattr(
        pull_worker,
        "ensure_zmq_send",
        send,
    )
    monkeypatch.setattr(
        pull_worker,
        "ensure_zmq_recv",
        recv,
    )

    first = thread._get_remote_metadata("engine-p", "10.0.0.1", 6000)
    second = thread._get_remote_metadata("engine-p", "10.0.0.1", 6000)

    assert first is second
    send.assert_called_once()
    request = msgspec.msgpack.decode(send.call_args.args[1])
    assert request == ([b"get_meta_msg", POOL_LOCAL_IDS_V1] if split else [b"get_meta_msg"])
    recv.assert_called_once()
    thread._build_remote_transfer_layout.assert_called_once_with(expected)
    assert thread.remote_tp_rank_groups["engine-p"] == {0: {(0, 0): [[0]]}}
    assert thread.remote_layer_index_pairs["engine-p"] == {0: [(0, 0)]}


@pytest.mark.parametrize(
    ("response", "error", "message"),
    [(b"", RuntimeError, "returned no transfer metadata"), (POOL_LAYOUT_MISMATCH, ValueError, "pool-local block IDs")],
)
def test_get_remote_metadata_rejects_invalid_response(monkeypatch, response, error, message) -> None:
    thread = make_thread()
    thread.encoder = msgspec.msgpack.Encoder()
    thread.decoder = msgspec.msgpack.Decoder(MooncakeTransferMetadataGroups)
    thread.remote_metadata = SizedDict()
    socket = MagicMock()
    context = MagicMock()
    context.__enter__.return_value = socket
    monkeypatch.setattr(
        pull_worker,
        "zmq_ctx",
        MagicMock(return_value=context),
    )
    monkeypatch.setattr(
        pull_worker,
        "ensure_zmq_send",
        MagicMock(),
    )
    monkeypatch.setattr(
        pull_worker,
        "ensure_zmq_recv",
        MagicMock(return_value=response),
    )

    with pytest.raises(error, match=message):
        thread._get_remote_metadata("engine-p", "10.0.0.1", 6000)
    assert "engine-p" not in thread.remote_metadata


@pytest.mark.parametrize(
    ("metadata", "expected_error"),
    [
        (replace(make_metadata_groups(), engine_id="wrong"), "engine ID mismatch"),
        (replace(make_metadata_groups(), pcp_size=2), "incomplete PCP ranks"),
        (replace(make_metadata_groups(), metadata_by_pp_rank={}), "no PP metadata"),
        (
            replace(
                make_metadata_groups(),
                metadata_by_pp_rank={
                    0: replace(
                        make_pp_metadata(),
                        metadata_by_pcp_rank={
                            0: replace(
                                make_pp_metadata().metadata_by_pcp_rank[0],
                                metadata_by_tp_rank={},
                            )
                        },
                    )
                },
            ),
            "no TP metadata",
        ),
        (
            make_metadata_groups(
                pp_metadata=make_pp_metadata(tp_base_addrs={2: [[5000]]}),
            ),
            "invalid TP ranks",
        ),
    ],
)
def test_validate_remote_metadata_rejects_invalid_topology(
    metadata: MooncakeTransferMetadataGroups,
    expected_error: str,
) -> None:
    with pytest.raises(ValueError, match=expected_error):
        MooncakePullRecvingThread._validate_remote_metadata(metadata, "engine-p")


@pytest.mark.parametrize("can_report", [True, False])
@pytest.mark.parametrize("batch_error", [False, True])
def test_worker_run_marks_only_failed_requests_and_finishes_the_batch(
    monkeypatch: pytest.MonkeyPatch,
    can_report: bool,
    batch_error: bool,
) -> None:
    thread = make_thread(device=0, ready_event=threading.Event(), can_report_invalid_block_ids=can_report)
    requests = {
        "request-a": make_req_meta(local=([10],)),
        "request-b": make_req_meta(local=([20],)),
    }
    request_queue = MagicMock()
    request_queue.get.side_effect = [("engine-p", requests), _StopWorkerLoop()]
    thread.request_queue = request_queue
    thread._handle_requests = MagicMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("metadata unavailable") if batch_error else None,
        return_value={"request-b"},
    )
    set_device = MagicMock()
    monkeypatch.setattr(torch.npu, "set_device", set_device)

    with pytest.raises(_StopWorkerLoop):
        thread.run()

    set_device.assert_called_once_with(0)
    assert thread.ready_event.is_set()
    expected_failed = set(requests) if batch_error else {"request-b"}
    assert thread.invalid_block_ids == (({10, 20} if batch_error else {20}) if can_report else set())
    assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults(
        finished_recving=set(requests), failed_recving=expected_failed
    )
    assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults()
    request_queue.task_done.assert_called_once_with()


def test_whole_block_mla_address_generation_uses_independent_stride() -> None:
    spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    thread = make_thread(
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[1000]],
        block_strides=[[256]],
        block_lens=[[128]],
    )
    remote = make_pp_metadata(
        block_strides=[[512]],
        block_lens=[[128]],
        tp_base_addrs={0: [[5000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_spec_transfer_addresses(
        0,
        0,
        0,
        1,
        1,
        1,
        {(0, 0): [("request", [1, 2], [3, 4])]},
        remote,
        src,
        dst,
        lengths,
    )

    assert src == [1256, 1512]
    assert dst == [6536, 7048]
    assert lengths == [128, 128]


@pytest.mark.parametrize("spec", [make_circular_spec(), make_kpool_tail_spec()])
def test_circular_address_generation_transfers_whole_page_with_independent_stride(spec: KVCacheSpec) -> None:
    thread = make_thread(
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[1000]],
        block_strides=[[256]],
        block_lens=[[128]],
    )
    remote = make_pp_metadata(
        block_strides=[[512]],
        block_lens=[[128]],
        tp_base_addrs={0: [[5000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_spec_transfer_addresses(
        0,
        0,
        0,
        1,
        1,
        4,
        {(0, 0): [("request", [1], [3])]},
        remote,
        src,
        dst,
        lengths,
    )

    assert src == [1256]
    assert dst == [6536]
    assert lengths == [128]


@pytest.mark.parametrize("local_shape,remote_shape", [((9, 256), (2, 9, 128)), ((2, 9, 128), (9, 256))])
def test_circular_transfer_rejects_equal_size_different_layout(local_shape, remote_shape) -> None:
    thread = make_thread(
        kv_cache_specs=[make_kpool_tail_spec()],
        kv_caches_base_addr=[[1000]],
        block_shapes=[[local_shape]],
        block_strides=[[9216]],
        block_lens=[[9216]],
    )
    remote = make_pp_metadata(
        block_shapes=[[remote_shape]],
        block_strides=[[9216]],
        block_lens=[[9216]],
        tp_base_addrs={0: [[5000]]},
    )
    src, dst, lengths = list[int](), list[int](), list[int]()
    with pytest.raises(ValueError, match="circular cache layout mismatch"):
        thread._append_spec_transfer_addresses(
            0, 0, 0, 1, 1, 4, {(0, 0): [("request", [1], [3])]}, remote, src, dst, lengths
        )
    assert not src and not dst and not lengths


def test_whole_block_coalescing_is_prepared_per_request_and_reused_across_layers() -> None:
    spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    thread = make_thread(
        layer_names=["layer.0", "layer.1"],
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[1000], [2000]],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
    )
    remote = make_pp_metadata(
        layer_names=["layer.0", "layer.1"],
        block_strides=[[128], [128]],
        block_lens=[[128], [128]],
        tp_base_addrs={0: [[5000], [6000]]},
    )
    transfer_entries = [
        ("request-a", [1, 2], [3, 4]),
        ("request-b", [3, 5], [5, 8]),
    ]
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    with patch.object(
        pull_worker,
        "group_concurrent_contiguous",
        wraps=group_concurrent_contiguous,
    ) as mock_group:
        thread._append_spec_transfer_addresses(
            0,
            0,
            0,
            1,
            1,
            1,
            {(0, 0): transfer_entries, (1, 1): transfer_entries},
            remote,
            src,
            dst,
            lengths,
        )

    assert mock_group.call_count == 2
    mock_group.assert_any_call([1, 2], [3, 4])
    mock_group.assert_any_call([3, 5], [5, 8])
    assert src == [1128, 1384, 1640, 2128, 2384, 2640]
    assert dst == [5384, 5640, 6024, 6384, 6640, 7024]
    assert lengths == [256, 128, 128, 256, 128, 128]


def test_mamba_unequal_tp_slices_conv_projections_and_state() -> None:
    spec = SimpleNamespace(
        dtypes=(torch.float16, torch.float16),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    thread = make_thread(
        tp_size=1,
        tp_rank=0,
        kv_caches_base_addr=[[1000, 2000]],
        block_shapes=[[(3, 16), (2, 4, 4)]],
        block_strides=[[96, 64]],
        block_lens=[[96, 64]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(3, 8), (1, 4, 4)]],
        block_strides=[[48, 32]],
        block_lens=[[48, 32]],
        tp_base_addrs={0: [[5000, 6000]], 1: [[7000, 8000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_mamba_transfer_addresses(
        spec,  # type: ignore[arg-type]
        remote_pcp_rank=0,
        remote_tp_rank=1,
        remote_tp_size=2,
        transfer_entries_by_layer={(0, 0): [("request", [1], [2])]},
        remote_metadata=remote,
        src_list=src,
        dst_list=dst,
        length_list=lengths,
    )

    assert src == [1104, 1136, 1168, 1116, 1148, 1180, 1124, 1156, 1188, 2096]
    assert dst == [7096, 7112, 7128, 7104, 7120, 7136, 7108, 7124, 7140, 8064]
    assert lengths == [8, 8, 8, 4, 4, 4, 4, 4, 4, 32]


@pytest.mark.parametrize(
    (
        "local_dcp_size",
        "local_dcp_rank",
        "remote_dcp_size",
        "candidate_ranks",
        "remote_blocks",
        "expected",
    ),
    [
        (1, 0, 4, [0, 1, 2, 3], [20], [(0, [10], [20]), (1, [11], [20])]),
        (4, 2, 1, [0], list(range(20, 28)), [(0, [10, 11], [22, 26])]),
        (4, 2, 4, [0, 1, 2, 3], [20, 21], [(2, [10, 11], [20, 21])]),
    ],
)
def test_compute_same_block_size_dcp_matrix(
    local_dcp_size: int,
    local_dcp_rank: int,
    remote_dcp_size: int,
    candidate_ranks: list[int],
    remote_blocks: list[int],
    expected: list[tuple[int, list[int], list[int]]],
) -> None:
    thread = make_thread(
        tp_size=max(local_dcp_size, 1),
        tp_rank=local_dcp_rank,
        dcp_size=local_dcp_size,
        dcp_rank=local_dcp_rank,
    )

    prompt_tokens = min(32 * local_dcp_size, len(remote_blocks) * 16 * remote_dcp_size)
    result = thread._compute_group_block_ids(
        "request",
        [candidate_ranks],
        remote_dcp_size,
        0,
        16,
        16,
        [10, 11],
        [10, 11],
        remote_blocks,
        prompt_tokens + 1,
        prompt_tokens,
        0,
        1,
        1,
        make_full_spec(),
        0,
        remote_interleave_size=16,
    )

    assert result == expected


def test_compute_dcp_stops_when_remote_prompt_has_fewer_blocks() -> None:
    thread = make_thread(tp_size=4, tp_rank=2, dcp_size=4, dcp_rank=2)

    result = thread._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        16,
        16,
        [10, 11],
        [10, 11],
        [20, 21, 22],
        128,
        47,
        0,
        1,
        1,
        make_full_spec(),
        0,
        remote_interleave_size=16,
    )

    assert result == [(0, [10], [22])]


def test_get_remote_metadata_propagates_network_error_without_caching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = make_thread()
    thread.encoder = msgspec.msgpack.Encoder()
    thread.decoder = msgspec.msgpack.Decoder(MooncakeTransferMetadataGroups)
    thread.remote_metadata = SizedDict()
    context = MagicMock()
    context.__enter__.return_value = MagicMock()
    monkeypatch.setattr(
        pull_worker,
        "zmq_ctx",
        MagicMock(return_value=context),
    )
    monkeypatch.setattr(
        pull_worker,
        "ensure_zmq_send",
        MagicMock(),
    )
    monkeypatch.setattr(
        pull_worker,
        "ensure_zmq_recv",
        MagicMock(side_effect=RuntimeError("timed out")),
    )

    with pytest.raises(RuntimeError, match="timed out"):
        thread._get_remote_metadata("engine-p", "10.0.0.1", 6000)

    assert thread.remote_metadata.get("engine-p") is None


@pytest.mark.parametrize(("is_consumer", "expected_thread_count"), [(True, 1), (False, 0)])
def test_register_kv_caches_starts_receiving_thread_only_for_consumer(
    monkeypatch: pytest.MonkeyPatch,
    is_consumer: bool,
    expected_thread_count: int,
) -> None:
    worker = MooncakePullConnectorWorker.__new__(MooncakePullConnectorWorker)
    worker.kv_transfer_config = SimpleNamespace(is_kv_consumer=is_consumer)
    worker.engine = MagicMock()
    worker.vllm_config = MagicMock()
    worker.kv_cache_config = MagicMock()
    worker.kv_cache_specs = [make_full_spec()]
    worker.layer_name_to_group_index = {"model.layers.0.self_attn": 0}
    worker.layer_name_to_spec_index = {"model.layers.0.self_attn": 0}
    worker.tp_rank = worker.pp_rank = worker.dp_rank = worker.pcp_rank = worker.dcp_rank = 0
    worker.tp_size = worker.pp_size = worker.dp_size = worker.pcp_size = worker.dcp_size = 1
    worker._recving_thread = None

    def fake_register(instance: MooncakePullConnectorWorker, _kv_caches: object) -> None:
        instance.xfer_handshake_metadata = make_transfer_metadata()

    created_threads: list[MagicMock] = []

    def fake_thread(**kwargs: object) -> MagicMock:
        ready_event = kwargs["ready_event"]
        assert isinstance(ready_event, threading.Event)
        thread = MagicMock()
        thread.start.side_effect = ready_event.set
        thread.is_alive.return_value = True
        created_threads.append(thread)
        return thread

    monkeypatch.setattr(
        base_worker.MooncakeBaseConnectorWorker,
        "register_kv_caches",
        fake_register,
    )
    monkeypatch.setattr(
        pull_worker,
        "MooncakePullRecvingThread",
        fake_thread,
    )
    monkeypatch.setattr(torch.npu, "current_device", MagicMock(return_value=0))

    worker.register_kv_caches({})

    assert len(created_threads) == expected_thread_count
    if is_consumer:
        created_threads[0].start.assert_called_once_with()
        assert worker._recving_thread is created_threads[0]
    else:
        assert worker._recving_thread is None


def test_mamba_unequal_tp_slices_into_wider_remote_cache() -> None:
    spec = SimpleNamespace(
        dtypes=(torch.float16, torch.float16),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    thread = make_thread(
        tp_size=2,
        tp_rank=1,
        kv_caches_base_addr=[[1000, 2000]],
        block_shapes=[[(3, 8), (1, 4, 4)]],
        block_strides=[[48, 32]],
        block_lens=[[48, 32]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(3, 16), (2, 4, 4)]],
        block_strides=[[96, 64]],
        block_lens=[[96, 64]],
        tp_base_addrs={0: [[5000, 6000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_mamba_transfer_addresses(
        spec,  # type: ignore[arg-type]
        remote_pcp_rank=0,
        remote_tp_rank=0,
        remote_tp_size=1,
        transfer_entries_by_layer={(0, 0): [("request", [1], [2])]},
        remote_metadata=remote,
        src_list=src,
        dst_list=dst,
        length_list=lengths,
    )

    assert src == [1048, 1064, 1080, 1056, 1072, 1088, 1060, 1076, 1092, 2032]
    assert dst == [5200, 5232, 5264, 5212, 5244, 5276, 5220, 5252, 5284, 6160]
    assert lengths == [8, 8, 8, 4, 4, 4, 4, 4, 4, 32]


@pytest.mark.parametrize(
    (
        "local_tp_size",
        "remote_tp_size",
        "local_heads",
        "remote_heads",
        "local_dcp_size",
        "remote_dcp_size",
        "fixed_heads",
        "expected_heads",
    ),
    [
        (8, 4, 1, 1, 1, 1, None, 4),
        (4, 8, 2, 1, 1, 1, None, 8),
        (16, 8, 1, 1, 4, 2, None, 4),
        (8, 16, 1, 1, 2, 4, None, 4),
        (16, 8, 1, 1, 4, 2, 1, 1),
    ],
)
def test_infer_total_kv_heads_across_tp_and_dcp_strategies(
    local_tp_size: int,
    remote_tp_size: int,
    local_heads: int,
    remote_heads: int,
    local_dcp_size: int,
    remote_dcp_size: int,
    fixed_heads: int | None,
    expected_heads: int,
) -> None:
    thread = make_thread(tp_size=local_tp_size)

    assert (
        thread._infer_total_num_kv_heads(
            local_num_kv_heads=local_heads,
            remote_num_kv_heads=remote_heads,
            local_pcp_size=1,
            remote_pcp_size=1,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            fixed_total_num_kv_heads=fixed_heads,
        )
        == expected_heads
    )


def test_infer_total_kv_heads_keeps_tp_replicas_when_dcp_spans_only_pcp() -> None:
    thread = make_thread(tp_size=8, pcp_size=2, dcp_size=2)

    assert (
        thread._infer_total_num_kv_heads(
            local_num_kv_heads=1,
            remote_num_kv_heads=2,
            local_pcp_size=2,
            remote_pcp_size=2,
            remote_tp_size=2,
            local_dcp_size=2,
            remote_dcp_size=1,
            fixed_total_num_kv_heads=None,
        )
        == 4
    )


def test_infer_total_kv_heads_rejects_inconsistent_topology() -> None:
    thread = make_thread(tp_size=4)

    with pytest.raises(ValueError, match="inconsistent total KV head counts"):
        thread._infer_total_num_kv_heads(
            local_num_kv_heads=2,
            remote_num_kv_heads=2,
            local_pcp_size=1,
            remote_pcp_size=1,
            remote_tp_size=8,
            local_dcp_size=1,
            remote_dcp_size=1,
            fixed_total_num_kv_heads=None,
        )


@pytest.mark.parametrize(
    (
        "local_tp_size",
        "local_tp_rank",
        "local_dcp_size",
        "remote_tp_size",
        "remote_dcp_size",
        "total_heads",
        "expected_groups",
    ),
    [
        (4, 2, 1, 8, 1, 4, [[4, 5]]),
        (2, 0, 1, 4, 1, 8, [[0], [1]]),
        (16, 10, 4, 8, 2, 4, [[4, 5]]),
        (8, 5, 2, 16, 4, 4, [[8, 9, 10, 11]]),
        (8, 6, 4, 16, 4, 4, [[8, 9, 10, 11], [12, 13, 14, 15]]),
        (16, 13, 4, 8, 4, 4, [[4, 5, 6, 7]]),
        (4, 3, 4, 8, 8, 1, [list(range(8))]),
        (8, 6, 8, 4, 4, 1, [list(range(4))]),
    ],
)
def test_attention_remote_tp_rank_groups_cover_tp_and_dcp_matrix(
    local_tp_size: int,
    local_tp_rank: int,
    local_dcp_size: int,
    remote_tp_size: int,
    remote_dcp_size: int,
    total_heads: int,
    expected_groups: list[list[int]],
) -> None:
    thread = make_thread(tp_size=local_tp_size, tp_rank=local_tp_rank, dcp_size=local_dcp_size)

    assert (
        thread._get_attention_remote_tp_rank_groups(
            remote_tp_size=remote_tp_size,
            remote_pcp_size=1,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            total_num_kv_heads=total_heads,
        )
        == expected_groups
    )


def test_layer_remote_tp_rank_groups_apply_spec_specific_dcp_rules() -> None:
    full_thread = make_thread(
        tp_size=16,
        tp_rank=10,
        dcp_size=4,
        block_shapes=[[(1, 16, 4)]],
    )
    full_remote = make_pp_metadata(block_shapes=[[(1, 16, 4)]])
    assert full_thread._get_layer_remote_tp_rank_groups(
        0, 0, make_full_spec(), full_remote, remote_pcp_size=1, remote_tp_size=8, remote_dcp_size=2
    ) == [[4, 5]]

    mla_thread = make_thread(tp_size=4, tp_rank=2, dcp_size=4)
    mla_spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    assert mla_thread._get_layer_remote_tp_rank_groups(
        0, 0, mla_spec, make_pp_metadata(), remote_pcp_size=1, remote_tp_size=8, remote_dcp_size=8
    ) == [list(range(8))]

    swa_thread = make_thread(
        tp_size=4,
        tp_rank=2,
        dcp_size=4,
        block_shapes=[[(1, 16, 4)]],
    )
    swa_remote = make_pp_metadata(block_shapes=[[(1, 16, 4)]])
    assert swa_thread._get_layer_remote_tp_rank_groups(
        0, 0, make_sliding_spec(), swa_remote, remote_pcp_size=1, remote_tp_size=4, remote_dcp_size=4
    ) == [[2]]

    circular_thread = make_thread(tp_size=4, tp_rank=2, pcp_size=2, dcp_size=4)
    for circular_spec in (make_circular_spec(), make_kpool_tail_spec()):
        assert circular_thread._get_layer_remote_tp_rank_groups(
            0,
            0,
            circular_spec,
            make_pp_metadata(),
            remote_pcp_size=2,
            remote_tp_size=4,
            remote_dcp_size=4,
        ) == [list(range(8))]


@pytest.mark.parametrize(
    (
        "local_dcp_size",
        "local_dcp_rank",
        "remote_dcp_size",
        "candidate_ranks",
        "local_blocks",
        "remote_blocks",
        "expected",
    ),
    [
        (
            1,
            0,
            4,
            [0, 1, 2, 3],
            [10, 11, 12, 13],
            [20],
            [(0, [10], [20]), (1, [11], [20]), (2, [12], [20]), (3, [13], [20])],
        ),
        (4, 3, 2, [4, 5], [10, 11], [20, 21, 22, 23], [(5, [10, 11], [21, 23])]),
        (
            2,
            1,
            4,
            [4, 5, 6, 7],
            [10, 11, 12, 13],
            [20, 21],
            [(5, [10, 12], [20, 21]), (7, [11, 13], [20, 21])],
        ),
        (4, 2, 4, [4, 5, 6, 7], [10, 11], [20, 21], [(6, [10, 11], [20, 21])]),
    ],
)
def test_compute_block_ids_across_equal_block_size_dcp_matrix(
    local_dcp_size: int,
    local_dcp_rank: int,
    remote_dcp_size: int,
    candidate_ranks: list[int],
    local_blocks: list[int],
    remote_blocks: list[int],
    expected: list[tuple[int, list[int], list[int]]],
) -> None:
    thread = make_thread(
        tp_size=max(local_dcp_size, 1),
        tp_rank=local_dcp_rank,
        dcp_size=local_dcp_size,
        dcp_rank=local_dcp_rank,
    )

    # Supply a complete prompt range covered by both block tables.
    prompt_tokens = min(len(local_blocks) * 16 * local_dcp_size, len(remote_blocks) * 16 * remote_dcp_size)
    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[candidate_ranks],
        remote_dcp_size=remote_dcp_size,
        spec_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=local_blocks,
        local_full_group_block_ids=local_blocks,
        remote_group_block_ids=remote_blocks,
        local_num_prompt_tokens=prompt_tokens + 1,
        remote_num_prompt_tokens=prompt_tokens,
        num_computed_tokens=0,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_full_spec(),
        selection_index=0,
        remote_interleave_size=16,
    )

    assert result == expected


@pytest.mark.parametrize(
    (
        "local_dcp_size",
        "local_dcp_rank",
        "remote_dcp_size",
        "candidate_ranks",
        "local_block_size",
        "remote_block_size",
        "local_scale",
        "remote_scale",
        "local_blocks",
        "remote_blocks",
        "prompt_tokens",
        "expected",
    ),
    [
        (
            2,
            0,
            4,
            [0, 1, 2, 3],
            16,
            32,
            1,
            2,
            [10, 11, 12, 13],
            [20],
            128,
            [(0, [10], [40]), (1, [11], [40]), (2, [12], [40]), (3, [13], [40])],
        ),
        (
            4,
            1,
            2,
            [4, 5],
            32,
            16,
            2,
            1,
            [10, 11],
            [30, 31, 32, 33, 34, 35],
            256,
            [(4, [20, 22], [31, 35]), (5, [21, 23], [31, 35])],
        ),
    ],
)
def test_compute_block_ids_across_unequal_block_size_dcp_matrix(
    local_dcp_size: int,
    local_dcp_rank: int,
    remote_dcp_size: int,
    candidate_ranks: list[int],
    local_block_size: int,
    remote_block_size: int,
    local_scale: int,
    remote_scale: int,
    local_blocks: list[int],
    remote_blocks: list[int],
    prompt_tokens: int,
    expected: list[tuple[int, list[int], list[int]]],
) -> None:
    thread = make_thread(
        tp_size=max(local_dcp_size, 1),
        tp_rank=local_dcp_rank,
        dcp_size=local_dcp_size,
        dcp_rank=local_dcp_rank,
    )

    thread.vllm_config.parallel_config.cp_kv_cache_interleave_size = local_block_size
    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[candidate_ranks],
        remote_dcp_size=remote_dcp_size,
        spec_index=0,
        local_block_size=local_block_size,
        remote_block_size=remote_block_size,
        local_group_block_ids=local_blocks,
        local_full_group_block_ids=local_blocks,
        remote_group_block_ids=remote_blocks,
        local_num_prompt_tokens=prompt_tokens,
        remote_num_prompt_tokens=prompt_tokens,
        num_computed_tokens=0,
        local_block_size_scale=local_scale,
        remote_block_size_scale=remote_scale,
        spec=make_full_spec(local_block_size),
        selection_index=0,
        remote_interleave_size=remote_block_size,
    )

    assert result == expected


@pytest.mark.parametrize(("local_tp", "remote_tp"), [(4, 8), (8, 4), (4, 4), (2, 3)])
@pytest.mark.parametrize("remote_pcp", [1, 2])
def test_replicated_mamba_selects_one_complete_producer_replica(local_tp: int, remote_tp: int, remote_pcp: int) -> None:
    spec = replace(make_mamba_spec(), tp_replicated=True)
    thread = make_thread(tp_size=local_tp, tp_rank=local_tp - 1)
    groups = thread._get_layer_remote_tp_rank_groups(0, 0, spec, make_pp_metadata(), remote_pcp, remote_tp, 1)
    assert groups == [list(range(remote_pcp * remote_tp))]
    transfers = thread._compute_group_block_ids(
        "request", groups, 1, 0, 16, 16, [2], [2], [3], 15, 15, 0, 1, 1, spec, 1, remote_interleave_size=1
    )
    assert transfers == [(1, [2], [3])]


@pytest.mark.parametrize(("local_tp", "remote_tp"), [(4, 8), (8, 4), (4, 4), (2, 3)])
@pytest.mark.parametrize("mismatch", [None, "shape", "length"])
def test_replicated_short_conv_copies_complete_state_between_different_ranks(
    local_tp: int, remote_tp: int, mismatch: str | None
) -> None:
    spec = replace(
        make_mamba_spec(),
        shapes=((3, 16),),
        dtypes=(torch.float16,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
        tp_replicated=True,
    )
    thread = make_thread(
        tp_size=local_tp,
        tp_rank=local_tp - 1,
        kv_caches_base_addr=[[1000]],
        block_shapes=[[(3, 16)]],
        block_strides=[[128]],
        block_lens=[[96]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(6, 8) if mismatch == "shape" else (3, 16)]],
        block_strides=[[160]],
        block_lens=[[94 if mismatch == "length" else 96]],
        tp_base_addrs={0: [[5000]]},
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    def append() -> None:
        thread._append_mamba_transfer_addresses(
            spec, 0, 0, remote_tp, {(0, 0): [("request", [1], [2])]}, remote, src, dst, lengths
        )

    if mismatch is not None:
        with pytest.raises(ValueError, match="replicated Mamba metadata mismatch"):
            append()
    else:
        append()
        assert src == [1128]
        assert dst == [5320]
        assert lengths == [96]


@pytest.mark.parametrize(
    ("interleave", "message"),
    [
        (0, "positive multiple of the kernel block size"),
        (-128, "positive multiple of the kernel block size"),
        (192, "positive multiple of the kernel block size"),
        (384, "must divide the local scheduler page size"),
    ],
)
def test_interleaved_dcp_rejects_invalid_alignment(interleave, message) -> None:
    thread = make_thread(
        dcp_size=2,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave)),
    )
    with pytest.raises(ValueError, match=message):
        thread._compute_group_block_ids(
            request_id="request",
            spec_index=0,
            spec=make_full_spec(block_size=512),
            local_group_block_ids=[],
            remote_dcp_size=1,
            remote_tp_rank_groups=[[0]],
            local_block_size=512,
            remote_block_size=512,
            local_full_group_block_ids=[10],
            remote_group_block_ids=[20],
            local_num_prompt_tokens=513,
            remote_num_prompt_tokens=512,
            num_computed_tokens=0,
            local_block_size_scale=4,
            remote_block_size_scale=4,
            selection_index=0,
            remote_interleave_size=512,
        )


def test_interleaved_dcp_does_not_copy_a_fully_cached_partial_block() -> None:
    thread = make_thread(
        dcp_size=2,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=128)),
    )
    assert (
        thread._compute_group_block_ids(
            request_id="request",
            spec_index=0,
            spec=make_full_spec(block_size=512),
            local_group_block_ids=[],
            remote_dcp_size=1,
            remote_tp_rank_groups=[[0]],
            local_block_size=512,
            remote_block_size=512,
            local_full_group_block_ids=[],
            remote_group_block_ids=[],
            local_num_prompt_tokens=124,
            remote_num_prompt_tokens=123,
            num_computed_tokens=123,
            local_block_size_scale=4,
            remote_block_size_scale=4,
            selection_index=0,
            remote_interleave_size=512,
        )
        == []
    )


@pytest.mark.parametrize(
    ("computed", "local_ids", "remote_ids"),
    [(0, [40, 41, 42, 43, 68, 69], [41, 47, 53, 59, 65, 71]), (1024, [68, 69], [65, 71])],
)
def test_interleaved_dcp_crosses_local_pages_using_full_block_table(computed, local_ids, remote_ids) -> None:
    thread = make_thread(
        dcp_size=2,
        dcp_rank=1,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=128)),
    )
    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        spec_index=0,
        local_block_size=512,
        remote_block_size=256,
        local_group_block_ids=[17] if computed else [10, 17],
        local_full_group_block_ids=[10, 17],
        remote_group_block_ids=[20, 23, 26, 29, 32, 35],
        local_num_prompt_tokens=1537,
        remote_num_prompt_tokens=1536,
        num_computed_tokens=computed,
        local_block_size_scale=4,
        remote_block_size_scale=2,
        spec=make_full_spec(block_size=512),
        selection_index=0,
        remote_interleave_size=256,
    )
    assert result == [(0, local_ids, remote_ids)]


@pytest.mark.parametrize(("local_dcp", "remote_dcp"), [(1, 4), (4, 1), (2, 4), (4, 2), (8, 8)])
@pytest.mark.parametrize(
    ("local_page", "remote_page", "local_interleave", "remote_interleave"),
    [
        (512, 768, 128, 256),
        (768, 512, 384, 128),
        (512, 512, 256, 128),
        (768, 1536, 768, 1536),
    ],
)
@pytest.mark.parametrize("computed", [0, 133, 1536])
def test_dcp_mapping_uses_each_peers_interleave(
    local_dcp, remote_dcp, local_page, remote_page, local_interleave, remote_interleave, computed
) -> None:
    kernel_size = 128
    end_token = 3179
    local_blocks = [10 + 3 * i for i in range(32)]
    remote_blocks = [20 + 5 * i for i in range(32)]
    # Two independent head pieces, each with two replicas of all P DCP shards.
    rank_groups = [list(range(2 * remote_dcp)), list(range(100, 100 + 2 * remote_dcp))]
    selection = 1
    for local_rank in range(local_dcp):
        thread = make_thread(
            dcp_size=local_dcp,
            dcp_rank=local_rank,
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=local_interleave)),
        )
        result = thread._compute_group_block_ids(
            request_id="request",
            remote_tp_rank_groups=rank_groups,
            remote_dcp_size=remote_dcp,
            spec_index=0,
            local_block_size=local_page,
            remote_block_size=remote_page,
            local_group_block_ids=[],
            local_full_group_block_ids=local_blocks,
            remote_group_block_ids=remote_blocks,
            local_num_prompt_tokens=end_token + 1,
            remote_num_prompt_tokens=end_token,
            num_computed_tokens=computed,
            local_block_size_scale=local_page // kernel_size,
            remote_block_size_scale=remote_page // kernel_size,
            spec=make_full_spec(block_size=local_page),
            selection_index=selection,
            remote_interleave_size=remote_interleave,
        )
        # Independent slot-writer oracle: restart ownership at virtual pages,
        # then index each peer's kernel block table using the local offset.
        expected: dict[int, list[tuple[int, int]]] = {}
        for token in range(computed // kernel_size * kernel_size, end_token, kernel_size):
            lp, lo = divmod(token, local_page * local_dcp)
            if local_dcp > 1:
                if lo // local_interleave % local_dcp != local_rank:
                    continue
                lo = lo // (local_interleave * local_dcp) * local_interleave + lo % local_interleave
            rp, ro = divmod(token, remote_page * remote_dcp)
            owner = 0
            if remote_dcp > 1:
                owner = ro // remote_interleave % remote_dcp
                ro = ro // (remote_interleave * remote_dcp) * remote_interleave + ro % remote_interleave
            pair = (
                local_blocks[lp] * (local_page // kernel_size) + lo // kernel_size,
                remote_blocks[rp] * (remote_page // kernel_size) + ro // kernel_size,
            )
            for ranks in rank_groups:
                rank = ranks[remote_dcp + owner]
                expected.setdefault(rank, []).append(pair)
        actual = {rank: list(zip(local_ids, remote_ids)) for rank, local_ids, remote_ids in result}
        assert len(actual) == len(result)
        assert actual == expected


@pytest.mark.parametrize(
    ("interleave", "message"),
    [
        (192, "positive multiple of the kernel block size"),
        (384, "divide the remote scheduler page size"),
    ],
)
def test_dcp_mapping_rejects_invalid_remote_interleave(interleave, message) -> None:
    thread = make_thread(
        dcp_size=2, vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=128))
    )
    with pytest.raises(ValueError, match=message):
        thread._compute_group_block_ids(
            "request",
            [[0, 1]],
            2,
            0,
            512,
            512,
            [10],
            [10],
            [20],
            513,
            512,
            0,
            4,
            4,
            make_full_spec(block_size=512),
            0,
            remote_interleave_size=interleave,
        )


@pytest.mark.parametrize("missing_side", ["local", "remote"])
def test_dcp_mapping_rejects_incomplete_block_tables(missing_side) -> None:
    thread = make_thread(
        dcp_size=2, vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=128))
    )
    with pytest.raises(ValueError, match="do not cover"):
        thread._compute_group_block_ids(
            "request",
            [[0, 1]],
            2,
            0,
            512,
            512,
            [10],
            [] if missing_side == "local" else [10],
            [] if missing_side == "remote" else [20],
            513,
            512,
            0,
            4,
            4,
            make_full_spec(block_size=512),
            0,
            remote_interleave_size=256,
        )


def test_transfer_bucket_caches_remote_interleave_separately() -> None:
    thread = make_thread()
    thread._compute_group_block_ids = MagicMock(return_value=[(0, [10], [20])])
    cache: dict[str, Any] = {}
    for interleave in [8, 16]:
        remote = replace(make_pp_metadata(), cp_kv_cache_interleave_size=interleave)
        thread._build_transfer_block_buckets(
            remote,
            [(0, 0)],
            {(0, 0): [[0]]},
            1,
            1,
            {"request": make_req_meta()},
            cache,
        )
    calls = thread._compute_group_block_ids.call_args_list
    assert len(calls) == 2
    assert [call.args[16] for call in calls] == [8, 16]


@pytest.mark.parametrize("mode", ["none", "align"])
@pytest.mark.parametrize("tail,expected", [(0, 25), (1, 24), (3, 22)])
def test_c16_mamba_receiver_uses_spec_reservation(mode, tail, expected):
    thread = make_thread(num_speculative_tokens=3, _kimi_c8_enabled=False)
    state = replace(make_mamba_spec(), mamba_cache_mode=mode, num_speculative_blocks=tail)
    result = thread._compute_group_block_ids(
        "c16",
        [[0]],
        1,
        0,
        16,
        16,
        [20, 21, 22, 23, 24, 25],
        [20, 21, 22, 23, 24, 25],
        [99],
        33,
        32,
        0,
        1,
        1,
        state,
        0,
        remote_interleave_size=16,
    )
    assert result == [(0, [expected], [99])]
