# SPDX-License-Identifier: Apache-2.0

import ctypes
import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import msgspec
import numpy as np
import numpy.typing as npt
import pytest
import torch
from cachetools import LRUCache
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, pull_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    MooncakeConnectorMetadata,
    MooncakeTransferMetadataGroups,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import (
    MooncakePullConnectorWorker,
    MooncakePullRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.stats import MooncakeKVConnectorStats
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    REMOTE_ENGINE_CACHE_MAX_SIZE,
    group_concurrent_contiguous,
)
from vllm_ascend.distributed.kv_transfer.utils.utils import concat_uint64_chunks

from .helpers import (
    make_attention_spec,
    make_circular_spec,
    make_full_spec,
    make_group,
    make_kpool_tail_spec,
    make_mamba_spec,
    make_metadata_groups,
    make_pp_metadata,
    make_sfa_indexer_spec,
    make_sliding_spec,
    make_transfer_metadata,
    vllm_dcp_ranks_by_worker,
)


def _flatten_chunks(
    src: list[npt.NDArray[np.uint64]],
    dst: list[npt.NDArray[np.uint64]],
    lengths: list[npt.NDArray[np.uint64]],
) -> tuple[list[int], list[int], list[int]]:
    return (
        concat_uint64_chunks(src).tolist(),
        concat_uint64_chunks(dst).tolist(),
        concat_uint64_chunks(lengths).tolist(),
    )


@pytest.mark.parametrize("heads", [2, 7])
def test_equal_tp1_nhd_transfers_physical_pages_without_head_slicing(heads):
    spec = make_full_spec(num_kv_heads=heads)
    shape = (spec.block_size, heads, spec.head_size)
    source = np.arange(4 * np.prod(shape), dtype=np.uint16).reshape((4, *shape))
    destination = np.zeros_like(source)
    size = source[0].nbytes
    thread = make_thread()
    thread.kv_cache_specs = [spec]
    name = thread.layer_names[0]
    thread.nhd_layers = (name,)
    thread.block_shapes = [[shape]]
    thread.block_lens = thread.block_strides = [[size]]
    thread.kv_caches_base_addr = [[destination.ctypes.data]]
    remote = replace(
        make_pp_metadata(
            block_shapes=[[shape]],
            block_lens=[[size]],
            block_strides=[[size]],
            tp_base_addrs={0: [[source.ctypes.data]]},
        ),
        nhd_layers=(name,),
    )
    assert thread._get_layer_remote_tp_rank_groups(0, 0, spec, remote, 1, 1, 1) == [[0]]
    for local_tp, remote_tp in [(1, heads), (heads, 1)]:
        thread.tp_size = local_tp
        with pytest.raises(ValueError, match="unequal TP requires HND"):
            thread._get_layer_remote_tp_rank_groups(0, 0, spec, remote, 1, remote_tp, 1)
    thread.tp_size = 1
    local: list[npt.NDArray[np.uint64]] = []
    peer: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("request", [0, 2], [3, 1])]}, remote, local, peer, lengths
    )
    dst, src, sizes = _flatten_chunks(local, peer, lengths)
    assert sizes == [size, size]
    for target, origin, count in zip(dst, src, sizes, strict=True):
        ctypes.memmove(target, origin, count)
    np.testing.assert_array_equal(destination[[0, 2]], source[[3, 1]])
    assert not destination[[1, 3]].any()


def test_nhd_tp1_preserves_context_parallel_rank_groups():
    thread = make_thread()
    thread.pcp_size = thread.dcp_size = 2
    name = thread.layer_names[0]
    thread.nhd_layers = (name,)
    spec = make_full_spec(num_kv_heads=7)
    thread.block_shapes = [[(spec.block_size, spec.num_kv_heads, spec.head_size)]]
    remote = replace(
        make_pp_metadata(
            layer_dcp_sizes=[thread.dcp_size],
            block_shapes=thread.block_shapes,
        ),
        nhd_layers=(name,),
    )
    assert thread._get_layer_remote_tp_rank_groups(0, 0, spec, remote, 2, 1, 2) == [[0, 1]]


def make_thread(*, thread_cls=MooncakePullRecvingThread, **overrides: object) -> MooncakePullRecvingThread:
    thread = thread_cls.__new__(thread_cls)
    thread.staging_reader = None
    thread.remote_metadata_lock = threading.Lock()
    thread.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=16, enable_fault_tolerance=False)
    )
    thread.pull_transfer_mode = "batch"
    thread.tp_rank = 0
    thread.tp_size = 1
    thread.pp_rank = 0
    thread.pcp_rank = 0
    thread.pcp_size = 1
    thread.dcp_rank = 0
    thread.dcp_size = 1
    thread._dp_index = 0
    thread._replica_selection_counters = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
    thread.num_key_value_heads = 0
    thread.num_speculative_tokens = 0
    thread.layer_names = ["model.layers.0.self_attn"]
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
    thread.transfer_stats = MooncakeKVConnectorStats()
    thread.transfer_stats_lock = threading.Lock()
    thread.finished_requests = queue.SimpleQueue()
    thread.request_queue = queue.Queue()
    for name, value in overrides.items():
        setattr(thread, name, value)
    if "group_indices" not in overrides:
        thread.group_indices = [0] * len(thread.layer_names)
    if "kv_cache_config" not in overrides:
        thread.kv_cache_config = SimpleNamespace(kv_cache_groups=[make_group(thread.kv_cache_specs[0])])
    thread._process_next = (
        thread._process_next_request if thread.pull_transfer_mode == "request" else thread._process_next_batch
    )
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
        num_external_tokens=32,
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
    dcp_ranks = vllm_dcp_ranks_by_worker(8, 2, remote_dcp_size)
    expected_group = sorted(expected_group, key=lambda worker: (worker // remote_dcp_size, dcp_ranks[worker]))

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
        group_index=0,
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
    for worker_rank, dcp_rank in enumerate(vllm_dcp_ranks_by_worker(4, 2, 8)):
        tp_rank, pcp_rank = divmod(worker_rank, 2)
        thread = make_thread(
            tp_size=4,
            tp_rank=tp_rank,
            pcp_size=2,
            pcp_rank=pcp_rank,
            dcp_size=8,
            dcp_rank=dcp_rank,
        )
        result = thread._compute_group_block_ids(
            request_id="request",
            remote_tp_rank_groups=thread._get_attention_remote_tp_rank_groups(4, 2, 8, 8, 1),
            remote_dcp_size=8,
            group_index=0,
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

        assert result == [(worker_rank, [10], [20])]


@pytest.mark.parametrize("local_pcp", [False, True])
@pytest.mark.parametrize("remote_pcp", [False, True])
def test_mamba_tp_groups_follow_non_replicated_tp_ratio(local_pcp: bool, remote_pcp: bool) -> None:
    local_smaller = make_thread(
        tp_size=1 if local_pcp else 2,
        tp_rank=0 if local_pcp else 1,
        pcp_size=2 if local_pcp else 1,
        pcp_rank=1 if local_pcp else 0,
    )
    assert local_smaller._get_mamba_remote_tp_rank_groups(4 if remote_pcp else 1, 1 if remote_pcp else 4) == [[2], [3]]

    local_larger = make_thread(
        tp_size=1 if local_pcp else 4,
        tp_rank=0 if local_pcp else 3,
        pcp_size=4 if local_pcp else 1,
        pcp_rank=3 if local_pcp else 0,
    )
    assert local_larger._get_mamba_remote_tp_rank_groups(2 if remote_pcp else 1, 1 if remote_pcp else 2) == [[1]]

    with pytest.raises(ValueError, match="integer ratio"):
        local_larger._get_mamba_remote_tp_rank_groups(3 if remote_pcp else 1, 1 if remote_pcp else 3)


@pytest.mark.parametrize(("local_tp", "local_pcp"), [(1, 8), (8, 1), (4, 2), (2, 2), (1, 1)])
@pytest.mark.parametrize(("remote_tp", "remote_pcp"), [(1, 8), (8, 1), (4, 2), (2, 2), (1, 1)])
def test_mamba_head_groups_follow_worker_rank(local_tp, local_pcp, remote_tp, remote_pcp) -> None:
    local_size, remote_size = local_tp * local_pcp, remote_tp * remote_pcp
    for local_rank in range(local_size):
        tp_rank, pcp_rank = divmod(local_rank, local_pcp)
        thread = make_thread(tp_size=local_tp, tp_rank=tp_rank, pcp_size=local_pcp, pcp_rank=pcp_rank)
        # Select every producer whose global head interval overlaps this consumer.
        expected = [
            [rank]
            for rank in range(remote_size)
            if rank * local_size < (local_rank + 1) * remote_size and local_rank * remote_size < (rank + 1) * local_size
        ]
        assert thread._get_mamba_remote_tp_rank_groups(remote_pcp, remote_tp) == expected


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


@pytest.mark.parametrize("ordinary_dcp,layer_dcp", [(2, 1), (1, 2), (1, 4)])
def test_build_remote_layout_rejects_remote_kv_parallel_with_remote_dcp(ordinary_dcp, layer_dcp) -> None:
    thread = make_thread()
    groups = replace(
        make_metadata_groups(use_kv_pp=True, pp_metadata=make_pp_metadata(layer_dcp_sizes=[layer_dcp])),
        dcp_size=ordinary_dcp,
    )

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
    assert make_thread()._select_remote_tp_rank([2, 3, 4], 4) == 3


def test_compute_full_attention_blocks_skips_remote_prefix_and_balances_replica() -> None:
    thread = make_thread()

    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[2, 3]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[9, 10, 11],
        remote_group_block_ids=[20, 21, 22],
        local_num_prompt_tokens=48,
        remote_num_prompt_tokens=48,
        num_computed_tokens=16,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_full_spec(),
        selection_index=1,
        remote_interleave_size=16,
        num_external_tokens=32,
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
        group_index=0,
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
        group_index=0,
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


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("pages_per_rank", [1, 2])
@pytest.mark.parametrize("shared_table", [False, True])
@pytest.mark.parametrize("prefix_hit", [False, True])
@pytest.mark.parametrize("local_on,remote_on", [(False, False), (False, True), (True, False), (True, True)])
def test_indexer_cp_original_specs_copy_main_kv_and_owned_index_tokens(
    tp, pages_per_rank, shared_table, prefix_hit, local_on, remote_on
):
    span = 128 * tp * pages_per_rank
    history = 3 * span + 67
    prefix = span if prefix_hit else 0
    positions = torch.arange((history + 127) // 128 * 128)
    producer_ids = 1 + 2 * torch.arange(len(positions) // 128)
    main_ids = [2, 5, 8, 11]
    index_ids = main_ids if shared_table else [3, 7, 10, 13]
    for rank in range(tp):
        thread = make_thread(
            tp_size=tp,
            tp_rank=rank,
            dcp_size=1,
            dcp_rank=0,
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=128)),
        )
        for is_index in (False, True):
            shards = tp if is_index and local_on else 1
            remote_shards = tp if is_index and remote_on else 1
            spec = (
                replace(make_sfa_indexer_spec(block_size=span, replication_size=1), indexer_cp_size=shards)
                if is_index
                else make_full_spec(block_size=span)
            )
            remote = make_pp_metadata(layer_dcp_sizes=[remote_shards])
            assert thread._get_attention_dcp_sizes(spec, 0, remote) == (shards, remote_shards)
            block_ids = index_ids if is_index else main_ids
            scale = span // (128 * shards)
            values = positions + 10000 * (1 + is_index) + (0 if is_index else rank)
            valid = positions < history
            sources = []
            for remote_rank in range(tp):
                source = torch.full((int(producer_ids[-1]) + 1, 128), -17, dtype=torch.int64)
                remote_owned = valid & ((positions // 128 % remote_shards) == remote_rank % remote_shards)
                remote_pages = producer_ids[positions[remote_owned] // (128 * remote_shards)]
                source[remote_pages, positions[remote_owned] % 128] = values[remote_owned]
                sources.append(source)
            target = torch.full(((max(block_ids) + 1) * scale, 128), -99, dtype=torch.int64)
            expected = torch.full_like(target, -99)
            owned = (positions // 128 % tp == rank) if shards > 1 else torch.ones_like(positions, dtype=torch.bool)
            local_positions = positions[owned]
            pages = torch.tensor(block_ids)[local_positions // span] * scale + local_positions % span // (128 * shards)
            offsets = local_positions % 128
            expected[pages, offsets] = torch.where(local_positions < history, values[owned], -17)
            cached = local_positions < prefix
            target[pages[cached], offsets[cached]] = values[owned][cached]
            transfers = thread._compute_group_block_ids(
                request_id="indexer-cp",
                remote_tp_rank_groups=[list(range(tp))] if is_index else [[rank]],
                remote_dcp_size=remote_shards,
                group_index=0,
                local_block_size=span // shards,
                remote_block_size=128,
                local_group_block_ids=block_ids[prefix // span :],
                local_full_group_block_ids=block_ids,
                remote_group_block_ids=producer_ids.tolist(),
                local_num_prompt_tokens=history + 1,
                remote_num_prompt_tokens=history,
                num_computed_tokens=prefix,
                local_block_size_scale=scale,
                remote_block_size_scale=1,
                spec=spec,
                selection_index=rank,
                remote_interleave_size=128,
            )
            for remote_rank, local_pages, remote_pages in transfers:
                assert remote_rank in range(tp)
                for local_page, remote_page in zip(local_pages, remote_pages, strict=True):
                    target[local_page].copy_(sources[remote_rank][remote_page])
            torch.testing.assert_close(target, expected, rtol=0, atol=0)
            assert spec.block_size == span


@pytest.mark.parametrize("rank", range(8))
@pytest.mark.parametrize("computed", [0, 1536])
def test_dcp8_sharded_indexer_pd_uses_interleave_not_kernel_multiplier(rank, computed):
    thread = make_thread(tp_size=8, tp_rank=rank, dcp_size=8, dcp_rank=rank)
    thread.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=768))
    result = thread._compute_group_block_ids(
        request_id="request",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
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
        layer_dcp_sizes=[1 if remote_replication_size > 1 else remote_dcp_size],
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
        requests={
            "request": replace(
                make_req_meta(),
                local_num_prompt_tokens=64,
                remote_num_prompt_tokens=64,
                num_external_tokens=64,
            )
        },
        transfer_block_ids_by_spec={},
    )

    assert buckets[(0, 0)][0][(0, 0)] == [("request", [20, 21, 22, 23], [80, 81, 82, 83])]
    assert request_ids == {(0, 0): {"request"}}


def test_qsa_compressed_pull_mapping_accepts_prefill_only_pcp(
    qsa_compressed_block_scales: tuple[int, int, int],
) -> None:
    manager_block_size, prefill_scale, decode_scale = qsa_compressed_block_scales
    spec = make_full_spec(block_size=manager_block_size, num_kv_heads=1)
    thread = make_thread(
        pcp_size=1,
        kv_cache_specs=[spec],
        layer_block_sizes=[manager_block_size],
        block_size_scales=[[decode_scale]],
    )
    remote = make_pp_metadata(
        layer_block_sizes=[manager_block_size],
        block_size_scales=[[prefill_scale]],
    )
    req = replace(
        make_req_meta(local=([1, 2],), remote=([5, 6],)),
        local_num_prompt_tokens=2048,
        remote_num_prompt_tokens=2048,
        num_external_tokens=2048,
    )

    buckets, request_ids = thread._build_transfer_block_buckets(
        remote_metadata=remote,
        layer_pairs=[(0, 0)],
        tp_rank_groups_by_layer={(0, 0): [[0, 1]]},
        remote_pcp_size=2,
        remote_dcp_size=1,
        requests={"request": req},
        transfer_block_ids_by_spec={},
    )

    assert buckets[(0, 0)][0][(0, 0)] == [("request", [2, 3, 4, 5], [10, 11, 12, 13])]
    assert request_ids == {(0, 0): {"request"}}


def test_unsharded_fa_uses_tp_transfer_with_global_dcp() -> None:
    spec = replace(make_full_spec(num_kv_heads=4), dcp_sharded=False)
    thread = make_thread(
        tp_size=2,
        tp_rank=1,
        dcp_size=2,
        dcp_rank=1,
        kv_cache_specs=[spec],
        block_shapes=[[(2, 16, 4)]],
    )
    remote = make_pp_metadata(
        dcp_sharded=[False],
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

    src: list[npt.NDArray[np.uint64]] = []
    dst: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []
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
    assert _flatten_chunks(src, dst, lengths) == ([2280], [8560], [256])


def test_compute_sliding_window_blocks_uses_unhashed_suffix() -> None:
    spec = make_attention_spec()
    thread = make_thread(kv_cache_specs=[spec])
    thread.kv_cache_config.kv_cache_groups = [make_group(spec, SlidingWindowManager.config(sliding_window=64))]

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
        spec,
        0,
        remote_interleave_size=16,
    )

    assert result == [(0, [10, 11], [20, 21])]


def test_swa_pull_with_unequal_logical_pages() -> None:
    spec = make_attention_spec()
    thread = make_thread(kv_cache_specs=[spec])
    thread.kv_cache_config.kv_cache_groups = [make_group(spec, SlidingWindowManager.config(sliding_window=64))]
    result = thread._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        local_block_size=16,
        remote_block_size=8,
        local_group_block_ids=[7, 13],
        local_full_group_block_ids=[0, 7, 13],
        remote_group_block_ids=[11, 0, 17, 23],
        local_num_prompt_tokens=44,
        remote_num_prompt_tokens=43,
        num_computed_tokens=21,
        local_block_size_scale=4,
        remote_block_size_scale=2,
        spec=spec,
        selection_index=0,
        remote_interleave_size=4,
    )

    # Pull returns D's physical blocks first, paired with the resident blocks on P.
    assert result == [(0, [29, 52, 53, 54], [23, 34, 35, 46])]


@pytest.mark.parametrize(
    "remote_prompt_len,local_prompt_len,remote_start,unhashed_start,scale",
    [
        (17, 18, 0, 0, 1),  # Short prompt: no tail clipping.
        (128, 129, 3, 0, 2),  # Tail begins after the local uncached suffix.
        (128, 129, 3, 3, 1),  # Matching suffix boundaries.
        (128, 129, 3, 7, 2),  # Only the final producer page is missing locally.
        (129, 130, 3, 4, 2),  # Extra retention crosses a page before the local suffix.
        (129, 130, 4, 9, 1),  # No uncached producer pages remain.
    ],
)
def test_compute_sliding_window_tail_preserves_logical_positions(
    remote_prompt_len, local_prompt_len, remote_start, unhashed_start, scale
) -> None:
    spec = make_attention_spec()
    thread = make_thread(kv_cache_specs=[spec])
    thread.kv_cache_config.kv_cache_groups = [make_group(spec, SlidingWindowManager.config(sliding_window=64))]
    remote_end = (remote_prompt_len + 15) // 16
    local_end = (local_prompt_len + 15) // 16
    local_full = list(range(100, 100 + local_end))
    remote_tail = list(range(200 + remote_start, 200 + remote_end))

    result = thread._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        16,
        16,
        local_full[unhashed_start:],
        local_full,
        remote_tail,
        local_prompt_len,
        remote_prompt_len,
        unhashed_start * 16,
        scale,
        scale,
        spec,
        0,
        remote_interleave_size=16,
    )

    logical_pages = range(max(unhashed_start, remote_start), min(local_end, remote_end))
    expected_local = [(100 + page) * scale + offset for page in logical_pages for offset in range(scale)]
    expected_remote = [(200 + page) * scale + offset for page in logical_pages for offset in range(scale)]
    assert result == [(0, expected_local, expected_remote)]


@pytest.mark.parametrize("spec", [make_circular_spec(), make_kpool_tail_spec()])
def test_compute_circular_blocks_transfers_the_single_complete_page(spec: KVCacheSpec) -> None:
    thread = make_thread(num_speculative_tokens=3)
    thread.kv_cache_config.kv_cache_groups = [KVCacheGroupSpec(["layer.0"], spec)]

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
    spec = make_attention_spec()
    thread.kv_cache_config.kv_cache_groups = [make_group(spec, CircularBufferManager.config())]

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


@pytest.mark.parametrize("remote_blocks", [[10], [8, 9, 10]])
@pytest.mark.parametrize(
    "num_speculative_tokens,num_speculative_blocks,local_blocks,checkpoint",
    [(2, 2, [1, 2, 3, 4], 2), (5, 0, [7], 7)],
)
def test_compute_mamba_state_selects_pre_speculative_local_block(
    num_speculative_tokens, num_speculative_blocks, local_blocks, checkpoint, remote_blocks
) -> None:
    thread = make_thread(num_speculative_tokens=num_speculative_tokens)
    spec = make_mamba_spec()
    thread.kv_cache_config.kv_cache_groups = [
        make_group(spec, MambaManager.config(num_speculative_blocks=num_speculative_blocks))
    ]

    result = thread._compute_group_block_ids(
        "request",
        [[0]],
        1,
        0,
        16,
        16,
        local_blocks,
        local_blocks,
        remote_blocks,
        32,
        31,
        0,
        1,
        1,
        spec,
        0,
        remote_interleave_size=16,
    )

    assert result == [(0, [checkpoint], [10])]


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


def test_pull_uses_local_group_policy_when_spec_and_group_indices_differ() -> None:
    # A preceding group has two layouts. The next group reuses its first
    # layout, but has an independent block table and a sliding window.
    spec = make_attention_spec()
    other = replace(spec, head_size=16)
    full = make_group(spec)
    full.kv_cache_specs["layer.1"] = other
    swa = make_group(spec, SlidingWindowManager.config(sliding_window=64))
    thread = make_thread(kv_cache_specs=[spec, other, spec], spec_indices=[2], group_indices=[1])
    thread.kv_cache_config.kv_cache_groups = [full, swa]
    # P published pages 3..7 as group 0. D already has pages 0..4.
    request = replace(
        make_req_meta(local=([], [15, 16, 17]), remote=([23, 24, 25, 26, 27],)),
        local_full_block_ids=([], list(range(10, 18))),
        local_num_prompt_tokens=128,
        remote_num_prompt_tokens=128,
        num_computed_tokens=80,
    )
    buckets, _ = thread._build_transfer_block_buckets(
        make_pp_metadata(), [(0, 0)], {(0, 0): [[0]]}, 1, 1, {"request": request}, {}
    )
    assert buckets[(0, 0)][2][(0, 0)] == [("request", [15, 16, 17], [25, 26, 27])]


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
        **kwargs: object,
    ) -> list[tuple[int, list[int], list[int]]]:
        del request_id, args, kwargs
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
        block_lens=[[1024]],
        block_strides=[[1024]],
        kv_caches_base_addr=[[1000]],
    )
    remote = make_pp_metadata(
        block_shapes=[[(2, 16, 8)]],
        block_lens=[[512]],
        block_strides=[[512]],
        tp_base_addrs={0: [[5000]], 1: [[6000]]},
    )
    src: list[npt.NDArray[np.uint64]] = []
    dst: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []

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

    assert _flatten_chunks(src, dst, lengths) == ([1000 + 1024 + 512], [6000 + 2 * 512], [512])


# Original suite cross-multiplied local topology (3) x remote topology (3) x
# worker_rank (3) x state_layout (4) into 108 identical-body cases; each axis
# keeps its own sweep over a fixed baseline.
_MAMBA_PULL_BASELINE = dict(local_tp=2, local_pcp=2, remote_tp=4, remote_pcp=1, worker_rank=1, state_layout="native")


def _run_mamba_equal_tp_address_generation(
    local_tp, local_pcp, remote_tp, remote_pcp, worker_rank, state_layout
) -> None:
    tp_rank, pcp_rank = divmod(worker_rank, local_pcp)
    remote_tp_rank, remote_pcp_rank = divmod(worker_rank, remote_pcp)
    shapes = [(3, 16), (2, 4, 4)]
    dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.float32)
    local_bases, remote_bases = [1000, 2000], [5000, 6000]
    strides, block_lens = [128, 256], [96, 128]
    expected_src = [1128, 2256]
    if state_layout == "kda_recoverssm":
        shapes += [(2, 6, 4), (2, 6, 8)]
        dtypes += (torch.float32, torch.float16)
        local_bases += [3000, 4000]
        remote_bases += [7000, 8000]
        strides += [256, 256]
        block_lens += [192, 192]
        expected_src += [3256, 4256]
    elif state_layout.startswith("gdn_recoverssm"):
        # TP-local Qwen geometry with a four-token speculative window.
        shapes = [(7, 2048), (8, 128, 128), (8, 5, 257)]
        checkpoint_dtype = torch.bfloat16 if state_layout.endswith("bf16") else torch.float32
        dtypes = (torch.bfloat16, checkpoint_dtype, torch.float32)
        local_bases = [1000000, 2000000, 3000000]
        remote_bases = [6000000, 7000000, 8000000]
        checkpoint_bytes = 262144 if checkpoint_dtype == torch.bfloat16 else 524288
        block_lens = [28672, checkpoint_bytes, 41120]
        strides = [length + 256 for length in block_lens]
        expected_src = [base + stride for base, stride in zip(local_bases, strides)]
    remote_strides = [stride + 128 for stride in strides]
    expected_dst = [base + 2 * stride for base, stride in zip(remote_bases, remote_strides)]
    thread = make_thread(
        tp_size=local_tp,
        tp_rank=tp_rank,
        pcp_size=local_pcp,
        pcp_rank=pcp_rank,
        kv_caches_base_addr=[local_bases],
        block_shapes=[shapes],
        block_strides=[strides],
        block_lens=[block_lens],
    )
    remote = make_pp_metadata(
        block_shapes=[shapes],
        block_strides=[remote_strides],
        block_lens=[block_lens],
        pcp_tp_base_addrs={
            pcp: {
                tp: [remote_bases] if tp * remote_pcp + pcp == worker_rank else [[base + 2000 for base in remote_bases]]
                for tp in range(remote_tp)
            }
            for pcp in range(remote_pcp)
        },
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []
    thread._append_mamba_transfer_addresses(
        replace(
            make_mamba_spec(),
            shapes=tuple(shapes),
            dtypes=dtypes,
            mamba_type=(
                MambaAttentionBackendEnum.GDN_ATTN
                if state_layout.startswith("gdn_recoverssm")
                else MambaAttentionBackendEnum.MAMBA2
            ),
        ),
        remote_pcp_rank,
        remote_tp_rank,
        remote_tp,
        {(0, 0): [("request", [1], [2])]},
        remote,
        src,
        dst,
        lengths,
    )
    assert src == expected_src
    assert dst == expected_dst
    assert lengths == block_lens


@pytest.mark.parametrize("state_layout", ["native", "kda_recoverssm", "gdn_recoverssm", "gdn_recoverssm_bf16"])
@pytest.mark.parametrize("worker_rank", [1, 2, 3])
def test_mamba_pull_state_layout_and_rank_matrix(worker_rank, state_layout) -> None:
    _run_mamba_equal_tp_address_generation(2, 2, 4, 1, worker_rank, state_layout)


@pytest.mark.parametrize(("local_tp", "local_pcp"), [(1, 4), (4, 1), (2, 2)])
def test_mamba_pull_local_topology_sweep(local_tp, local_pcp) -> None:
    _run_mamba_equal_tp_address_generation(local_tp, local_pcp, 4, 1, 1, "native")


@pytest.mark.parametrize(("remote_tp", "remote_pcp"), [(1, 4), (4, 1), (2, 2)])
def test_mamba_pull_remote_topology_sweep(remote_tp, remote_pcp) -> None:
    _run_mamba_equal_tp_address_generation(2, 2, remote_tp, remote_pcp, 1, "native")


def test_recoverssm_pcp8_producer_reassembles_all_cache_contents_on_tp1_consumer() -> None:
    shapes = ((8, 3 * 8 * 2), (8, 2, 2), (8, 6, 2), (8, 6, 4))
    dtypes = (torch.bfloat16, torch.float32, torch.float32, torch.bfloat16)
    expected = [
        torch.arange(torch.empty(shape).numel()).reshape(shape).to(dtype) for shape, dtype in zip(shapes, dtypes)
    ]
    local_caches = [torch.full((3, *shape), -1, dtype=dtype) for shape, dtype in zip(shapes, dtypes)]
    producer_caches = []
    for rank in range(8):
        shards = [expected[0].reshape(8, 3, 8, 2)[:, :, rank : rank + 1].reshape(8, 6)]
        shards.extend(cache[rank : rank + 1] for cache in expected[1:])
        caches = [torch.full((3, *shard.shape), -5, dtype=shard.dtype) for shard in shards]
        for cache, shard in zip(caches, shards):
            cache[2].copy_(shard)
        producer_caches.append(caches)

    thread = make_thread(
        kv_caches_base_addr=[[cache.data_ptr() for cache in local_caches]],
        block_shapes=[[tuple(cache.shape[1:]) for cache in local_caches]],
        block_strides=[[cache.stride(0) * cache.element_size() for cache in local_caches]],
        block_lens=[[cache[0].numel() * cache.element_size() for cache in local_caches]],
    )
    remote = make_pp_metadata(
        block_shapes=[[tuple(cache.shape[1:]) for cache in producer_caches[0]]],
        block_strides=[[cache.stride(0) * cache.element_size() for cache in producer_caches[0]]],
        block_lens=[[cache[0].numel() * cache.element_size() for cache in producer_caches[0]]],
        pcp_tp_base_addrs={
            rank: {0: [[cache.data_ptr() for cache in caches]]} for rank, caches in enumerate(producer_caches)
        },
    )
    spec = replace(make_mamba_spec(), shapes=shapes, dtypes=dtypes, mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    groups = thread._get_mamba_remote_tp_rank_groups(8, 1)
    assert groups == [[rank] for rank in range(8)]
    local_pages = [cache[1].view(torch.uint8).reshape(-1) for cache in local_caches]
    for (rank,) in groups:
        src: list[int] = []
        dst: list[int] = []
        lengths: list[int] = []
        thread._append_mamba_transfer_addresses(
            spec, rank, 0, 1, {(0, 0): [("request", [1], [2])]}, remote, src, dst, lengths
        )
        remote_pages = [cache[2].view(torch.uint8).reshape(-1) for cache in producer_caches[rank]]
        for local_addr, remote_addr, length in zip(src, dst, lengths):
            local_page = next(
                page for page in local_pages if page.data_ptr() <= local_addr < page.data_ptr() + page.numel()
            )
            remote_page = next(
                page for page in remote_pages if page.data_ptr() <= remote_addr < page.data_ptr() + page.numel()
            )
            local_offset = local_addr - local_page.data_ptr()
            remote_offset = remote_addr - remote_page.data_ptr()
            local_page[local_offset : local_offset + length].copy_(remote_page[remote_offset : remote_offset + length])
    for cache, full_state in zip(local_caches, expected):
        torch.testing.assert_close(cache[1], full_state, atol=0, rtol=0)
        assert torch.all(cache[0] == -1) and torch.all(cache[2] == -1)


def test_per_layer_width_separates_topology_and_block_mapping_caches():
    names = ["index.0", "index.1", "index.2"]
    thread = make_thread(
        tp_size=4,
        layer_names=names,
        spec_indices=[0] * 3,
        group_indices=[0] * 3,
        kv_cache_specs=[make_sfa_indexer_spec(replication_size=1)],
        layer_block_sizes=[16] * 3,
        block_size_scales=[[1]] * 3,
        block_shapes=[[(1, 16, 4)]] * 3,
    )
    remote = make_pp_metadata(
        layer_names=names,
        layer_dcp_sizes=[1, 4, 1],
        tp_base_addrs={rank: [[5000], [6000], [7000]] for rank in range(4)},
    )
    groups = make_metadata_groups(tp_size=4, pp_metadata=remote)
    with patch.object(thread, "_get_layer_remote_tp_rank_groups", wraps=thread._get_layer_remote_tp_rank_groups) as get:
        ranks, pairs = thread._build_remote_transfer_layout(groups)
    assert get.call_count == 2
    thread._compute_group_block_ids = MagicMock(return_value=[(0, [10], [20])])
    thread._build_transfer_block_buckets(remote, pairs[0], ranks[0], 1, 1, {"request": make_req_meta()}, {})
    assert thread._compute_group_block_ids.call_count == 2
    assert [call.args[2] for call in thread._compute_group_block_ids.call_args_list] == [1, 4]


def test_execute_bucket_calls_mooncake_and_raises_on_negative_return() -> None:
    thread = make_thread(engine=MagicMock())
    post_read = MagicMock()

    def append_addresses(**kwargs):
        kwargs["src_list"].append(np.array([1000], dtype=np.uint64))
        kwargs["dst_list"].append(np.array([2000], dtype=np.uint64))
        kwargs["length_list"].append(np.array([128], dtype=np.uint64))
        return post_read

    thread._append_spec_transfer_addresses = MagicMock(side_effect=append_addresses)  # type: ignore[method-assign]
    remote = make_pp_metadata()
    entries = {0: {(0, 0): [("request", [1], [2])]}}

    thread.engine.batch_transfer_sync_read.return_value = 0
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, entries)
    thread.engine.batch_transfer_sync_read.assert_called_once_with("10.0.0.1:9000", [1000], [2000], [128])
    post_read.assert_called_once_with()

    thread.engine.batch_transfer_sync_read.return_value = -1
    with pytest.raises(RuntimeError, match="transfer failed"):
        thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, entries)
    post_read.assert_called_once_with()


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

    def submit(_func: object, _pp: int, _pcp: int, tp_rank: int, *_args: object, **kwargs: object) -> Future[None]:
        assert kwargs == {"metadata_snapshot": remote_groups}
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

    thread.add_requests("engine-p", requests)
    thread._process_next()
    assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults(
        finished_recving=set(requests),
        failed_recving=set(requests) if submission_error else {"request-b"},
    )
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


def test_get_remote_metadata_fetches_once_and_populates_layout_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = make_thread()
    thread.encoder = msgspec.msgpack.Encoder()
    thread.decoder = msgspec.msgpack.Decoder(MooncakeTransferMetadataGroups)
    thread.remote_metadata = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
    thread.remote_tp_rank_groups = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
    thread.remote_layer_index_pairs = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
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
    recv.assert_called_once()
    thread._build_remote_transfer_layout.assert_called_once_with(expected)
    assert thread.remote_tp_rank_groups["engine-p"] == {0: {(0, 0): [[0]]}}
    assert thread.remote_layer_index_pairs["engine-p"] == {0: [(0, 0)]}


@pytest.mark.parametrize("missing", [None, "remote_tp_rank_groups", "remote_layer_index_pairs"])
def test_remote_metadata_lrus_refresh_and_recover_together(monkeypatch, missing):
    thread = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    thread.remote_metadata_lock = threading.Lock()
    names = ("remote_metadata", "remote_tp_rank_groups", "remote_layer_index_pairs")
    for name in names:
        setattr(thread, name, LRUCache(maxsize=2))
    thread.encoder = Mock()
    thread.decoder = Mock()
    thread._validate_remote_metadata = Mock()
    thread._build_remote_transfer_layout = Mock(return_value=({0: {(0, 0): [[0]]}}, {0: [(0, 0)]}))
    context = MagicMock()
    monkeypatch.setattr(pull_worker, "zmq_ctx", Mock(return_value=context))
    monkeypatch.setattr(pull_worker, "ensure_zmq_send", Mock())
    recv = Mock(return_value=b"metadata")
    monkeypatch.setattr(pull_worker, "ensure_zmq_recv", recv)

    def get(engine_id):
        thread.decoder.decode.return_value = SimpleNamespace(engine_id=engine_id)
        return thread._get_remote_metadata(engine_id, "10.0.0.1", 6000)

    first = get("a")
    get("b")
    assert get("a") is first
    get("c")
    for name in names:
        assert set(getattr(thread, name)) == {"a", "c"}
    assert recv.call_count == 3
    if missing is not None:
        del getattr(thread, missing)["a"]
        refreshed = get("a")
        assert refreshed is not first
        assert recv.call_count == 4
        for name in names:
            assert "a" in getattr(thread, name)
    else:
        assert get("a") is first
    # Revisit an evicted engine: rebuild all of its metadata and layout.
    before = recv.call_count
    get("b")
    assert recv.call_count == before + 1
    for name in names:
        assert set(getattr(thread, name)) == {"a", "b"}


def test_get_remote_metadata_rejects_empty_response(monkeypatch: pytest.MonkeyPatch) -> None:
    thread = make_thread()
    thread.encoder = msgspec.msgpack.Encoder()
    thread.decoder = msgspec.msgpack.Decoder(MooncakeTransferMetadataGroups)
    thread.remote_metadata = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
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
        MagicMock(return_value=b""),
    )

    with pytest.raises(RuntimeError, match="returned no transfer metadata"):
        thread._get_remote_metadata("engine-p", "10.0.0.1", 6000)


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
@pytest.mark.parametrize("mode", ["batch", "request"])
def test_worker_run_marks_only_failed_requests_and_finishes_the_batch(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    can_report: bool,
    batch_error: bool,
) -> None:
    thread = make_thread(
        pull_transfer_mode=mode, device=0, ready_event=threading.Event(), can_report_invalid_block_ids=can_report
    )
    requests = {
        "request-a": make_req_meta(local=([10],)),
        "request-b": make_req_meta(local=([20],)),
    }
    request_queue = MagicMock()
    request_queue.get.side_effect = [("engine-p", requests), _StopWorkerLoop()]
    thread.request_queue = request_queue
    thread._get_remote_metadata = MagicMock(
        side_effect=RuntimeError("metadata unavailable") if batch_error else None,
    )

    def submit_group(_engine, _metadata, group, *_args):
        futures = {}
        for request_id in group:
            future: Future[None] = Future()
            if request_id == "request-b":
                future.set_exception(RuntimeError("READ failed"))
            else:
                future.set_result(None)
            futures[future] = (0, 0, 0, {request_id})
        return futures, None

    thread._submit_transfer_group = MagicMock(side_effect=submit_group)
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


@pytest.mark.parametrize("local_padding,remote_padding", [(0, 0), (24, 24), (24, 40)])
@pytest.mark.parametrize("gap", [0, 8])
@pytest.mark.parametrize("offset", [0, 16])
@pytest.mark.parametrize("local_spare,remote_spare", [(0, 64), (64, 0)])
def test_merged_mla_spans_copy_internal_padding_and_coalesce_only_full_pages(
    local_padding, remote_padding, gap, offset, local_spare, remote_spare
) -> None:
    # Build real K/scale views on peers with different backing capacities,
    # including a final destination block ending exactly at the storage bound.
    block_len = 40 + gap
    local_stride, remote_stride = block_len + local_padding, block_len + remote_padding
    local_raw = torch.full((offset + 3 * local_stride + block_len + local_spare,), 255, dtype=torch.uint8)
    remote_raw = torch.full((offset + 3 * remote_stride + block_len + remote_spare,), 127, dtype=torch.uint8)
    local_caches = (
        local_raw.as_strided((4, 32), (local_stride, 1), offset),
        local_raw.as_strided((4, 8), (local_stride, 1), offset + 32 + gap),
    )
    remote_caches = (
        remote_raw.as_strided((4, 32), (remote_stride, 1), offset),
        remote_raw.as_strided((4, 8), (remote_stride, 1), offset + 32 + gap),
    )
    for index, cache in enumerate(remote_caches):
        for block in range(4):
            cache[block].fill_(10 * index + block)
    worker = base_worker.MooncakeBaseConnectorWorker.__new__(base_worker.MooncakeBaseConnectorWorker)
    worker.num_blocks = 4
    local_metadata = worker._get_shared_page_metadata(local_caches)
    remote_metadata = worker._get_shared_page_metadata(remote_caches)
    assert local_metadata is not None and remote_metadata is not None
    local_base, local_stride, local_len, local_shape, _ = local_metadata
    remote_base, remote_stride, remote_len, remote_shape, _ = remote_metadata
    assert local_len == remote_len == block_len
    thread = make_thread(
        kv_cache_specs=[MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=32, dtype=torch.uint8)],
        kv_caches_base_addr=[[local_base]],
        block_strides=[[local_stride]],
        block_lens=[[local_len]],
        block_shapes=[[local_shape]],
    )
    remote = make_pp_metadata(
        block_strides=[[remote_stride]],
        block_lens=[[remote_len]],
        block_shapes=[[remote_shape]],
        tp_base_addrs={0: [[remote_base]]},
    )
    src_chunks: list[npt.NDArray[np.uint64]] = []
    dst_chunks: list[npt.NDArray[np.uint64]] = []
    length_chunks: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("request", [2, 3], [0, 1])]}, remote, src_chunks, dst_chunks, length_chunks
    )
    src, dst, lengths = _flatten_chunks(src_chunks, dst_chunks, length_chunks)
    if local_stride == remote_stride == block_len:
        assert src == [local_base + 2 * local_stride]
        assert dst == [remote_base]
        assert lengths == [2 * block_len]
    else:
        assert src == [local_base + block * local_stride for block in (2, 3)]
        assert dst == [remote_base + block * remote_stride for block in (0, 1)]
        assert lengths == [block_len, block_len]

    # Mooncake READ takes local addresses first. Apply the generated ranges
    # to CPU buffers. Internal padding is copied; leading/trailing regions
    # and unselected blocks must survive unchanged.
    expected = local_raw.clone()
    for local_block, remote_block in ((2, 0), (3, 1)):
        for local_cache, remote_cache in zip(local_caches, remote_caches):
            start = local_cache[local_block].data_ptr() - local_raw.data_ptr()
            expected[start : start + local_cache.shape[1]].copy_(remote_cache[remote_block])
        gap_start = offset + local_block * local_stride + 32
        expected[gap_start : gap_start + gap].fill_(127)
    for local_addr, remote_addr, length in zip(src, dst, lengths):
        local_start = local_addr - local_raw.data_ptr()
        remote_start = remote_addr - remote_raw.data_ptr()
        assert local_start >= 0 and local_start + length <= local_raw.numel()
        assert remote_start >= 0 and remote_start + length <= remote_raw.numel()
        local_raw[local_start : local_start + length].copy_(remote_raw[remote_start : remote_start + length])
    torch.testing.assert_close(local_raw, expected, atol=0, rtol=0)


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
    src: list[npt.NDArray[np.uint64]] = []
    dst: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []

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

    assert _flatten_chunks(src, dst, lengths) == ([1256, 1512], [6536, 7048], [128, 128])


@pytest.mark.parametrize("spec", [make_circular_spec(), make_kpool_tail_spec()])
def test_circular_address_generation_transfers_whole_page_with_independent_stride(spec: KVCacheSpec) -> None:
    thread = make_thread(
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[1000]],
        block_strides=[[256]],
        block_lens=[[128]],
    )
    thread.kv_cache_config.kv_cache_groups = [KVCacheGroupSpec(["layer.0"], thread.kv_cache_specs[0])]
    remote = make_pp_metadata(
        block_strides=[[512]],
        block_lens=[[128]],
        tp_base_addrs={0: [[5000]]},
    )
    src: list[npt.NDArray[np.uint64]] = []
    dst: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []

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

    assert _flatten_chunks(src, dst, lengths) == ([1256], [6536], [128])


@pytest.mark.parametrize("local_shape,remote_shape", [((9, 256), (2, 9, 128)), ((2, 9, 128), (9, 256))])
def test_circular_transfer_rejects_equal_size_different_layout(local_shape, remote_shape) -> None:
    thread = make_thread(
        kv_cache_specs=[make_kpool_tail_spec()],
        kv_caches_base_addr=[[1000]],
        block_shapes=[[local_shape]],
        block_strides=[[9216]],
        block_lens=[[9216]],
    )
    thread.kv_cache_config.kv_cache_groups = [KVCacheGroupSpec(["layer.0"], thread.kv_cache_specs[0])]
    remote = make_pp_metadata(
        block_shapes=[[remote_shape]],
        block_strides=[[9216]],
        block_lens=[[9216]],
        tp_base_addrs={0: [[5000]]},
    )
    src: list[npt.NDArray[np.uint64]] = []
    dst: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []
    with pytest.raises(ValueError, match="circular cache layout mismatch"):
        thread._append_spec_transfer_addresses(
            0, 0, 0, 1, 1, 4, {(0, 0): [("request", [1], [3])]}, remote, src, dst, lengths
        )
    assert not src and not dst and not lengths


@pytest.mark.parametrize(
    "local_strides,remote_strides,block_lengths",
    [
        ([128, 128], [128, 128], [128, 128]),
        ([256, 256], [384, 384], [128, 128]),
        ([128, 256, 256, 256], [128, 384, 384, 384], [128, 128, 64, 128]),
    ],
)
def test_whole_block_coalescing_is_prepared_per_request_and_reused_across_layers(
    local_strides, remote_strides, block_lengths
) -> None:
    layer_names = [f"layer.{i}" for i in range(len(local_strides))]
    thread = make_thread(
        layer_names=layer_names,
        kv_cache_specs=[MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)],
        kv_caches_base_addr=[[1000 * (i + 1)] for i in range(len(layer_names))],
        block_strides=[[stride] for stride in local_strides],
        block_lens=[[length] for length in block_lengths],
    )
    remote = make_pp_metadata(
        layer_names=layer_names,
        block_strides=[[stride] for stride in remote_strides],
        block_lens=[[length] for length in block_lengths],
        tp_base_addrs={0: [[5000 + 1000 * i] for i in range(len(layer_names))]},
    )
    modes = {local == remote == length for local, remote, length in zip(local_strides, remote_strides, block_lengths)}
    # Same request IDs, different blocks: caches must not survive the call.
    for shift in (0, 100):
        requests = [
            ("request-a", [1 + shift, 2 + shift], [3 + 2 * shift, 4 + 2 * shift]),
            ("request-b", [3 + shift, 5 + shift], [5 + 2 * shift, 8 + 2 * shift]),
        ]
        src: list[npt.NDArray[np.uint64]] = []
        dst: list[npt.NDArray[np.uint64]] = []
        lengths: list[npt.NDArray[np.uint64]] = []
        with patch.object(
            thread, "_prepare_block_transfer_ranges", wraps=thread._prepare_block_transfer_ranges
        ) as group:
            thread._append_spec_transfer_addresses(
                0, 0, 0, 1, 1, 1, {(i, i): requests for i in range(len(layer_names))}, remote, src, dst, lengths
            )
        assert group.call_count == len(requests) * len(modes)
        for _, local_ids, remote_ids in requests:
            for coalesce in modes:
                group.assert_any_call(local_ids, remote_ids, coalesce)
        expected_src: list[int] = []
        expected_dst: list[int] = []
        expected_lengths: list[int] = []
        for layer, (local_stride, remote_stride, length) in enumerate(
            zip(local_strides, remote_strides, block_lengths)
        ):
            local_ids, remote_ids, counts = (
                ([1, 3, 5], [3, 5, 8], [2, 1, 1])
                if local_stride == remote_stride == length
                else ([1, 2, 3, 5], [3, 4, 5, 8], [1, 1, 1, 1])
            )
            expected_src.extend(1000 * (layer + 1) + (block + shift) * local_stride for block in local_ids)
            expected_dst.extend(5000 + 1000 * layer + (block + 2 * shift) * remote_stride for block in remote_ids)
            expected_lengths.extend(count * length for count in counts)
        assert _flatten_chunks(src, dst, lengths) == (expected_src, expected_dst, expected_lengths)


@pytest.mark.parametrize("remote_pcp", [False, True])
def test_mamba_unequal_tp_slices_conv_projections_and_state(remote_pcp: bool) -> None:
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
        pcp_tp_base_addrs=(
            {0: {0: [[5000, 6000]]}, 1: {0: [[7000, 8000]]}}
            if remote_pcp
            else {0: {0: [[5000, 6000]], 1: [[7000, 8000]]}}
        ),
    )
    src: list[int] = []
    dst: list[int] = []
    lengths: list[int] = []

    thread._append_mamba_transfer_addresses(
        spec,  # type: ignore[arg-type]
        remote_pcp_rank=1 if remote_pcp else 0,
        remote_tp_rank=0 if remote_pcp else 1,
        remote_tp_size=1 if remote_pcp else 2,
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
        48,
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
    thread.remote_metadata = LRUCache(maxsize=REMOTE_ENGINE_CACHE_MAX_SIZE)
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
        pull_worker.MooncakePullConnectorWorker,
        "receiving_thread_cls",
        staticmethod(fake_thread),
    )
    monkeypatch.setattr(torch.npu, "current_device", MagicMock(return_value=0))

    worker.register_kv_caches({})

    assert len(created_threads) == expected_thread_count
    if is_consumer:
        created_threads[0].start.assert_called_once_with()
        assert worker._recving_thread is created_threads[0]
    else:
        assert worker._recving_thread is None


@pytest.mark.parametrize("local_pcp", [False, True])
def test_mamba_unequal_tp_slices_into_wider_remote_cache(local_pcp: bool) -> None:
    spec = SimpleNamespace(
        dtypes=(torch.float16, torch.float16),
        mamba_type=MambaAttentionBackendEnum.MAMBA2,
    )
    thread = make_thread(
        tp_size=1 if local_pcp else 2,
        tp_rank=0 if local_pcp else 1,
        pcp_size=2 if local_pcp else 1,
        pcp_rank=1 if local_pcp else 0,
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
    full_remote = make_pp_metadata(block_shapes=[[(1, 16, 4)]], layer_dcp_sizes=[2])
    assert full_thread._get_layer_remote_tp_rank_groups(
        0, 0, make_full_spec(), full_remote, remote_pcp_size=1, remote_tp_size=8, remote_dcp_size=2
    ) == [[4, 5]]

    mla_thread = make_thread(tp_size=4, tp_rank=2, dcp_size=4)
    mla_spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    assert mla_thread._get_layer_remote_tp_rank_groups(
        0, 0, mla_spec, make_pp_metadata(layer_dcp_sizes=[8]), remote_pcp_size=1, remote_tp_size=8, remote_dcp_size=8
    ) == [list(range(8))]

    swa_thread = make_thread(
        tp_size=4,
        tp_rank=2,
        dcp_size=4,
        block_shapes=[[(1, 16, 4)]],
    )
    swa_remote = make_pp_metadata(dcp_sharded=[False], block_shapes=[[(1, 16, 4)]])
    assert swa_thread._get_layer_remote_tp_rank_groups(
        0, 0, make_sliding_spec(), swa_remote, remote_pcp_size=1, remote_tp_size=4, remote_dcp_size=4
    ) == [[2]]

    circular_thread = make_thread(tp_size=4, tp_rank=2, pcp_size=2, dcp_size=4)
    for circular_spec in (make_circular_spec(), make_kpool_tail_spec()):
        circular_thread.kv_cache_config.kv_cache_groups = [KVCacheGroupSpec(["layer.0"], circular_spec)]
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
        group_index=0,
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
        group_index=0,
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
    thread.kv_cache_config.kv_cache_groups = [make_group(spec, MambaManager.config())]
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
            group_index=0,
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
            group_index=0,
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
        group_index=0,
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


# Original suite cross-multiplied dcp pairs (5) x page/interleave configs (4)
# x computed (3) into 60 identical-body cases; orthogonal sweeps below.
_DCP_MAPPING_BASELINE = dict(
    local_dcp=4,
    remote_dcp=2,
    local_page=512,
    remote_page=768,
    local_interleave=128,
    remote_interleave=256,
    computed=133,
)


def _run_dcp_mapping_uses_each_peers_interleave(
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
            group_index=0,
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


@pytest.mark.parametrize("computed", [0, 133, 1536])
@pytest.mark.parametrize(("local_dcp", "remote_dcp"), [(1, 4), (4, 1), (2, 4), (4, 2), (8, 8)])
def test_dcp_mapping_peer_pairs_and_computed_matrix(local_dcp, remote_dcp, computed) -> None:
    _run_dcp_mapping_uses_each_peers_interleave(local_dcp, remote_dcp, 512, 768, 128, 256, computed)


@pytest.mark.parametrize(
    ("local_page", "remote_page", "local_interleave", "remote_interleave"),
    [
        (512, 768, 128, 256),
        (768, 512, 384, 128),
        (512, 512, 256, 128),
        (768, 1536, 768, 1536),
    ],
)
def test_dcp_mapping_page_interleave_sweep(local_page, remote_page, local_interleave, remote_interleave) -> None:
    _run_dcp_mapping_uses_each_peers_interleave(4, 2, local_page, remote_page, local_interleave, remote_interleave, 133)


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


class TestDCPLastPromptToken:
    """DCP transfer boundaries for the final prompt token (block_size=128, P DCP=2, D DCP=1)."""

    # cp interleave size == block size
    BLOCK_SIZE = 128
    REMOTE_DCP_SIZE = 2
    # Arbitrary non-sequential physical block IDs: D (DCP=1) holds pages 0, 1, 2;
    # P (DCP=2) stripes page 0 & 2 on rank 0 and page 1 on rank 1.
    LOCAL_BLOCKS = [9, 2, 11]
    REMOTE_BLOCKS = [105, 102]
    # Token-to-block mapping (interleave=128):
    #   tokens   | D(DCP=1) block | P(DCP=2) rank | P block
    #   0..127   | 9              | rank 0        | 105
    #   128..255 | 2              | rank 1        | 105
    #   256..383 | 11             | rank 0        | 102
    # Expected buckets: {P_rank: (D_block_ids, P_block_ids)}
    TWO_BLOCKS = {0: ([9], [105]), 1: ([2], [105])}
    THREE_BLOCKS = {0: ([9, 11], [105, 102]), 1: ([2], [105])}
    TAIL_ONLY = {0: ([11], [102])}

    # host_resident=True:  HiSparse Host Source
    # host_resident=False: Ordinary Decode
    # need_truncate=True:  Linear Attention
    # need_truncate=False: SFA/MLA
    @pytest.mark.parametrize("host_resident", [False, True])
    @pytest.mark.parametrize("need_truncate", [False, True])
    def test_prompt_tail_boundaries(self, host_resident: bool, need_truncate: bool) -> None:
        for offset in (-1, 0, 1, 2):
            remote_num_prompt_tokens = self.BLOCK_SIZE * 2 + offset
            actual = self._pull_buckets(
                host_resident,
                local_num_prompt_tokens=remote_num_prompt_tokens + int(need_truncate),
                remote_num_prompt_tokens=remote_num_prompt_tokens,
            )
            expected = (
                self.THREE_BLOCKS
                if self._should_pull_tail_block(offset, need_truncate, host_resident)
                else self.TWO_BLOCKS
            )
            assert actual == expected

    @pytest.mark.parametrize("host_resident", [False, True])
    @pytest.mark.parametrize("need_truncate", [False, True])
    def test_prefix_hit_at_block_boundary(self, host_resident: bool, need_truncate: bool) -> None:
        for offset in (0, 1, 2):
            remote_num_prompt_tokens = self.BLOCK_SIZE * 2 + offset
            actual = self._pull_buckets(
                host_resident,
                local_num_prompt_tokens=remote_num_prompt_tokens + int(need_truncate),
                remote_num_prompt_tokens=remote_num_prompt_tokens,
                num_computed_tokens=self.BLOCK_SIZE * 2,
            )
            expected = self.TAIL_ONLY if self._should_pull_tail_block(offset, need_truncate, host_resident) else {}
            assert actual == expected

    def test_host_resident_rejects_missing_tail_block(self) -> None:
        """Raise when the last token is not truncated but only two local blocks are allocated."""
        single_token_tail = self.BLOCK_SIZE * 2 + 1
        with pytest.raises(ValueError, match="do not cover"):
            self._pull_buckets(
                True,
                local_num_prompt_tokens=single_token_tail,
                remote_num_prompt_tokens=single_token_tail,
                local_full_block_ids=self.LOCAL_BLOCKS[:2],
            )

    @staticmethod
    def _should_pull_tail_block(offset: int, need_truncate: bool, host_resident: bool) -> bool:
        return (
            offset >= 2  # Tail block has >= 2 remote tokens
            or (offset == 1 and need_truncate)  # Prefill already truncated the last token
            or (offset == 1 and host_resident)  # HiSparse Host Source requires full restore
        )

    @classmethod
    def _pull_buckets(
        cls,
        host_resident: bool,
        *,
        local_num_prompt_tokens: int,
        remote_num_prompt_tokens: int,
        num_computed_tokens: int = 0,
        local_full_block_ids: list[int] | None = None,
    ) -> dict[int, tuple[list[int], list[int]]]:
        block_size = cls.BLOCK_SIZE
        thread = make_thread(
            layer_block_sizes=[block_size],
            kv_cache_specs=[make_full_spec(block_size=block_size)],
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=block_size)),
        )
        thread.kv_cache_config.kv_cache_groups[0].host_resident = host_resident
        pp_metadata = replace(
            make_pp_metadata(layer_block_sizes=[block_size], tp_base_addrs={0: [[5000]], 1: [[6000]]}),
            block_size=block_size,
            layer_dcp_sizes=[cls.REMOTE_DCP_SIZE],
            cp_kv_cache_interleave_size=block_size,
        )
        if local_full_block_ids is None:
            local_full_block_ids = cls.LOCAL_BLOCKS[: cdiv(remote_num_prompt_tokens, block_size)]
        remote_blocks = cls.REMOTE_BLOCKS[: cdiv(remote_num_prompt_tokens, block_size * cls.REMOTE_DCP_SIZE)]
        req = replace(
            make_req_meta(local=(local_full_block_ids,), remote=(remote_blocks,)),
            local_block_ids=(local_full_block_ids[num_computed_tokens // block_size :],),
            local_num_prompt_tokens=local_num_prompt_tokens,
            remote_num_prompt_tokens=remote_num_prompt_tokens,
            num_computed_tokens=num_computed_tokens,
            num_external_tokens=max(remote_num_prompt_tokens - num_computed_tokens, 0),
        )
        buckets, _ = thread._build_transfer_block_buckets(
            pp_metadata, [(0, 0)], {(0, 0): [[0, 1]]}, 1, cls.REMOTE_DCP_SIZE, {"req": req}, {}
        )
        return {
            tp_rank: (entries[0][1], entries[0][2])
            for (_, tp_rank), by_spec in buckets.items()
            for entries in by_spec[0].values()
        }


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


@pytest.mark.parametrize("mode,read_count", [("batch", 1), ("request", 2)])
def test_pull_modes_preserve_addresses_and_select_read_granularity(mode, read_count) -> None:
    options = {} if mode == "request" else {"pull_transfer_mode": mode}
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(get_from_extra_config=options.get))
    thread = make_thread(pull_transfer_mode=MooncakePullRecvingThread._get_pull_transfer_mode(config))
    thread._get_remote_metadata = MagicMock(return_value=make_metadata_groups(pp_metadata=make_pp_metadata()))
    thread.remote_tp_rank_groups = {"engine-p": {0: {(0, 0): [[0]]}}}
    thread.remote_layer_index_pairs = {"engine-p": {0: [(0, 0)]}}
    thread.engine = MagicMock()
    thread.engine.batch_transfer_sync_read.return_value = 0
    thread.executor = _make_sync_executor()
    requests = {
        "a": make_req_meta(local=([1, 2],), remote=([3, 4],)),
        "b": make_req_meta(local=([5, 6],), remote=([7, 8],)),
    }
    thread.add_requests("engine-p", requests)
    thread._process_next()

    calls = thread.engine.batch_transfer_sync_read.call_args_list
    assert len(calls) == read_count
    assert all(call.args[0] == "10.0.0.1:9000" for call in calls)
    # Same ordered byte ranges in both modes, grouped into one or two READs.
    assert [address for call in calls for address in call.args[1]] == [1128, 1640]
    assert [address for call in calls for address in call.args[2]] == [5384, 5896]
    assert [length for call in calls for length in call.args[3]] == [256, 256]
    assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults(finished_recving={"a", "b"})
    assert all(call.args[0] == thread._execute_tp_transfer_bucket for call in thread.executor.submit.call_args_list)


@pytest.mark.parametrize("failure", ["submit", "read"])
def test_request_completion_drains_reads(failure, monkeypatch):
    thread = make_thread(pull_transfer_mode="request", device=0, ready_event=threading.Event())
    remote = make_metadata_groups(pp_metadata=make_pp_metadata())
    remote.metadata_by_pp_rank[1] = remote.metadata_by_pp_rank[0]
    thread._get_remote_metadata = MagicMock(return_value=remote)
    thread.remote_tp_rank_groups = {"engine-p": {pp: {(0, 0): [[0]]} for pp in range(2)}}
    thread.remote_layer_index_pairs = {"engine-p": {pp: [(0, 0)] for pp in range(2)}}
    futures: dict[tuple[str, int], Future[None]] = {}

    def submit(fn, pp, pcp, tp, *args, metadata_snapshot=None):
        assert metadata_snapshot is remote
        name = args[-1][0][(0, 0)][0][0]
        if failure == "submit" and (name, pp) == ("a", 1):
            raise RuntimeError("submit failed")
        future = futures[name, pp] = Future()
        return future

    thread.executor = MagicMock()
    thread.executor.submit.side_effect = submit
    thread.request_queue = MagicMock()
    thread.request_queue.get.side_effect = [
        (
            "engine-p",
            {
                "a": replace(
                    make_req_meta(local=([10],), remote=([20],)),
                    local_num_prompt_tokens=16,
                    remote_num_prompt_tokens=16,
                    num_external_tokens=16,
                ),
                "b": replace(
                    make_req_meta(local=([20],), remote=([21],)),
                    local_num_prompt_tokens=16,
                    remote_num_prompt_tokens=16,
                    num_external_tokens=16,
                ),
            },
        ),
        _StopWorkerLoop(),
    ]
    monkeypatch.setattr(torch.npu, "set_device", MagicMock())
    with pytest.raises(_StopWorkerLoop):
        thread.run()
    assert thread.finished_requests.empty()
    # B completes independently while A still owns an in-flight READ.
    futures["b", 0].set_result(None)
    assert thread.finished_requests.empty()
    futures["b", 1].set_result(None)
    assert thread.finished_requests.get_nowait() == ("b", False)
    if failure == "read":
        futures["a", 1].set_exception(RuntimeError("READ failed"))
    assert thread.finished_requests.empty()
    assert not thread.invalid_block_ids
    futures["a", 0].set_result(None)
    assert thread.finished_requests.get_nowait() == ("a", True)
    assert thread.invalid_block_ids == {10}
    assert thread.finished_requests.empty()


@pytest.mark.parametrize("registration", ["before", "after", "completed"])
def test_callback_registration_failure_drains_and_finishes_once(registration, monkeypatch):
    thread = make_thread()
    futures: list[Future[None]] = [Future() for _ in range(3)]
    futures[0].set_result(None)
    entered = threading.Event()
    original = futures[1].add_done_callback
    callbacks = []

    def register(callback):
        callbacks.append(callback)
        if registration != "before":
            original(callback)
        if registration == "completed":
            futures[1].set_result(None)
        entered.set()
        raise RuntimeError("callback registration failed")

    monkeypatch.setattr(futures[1], "add_done_callback", register)
    tasks = {future: (0, 0, rank, {"a"}) for rank, future in enumerate(futures)}
    with ThreadPoolExecutor(max_workers=1) as executor:
        tracking = executor.submit(thread._track_request, "a", make_req_meta(local=([10],)), tasks, None)
        try:
            assert entered.wait(5)
            assert thread.finished_requests.empty()
            assert not thread.invalid_block_ids
            if not futures[1].done():
                futures[1].set_result(None)
            assert thread.finished_requests.empty()  # The third READ still owns blocks.
            futures[2].set_result(None)
            tracking.result(timeout=5)
            assert thread.finished_requests.get_nowait() == ("a", True)
            callbacks[0](futures[1])  # A late/repeated callback must not publish twice.
            assert thread.finished_requests.empty()
            assert thread.invalid_block_ids == {10}
        finally:
            for future in futures:
                if not future.done():
                    future.set_result(None)


@pytest.mark.parametrize("mode", ["request", "batch"])
def test_pull_fallback_drains_before_finish_and_keeps_other_engines(mode, monkeypatch):
    thread = make_thread(pull_transfer_mode=mode, device=0, ready_event=threading.Event())
    pending: Future[None] = Future()
    healthy: Future[None] = Future()
    healthy.set_result(None)
    thread._get_remote_metadata = MagicMock()
    thread._submit_transfer_group = MagicMock(
        side_effect=lambda _engine, _metadata, requests, *_args: (
            {pending if request_id == "bad" else healthy: (0, 0, 0, {request_id}) for request_id in requests},
            None,
        )
    )
    entered = threading.Event()
    if mode == "request":
        track = thread._track_request

        def fail_after_tracking(request_id, *args):
            track(request_id, *args)
            if request_id == "bad":
                entered.set()
                raise RuntimeError("unexpected handler failure after callbacks attached")

        thread._track_request = fail_after_tracking
    else:
        original = pull_worker.as_completed

        def fail_aggregation(futures):
            if pending in futures:
                entered.set()
                raise RuntimeError("unexpected aggregation failure")
            return original(futures)

        monkeypatch.setattr(pull_worker, "as_completed", fail_aggregation)
    thread.request_queue = MagicMock()
    thread.request_queue.get.side_effect = [
        ("bad", {"bad": make_req_meta(local=([10],)), "same-engine": make_req_meta(local=([30],))}),
        ("good", {"good": make_req_meta(local=([20],))}),
        _StopWorkerLoop(),
    ]
    monkeypatch.setattr(torch.npu, "set_device", MagicMock())
    with ThreadPoolExecutor(max_workers=1) as executor:
        running = executor.submit(thread.run)
        try:
            assert entered.wait(5)
            if mode == "request":
                # Both healthy requests complete while the first READ is still pending.
                with pytest.raises(_StopWorkerLoop):
                    running.result(timeout=5)
                assert thread.get_and_clear_finished_requests() == KVConnectorTransferResults(
                    finished_recving={"same-engine", "good"}
                )
            assert thread.finished_requests.empty()
            assert not thread.invalid_block_ids
            pending.set_result(None)
            with pytest.raises(_StopWorkerLoop):
                running.result(timeout=5)
            results = thread.get_and_clear_finished_requests()
            assert results.finished_recving == ({"bad"} if mode == "request" else {"bad", "same-engine", "good"})
            assert results.failed_recving == (set() if mode == "request" else {"bad", "same-engine"})
            assert thread.invalid_block_ids == (set() if mode == "request" else {10, 30})
            assert thread.finished_requests.empty()
            assert thread.request_queue.task_done.call_count == 2
        finally:
            if not pending.done():
                pending.set_result(None)


@pytest.mark.parametrize("coalesce", [False, True])
@pytest.mark.parametrize(
    "local_ids,remote_ids", [([], []), ([7], [3]), ([1, 2, 5, 6], [4, 5, 9, 11]), ([8, 3, 4], [2, 7, 8])]
)
def test_vector_addresses_match_scalar_ranges(local_ids, remote_ids, coalesce):
    thread = make_thread()
    local_base, remote_base = 2**63 + 1024, 2**63 + 4096
    local_stride, remote_stride, size = (128, 128, 128) if coalesce else (256, 384, 64)
    groups = (
        group_concurrent_contiguous(local_ids, remote_ids)
        if coalesce
        else ([[block] for block in local_ids], [[block] for block in remote_ids])
    )
    expected = (
        [local_base + group[0] * local_stride + 16 for group in groups[0]],
        [remote_base + group[0] * remote_stride + 32 for group in groups[1]],
        [len(group) * size for group in groups[0]],
    )
    src: list[npt.NDArray[np.uint64]] = []
    dst: list[npt.NDArray[np.uint64]] = []
    lengths: list[npt.NDArray[np.uint64]] = []
    thread._append_block_transfer_addresses(
        thread._prepare_block_transfer_ranges(local_ids, remote_ids, coalesce),
        local_base,
        remote_base,
        local_stride,
        remote_stride,
        size,
        src,
        dst,
        lengths,
        16,
        32,
    )
    for column in (src, dst, lengths):
        assert all(
            isinstance(chunk, np.ndarray) and chunk.dtype == np.uint64 and chunk.ndim == 1 and chunk.flags.c_contiguous
            for chunk in column
        )
    assert _flatten_chunks(src, dst, lengths) == expected


@pytest.mark.parametrize("api_mode", ["available", "missing", "not_callable", "bare_mock"])
def test_pull_read_arrays_api_and_legacy_fallback(api_mode: str) -> None:
    remote_attn_l0 = torch.arange(6 * 16, dtype=torch.int32).reshape(6, 1, 4, 4)
    remote_attn_l1 = torch.arange(100, 100 + 6 * 16, dtype=torch.int32).reshape(6, 1, 4, 4)
    local_attn_l0 = torch.zeros_like(remote_attn_l0)
    local_attn_l1 = torch.zeros_like(remote_attn_l1)
    remote_mamba = torch.arange(200, 200 + 4 * 8, dtype=torch.int32).reshape(4, 2, 4)
    local_mamba = torch.zeros_like(remote_mamba)

    attn_bytes = remote_attn_l0[0].nbytes
    mamba_bytes = remote_mamba[0].nbytes
    mamba_spec = replace(make_mamba_spec(), shapes=((2, 4),), dtypes=(torch.int32,))
    thread = make_thread(
        layer_names=["attn.0", "attn.1", "mamba.0"],
        kv_cache_specs=[make_full_spec(), mamba_spec],
        kv_caches_base_addr=[[local_attn_l0.data_ptr()], [local_attn_l1.data_ptr()], [local_mamba.data_ptr()]],
        block_strides=[[attn_bytes], [attn_bytes], [mamba_bytes]],
        block_lens=[[attn_bytes], [attn_bytes], [mamba_bytes]],
        block_shapes=[[(1, 4, 4)], [(1, 4, 4)], [(2, 4)]],
    )
    remote = make_pp_metadata(
        layer_names=["attn.0", "attn.1", "mamba.0"],
        block_strides=[[attn_bytes], [attn_bytes], [mamba_bytes]],
        block_lens=[[attn_bytes], [attn_bytes], [mamba_bytes]],
        block_shapes=[[(1, 4, 4)], [(1, 4, 4)], [(2, 4)]],
        tp_base_addrs={0: [[remote_attn_l0.data_ptr()], [remote_attn_l1.data_ptr()], [remote_mamba.data_ptr()]]},
    )

    calls: list[tuple[str, str, Any, Any, Any]] = []

    def record(
        kind: str, session: str, local_addrs: Any, remote_addrs: Any, lengths: Any, *, do_copy: bool = True
    ) -> int:
        calls.append((kind, session, local_addrs, remote_addrs, lengths))
        for col in (local_addrs, remote_addrs, lengths):
            if kind == "arrays":
                assert (
                    isinstance(col, np.ndarray) and col.dtype == np.uint64 and col.ndim == 1 and col.flags.c_contiguous
                )
            else:
                assert isinstance(col, list) and all(type(v) is int for v in col)
        if do_copy:
            for dst_addr, src_addr, nbytes in zip(local_addrs, remote_addrs, lengths, strict=True):
                ctypes.memmove(int(dst_addr), int(src_addr), int(nbytes))
        return 0

    def make_engine(*, do_copy: bool = True) -> Any:
        engine: Any
        if api_mode == "bare_mock":
            engine = Mock()
            engine.batch_transfer_sync_read.side_effect = lambda *args: record("list", *args, do_copy=do_copy)
            return engine
        engine = SimpleNamespace(batch_transfer_sync_read=lambda *args: record("list", *args, do_copy=do_copy))
        if api_mode == "available":
            engine.batch_transfer_sync_read_arrays = lambda *args: record("arrays", *args, do_copy=do_copy)
        elif api_mode == "not_callable":
            engine.batch_transfer_sync_read_arrays = "not-callable"
        return engine

    thread.engine = make_engine(do_copy=True)

    # Mixed bucket: multi-block coalesced attn.0 (2 ranges), single-block attn.1 (size == 1), and Mamba (1 range).
    entries = {
        0: {(0, 0): [("req", [1, 2, 4], [0, 1, 5])], (1, 1): [("req-single", [3], [2])]},
        1: {(2, 2): [("req", [2], [3])]},
    }
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, entries)

    peer = remote.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    expected_kind = "arrays" if api_mode == "available" else "list"
    assert len(calls) == 1
    assert calls[0][:2] == (expected_kind, f"{peer.local_ip}:{peer.te_rpc_port}")
    assert len(calls[0][2]) == 4
    assert torch.equal(local_attn_l0[[1, 2, 4]], remote_attn_l0[[0, 1, 5]])
    assert torch.equal(local_attn_l1[3], remote_attn_l1[2])
    assert torch.equal(local_mamba[2], remote_mamba[3])
    assert torch.all(local_attn_l0[[0, 3, 5]] == 0)

    # Empty bucket returns early without calling the engine.
    thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, {0: {(0, 0): [("empty", [], [])]}})
    assert len(calls) == 1

    # High-bit uint64 addresses (>= 2**63) across single-block and multi-block chunks preserve exact values.
    high_local, high_remote = 0xFF00000000100000, 0xFF00000000200000
    high_thread = make_thread(
        engine=make_engine(do_copy=False),
        kv_caches_base_addr=[[high_local]],
        block_strides=[[128]],
        block_lens=[[128]],
    )
    high_remote_meta = make_pp_metadata(
        block_strides=[[128]],
        block_lens=[[128]],
        tp_base_addrs={0: [[high_remote]]},
    )
    high_thread._execute_tp_transfer_bucket(
        0, 0, 0, 1, 1, 1, high_remote_meta, {0: {(0, 0): [("s", [1], [2]), ("m", [3, 5], [4, 7])]}}
    )
    assert len(calls) == 2
    assert calls[1][0] == expected_kind
    np.testing.assert_array_equal(calls[1][2], [high_local + 128, high_local + 3 * 128, high_local + 5 * 128])
    np.testing.assert_array_equal(calls[1][3], [high_remote + 2 * 128, high_remote + 4 * 128, high_remote + 7 * 128])
    np.testing.assert_array_equal(calls[1][4], [128, 128, 128])

    if api_mode == "available":
        thread.engine.batch_transfer_sync_read_arrays = MagicMock(return_value=-5)
        with pytest.raises(RuntimeError, match="ret=-5"):
            thread._execute_tp_transfer_bucket(0, 0, 0, 1, 1, 1, remote, entries)


def _make_sync_executor() -> MagicMock:
    executor = MagicMock()

    def submit(fn, *args, **kwargs):
        future: Future[None] = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future

    executor.submit.side_effect = submit
    return executor


@pytest.mark.parametrize("mode", ["request", "batch"])
def test_replica_round_robin_continues_per_engine_across_queue_items(mode: str) -> None:
    """Counters persist per engine across queue items, start from worker rank offset, and skip failed lookups."""
    thread = make_thread(pull_transfer_mode=mode, _dp_index=1, tp_rank=2)
    thread._get_remote_metadata = MagicMock(side_effect=[None, RuntimeError("unavailable"), None, None, None])
    indices: dict[str, int] = {}

    def record_indices(_engine, _metadata, requests, selection_index_offset=0):
        indices.update({rid: i for i, rid in enumerate(requests, start=selection_index_offset)})
        return {}, None

    thread._submit_transfer_group = MagicMock(side_effect=record_indices)
    for engine, ids in [("p0", "a"), ("p0", "b"), ("p1", "c"), ("p0", "de"), ("p0", "f")]:
        thread.add_requests(engine, {rid: make_req_meta(engine_id=engine) for rid in ids})
        thread._process_next()

    # Initial offset = _dp_index (1) + tp_rank (2) = 3; failed metadata lookup "b" consumes no index.
    assert indices == {"a": 3, "c": 3, "d": 4, "e": 5, "f": 6}
    assert thread.get_and_clear_finished_requests().failed_recving == {"b"}


@pytest.mark.parametrize("mode", ["request", "batch"])
def test_persistent_replica_rr_rotates_reads_across_producers(mode: str) -> None:
    """Consecutive single-request pulls hit distinct producer URLs in both request and batch modes."""
    thread = make_thread(pull_transfer_mode=mode)
    remote = make_metadata_groups(
        engine_id="engine-p",
        pcp_size=4,
        pp_metadata=make_pp_metadata(pcp_tp_base_addrs={pcp: {0: [[5000]]} for pcp in range(4)}),
    )
    thread._get_remote_metadata = MagicMock(return_value=remote)
    thread.remote_tp_rank_groups = {"engine-p": {0: {(0, 0): [[0, 1, 2, 3]]}}}
    thread.remote_layer_index_pairs = {"engine-p": {0: [(0, 0)]}}
    thread.engine = MagicMock()
    thread.engine.batch_transfer_sync_read.return_value = 0
    thread.executor = _make_sync_executor()

    for i in range(4):
        thread.add_requests("engine-p", {f"r{i}": make_req_meta(engine_id="engine-p")})
        thread._process_next()

    assert [call.args[0] for call in thread.engine.batch_transfer_sync_read.call_args_list] == [
        "10.0.0.1:9000",
        "10.1.0.1:9100",
        "10.2.0.1:9200",
        "10.3.0.1:9300",
    ]


@pytest.mark.parametrize(
    "worker_overrides",
    [
        [{"_dp_index": 0}, {"_dp_index": 1}],  # PCP2 -> DP2
        [{"tp_rank": 0, "tp_size": 2}, {"tp_rank": 1, "tp_size": 2}],  # PCP2 -> TP2 (same-DP TP workers)
        [{"pp_rank": 0}, {"pp_rank": 1}],  # PP1/PCP2 -> PP2
        [{"pcp_rank": 0, "pcp_size": 2}, {"pcp_rank": 1, "pcp_size": 2}],  # PCP2 -> PCP2
    ],
)
def test_replica_selection_staggers_concurrent_workers(worker_overrides: list[dict[str, int]]) -> None:
    """Competing workers start on disjoint replicas (0% intra-request collision) and stay balanced."""
    remote = make_metadata_groups(
        engine_id="engine-p",
        pcp_size=2,
        pp_metadata=make_pp_metadata(pcp_tp_base_addrs={pcp: {0: [[5000]]} for pcp in range(2)}),
    )
    workers = []
    for overrides in worker_overrides:
        w = make_thread(pull_transfer_mode="request", **overrides)
        w._get_remote_metadata = MagicMock(return_value=remote)
        w.remote_tp_rank_groups = {"engine-p": {0: {(0, 0): [[0, 1]]}}}
        w.remote_layer_index_pairs = {"engine-p": {0: [(0, 0)]}}
        w.engine = MagicMock()
        w.engine.batch_transfer_sync_read.return_value = 0
        w.executor = _make_sync_executor()
        workers.append(w)

    for req_idx in range(4):
        targets = []
        for w in workers:
            w.engine.batch_transfer_sync_read.reset_mock()
            w.add_requests("engine-p", {f"r{req_idx}": make_req_meta(engine_id="engine-p")})
            w._process_next()
            targets.append(w.engine.batch_transfer_sync_read.call_args.args[0])
        assert len(set(targets)) == 2


def test_init_uses_data_parallel_index_and_handles_missing_parallel_config() -> None:
    """__init__ preserves dense data_parallel_index when dp_rank is reset and handles minimal configs."""
    kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(host_resident=False)])

    dense_config = SimpleNamespace(
        model_config=SimpleNamespace(is_deepseek_mla=False, hf_text_config=SimpleNamespace()),
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(get_from_extra_config=lambda _k, default=None: default),
        parallel_config=SimpleNamespace(data_parallel_index=3),
    )
    dense_thread = MooncakePullRecvingThread(
        engine=MagicMock(),
        vllm_config=dense_config,  # type: ignore[arg-type]
        kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        kv_cache_specs=[make_full_spec()],
        layer_name_to_group_index={"model.layers.0.self_attn": 0},
        layer_name_to_spec_index={"model.layers.0.self_attn": 0},
        local_metadata=make_transfer_metadata(engine_id="engine-d"),
        tp_rank=1,
        tp_size=2,
        pp_rank=0,
        pp_size=1,
        dp_rank=0,
        dp_size=1,
        pcp_rank=0,
        pcp_size=1,
        dcp_rank=0,
        dcp_size=1,
        device=0,
        ready_event=threading.Event(),
    )
    try:
        assert dense_thread._dp_index == 3
        assert dense_thread._allocate_selection_index_offset("engine-p", 1) == 4
        assert isinstance(dense_thread._replica_selection_counters, LRUCache)
        assert dense_thread._replica_selection_counters.maxsize == REMOTE_ENGINE_CACHE_MAX_SIZE
    finally:
        dense_thread.executor.shutdown(wait=True)

    minimal_config = SimpleNamespace(
        model_config=SimpleNamespace(is_deepseek_mla=False, hf_text_config=SimpleNamespace()),
        speculative_config=None,
        kv_transfer_config=SimpleNamespace(get_from_extra_config=lambda _k, default=None: default),
    )
    minimal_thread = MooncakePullRecvingThread(
        engine=MagicMock(),
        vllm_config=minimal_config,  # type: ignore[arg-type]
        kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        kv_cache_specs=[make_full_spec()],
        layer_name_to_group_index={"model.layers.0.self_attn": 0},
        layer_name_to_spec_index={"model.layers.0.self_attn": 0},
        local_metadata=make_transfer_metadata(engine_id="engine-sfa"),
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        dp_rank=2,
        dp_size=4,
        pcp_rank=0,
        pcp_size=1,
        dcp_rank=0,
        dcp_size=1,
        device="cpu",
        ready_event=threading.Event(),
    )
    try:
        assert minimal_thread._dp_index == 2
        assert minimal_thread._allocate_selection_index_offset("engine-p", 1) == 2
    finally:
        minimal_thread.executor.shutdown(wait=True)


@pytest.mark.parametrize("tail_padding", [0, 64])
def test_pull_coalesces_adjacent_packed_full_attention_components_for_equal_tp(tail_padding: int) -> None:
    # Simulate 4-component block-packed QSA MXFP8 pages: [K | V | K_scale | V_scale].
    # Equal-TP transfers all heads, so adjacent components merge into one span per page;
    # when tail_padding == 0, contiguous blocks also coalesce into a single transfer.
    k_len, v_len, ks_len, vs_len = 512, 512, 32, 32
    merged_len = k_len + v_len + ks_len + vs_len
    page_stride = merged_len + tail_padding
    local_raw = torch.full((4 * page_stride,), 255, dtype=torch.uint8)
    remote_raw = torch.arange(4 * page_stride, dtype=torch.int64).remainder(251).to(torch.uint8)
    offsets = (0, k_len, k_len + v_len, k_len + v_len + ks_len)
    lens = (k_len, v_len, ks_len, vs_len)
    shapes: list[tuple[int, ...]] = [(2, 16, 16), (2, 16, 16), (2, 16, 1), (2, 2, 8)]
    local_base = local_raw.data_ptr()
    remote_base = remote_raw.data_ptr()

    spec = make_full_spec(block_size=16, num_kv_heads=2)
    thread = make_thread(
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[local_base + off for off in offsets]],
        block_strides=[[page_stride] * 4],
        block_lens=[list(lens)],
        block_shapes=[shapes],
        tp_size=1,
        tp_rank=0,
    )
    remote = make_pp_metadata(
        block_strides=[[page_stride] * 4],
        block_lens=[list(lens)],
        block_shapes=[shapes],
        tp_base_addrs={0: [[remote_base + off for off in offsets]]},
    )
    src_chunks: list[npt.NDArray[np.uint64]] = []
    dst_chunks: list[npt.NDArray[np.uint64]] = []
    length_chunks: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("req", [2, 3], [0, 1])]}, remote, src_chunks, dst_chunks, length_chunks
    )
    src, dst, lengths = _flatten_chunks(src_chunks, dst_chunks, length_chunks)
    if tail_padding == 0:
        assert src == [local_base + 2 * page_stride]
        assert dst == [remote_base]
        assert lengths == [2 * merged_len]
    else:
        assert src == [local_base + 2 * page_stride, local_base + 3 * page_stride]
        assert dst == [remote_base, remote_base + page_stride]
        assert lengths == [merged_len, merged_len]

    expected = local_raw.clone()
    for local_block, remote_block in ((2, 0), (3, 1)):
        for off, comp_len in zip(offsets, lens):
            expected[local_block * page_stride + off : local_block * page_stride + off + comp_len].copy_(
                remote_raw[remote_block * page_stride + off : remote_block * page_stride + off + comp_len]
            )
    for local_addr, remote_addr, length in zip(src, dst, lengths):
        l_off = local_addr - local_base
        r_off = remote_addr - remote_base
        local_raw[l_off : l_off + length].copy_(remote_raw[r_off : r_off + length])
    torch.testing.assert_close(local_raw, expected, atol=0, rtol=0)


def test_pull_keeps_unequal_tp_packed_components_separate() -> None:
    # Unequal TP (remote TP1 with 2 heads -> local TP2 rank 1 with 1 head) must slice
    # each component by head and must not merge adjacent components across head gaps.
    local_lens = [256, 256, 16, 16]
    remote_lens = [512, 512, 32, 32]
    local_stride = sum(local_lens)
    remote_stride = sum(remote_lens)
    local_offsets = [0, 256, 512, 528]
    remote_offsets = [0, 512, 1024, 1056]
    local_shapes: list[tuple[int, ...]] = [(1, 16, 16), (1, 16, 16), (1, 16, 1), (1, 2, 8)]
    remote_shapes: list[tuple[int, ...]] = [(2, 16, 16), (2, 16, 16), (2, 16, 1), (2, 2, 8)]

    spec = make_full_spec(block_size=16, num_kv_heads=1)
    thread = make_thread(
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[10000 + off for off in local_offsets]],
        block_strides=[[local_stride] * 4],
        block_lens=[local_lens],
        block_shapes=[local_shapes],
        tp_size=2,
        tp_rank=1,
    )
    remote = make_pp_metadata(
        block_strides=[[remote_stride] * 4],
        block_lens=[remote_lens],
        block_shapes=[remote_shapes],
        tp_base_addrs={0: [[20000 + off for off in remote_offsets]]},
    )
    src_chunks: list[npt.NDArray[np.uint64]] = []
    dst_chunks: list[npt.NDArray[np.uint64]] = []
    length_chunks: list[npt.NDArray[np.uint64]] = []
    thread._append_spec_transfer_addresses(
        0, 0, 0, 1, 1, 1, {(0, 0): [("req", [0], [0])]}, remote, src_chunks, dst_chunks, length_chunks
    )
    src, dst, lengths = _flatten_chunks(src_chunks, dst_chunks, length_chunks)
    assert src == [10000 + off for off in local_offsets]
    assert dst == [20000 + off + length for off, length in zip(remote_offsets, local_lens)]
    assert lengths == local_lens


def test_pull_unequal_tp_p_tp4_to_d_tp2_packed_components() -> None:
    # 4 total KV heads: P TP4 (1 head/rank) -> D TP2 rank 0 (2 heads/rank).
    # P rank 0 has local_head_offset == remote_head_offset == 0, yet transfers only
    # 1 of D's 2 heads, so all 4 packed components must remain separate and P ranks 0
    # and 1 must populate disjoint, exact head slices on D rank 0.
    p_lens = [256, 256, 16, 16]
    d_lens = [512, 512, 32, 32]
    p_stride = sum(p_lens)
    d_stride = sum(d_lens)
    p_offsets = [0, 256, 512, 528]
    d_offsets = [0, 512, 1024, 1056]
    p_shapes: list[tuple[int, ...]] = [(1, 16, 16), (1, 16, 16), (1, 16, 1), (1, 2, 8)]
    d_shapes: list[tuple[int, ...]] = [(2, 16, 16), (2, 16, 16), (2, 16, 1), (2, 2, 8)]

    d_raw = torch.full((3 * d_stride,), 255, dtype=torch.uint8)
    p0_raw = torch.arange(2 * p_stride, dtype=torch.int64).remainder(251).to(torch.uint8)
    p1_raw = (torch.arange(2 * p_stride, dtype=torch.int64) + 73).remainder(251).to(torch.uint8)
    d_base = d_raw.data_ptr()
    p0_base = p0_raw.data_ptr()
    p1_base = p1_raw.data_ptr()

    spec = make_full_spec(block_size=16, num_kv_heads=2)
    thread = make_thread(
        kv_cache_specs=[spec],
        kv_caches_base_addr=[[d_base + off for off in d_offsets]],
        block_strides=[[d_stride] * 4],
        block_lens=[d_lens],
        block_shapes=[d_shapes],
        tp_size=2,
        tp_rank=0,
    )
    assert thread._get_attention_remote_tp_rank_groups(4, 1, 1, 1, 4) == [[0], [1]]

    remote = make_pp_metadata(
        block_strides=[[p_stride] * 4],
        block_lens=[p_lens],
        block_shapes=[p_shapes],
        tp_base_addrs={
            0: [[p0_base + off for off in p_offsets]],
            1: [[p1_base + off for off in p_offsets]],
        },
    )

    written_intervals: list[tuple[int, int]] = []
    for remote_tp_rank, p_raw, p_base in ((0, p0_raw, p0_base), (1, p1_raw, p1_base)):
        src_chunks: list[npt.NDArray[np.uint64]] = []
        dst_chunks: list[npt.NDArray[np.uint64]] = []
        length_chunks: list[npt.NDArray[np.uint64]] = []
        thread._append_spec_transfer_addresses(
            0,
            0,
            remote_tp_rank,
            1,
            4,
            1,
            {(0, 0): [("req", [1, 2], [0, 1])]},
            remote,
            src_chunks,
            dst_chunks,
            length_chunks,
        )
        src, dst, lengths = _flatten_chunks(src_chunks, dst_chunks, length_chunks)
        assert lengths == [256, 256, 256, 256, 16, 16, 16, 16]
        expected_src = [
            d_base + d_blk * d_stride + d_off + remote_tp_rank * p_len
            for d_off, p_len in zip(d_offsets, p_lens)
            for d_blk in (1, 2)
        ]
        expected_dst = [p_base + p_blk * p_stride + p_off for p_off in p_offsets for p_blk in (0, 1)]
        assert src == expected_src
        assert dst == expected_dst
        for local_addr, remote_addr, length in zip(src, dst, lengths):
            l_off = local_addr - d_base
            r_off = remote_addr - p_base
            written_intervals.append((l_off, l_off + length))
            d_raw[l_off : l_off + length].copy_(p_raw[r_off : r_off + length])

    written_intervals.sort()
    assert len(written_intervals) == 16
    assert written_intervals[0][0] == d_stride
    assert written_intervals[-1][1] == 3 * d_stride
    assert all(
        prev_end == next_start for (_, prev_end), (next_start, _) in zip(written_intervals, written_intervals[1:])
    )

    expected = torch.full((3 * d_stride,), 255, dtype=torch.uint8)
    for d_blk, p_blk in ((1, 0), (2, 1)):
        for d_off, p_off, p_len in zip(d_offsets, p_offsets, p_lens):
            expected[d_blk * d_stride + d_off : d_blk * d_stride + d_off + p_len].copy_(
                p0_raw[p_blk * p_stride + p_off : p_blk * p_stride + p_off + p_len]
            )
            expected[d_blk * d_stride + d_off + p_len : d_blk * d_stride + d_off + 2 * p_len].copy_(
                p1_raw[p_blk * p_stride + p_off : p_blk * p_stride + p_off + p_len]
            )
    torch.testing.assert_close(d_raw, expected, atol=0, rtol=0)


@pytest.mark.parametrize("missing_side", ["remote", "local"])
@pytest.mark.parametrize(
    "spec", [make_full_spec(), MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16)]
)
def test_compute_full_attention_blocks_rejects_one_sided_shortage(
    missing_side: str,
    spec: KVCacheSpec,
) -> None:
    thread = make_thread()
    local_blocks = [10] if missing_side == "local" else [10, 11]
    remote_blocks = [20] if missing_side == "remote" else [20, 21]

    with pytest.raises(ValueError, match="do not cover"):
        thread._compute_group_block_ids(
            request_id="req-short",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=16,
            remote_block_size=16,
            local_group_block_ids=local_blocks,
            local_full_group_block_ids=local_blocks,
            remote_group_block_ids=remote_blocks,
            local_num_prompt_tokens=32,
            remote_num_prompt_tokens=32,
            num_computed_tokens=0,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=spec,
            selection_index=0,
            remote_interleave_size=16,
        )


@pytest.mark.parametrize(
    ("local_blocks", "local_full_blocks", "remote_blocks", "prompt_tokens", "num_computed_tokens"),
    [
        ([10], [10], [20], 32, 0),
        ([10], [9, 10], [20, 21], 48, 16),
    ],
    ids=["no-prefix", "with-apc-prefix"],
)
def test_compute_full_attention_blocks_rejects_both_sided_equal_length_shortage(
    local_blocks: list[int],
    local_full_blocks: list[int],
    remote_blocks: list[int],
    prompt_tokens: int,
    num_computed_tokens: int,
) -> None:
    thread = make_thread()

    with pytest.raises(ValueError, match="do not cover"):
        thread._compute_group_block_ids(
            request_id="req-both-short",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=16,
            remote_block_size=16,
            local_group_block_ids=local_blocks,
            local_full_group_block_ids=local_full_blocks,
            remote_group_block_ids=remote_blocks,
            local_num_prompt_tokens=prompt_tokens,
            remote_num_prompt_tokens=prompt_tokens,
            num_computed_tokens=num_computed_tokens,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=make_full_spec(),
            selection_index=0,
            remote_interleave_size=16,
            num_external_tokens=prompt_tokens - num_computed_tokens,
        )


@pytest.mark.parametrize(
    ("local_prompt_tokens", "remote_prompt_tokens", "num_computed_tokens", "num_external_tokens"),
    [
        (48, 16, 0, 48),
        (48, 16, 16, 32),
        (32, 30, 0, 32),
    ],
    ids=["short-remote-no-apc", "short-remote-hits-apc-boundary", "short-remote-partial-tail"],
)
@pytest.mark.parametrize("pass_external_tokens", [True, False], ids=["explicit-ext", "implicit-ext"])
def test_compute_full_attention_blocks_rejects_short_remote_prompt_tokens(
    local_prompt_tokens: int,
    remote_prompt_tokens: int,
    num_computed_tokens: int,
    num_external_tokens: int,
    pass_external_tokens: bool,
) -> None:
    thread = make_thread()
    num_local_full = cdiv(local_prompt_tokens, 16)
    num_cached_pages = num_computed_tokens // 16
    local_full = list(range(10, 10 + num_local_full))
    local_unhashed = local_full[num_cached_pages:]
    remote_blocks = list(range(20, 20 + cdiv(remote_prompt_tokens, 16)))

    with pytest.raises(ValueError, match="do not cover"):
        thread._compute_group_block_ids(
            request_id="req-short-remote-prompt",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=16,
            remote_block_size=16,
            local_group_block_ids=local_unhashed,
            local_full_group_block_ids=local_full,
            remote_group_block_ids=remote_blocks,
            local_num_prompt_tokens=local_prompt_tokens,
            remote_num_prompt_tokens=remote_prompt_tokens,
            num_computed_tokens=num_computed_tokens,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=make_full_spec(),
            selection_index=0,
            remote_interleave_size=16,
            num_external_tokens=num_external_tokens if pass_external_tokens else None,
        )


@pytest.mark.parametrize(
    ("block_size", "local_prompt_tokens", "remote_prompt_tokens", "local_blocks", "remote_blocks", "expected"),
    [
        (16, 33, 32, [10, 11, 12], [20, 21], ([10, 11], [20, 21])),
        (2, 5, 4, [10, 11, 12], [20, 21], ([10, 11], [20, 21])),
    ],
    ids=["need-truncate-33-to-32", "hisparse-truncated-5-to-4"],
)
def test_compute_full_attention_blocks_accepts_legal_prefill_truncation(
    block_size: int,
    local_prompt_tokens: int,
    remote_prompt_tokens: int,
    local_blocks: list[int],
    remote_blocks: list[int],
    expected: tuple[list[int], list[int]],
) -> None:
    thread = make_thread()

    for num_external_tokens in (remote_prompt_tokens, None):
        result = thread._compute_group_block_ids(
            request_id="req-truncated",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=block_size,
            remote_block_size=block_size,
            local_group_block_ids=local_blocks,
            local_full_group_block_ids=local_blocks,
            remote_group_block_ids=remote_blocks,
            local_num_prompt_tokens=local_prompt_tokens,
            remote_num_prompt_tokens=remote_prompt_tokens,
            num_computed_tokens=0,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=make_full_spec(block_size=block_size),
            selection_index=0,
            remote_interleave_size=block_size,
            num_external_tokens=num_external_tokens,
        )
        assert result == [(0, *expected)]


def test_compute_full_attention_blocks_maps_complete_pages_and_trims_redundant_tail() -> None:
    thread = make_thread()

    # Exact complete P/D mapping.
    complete = thread._compute_group_block_ids(
        request_id="req-complete",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[20, 21],
        local_num_prompt_tokens=32,
        remote_num_prompt_tokens=32,
        num_computed_tokens=0,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_full_spec(),
        selection_index=0,
        remote_interleave_size=16,
    )
    assert complete == [(0, [10, 11], [20, 21])]

    # 17 tokens with 2 physical sub-blocks per 16-token logical block (kernel=8):
    # both sides expand to 4 sub-blocks, and the 4th unused trailing sub-block is trimmed.
    trimmed_sub_blocks = thread._compute_group_block_ids(
        request_id="req-subblocks",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[20, 21],
        local_num_prompt_tokens=17,
        remote_num_prompt_tokens=17,
        num_computed_tokens=0,
        local_block_size_scale=2,
        remote_block_size_scale=2,
        spec=make_full_spec(),
        selection_index=0,
        remote_interleave_size=8,
    )
    assert trimmed_sub_blocks == [(0, [20, 21, 22], [40, 41, 42])]

    # Unequal logical page sizes (D: 32/scale=2, P: 64/scale=4, kernel=16) for 48 tokens:
    # trims the unused 4th kernel sub-block on both sides.
    unequal_pages = thread._compute_group_block_ids(
        request_id="req-unequal-pages",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=32,
        remote_block_size=64,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[20],
        local_num_prompt_tokens=48,
        remote_num_prompt_tokens=48,
        num_computed_tokens=0,
        local_block_size_scale=2,
        remote_block_size_scale=4,
        spec=make_full_spec(block_size=32),
        selection_index=0,
        remote_interleave_size=16,
    )
    assert unequal_pages == [(0, [20, 21, 22], [80, 81, 82])]

    # Extra trailing lookahead page on D (e.g. P truncated last token) trims cleanly.
    trimmed_lookahead = thread._compute_group_block_ids(
        request_id="req-lookahead",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11, 12],
        local_full_group_block_ids=[10, 11, 12],
        remote_group_block_ids=[20, 21],
        local_num_prompt_tokens=33,
        remote_num_prompt_tokens=32,
        num_computed_tokens=0,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=make_full_spec(),
        selection_index=0,
        remote_interleave_size=16,
    )
    assert trimmed_lookahead == [(0, [10, 11], [20, 21])]


def test_compute_full_attention_blocks_handles_apc_prefix_and_empty_transfer() -> None:
    thread = make_thread()

    # Mid-logical-page APC hit: local page=32 (scale=2, kernel=16), remote page=16 (scale=1),
    # 16 tokens already computed -> skips local sub-block 0 and remote block 0.
    mid_page_prefix = thread._compute_group_block_ids(
        request_id="req-mid-apc",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=32,
        remote_block_size=16,
        local_group_block_ids=[10, 11],
        local_full_group_block_ids=[10, 11],
        remote_group_block_ids=[30, 31, 32],
        local_num_prompt_tokens=48,
        remote_num_prompt_tokens=48,
        num_computed_tokens=16,
        local_block_size_scale=2,
        remote_block_size_scale=1,
        spec=make_full_spec(block_size=32),
        selection_index=0,
        remote_interleave_size=16,
    )
    assert mid_page_prefix == [(0, [21, 22], [31, 32])]

    # Missing the second local logical page for that same mid-page APC transfer must raise.
    with pytest.raises(ValueError, match="do not cover"):
        thread._compute_group_block_ids(
            request_id="req-mid-apc-short",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=32,
            remote_block_size=16,
            local_group_block_ids=[10],
            local_full_group_block_ids=[10],
            remote_group_block_ids=[30, 31, 32],
            local_num_prompt_tokens=48,
            remote_num_prompt_tokens=48,
            num_computed_tokens=16,
            local_block_size_scale=2,
            remote_block_size_scale=1,
            spec=make_full_spec(block_size=32),
            selection_index=0,
            remote_interleave_size=16,
        )

    # Full APC prefix hit -> empty transfer, no error even with empty block tables.
    assert (
        thread._compute_group_block_ids(
            request_id="req-empty",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            group_index=0,
            local_block_size=16,
            remote_block_size=16,
            local_group_block_ids=[],
            local_full_group_block_ids=[],
            remote_group_block_ids=[],
            local_num_prompt_tokens=32,
            remote_num_prompt_tokens=32,
            num_computed_tokens=32,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=make_full_spec(),
            selection_index=0,
            remote_interleave_size=16,
        )
        == []
    )


def test_compute_sliding_window_unequal_pages_and_window_suffix_succeeds() -> None:
    # Regression guard: SWA window-suffix publishing and unequal logical page sizes
    # must remain accepted when P only retains the trailing window suffix.
    unequal_spec = make_sliding_spec(16)
    thread = make_thread(kv_cache_specs=[unequal_spec])
    thread.kv_cache_config.kv_cache_groups = [
        make_group(unequal_spec, SlidingWindowManager.config(sliding_window=unequal_spec.sliding_window))
    ]

    unequal_swa = thread._compute_group_block_ids(
        request_id="req-swa-unequal",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=16,
        remote_block_size=8,
        local_group_block_ids=[7, 13],
        local_full_group_block_ids=[0, 7, 13],
        remote_group_block_ids=[11, 0, 17, 23],
        local_num_prompt_tokens=44,
        remote_num_prompt_tokens=43,
        num_computed_tokens=21,
        local_block_size_scale=4,
        remote_block_size_scale=2,
        spec=unequal_spec,
        selection_index=0,
        remote_interleave_size=4,
    )
    assert unequal_swa == [(0, [29, 52, 53, 54], [23, 34, 35, 46])]

    suffix_spec = replace(make_sliding_spec(16), sliding_window=16)
    thread.kv_cache_config.kv_cache_groups = [make_group(suffix_spec, SlidingWindowManager.config(sliding_window=16))]
    suffix_swa = thread._compute_group_block_ids(
        request_id="req-swa-suffix",
        remote_tp_rank_groups=[[0]],
        remote_dcp_size=1,
        group_index=0,
        local_block_size=16,
        remote_block_size=16,
        local_group_block_ids=[10, 11, 12, 13, 14],
        local_full_group_block_ids=[10, 11, 12, 13, 14],
        remote_group_block_ids=[22, 23],
        local_num_prompt_tokens=65,
        remote_num_prompt_tokens=64,
        num_computed_tokens=0,
        local_block_size_scale=1,
        remote_block_size_scale=1,
        spec=suffix_spec,
        selection_index=0,
        remote_interleave_size=16,
    )
    assert suffix_swa == [(0, [12, 13], [22, 23])]


@pytest.mark.parametrize(
    ("local_prompt_tokens", "remote_prompt_tokens", "num_computed_tokens", "num_external_tokens"),
    [
        (48, 16, 16, 32),
        (48, 16, 0, 48),
        (32, 30, 0, 32),
    ],
    ids=["short-remote-hits-apc-boundary", "short-remote-no-apc", "short-remote-partial-tail"],
)
@pytest.mark.parametrize("pass_external_tokens", [True, False], ids=["explicit-ext", "implicit-ext"])
@pytest.mark.parametrize("include_last_prompt_token", [False, True], ids=["replay-last", "include-last"])
def test_compute_dcp_blocks_rejects_short_remote_prompt_tokens(
    local_prompt_tokens: int,
    remote_prompt_tokens: int,
    num_computed_tokens: int,
    num_external_tokens: int,
    pass_external_tokens: bool,
    include_last_prompt_token: bool,
) -> None:
    thread = make_thread(dcp_size=1, dcp_rank=0)
    num_local_full = cdiv(local_prompt_tokens, 16)
    num_cached_pages = num_computed_tokens // 16
    local_full = list(range(10, 10 + num_local_full))
    local_unhashed = local_full[num_cached_pages:]
    remote_blocks = list(range(20, 20 + cdiv(remote_prompt_tokens, 32)))

    with pytest.raises(ValueError, match="do not cover"):
        thread._compute_group_block_ids(
            request_id="req-dcp-short-remote",
            remote_tp_rank_groups=[[0, 1]],
            remote_dcp_size=2,
            group_index=0,
            local_block_size=16,
            remote_block_size=16,
            local_group_block_ids=local_unhashed,
            local_full_group_block_ids=local_full,
            remote_group_block_ids=remote_blocks,
            local_num_prompt_tokens=local_prompt_tokens,
            remote_num_prompt_tokens=remote_prompt_tokens,
            num_computed_tokens=num_computed_tokens,
            local_block_size_scale=1,
            remote_block_size_scale=1,
            spec=make_full_spec(),
            selection_index=0,
            remote_interleave_size=16,
            include_last_prompt_token=include_last_prompt_token,
            num_external_tokens=num_external_tokens if pass_external_tokens else None,
        )


def test_dcp_short_remote_prompt_reports_failed_recving_in_request_mode() -> None:
    thread = make_thread(pull_transfer_mode="request", dcp_size=1, dcp_rank=0)
    pp_meta = replace(
        make_pp_metadata(tp_base_addrs={0: [[5000]], 1: [[6000]]}),
        layer_dcp_sizes=[2],
        cp_kv_cache_interleave_size=16,
    )
    remote = replace(make_metadata_groups(tp_size=2, pp_metadata=pp_meta), dcp_size=2)
    thread._get_remote_metadata = MagicMock(return_value=remote)  # type: ignore[method-assign]
    thread.remote_tp_rank_groups = {"engine-p": {0: {(0, 0): [[0, 1]]}}}
    thread.remote_layer_index_pairs = {"engine-p": {0: [(0, 0)]}}

    submitted: list[str] = []

    def submit(fn, pp, pcp, tp, *args, metadata_snapshot=None):
        entries = args[-1][0][(0, 0)]
        submitted.extend(req_id for req_id, _, _ in entries)
        future: Future[None] = Future()
        future.set_result(None)
        return future

    thread.executor = MagicMock()
    thread.executor.submit.side_effect = submit
    thread.add_requests(
        "engine-p",
        {
            "bad-dcp": replace(
                make_req_meta(local=([11, 12],), remote=([20],)),
                local_full_block_ids=([10, 11, 12],),
                local_num_prompt_tokens=48,
                remote_num_prompt_tokens=16,
                num_computed_tokens=16,
                num_external_tokens=32,
            ),
            "good-dcp-truncated": replace(
                make_req_meta(local=([14, 15, 16],), remote=([21],)),
                local_full_block_ids=([14, 15, 16],),
                local_num_prompt_tokens=33,
                remote_num_prompt_tokens=32,
                num_computed_tokens=0,
                num_external_tokens=32,
            ),
        },
    )

    thread._process_next_request()

    assert submitted == ["good-dcp-truncated", "good-dcp-truncated"]
    results = thread.get_and_clear_finished_requests()
    assert results == KVConnectorTransferResults(
        finished_recving={"bad-dcp", "good-dcp-truncated"},
        failed_recving={"bad-dcp"},
    )
    assert thread.get_and_clear_invalid_block_ids() == {11, 12}


def test_incomplete_full_attention_blocks_report_failed_recving_in_request_mode() -> None:
    thread = make_thread(pull_transfer_mode="request")
    remote = make_metadata_groups(pp_metadata=make_pp_metadata())
    thread._get_remote_metadata = MagicMock(return_value=remote)  # type: ignore[method-assign]
    thread.remote_tp_rank_groups = {"engine-p": {0: {(0, 0): [[0]]}}}
    thread.remote_layer_index_pairs = {"engine-p": {0: [(0, 0)]}}

    submitted: list[str] = []

    def submit(fn, pp, pcp, tp, *args, metadata_snapshot=None):
        entries = args[-1][0][(0, 0)]
        submitted.extend(req_id for req_id, _, _ in entries)
        future: Future[None] = Future()
        future.set_result(None)
        return future

    thread.executor = MagicMock()
    thread.executor.submit.side_effect = submit
    thread.add_requests(
        "engine-p",
        {
            "bad-blocks": make_req_meta(local=([10, 11],), remote=([20],)),
            "bad-remote-prompt": replace(
                make_req_meta(local=([14, 15, 16],), remote=([24],)),
                local_num_prompt_tokens=48,
                remote_num_prompt_tokens=16,
                num_external_tokens=48,
            ),
            "good": make_req_meta(local=([12, 13],), remote=([22, 23],)),
        },
    )

    thread._process_next_request()

    assert submitted == ["good"]
    results = thread.get_and_clear_finished_requests()
    assert results == KVConnectorTransferResults(
        finished_recving={"bad-blocks", "bad-remote-prompt", "good"},
        failed_recving={"bad-blocks", "bad-remote-prompt"},
    )
    assert thread.get_and_clear_invalid_block_ids() == {10, 11, 14, 15, 16}
