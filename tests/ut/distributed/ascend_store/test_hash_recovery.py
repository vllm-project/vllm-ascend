# SPDX-License-Identifier: Apache-2.0
"""Hash hits reuse the existing coordinator, scheduler and byte IO paths."""

import ctypes
import importlib
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import KVConnectorBlockState

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import coordinator, metadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import LayerBatchBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    apply_layerwise_kv_cache_plan,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBlockRange,
    LayerTransferTask,
    load_hashes,
    prepare_pmu_requests,
    save_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key import BlockKeyDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

try:
    importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator")
except ModuleNotFoundError:
    CORE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
else:
    CORE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store"


def groups(attention_block_size=16):
    return [
        KVCacheGroupSpec(
            ["attention"],
            FullAttentionSpec(block_size=attention_block_size, num_kv_heads=1, head_size=1, dtype=torch.float32),
        ),
        KVCacheGroupSpec(
            ["mamba"], LegacyMambaSpec(block_size=16, shapes=((2,),), dtypes=(torch.float32,), mamba_cache_mode="align")
        ),
    ]


@pytest.mark.parametrize("backend", ["memcache", "mooncake"])
@pytest.mark.parametrize(
    "unit,attention_page,apc,method,dtype,pp,reuse,enabled",
    [
        (4, 16, True, None, "auto", 1, False, True),
        (4, 16, True, "mtp", "bfloat16", 1, False, True),
        (4, 16, True, None, "float16", 1, False, True),
        (None, 4, True, None, "auto", 1, False, True),  # Core derives a four-token hash from the two page sizes.
        (None, 16, True, None, "auto", 1, False, False),
        (4, 16, False, None, "auto", 1, False, False),
        (4, 16, True, "dspark", "auto", 1, False, False),
        (4, 16, True, None, "fp8", 1, False, False),
        (4, 16, True, None, "auto", 4, False, False),
        (4, 16, True, None, "auto", 1, True, False),
    ],
)
def test_layerwise_pmu_capability(backend, unit, attention_page, apc, method, dtype, pp, reuse, enabled):
    engine = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=apc, prefix_match_unit=unit, cache_dtype=dtype),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=pp, prefill_context_parallel_size=1, decode_context_parallel_size=1
        ),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"backend": backend}),
        speculative_config=SimpleNamespace(method=method, num_speculative_tokens=3) if method else None,
        additional_config={},
    )
    config = make_resolved_cache_config(
        engine, SimpleNamespace(kv_cache_groups=groups(attention_page), prefix_cache_retention_interval=None)
    )
    for cls in (LayerwiseKVPoolScheduler, LayerwiseKVPoolWorker):
        policy = object.__new__(cls)
        policy.vllm_config = engine
        policy.use_layerwise = True
        policy.num_hash_lookahead_tokens = 1 if method else 0
        if reuse:
            if cls is LayerwiseKVPoolScheduler:
                config.kv_transfer_config = SimpleNamespace(
                    kv_connector_extra_config={LAYERWISE_REUSE_BACKING_BYTES: 2048}
                )
            else:
                layout = SimpleNamespace(kv_cache_tensors=[], has_layer_reuse=True)
                config = apply_layerwise_kv_cache_plan(config, KVTransferConfig(), layout)
        policy._init_cache_blocks(config, 16, 1, hisparse=False)
        assert policy.layerwise_pmu is policy.enable_partial_hash_hits is enabled


@pytest.mark.parametrize("cached, key_end", [(28, 32), (32, 32), (28, 28), (20, 24)])
def test_layerwise_load_keeps_hashes_lazy(cached, key_end):
    hashes = MagicMock()
    hashes.__len__.return_value = 8
    hashes.__getitem__.side_effect = list(range(8)).__getitem__
    request = SimpleNamespace(
        block_hashes=hashes, load_spec=metadata.LoadSpec(16, cached, True, tail_key_boundaries=((0, key_end),))
    )
    values, count = load_hashes(request, 0, 16, 4, cached)
    assert len(values) == count == 2
    hashes.__getitem__.assert_not_called()
    assert values[-1] == key_end // 4 - 1
    hashes.__getitem__.assert_called_once_with(key_end // 4 - 1)
    assert values[:] == [3, key_end // 4 - 1]


@pytest.mark.parametrize("block_key", [False, True])
@pytest.mark.parametrize("last_id", [9, 0, -1, None])
def test_layerwise_pmu_load_beyond_short_mask(block_key, last_id):
    # Page 0 is local and page 1 is masked. The tail beyond the mask still needs a GET.
    ids = [[1, 0] if last_id is None else [1, 0, last_id]]
    request = metadata.ReqMeta(
        "short-mask",
        block_ids_by_group=ids,
        ids_source=ids,
        block_hashes=[BlockHash(bytes([i])) for i in range(10)],
        load_spec=metadata.LoadSpec(16, 36, True, tail_key_boundaries=((0, 40),)),
    )
    worker = Mock(
        kv_role="kv_producer",
        backend_name="mooncake" if block_key else "memcache",
        num_kv_cache_groups=1,
        cacheable_group_ids=[0],
        grouped_block_size=[16],
        hash_block_size=4,
        group_num_layers={0: 1},
        use_eagle=False,
        layerwise_pmu=True,
        layerwise_offload=False,
        block_key_hybrid=True,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(architectures=[])),
    )
    worker._compute_reachable_load_masks.return_value = ([True, False],)
    worker._make_layerwise_full_key.side_effect = lambda group, value: value

    def plan():
        if block_key:
            BlockKeyDataPlane(worker)._prepare_group_sessions([request])
            return [key for _, key, _, _ in worker._open_layerwise_get_sessions.call_args.args[0]]
        groups, _ = GvaDataPlane(worker)._plan_load_gvas_for_request(request)
        return groups[0].keys

    if last_id == 9:
        assert plan() == ["09"]
    else:
        with pytest.raises(RuntimeError, match="allocated destination"):
            plan()


@pytest.mark.parametrize("block_key", [False, True])
def test_layerwise_tail_lookup_restores_shorter_exact_state(block_key):
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.layerwise_offload = False
    scheduler.enable_partial_hash_hits = True
    scheduler.use_block_key_layerwise = block_key
    scheduler.use_layerwise_transfer = not block_key
    scheduler.kv_role = "kv_both"
    scheduler.hash_block_size = 4
    scheduler.grouped_block_size = [16, 16]
    scheduler.cache_coordinator = coordinator.AscendStoreCoordinator(
        groups(), 16, 4, [16, 16], ["default"] * 2, enable_partial_hash_hits=True, num_hash_lookahead_tokens=1
    )
    hashes = [BlockHash(bytes([i]) * 8) for i in range(1, 4)]
    request = SimpleNamespace(prompt_token_ids=list(range(13)), block_hashes=hashes)
    scheduler._make_layerwise_hit_check_keys = lambda group, value: [(group, value, rank) for rank in range(2)]
    keys = [value.hex() for value in hashes]
    present = {(group, keys[i], rank) for group, i in [(0, 2), (1, 1)] for rank in range(2)}
    scheduler.store_scheduler = SimpleNamespace(exists=lambda values: [int(key in present) for key in values])
    result = scheduler._lookup_external_hit_tokens(request, 0)
    assert result.hit_length == 8
    assert result.tail_key_boundaries == ((0, 12), (1, 8))
    request.load_spec = metadata.LoadSpec(0, 8, True, tail_key_boundaries=result.tail_key_boundaries)
    for group, expected in enumerate((hashes[2], hashes[1])):
        values, count = load_hashes(request, group, 16, 4, 8)
        assert count == 1 and list(values) == [expected]
    with pytest.raises(ValueError, match="Invalid layerwise tail key"):
        load_hashes(SimpleNamespace(block_hashes=hashes[:2], load_spec=request.load_spec), 0, 16, 4, 8)
    present.remove((1, keys[1], 1))
    assert scheduler._lookup_external_hit_tokens(request, 0).hit_length == 0


@pytest.mark.parametrize("state", ["cold", "warm", "shorter", "missing_rank", "local", "retained"])
def test_layerwise_lookup_probes_only_needed_keys(state):
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.enable_partial_hash_hits = True
    scheduler.layerwise_offload = False
    scheduler.kv_role = "kv_producer"
    scheduler.hash_block_size = 4
    scheduler.cache_coordinator = coordinator.AscendStoreCoordinator(
        groups(), 16, 4, [16, 16], ["default"] * 2, enable_partial_hash_hits=True, num_hash_lookahead_tokens=2
    )
    # 71 tokens leave a reusable boundary at 68. The local prefix covers the first page.
    hashes = [BlockHash(bytes([end])) for end in range(4, 73, 4)]
    request = SimpleNamespace(prompt_token_ids=list(range(71)), block_hashes=hashes)
    scheduler._make_layerwise_hit_check_keys = lambda g, h: [(g, int(h, 16), rank) for rank in range(2)]
    available = {(0, 32), (0, 44), (1, 40)}
    if state in ("warm", "missing_rank"):
        available.update([(0, 48), (0, 64), (0, 68), (1, 68)])
    if state == "retained":
        request.kv_transfer_params = {"do_remote_decode": True, "retained_window_start": 44}
    if state == "cold":
        available.clear()
    batches = []

    def exists(keys):
        batches.append(keys)
        return [
            int((g, end) in available and not (state == "missing_rank" and (g, end, r) == (1, 68, 1)))
            for g, end, r in keys
        ]

    scheduler.store_scheduler = SimpleNamespace(exists=exists)
    local = 68 if state == "local" else 16
    result = scheduler._lookup_external_hit_tokens(request, local)
    if state == "local":
        assert result.hit_length == local and not batches
        return
    queried = [key for batch in batches for key in batch]
    assert len(queried) == len(set(queried))
    assert all(local < end <= 68 for _, end, _ in queried)
    if state == "retained":
        assert result.hit_length == 40
        assert all(end <= 44 for _, end, _ in queried)
        assert scheduler._lookup_external_hit_tokens(request, 44) is None
    elif state in ("cold", "warm"):
        assert result.hit_length == (68 if state == "warm" else local)
        assert len(batches) == 1
        assert len(queried) == 16  # Eight candidates across two ranks.
    else:
        assert result.hit_length == 40
        assert result.tail_key_boundaries == ((0, 44), (1, 40))
        assert len(batches) == 2
        if state == "shorter":
            # A missing page at 48 rules out later checkpoints.
            assert all(end <= 48 for _, end, _ in batches[1])


def test_pmu_scheduler_lease_resolves_addresses_after_pinning():
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.use_layerwise = scheduler.enable_partial_hash_hits = True
    scheduler._scheduler_read_leases = {}
    scheduler._read_lease_ids = iter([42])
    scheduler._read_lease_worker_count = 1
    scheduler._scheduler_read_keys = Mock(return_value=["live", "gone", "empty"])
    store = scheduler.store_scheduler = Mock()
    store.batch_add_lease.return_value = [0, -3102, 0]
    store.batch_get_key_info.return_value = [SimpleNamespace(size=lambda: 64, gva_list=lambda: [202]), None]
    lease = scheduler._prepare_scheduler_read_lease(metadata.AscendConnectorMetadata(set()))
    assert lease.key_gva_map == {"live": 202}
    store.batch_get_key_info.assert_called_once_with(["live", "empty"])
    store.batch_remove_lease.assert_called_once_with(["empty"])
    assert scheduler._scheduler_read_leases[42][0] == ["live"]


@pytest.mark.parametrize("backend", ["memcache", "mooncake"])
@pytest.mark.parametrize("failure", ["missing", "remote", "exception"])
def test_pmu_key_lost_after_lookup(backend, failure):
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_layerwise = worker.enable_partial_hash_hits = True
    worker.load_async = False
    worker.use_layerwise_transfer = True
    worker.layerwise_offload = worker.use_eagle = False
    worker.tp_size = 2 if failure == "remote" else 1
    worker.num_kv_cache_groups = 2
    worker.grouped_block_size = [16, 16]
    worker.hash_block_size = 4
    worker.cacheable_group_ids = [0, 1]
    worker.kv_role = "kv_producer"
    worker.backend_name = backend
    worker.m_store = Mock()
    worker._invalid_block_ids_lock = threading.Lock()
    worker._invalid_block_ids = set()
    worker._failed_requests = set()
    worker.pmu_blocked_saves = set()
    worker._release_layerwise_requests_for_retry = Mock()
    worker._save_disabled = threading.Event()
    worker._layer_load_aborted = threading.Event()
    worker.kv_recv_thread = worker.kv_send_thread = None
    worker._make_layerwise_full_key = lambda group, value: f"{group}-{value}"
    worker._step_load_keys = set()
    worker._uses_scheduler_lease = False
    worker._scheduler_gva_read_lease = None
    worker.block_key_hybrid = True
    worker.group_num_layers = {0: 1, 1: 1}
    worker._compute_reachable_load_masks = Mock(return_value=None)
    worker._layerwise_session_tracker = Mock()
    worker._release_failed_layerwise_get_attempts = Mock()
    worker._put_started_keys_lock = threading.Lock()
    worker._put_started_keys = {"prior"}
    worker._queue_layerwise_revoke_keys = Mock()
    worker._is_layerwise_save_owner = Mock(return_value=True)
    worker._filter_pool_existing_keys = lambda keys: keys
    worker._start_layerwise_put_keys = Mock(return_value=[0])
    worker.group_block_len = {0: [64], 1: [64]}
    worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(architectures=[]))
    requests = [
        metadata.ReqMeta(
            name,
            can_save=True,
            block_ids_by_group=[[i], [i]],
            ids_source=[[i], [i]],
            block_hashes=[BlockHash(bytes([i])), BlockHash(bytes([i + 10]))],
            load_spec=metadata.LoadSpec(0, 4, True, tail_key_boundaries=((0, 4), (1, 4))),
        )
        for i, name in enumerate(("lost", "ok"), 1)
    ]

    def statuses(keys, *args):
        return [-3102 if key == "1-01" and failure == "missing" else 0 for key in keys]

    worker.m_store.batch_get_start.side_effect = RuntimeError("GET failed") if failure == "exception" else statuses
    if backend == "memcache":
        # Never reuse the expired address, including when a fresh lease succeeds.
        worker._scheduler_gva_read_lease = metadata.SchedulerGvaReadLease(1, {"1-01": 404, "1-02": 405}, 0)
        if failure == "exception":
            worker.m_store.batch_get_key_info.side_effect = RuntimeError("lookup failed")
    worker.m_store.batch_add_lease.side_effect = statuses
    if failure != "exception":
        worker.m_store.batch_get_key_info.side_effect = lambda keys: [
            None if status else SimpleNamespace(size=lambda: 64, gva_list=lambda: [123]) for status in statuses(keys)
        ]
    plane = GvaDataPlane(worker) if backend == "memcache" else BlockKeyDataPlane(worker)
    # A detached checkpoint starts its PUT before Mooncake discovers the missing GET.
    requests[0].boundary_puts = [metadata.BoundaryPut(1, 42, 8)]
    requests = prepare_pmu_requests(requests, 2, 4)

    def remote_miss(flags, **kwargs):
        flags[0] = 1

    with (
        patch.object(torch.distributed, "all_reduce", side_effect=remote_miss) as reduce,
        patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.get_tp_group"),
    ):
        views = plane.prepare_sessions(requests)
        assert reduce.call_count == (failure == "remote")
    worker._check_hybrid_load_errors()
    connector = object.__new__(AscendStoreConnector)
    connector.connector_worker = worker
    connector.use_layerwise = True
    connector.get_finished = Mock(return_value=(set(), set()))
    result = connector.get_transfer_results(set())
    expected = {"lost", "ok"} if failure == "exception" else {"lost"}
    assert result.failed_sync_recving == expected
    assert not requests[0].load_spec.can_load
    if failure != "exception":
        assert requests[1].load_spec.can_load
        if backend == "memcache":
            assert requests[1].transfer.load_block_gvas_by_group_np[1].tolist() == [123]
            assert not worker._uses_scheduler_lease
        else:
            assert all(
                not group[0].transfer.load_block_keys and group[1].transfer.load_block_keys for group in views.values()
            )
    assert not result.failed_recving and not connector.get_block_ids_with_load_errors()
    assert not connector.get_transfer_results(set()).failed_sync_recving
    if backend == "mooncake":
        worker._queue_layerwise_revoke_keys.assert_called_once_with(["1-0b"])
        worker._release_layerwise_requests_for_retry.assert_called_once_with(expected)
    else:
        assert not any(r.can_save for r in requests)
    assert all(not r.can_save for group in views.values() for r in group)
    assert worker._save_disabled.is_set()
    assert worker.pmu_blocked_saves == expected


@pytest.mark.parametrize("pool_first", [True, False])
def test_pmu_failure_blocks_pd_send_until_preemption(pool_first):
    multi = object.__new__(AscendMultiConnector)
    multi._range_load = False
    pool, push = Mock(), Mock()
    worker = pool.connector_worker = object.__new__(LayerwiseKVPoolWorker)
    worker.use_layerwise = worker.enable_partial_hash_hits = True
    worker.use_block_key_layerwise = worker.use_kvpp = worker.layerwise_offload = False
    worker.wait_for_previous_save = Mock()
    worker._compute_reachable_store_masks = Mock(return_value=None)
    worker._save_disabled = threading.Event()
    worker.kv_recv_thread = None
    worker.pmu_blocked_saves = set()
    pool.bind_connector_metadata.side_effect = worker.prepare_layerwise_step
    push.connector_worker = None
    multi._connectors = [pool, push] if pool_first else [push, pool]
    for step in ("missing", "inflight", "retry"):
        worker.process_layer_data = Mock(
            side_effect=((lambda *args, **kwargs: worker.pmu_blocked_saves.add("lost")) if step == "missing" else None)
        )
        store = metadata.AscendConnectorMetadata({"lost"} if step == "retry" else set())
        store.add_request(metadata.ReqMeta("lost", can_save=True))
        pd = SimpleNamespace(push_send_requests={"lost": 1, "ok": 2})
        multi.bind_connector_metadata(MultiKVConnectorMetadata((store, pd) if pool_first else (pd, store)))
        assert store.requests[0].can_save == (step != "inflight")
        assert pd.push_send_requests == ({"ok": 2} if step != "retry" else {"lost": 1, "ok": 2})


def test_layerwise_boundary_sources_preserve_live_table_and_hashes():
    hashes = [BlockHash(bytes([i])) for i in range(8)]
    req = metadata.ReqMeta(
        "mixed",
        can_save=True,
        save_end_token=16,
        block_ids_by_group=[[10, 13], [0, 20]],
        block_hashes=hashes,
        load_spec=metadata.LoadSpec(0, 16, True),
        boundary_puts=[
            metadata.BoundaryPut(0, 13, 24),
            metadata.BoundaryPut(1, 25, 24),
            metadata.BoundaryPut(1, 25, 24),
            metadata.BoundaryPut(1, 26, 32),
        ],
    )
    live, save = prepare_pmu_requests([req], 2, 4)
    assert live is req and live.block_ids_by_group == [[10, 13], [0, 20]]
    assert save.load_spec is None and save.block_ids_by_group == [[13], [25, 26]]
    assert save.block_hashes is hashes
    assert save_hashes(save, 0, 16, 4) == ([hashes[5]], 1)
    assert save_hashes(save, 1, 32, 4) == ([hashes[5], hashes[7]], 2)


@pytest.mark.parametrize("block_key", [False, True])
@pytest.mark.parametrize("is_save", [True, False])
def test_layerwise_pmu_transfer_bounds_and_exact_sources(block_key, is_save):
    hashes = [BlockHash(bytes([i])) for i in range(1, 4)]
    request = metadata.ReqMeta(
        "tail",
        block_hashes=hashes,
        block_ids_by_group=[[2], [3]],
        ids_source=[[2], [3]],
        boundary_puts=[metadata.BoundaryPut(0, 2, 12), metadata.BoundaryPut(1, 9, 8)],
    )
    if is_save:
        request.can_save = True
        (request,) = prepare_pmu_requests([request], 2, 4)
    else:
        request.load_spec = metadata.LoadSpec(0, 8, True, tail_key_boundaries=((0, 12), (1, 8)))
    transfer = request.transfer
    transfer.load_block_keys = transfer.save_block_keys = ["key"]
    transfer.block_gvas_by_group_np = transfer.load_block_gvas_by_group_np = [np.array([100]), np.array([200])]
    db = metadata.ChunkedTokenDatabase([], [16, 16], None, hash_block_size=4)
    db.cache_coordinator = SimpleNamespace(
        enable_partial_hash_hits=True, mamba_group_ids={1}, group_effective_block_sizes=[16, 16]
    )
    db.set_group_buffers({0: [1000, 2000], 1: [3000]}, {0: [64, 32], 1: [128]})
    for group in range(2):
        builder = LayerBatchBuilder(db, 128, 1, group)
        task = LayerTransferTask(0, [LayerBlockRange(request, 0, 1)], group_id=group, use_key_major_ranges=block_key)
        plan = builder.build(task, is_save=is_save)
        sizes = plan.all_sizes[0] if block_key else plan.size_array.tolist()
        addresses = plan.all_buffers[0] if block_key else plan.addr_array.tolist()
        if group == 0:
            assert sizes == ([48, 24] if is_save else [32, 16])
            assert addresses == [1128, 2064]
            assert (plan.all_offsets[0] if block_key else plan.gvas_array.tolist()) == (
                [0, 64] if block_key else [100, 164]
            )
        else:
            assert sizes == [128]
            assert addresses == [3000 + (9 if is_save else 3) * 128]


@pytest.mark.parametrize("block_key", [False, True])
def test_layerwise_tail_rows_follow_filtered_transfer_offsets(block_key):
    request = metadata.ReqMeta(
        "offset",
        ids_source=[[1, 2, 3, 4]],
        block_ids_by_group=[[1, 2, 3, 4]],
        load_spec=metadata.LoadSpec(16, 56, True, tail_key_boundaries=((0, 64),)),
    )
    request.transfer.load_key_block_offset = request.transfer.load_gva_block_offset = 1
    request.transfer.load_block_keys = [None, "full", "tail"]
    request.transfer.load_block_gvas_by_group_np = [np.array([0, 200, 300])]
    db = metadata.ChunkedTokenDatabase([], [16], None, hash_block_size=4)
    db.cache_coordinator = SimpleNamespace(
        enable_partial_hash_hits=True, mamba_group_ids=set(), group_effective_block_sizes=[16]
    )
    db.set_group_buffers({0: [1000]}, {0: [64]})
    builder = LayerBatchBuilder(db, 64, 1)
    ranges = [LayerBlockRange(request, 1, 4)]
    if not block_key:
        ranges.append(LayerBlockRange(request, 3, 4))
    task = LayerTransferTask(0, ranges, group_id=0, use_key_major_ranges=block_key)
    shared = builder.build_shared(task, is_save=False)
    assert shared.block_ids_arr.tolist() == [3, 4]
    assert shared.tail_rows == {1: 8}


@pytest.mark.parametrize("block_key", [False, True])
@pytest.mark.parametrize("tokens", [4, 12])
def test_layerwise_hnd_tail_preserves_kernel_gaps(block_key, tokens):
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.enable_partial_hash_hits = worker.use_layerwise = True
    worker.kv_cache_config = SimpleNamespace(kv_cache_layout="LBHNC")
    worker.group_uses_align_state = [False]
    worker.cacheable_group_ids = [0]
    worker.grouped_block_size = [16]
    worker.num_blocks = 4
    worker._get_host_num_blocks = lambda _: None
    worker._extract_physical_layer_index = lambda _: 0
    worker._global_to_local_layer = {}
    for attr in (
        "group_kv_caches_base_addr",
        "group_block_len",
        "group_block_stride",
        "group_layer_cache_entry_offsets",
        "group_cache_entry_segments",
        "group_num_layers",
    ):
        setattr(worker, attr, {})
    # Two 8-token kernel pages with two heads, plus four bytes of padding per page.
    cache = torch.empty_strided((8, 2, 8, 1), (20, 8, 1, 1), dtype=torch.uint8)
    worker.kv_caches = {"attn": (cache,)}
    worker._infer_cache_group_metadata(0, ["attn"])
    db = metadata.ChunkedTokenDatabase([], [16], None, hash_block_size=4)
    db.cache_coordinator = SimpleNamespace(enable_partial_hash_hits=True, mamba_group_ids=set())
    db.set_group_buffers(
        worker.group_kv_caches_base_addr,
        worker.group_block_len,
        worker.group_block_stride,
        group_cache_entry_segments=worker.group_cache_entry_segments,
    )
    req = metadata.ReqMeta(
        "tail",
        can_save=True,
        block_hashes=[bytes([i]) for i in range(3)],
        boundary_puts=[metadata.BoundaryPut(0, 2, tokens)],
    )
    (view,) = prepare_pmu_requests([req], 1, 4)
    view.transfer.save_block_keys = ["key"]
    view.transfer.block_gvas_by_group_np = [np.array([100])]
    task = LayerTransferTask(0, [LayerBlockRange(view, 0, 1)], group_id=0, use_key_major_ranges=block_key)
    plan = LayerBatchBuilder(db, 32, 1, 0).build(task, is_save=True)
    sizes = [4, 4] if tokens == 4 else [8, 8, 4, 4]
    offsets = [80, 88, 100, 108]
    if block_key:
        assert plan.all_sizes[0] == (sizes + [0, 0] if tokens == 4 else sizes)
        assert [a - cache.data_ptr() for a in plan.all_buffers[0]] == offsets
    else:
        addresses, bulk_sizes, _ = db.prepare_value(0, tokens, [2])
        assert plan.size_array.tolist() == bulk_sizes == sizes
        assert plan.addr_array.tolist() == addresses
        assert [a - cache.data_ptr() for a in addresses] == offsets[: len(sizes)]


@pytest.mark.parametrize("eagle", [False, True])
def test_same_group_hits_as_upstream(eagle):
    upstream = importlib.import_module(CORE + ".coordinator")
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(32)]
    # Start with a shared prefix, then leave different holes in each group.
    exists = {(g, bytes(h)) for g in range(2) for i, h in enumerate(hashes) if i not in (12 + g, 21 + g)}
    cache_groups = groups()
    from vllm.v1.kv_cache_interface import KVCacheGroup

    cache_groups = [
        KVCacheGroup(group.kv_cache_specs, group.manager_config, group.block_size) for group in cache_groups
    ]
    lookahead_tokens = 4 if eagle else 0
    policy = {"num_hash_lookahead_tokens": lookahead_tokens}
    results = []
    for module, cls in [
        (coordinator, coordinator.AscendStoreCoordinator),
        (upstream, upstream.MooncakeStoreCoordinator),
    ]:
        geometry = (
            {"group_block_sizes": [16, 16], "group_cache_families": ["default", "default"]}
            if cls is coordinator.AscendStoreCoordinator
            else {}
        )
        coord = cls(cache_groups, 16, 4, enable_partial_hash_hits=True, **policy, **geometry)
        pool = module.ExternalCachedBlockPool(4, exists)
        # Both native coordinators pass the hash lookahead through the
        # block pool to the allocation managers.
        pool.num_hash_lookahead_tokens = lookahead_tokens
        results.append([coord.find_longest_cache_hit(hashes, end, pool)[1] for end in range(4, 129, 4)])
    assert results[0] == results[1]


def test_partial_full_hit_falls_back_to_recoverable_hbm_boundary():
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        enable_partial_hash_hits=True,
    )
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(7)]
    pool = coordinator.ExternalCachedBlockPool(4, {(g, bytes(hashes[-1])) for g in range(2)})

    # The first page is local. The store can only supply the checkpoint at 28.
    assert coord.find_partial_hit_tokens(hashes, 29, pool, hbm_hit_tokens=0) == 0
    assert coord.find_partial_hit_tokens(hashes, 29, pool, hbm_hit_tokens=16) == 28
    assert coord.find_partial_hit_tokens(hashes, 28, pool, hbm_hit_tokens=16) == 16


@pytest.mark.parametrize(("prompt_len", "expected_hit"), [(30, 28), (29, 16)])
@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_both"])
def test_partial_lookup_reserves_all_mtp_lookahead_tokens(prompt_len, expected_hit, kv_role):
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        use_eagle=True,
        enable_partial_hash_hits=True,
        num_hash_lookahead_tokens=2,
    )
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(7)]
    db = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, g) for g in range(2)], [16, 16], None, hash_block_size=4
    )
    store = ByteStore()
    for group in range(2):
        store.values[db._get_key_prefix(group) + metadata.block_hash_to_str(hashes[-1])] = b"checkpoint"
    worker = bare_worker(coord, db, store, kv_role)
    scheduler = object.__new__(KVPoolScheduler)
    scheduler._failed_external_load_req_ids = set()
    scheduler.enable_partial_hash_hits = True
    scheduler.num_hash_lookahead_tokens = 2
    scheduler.cacheable_group_ids = scheduler.kv_cache_group_ids = [0, 1]
    scheduler.original_block_size = [16, 16]
    scheduler.cache_transfer_granularity = 16
    scheduler._lookup_prefixes = None
    scheduler.client = Mock(closed=False, lookup=worker.lookup_scheduler)
    request = SimpleNamespace(request_id="replay", prompt_token_ids=list(range(prompt_len)), block_hashes=hashes)

    # The checkpoint at 28 can be reused once the prompt has both proof tokens.
    result = scheduler._lookup_external_hit_tokens(request, num_computed_tokens=16)
    assert result is not None and result.hit_length == expected_hit

    # Local lookup must recover the same length and tail keys without the client.
    scheduler.client = None
    scheduler.cache_coordinator = coord
    scheduler.kv_role = kv_role
    scheduler.store_scheduler = store
    scheduler._lookup_prefixes = {g: [db._get_key_prefix(g)] for g in coord.cacheable_group_ids}
    assert scheduler._lookup_external_hit_tokens(request, num_computed_tokens=16) == result


class ByteStore:
    requires_exists_before_put = True

    def __init__(self):
        self.values = {}

    def exists(self, keys):
        return [int(key in self.values) for key in keys]

    def put(self, keys, addresses, sizes, session_ids=None):
        for key, ptrs, lengths in zip(keys, addresses, sizes, strict=True):
            self.values[key] = b"".join(ctypes.string_at(p, n) for p, n in zip(ptrs, lengths, strict=True))
        return [True] * len(keys)


def bare_worker(coord, db, store, kv_role="kv_both"):
    worker = object.__new__(KVPoolWorker)
    worker.cache_coordinator, worker.token_database, worker.m_store = coord, db, store
    worker.num_kv_cache_groups, worker.hash_block_size = 2, 4
    worker.max_model_len = 32
    worker.kv_role = kv_role
    worker._expand_lookup_key_variants = lambda key, group, all_ranks: [key]
    return worker


@pytest.mark.parametrize(("prompt_len", "local", "expected_hit"), [(29, 0, 28), (29, 16, 28), (17, 16, 16)])
def test_partial_lookup_queries_only_nonlocal_hashes(prompt_len, local, expected_hit):
    coord = coordinator.AscendStoreCoordinator(
        groups(), 16, 4, group_block_sizes=[16, 16], group_cache_families=["default"] * 2, enable_partial_hash_hits=True
    )
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(prompt_len // 4)]
    db = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, g) for g in range(2)], [16, 16], None, hash_block_size=4
    )
    store = ByteStore()
    # The first page can be absent from the store when it is already local.
    for group in range(2):
        for end in [16, 28] if not local else [28]:
            if end <= prompt_len:
                store.values[db._get_key_prefix(group) + metadata.block_hash_to_str(hashes[end // 4 - 1])] = b"kv"
    worker = bare_worker(coord, db, store)
    with patch.object(store, "exists", wraps=store.exists) as exists:
        result = worker._lookup_with_coordinator(prompt_len, hashes, [0, 1], True, hbm_hit_tokens=local)

    assert result is not None and result.hit_length == expected_hit
    assert result.tail_key_boundaries == (((0, 28), (1, 28)) if expected_hit > local else ())
    expected_keys = [
        db._get_key_prefix(group) + metadata.block_hash_to_str(value)
        for group in range(2)
        for value in hashes[local // 4 :]
    ]
    if expected_keys:
        exists.assert_called_once_with(expected_keys)
    else:
        exists.assert_not_called()


@pytest.mark.parametrize("store_job_id", [None, 99])
def test_boundary_save_lookup_and_physical_page_replay(store_job_id):
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        enable_partial_hash_hits=True,
    )
    rng = torch.Generator().manual_seed(42)
    sources = [torch.randn(4, 16, 1, generator=rng), torch.randn(4, 2, generator=rng)]
    db = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, g) for g in range(2)], [16, 16], None, hash_block_size=4
    )
    db.cache_coordinator = coord
    db.set_group_buffers(
        {g: [source.data_ptr()] for g, source in enumerate(sources)},
        {g: [source[0].numel() * 4] for g, source in enumerate(sources)},
        {g: [source.stride(0) * 4] for g, source in enumerate(sources)},
    )
    store = ByteStore()
    send = KVCacheStoreSendingThread(store, db, [16, 16], tp_rank=0)
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(5)]
    req = metadata.ReqMeta(
        "seed",
        token_len_chunk=0,
        can_save=True,
        block_hashes=hashes,
        kv_cache_group_ids=[],
        boundary_puts=[metadata.BoundaryPut(0, 1, 8), metadata.BoundaryPut(1, 3, 8)],
        store_job_id=store_job_id,
    )
    tracker = InFlightSaveBlockTracker(1)
    pool = SimpleNamespace(blocks=list(range(4)), touch=Mock(), free_blocks=Mock())
    tracker.retain(req, pool)
    assert req.store_job_id == store_job_id
    req.current_event = Mock()
    send.add_save_batch([req])
    assert req.store_job_id is not None and req.store_job_id != req.event_id
    send._handle_request(send.request_queue.get())
    req.current_event.synchronize.assert_called_once()
    completed = send.get_completed_events()
    assert completed == {req.event_id: 1}
    tracker.complete(completed, pool)
    pool.free_blocks.assert_called_once_with([3, 1])
    assert not tracker.has_pending_work()
    result = bare_worker(coord, db, store)._lookup_with_coordinator(13, hashes, [0, 1], True)
    assert result.hit_length == 8
    assert result.tail_key_boundaries == ((0, 8), (1, 8))
    # The worker's token-count API remains an int, even in hash mode.
    assert bare_worker(coord, db, store).lookup(13, hashes, [0, 1]) == 8
    # Attention is a whole physical page, and Mamba is an entire checkpoint,
    # even though the recoverable hash boundary is inside that page.
    output = 0
    for group, source in enumerate(sources):
        key = db._get_key_prefix(group) + metadata.block_hash_to_str(hashes[1])
        target = torch.full_like(source, -999)
        payload = store.values[key]
        ctypes.memmove(target.data_ptr(), payload, len(payload))
        torch.testing.assert_close(target[0], source[1 if group == 0 else 3])
        assert torch.all(target[1:] == -999)
        output += target[0].sum()
    torch.testing.assert_close(output, sources[0][1].sum() + sources[1][3].sum(), rtol=0, atol=0)


@pytest.mark.parametrize("tail_key_boundary, tail_hash_index", [(None, 4), (20, 4), (24, 5)])
def test_partial_chunks_do_not_fold_hashes_into_page_keys(tail_key_boundary, tail_hash_index):
    db = metadata.ChunkedTokenDatabase([metadata.KeyMetadata("model", 0, 0, 0, 0)], [16], None, hash_block_size=4)
    db.cache_coordinator = Mock(cacheable_group_ids=[0])
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(6)]
    with patch.object(metadata, "get_block_hashes", side_effect=AssertionError("unused page hash folding")):
        chunks = list(db._iter_token_chunks(20, hashes, tail_key_boundary=tail_key_boundary))
    assert chunks == [(0, 16, hashes[3], None), (16, 32, hashes[tail_hash_index], None)]


@pytest.mark.parametrize(
    "completed, mamba_tails, publish, release_puts, main_puts",
    [
        (40, [40], False, [], []),
        (75, [68], True, [(0, 17, 68), (0, 18, 72)], [(0, 17, 68)]),
        (75, [40, 68], True, [(0, 17, 68), (0, 18, 72)], [(0, 17, 68)]),
        (75, [68, 68], False, [(0, 17, 68), (0, 18, 72)], [(0, 17, 68)]),
        (68, [68], False, [], [(0, 17, 68)]),
        (75, [], True, [(0, 17, 68), (0, 18, 72)], [(0, 17, 68)]),
        (75, [], False, [], []),
    ],
)
def test_partial_tail_non_mamba_puts_follow_upstream_prompt_checkpoint(
    completed, mamba_tails, publish, release_puts, main_puts
):
    # Both pins checkpoint at token 68. The release needs attention KV through
    # token 72, while the main pin encodes lookahead proof in the hash.
    scheduler = object.__new__(KVPoolScheduler)
    scheduler.cache_coordinator = SimpleNamespace(
        mamba_group_ids=[1],
        hash_block_size=4,
        lcm_block_size=16,
        use_eagle=False,
        num_hash_lookahead_tokens=7,
        eagle_proof_margin_by_group={},
    )
    scheduler.grouped_block_size = [4, 16]
    scheduler.cacheable_group_ids = [0, 1]
    req_meta = metadata.ReqMeta(
        "tail",
        token_len_chunk=0,
        block_ids_by_group=[list(range(1, 20)), [50, 51, 52, 53, 54]],
        block_hashes=[bytes([i]) for i in range(18)],
        num_prompt_tokens=75,
        completed_token_len=completed,
        boundary_puts=[metadata.BoundaryPut(1, 60 + i, n) for i, n in enumerate(mamba_tails)],
        publish_partial_tail=publish,
    )
    assert scheduler._partial_tail_non_mamba_puts(req_meta) == main_puts


@pytest.mark.parametrize("blocks, expected", [([1, 2, 0], []), ([1, 2], []), ([1, 2, 3], [(0, 3, 44)])])
def test_partial_tail_non_mamba_puts_follow_upstream_eagle_drop(blocks, expected):
    # Like upstream, EAGLE block drop determines the checkpoint even when the
    # attention group itself has no EAGLE proof margin.
    scheduler = object.__new__(KVPoolScheduler)
    scheduler.cache_coordinator = SimpleNamespace(
        mamba_group_ids=[1],
        hash_block_size=4,
        lcm_block_size=16,
        use_eagle=False,
        num_hash_lookahead_tokens=5,
        eagle_proof_margin_by_group={},
    )
    scheduler.grouped_block_size = [16, 16]
    scheduler.cacheable_group_ids = [0, 1]
    req_meta = metadata.ReqMeta(
        "tail",
        token_len_chunk=0,
        block_ids_by_group=[blocks, [50]],
        block_hashes=[bytes([i]) for i in range(12)],
        num_prompt_tokens=49,
        completed_token_len=49,
        boundary_puts=[metadata.BoundaryPut(1, 50, 44)],
    )
    assert scheduler._partial_tail_non_mamba_puts(req_meta) == expected


@pytest.fixture
def finishing_tail():
    scheduler = object.__new__(KVPoolScheduler)
    scheduler.can_put = True
    scheduler.enable_partial_hash_hits = True
    scheduler.cache_coordinator = SimpleNamespace(
        mamba_group_ids=[1],
        hash_block_size=4,
        lcm_block_size=16,
        use_eagle=False,
        num_hash_lookahead_tokens=5,
        eagle_proof_margin_by_group={},
    )
    scheduler.grouped_block_size = [16, 16]
    scheduler.cacheable_group_ids = [0, 1]
    scheduler.num_mamba_speculative_blocks_by_group = {1: 1}
    scheduler._request_trackers = {"tail": SimpleNamespace(prefill_end_tokens=65, num_prompt_tokens=65)}
    scheduler._finished_partial_tail_metas = {}
    scheduler._in_flight_save_blocks = InFlightSaveBlockTracker(2)
    scheduler._block_pool = SimpleNamespace(blocks=list(range(100)), touch=Mock(), free_blocks=Mock())
    request = SimpleNamespace(
        request_id="tail",
        num_prompt_tokens=49,
        num_computed_tokens=65,
        block_hashes=[bytes([i]) for i in range(16)],
    )
    return scheduler, request


@pytest.mark.parametrize("partial_hits", [False, True])
def test_finished_partial_tail_pins_exact_sources_through_next_step(finishing_tail, partial_hits):
    scheduler, request = finishing_tail
    scheduler.enable_partial_hash_hits = partial_hits
    tables = ([1, 2, 3, 4], [50])
    # Duplicate entries must not take duplicate source references.
    assert scheduler.register_finished_partial_tail(request, tables, [(1, 50, 44), (1, 50, 44)]) is False
    req_meta = scheduler._finished_partial_tail_metas["tail"]
    assert req_meta.num_prompt_tokens == 49
    assert req_meta.token_len_chunk == 0 and req_meta.can_save
    assert req_meta.boundary_puts == [(0, 3, 44), (1, 50, 44), (1, 50, 44)]
    scheduler._block_pool.touch.assert_called_once_with([3, 50])
    # Core may now clear the request's containers. The queued save has its own
    # snapshots and references and requires no current block table next step.
    tables[0].clear()
    request.block_hashes.clear()
    scheduler._request_trackers.clear()
    assert req_meta.block_ids_by_group == [[1, 2, 3, 4], [50]]
    assert len(req_meta.block_hashes) == 16
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())
    state = SimpleNamespace(boundary_state_offloads={}, get_block_ids=Mock(side_effect=AssertionError("finished")))
    if state.boundary_state_offloads:
        scheduler._handle_boundary_state_offloads(state.boundary_state_offloads, meta)
    scheduler._apply_current_save_block_ids(meta, SimpleNamespace(kv_connector_block_state=state))
    for finished_meta in scheduler._finished_partial_tail_metas.values():
        meta.add_request(finished_meta)
    scheduler._finished_partial_tail_metas.clear()
    assert meta.requests == [req_meta]
    assert not scheduler._finished_partial_tail_metas
    scheduler.retain_blocks_for_save(req_meta)
    scheduler._block_pool.touch.assert_called_once_with([3, 50])
    tracker = scheduler._in_flight_save_blocks
    tracker.complete({req_meta.event_id: 1}, scheduler._block_pool)
    scheduler._block_pool.free_blocks.assert_not_called()
    tracker.complete({req_meta.event_id: 1}, scheduler._block_pool)
    scheduler._block_pool.free_blocks.assert_called_once_with([50, 3])
    assert not tracker.has_pending_work()


@pytest.mark.parametrize("offloads", [[], [(1, 50, 68)], [(0, 3, 44)], [(1, 0, 44)]])
def test_finished_partial_tail_rejects_unusable_handoff(finishing_tail, offloads):
    scheduler, request = finishing_tail
    assert scheduler.register_finished_partial_tail(request, ([1, 2, 3], [50]), offloads) is False
    assert not scheduler._finished_partial_tail_metas
    scheduler._block_pool.touch.assert_not_called()


def test_current_save_tables_are_refreshed_without_mamba_offloads():
    scheduler = object.__new__(KVPoolScheduler)
    req_meta = metadata.ReqMeta(req_id="dense", token_len_chunk=16, can_save=True)
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())
    meta.add_request(req_meta)
    state = SimpleNamespace(get_block_ids=Mock(return_value=([7], [8])))
    scheduler._apply_current_save_block_ids(meta, SimpleNamespace(kv_connector_block_state=state))
    assert req_meta.block_ids_by_group == [[7], [8]]
    state.get_block_ids.assert_called_once_with("dense")


def test_no_save_jobs_need_no_current_block_state():
    scheduler = object.__new__(KVPoolScheduler)
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())
    scheduler._apply_current_save_block_ids(meta, SimpleNamespace(kv_connector_block_state=None))


def test_finished_partial_tail_requires_common_boundary(finishing_tail):
    scheduler, request = finishing_tail
    with pytest.raises(ValueError, match="must share a boundary"):
        scheduler.register_finished_partial_tail(request, ([1, 2, 3], [50]), [(1, 50, 44), (1, 51, 40)])
    scheduler._block_pool.touch.assert_not_called()


@pytest.mark.parametrize("partial_hits", [False, True])
def test_core_boundary_offload_is_not_positional_recurrent_table(partial_hits):
    scheduler = object.__new__(KVPoolScheduler)
    scheduler.enable_partial_hash_hits = partial_hits
    scheduler.cache_coordinator = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        enable_partial_hash_hits=partial_hits,
    )
    scheduler.can_put = True
    scheduler._request_trackers = {"r": SimpleNamespace(prefill_end_tokens=12, num_prompt_tokens=12, token_len=12)}
    scheduler._unfinished_requests = {"r": (SimpleNamespace(block_hashes=[b"a", b"b", b"c"]), None)}
    scheduler._finished_partial_tail_metas = {}
    scheduler._partial_tail_non_mamba_puts = lambda req: []
    tables = {"r": ([1], [2])}
    state = KVConnectorBlockState(
        req_ids={"r"}, resolve_block_ids=tables.__getitem__, boundary_state_offloads={"r": [(1, 9, 8)]}
    )
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())
    if state.boundary_state_offloads:
        scheduler._handle_boundary_state_offloads(state.boundary_state_offloads, meta)
    scheduler._apply_current_save_block_ids(meta, SimpleNamespace(kv_connector_block_state=state))
    for finished_meta in scheduler._finished_partial_tail_metas.values():
        meta.add_request(finished_meta)
    scheduler._finished_partial_tail_metas.clear()
    assert meta.requests[0].boundary_puts == [(1, 9, 8)]
    assert meta.requests[0].block_ids_by_group == [[1], [2]]
    tracker = InFlightSaveBlockTracker(1)
    pool = SimpleNamespace(blocks=list(range(20)), touch=Mock(), free_blocks=Mock())
    tracker.retain(meta.requests[0], pool)
    pool.touch.assert_called_once_with([9])


def test_failed_save_acknowledges_without_advancing_saved_offset():
    db = Mock(cache_coordinator=None, group_block_len={0: [64]})
    send = KVCacheStoreSendingThread(Mock(), db, [16], tp_rank=0)
    req = metadata.ReqMeta("failed", token_len_chunk=16, can_save=True, event_id=3)
    send._handle_stored_request = Mock(return_value=False)
    send.add_save_batch([req])
    send._handle_request(send.request_queue.get())
    assert send.get_completed_events() == {3: 1}
    assert send.get_saved_offset("failed") == 0


@pytest.mark.parametrize("partial_hits", [False, True])
def test_aligned_boundary_put_uses_exact_state_without_positional_mamba_save(partial_hits):
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        enable_partial_hash_hits=partial_hits,
    )
    sources = [
        torch.arange(64, dtype=torch.float32).reshape(4, 16, 1),
        torch.arange(8, dtype=torch.float32).reshape(4, 2),
    ]
    db = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, g) for g in range(2)],
        [16, 16],
        None,
        hash_block_size=4,
    )
    db.cache_coordinator = coord
    db.set_group_buffers(
        {g: [source.data_ptr()] for g, source in enumerate(sources)},
        {g: [source[0].numel() * 4] for g, source in enumerate(sources)},
        {g: [source.stride(0) * 4] for g, source in enumerate(sources)},
    )
    store = ByteStore()
    send = KVCacheStoreSendingThread(store, db, [16, 16], tp_rank=0)
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(4)]
    req = metadata.ReqMeta(
        "aligned",
        token_len_chunk=16,
        can_save=True,
        block_hashes=hashes,
        block_ids_by_group=[[1], [2]],
        kv_cache_group_ids=[0, 1],
        num_prompt_tokens=16,
        boundary_puts=[metadata.BoundaryPut(1, 3, 16)],
    )
    assert send._handle_stored_request(req) is True
    state_key = db._get_key_prefix(1) + hashes[-1].hex()
    assert store.values[state_key] == sources[1][3].numpy().tobytes()
    # Whole-block mode retains positional saves for requests without a boundary
    # handoff. This request's explicit handoff still selected block 3 above.
    assert coord.store_mask(16, 16)[1] == [not partial_hits]


@pytest.mark.parametrize(
    "requires_exists, exists, expected_keys",
    [
        (True, [1, 0], ["g1-0202020202020202"]),
        (True, [1, 1], []),
        (False, [], ["g0-0101010101010101", "g1-0202020202020202"]),
    ],
)
def test_boundary_put_reuses_backend_exists_policy_and_deduplicates(requires_exists, exists, expected_keys):
    send = object.__new__(KVCacheStoreSendingThread)
    send.token_database = SimpleNamespace(hash_block_size=4, _get_key_prefix=lambda group: f"g{group}-")
    send.m_store = SimpleNamespace(
        requires_exists_before_put=requires_exists,
        exists=Mock(return_value=exists),
        put=Mock(return_value=True),
    )
    send._get_block_size = Mock(return_value=16)
    send._prepare_value = Mock(side_effect=lambda *args, block_id, **kwargs: ([block_id * 100], [16], block_id))
    req = metadata.ReqMeta(
        "boundary",
        block_hashes=[BlockHash(bytes([1]) * 8), BlockHash(bytes([2]) * 8)],
        boundary_puts=[metadata.BoundaryPut(0, 1, 4), metadata.BoundaryPut(1, 2, 8), metadata.BoundaryPut(0, 1, 4)],
    )
    assert send._store_boundary_puts(req) is True
    if expected_keys:
        actual_keys, addrs, sizes, session_ids = send.m_store.put.call_args.args
        assert actual_keys == expected_keys
        assert addrs == ([[200]] if requires_exists else [[100], [200]])
        assert sizes == [[16]] * len(expected_keys)
        # No session id on this meta: affinity falls back to the request id.
        assert session_ids == ["boundary"] * len(expected_keys)
    else:
        send.m_store.put.assert_not_called()
    if not requires_exists:
        send.m_store.exists.assert_not_called()


def test_boundary_put_keeps_session_affinity():
    send = object.__new__(KVCacheStoreSendingThread)
    send.token_database = SimpleNamespace(hash_block_size=4, _get_key_prefix=lambda group: f"g{group}-")
    send.m_store = SimpleNamespace(requires_exists_before_put=False, put=Mock(return_value=True))
    send._get_block_size = Mock(return_value=16)
    send._prepare_value = Mock(side_effect=lambda *args, block_id, **kwargs: ([block_id * 100], [16], block_id))
    req = metadata.ReqMeta(
        "turn-2",
        session_id="conversation-A",
        block_hashes=[BlockHash(bytes([1]) * 8), BlockHash(bytes([2]) * 8)],
        boundary_puts=[metadata.BoundaryPut(0, 1, 4), metadata.BoundaryPut(1, 2, 8)],
    )
    assert send._store_boundary_puts(req) is True
    _, _, _, session_ids = send.m_store.put.call_args.args
    assert session_ids == ["conversation-A", "conversation-A"]


@pytest.mark.parametrize("core_entries", [[], [(1, 7, 32)]])
def test_layerwise_aligned_chunk_only_saves_core_checkpoints(finishing_tail, core_entries):
    base, request = finishing_tail
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.__dict__.update(vars(base))
    scheduler._unfinished_requests = {"tail": (request, None)}
    scheduler.hash_block_size = 4
    req = metadata.ReqMeta(
        "tail",
        token_len_chunk=32,
        completed_token_len=32,
        can_save=True,
        num_prompt_tokens=49,
        block_hashes=request.block_hashes,
    )
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())
    meta.add_request(req)
    output = SimpleNamespace(
        kv_connector_block_state=SimpleNamespace(get_block_ids=lambda _: ([1, 2], [0, 5, 9])),
        scheduled_spec_decode_tokens={},
    )
    scheduler._handle_boundary_state_offloads({"tail": core_entries}, meta)
    scheduler._apply_current_save_block_ids(meta, output)
    scheduler.retain_blocks_for_save(req)
    # The live state in block 5 must never substitute for a missing checkpoint.
    assert req.block_ids_by_group[1] == [0, 5, 9]
    assert (req.boundary_puts or []) == core_entries
    if core_entries:
        scheduler._block_pool.touch.assert_called_once_with([7])
    else:
        scheduler._block_pool.touch.assert_not_called()


def test_layerwise_accepts_core_checkpoint_inside_a_page(finishing_tail):
    base, request = finishing_tail
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.__dict__.update(vars(base))
    scheduler._request_trackers["tail"] = SimpleNamespace(token_len=36, num_prompt_tokens=49, prefill_end_tokens=49)
    request.block_hashes = request.block_hashes[:11]
    scheduler._unfinished_requests = {"tail": (request, None)}
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())

    # Token 36 is inside a 16-token page and precedes the reusable prompt tail at 44.
    entries = [
        (1, 51, 36),
        (0, 3, 36),  # Non-Mamba group
        (1, 0, 36),  # Null block
        (1, -1, 36),  # Invalid source
        (1, 52, 0),  # Empty prefix
        (1, 53, 35),  # Unaligned
        (1, 54, 48),  # Missing hash
    ]
    scheduler._handle_boundary_state_offloads({"tail": entries}, meta)
    (job,) = meta.requests
    scheduler.retain_blocks_for_save(job)
    assert job.boundary_puts == [(1, 51, 36)]
    scheduler._block_pool.touch.assert_called_once_with([51])
    (save,) = prepare_pmu_requests(meta.requests, 2, 4)
    assert save.block_ids_by_group == [[], [51]]
    assert save_hashes(save, 1, 16, 4) == ([request.block_hashes[8]], 1)


def test_layerwise_skips_checkpoints_without_forward(finishing_tail):
    base, request = finishing_tail
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.__dict__.update(vars(base))
    scheduler.use_scheduler_lookup = False
    scheduler.use_block_key_layerwise = False
    scheduler.kv_role = "kv_producer"
    scheduler.hash_block_size = 4
    scheduler.num_hash_lookahead_tokens = 5
    tables = ([1, 2, 3, 4], [50])
    assert scheduler.register_finished_partial_tail(request, tables, [(1, 50, 44)]) is False
    assert not scheduler._finished_partial_tail_metas
    scheduler._newly_allocated_req_ids = set()
    scheduler._async_loading_req_ids = set()
    scheduler._unfinished_requests = {"tail": (request, tables)}
    scheduler._process_async_load_request = Mock(return_value=None)
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        num_scheduled_tokens={},
        kv_connector_block_state=SimpleNamespace(boundary_state_offloads={"tail": [(1, 50, 44)]}),
    )
    assert not scheduler.build_connector_meta(output).requests
    scheduler._block_pool.touch.assert_not_called()
    assert not scheduler.has_pending_push_work()


def test_layerwise_forward_save_separates_read_events(finishing_tail):
    base, request = finishing_tail
    scheduler = object.__new__(LayerwiseKVPoolScheduler)
    scheduler.__dict__.update(vars(base))
    scheduler.use_scheduler_lookup = False
    req = metadata.ReqMeta(
        "tail",
        can_save=True,
        token_len_chunk=49,
        num_prompt_tokens=49,
        completed_token_len=49,
        block_hashes=request.block_hashes,
        block_ids_by_group=[[1, 2, 3, 4], [50]],
        boundary_puts=[metadata.BoundaryPut(1, 50, 44)],
    )
    scheduler.retain_blocks_for_save(req)
    event = req.event_id
    assert scheduler.has_pending_push_work()
    completion = metadata.AscendStoreKVConnectorWorkerMetadata({event: 1}, {event: 1})
    assert completion.aggregate(completion).completed_save_events == {event: 2}
    output = SimpleNamespace(finished_recving=None, kv_connector_worker_meta=completion)
    scheduler.update_connector_output(output)
    scheduler._block_pool.free_blocks.assert_not_called()
    scheduler.update_connector_output(output)
    scheduler._block_pool.free_blocks.assert_called_once_with([50, 3])
    assert not scheduler.has_pending_push_work()
