# SPDX-License-Identifier: Apache-2.0
"""Hash hits reuse the existing coordinator, scheduler and byte IO paths."""

import ctypes
import importlib
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import WeakSet

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import BlockHash, get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import KVConnectorBlockState
from vllm.v1.request import Request

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import coordinator, metadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import LookupKeyClient, LookupKeyServer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_block_hashes import (
    PoolBlockHashes,
    partial_pool_lookahead,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.utils import vllm_version_is

try:
    importlib.import_module("vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.coordinator")
except ModuleNotFoundError:
    CORE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store"
else:
    CORE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store"


def groups():
    return [
        KVCacheGroupSpec(
            ["attention"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
        ),
        KVCacheGroupSpec(
            ["mamba"], LegacyMambaSpec(block_size=16, shapes=((2,),), dtypes=(torch.float32,), mamba_cache_mode="align")
        ),
    ]


@pytest.mark.parametrize("eagle", [False, True])
def test_same_group_hits_as_upstream(eagle):
    upstream = importlib.import_module(CORE + ".coordinator")
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(32)]
    # Start with a shared prefix, then leave different holes in each group.
    exists = {(g, bytes(h)) for g in range(2) for i, h in enumerate(hashes) if i not in (12 + g, 21 + g)}
    cache_groups = groups()
    if not vllm_version_is("0.34.0"):
        from vllm.v1.kv_cache_interface import KVCacheGroup

        cache_groups = [
            KVCacheGroup(group.kv_cache_specs, group.manager_config, group.block_size) for group in cache_groups
        ]
    lookahead_tokens = 4 if eagle else 0
    policy = {"use_eagle": eagle} if vllm_version_is("0.34.0") else {"num_hash_lookahead_tokens": lookahead_tokens}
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
        if not vllm_version_is("0.34.0"):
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
def test_partial_lookup_reserves_all_mtp_lookahead_tokens(prompt_len, expected_hit):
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
    worker = bare_worker(coord, db, store)
    scheduler = object.__new__(KVPoolScheduler)
    scheduler._failed_external_load_req_ids = set()
    scheduler.enable_partial_hash_hits = True
    scheduler.num_hash_lookahead_tokens = 2
    scheduler.cacheable_group_ids = scheduler.kv_cache_group_ids = [0, 1]
    scheduler.original_block_size = [16, 16]
    scheduler.cache_transfer_granularity = 16
    scheduler.client = Mock(closed=False, lookup=worker.lookup_scheduler)
    request = SimpleNamespace(request_id="replay", prompt_token_ids=list(range(prompt_len)), block_hashes=hashes)

    # The checkpoint at 28 can be reused once the prompt has both proof tokens.
    result = scheduler._lookup_external_hit_tokens(request, num_computed_tokens=16)
    assert result is not None and result.hit_length == expected_hit


class ByteStore:
    requires_exists_before_put = True

    def __init__(self):
        self.values = {}

    def exists(self, keys):
        return [int(key in self.values) for key in keys]

    def put(self, keys, addresses, sizes):
        for key, ptrs, lengths in zip(keys, addresses, sizes, strict=True):
            self.values[key] = b"".join(ctypes.string_at(p, n) for p, n in zip(ptrs, lengths, strict=True))
        return [True] * len(keys)


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Core main supplies its own lookahead hashes")
@pytest.mark.parametrize("lookahead", [1, 3])
@pytest.mark.parametrize("hbm", [0, 16])
def test_partial_hit_requires_the_drafters_input_tokens(monkeypatch, lookahead, hbm):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", b"fixed seed", raising=False)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
        speculative_config=SimpleNamespace(needs_eagle_block_drop=lambda: True),
        num_prefill_lookahead_tokens=lookahead,
        num_hash_lookahead_tokens=0,
    )
    pool_hashes = PoolBlockHashes(config, 4, partial_pool_lookahead(config, True))
    core_hasher = get_request_block_hasher(4, sha256)
    tokens = list(range(32))

    def request(ids):
        return Request("test", ids, SamplingParams(max_tokens=1), None, block_hasher=core_hasher)

    seed = request(tokens)
    hashes = pool_hashes(seed)
    assert hashes != seed.block_hashes[: len(hashes)]
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        [16, 16],
        ["default", "default"],
        True,
        enable_partial_hash_hits=True,
    )
    # One full page and one interior checkpoint. Both physical groups must
    # supply the exact-key data before the worker can recover the joint hit.
    store = coordinator.ExternalCachedBlockPool(4, {(g, hashes[i]) for g in range(2) for i in (3, 5)})
    for shared in range(24, 24 + lookahead + 1):
        sibling = request(tokens[:shared] + [99] * (len(tokens) - shared))
        assert sibling.block_hashes[5] == seed.block_hashes[5]
        expected = 24 if shared == 24 + lookahead else 16
        assert (
            coord.find_partial_hit_tokens(
                pool_hashes(sibling), len(tokens), store, hbm_hit_tokens=hbm, hash_lookahead=lookahead
            )
            == expected
        )
    assert coord.find_partial_hit_tokens(seed.block_hashes, len(tokens), store, hbm_hit_tokens=0) == 0
    # A plain local hit up to 16 does not establish the external draft KV
    # when the sibling changes inside that boundary's lookahead.
    fork = request(tokens[:16] + [99] * 16)
    assert (
        coord.find_partial_hit_tokens(pool_hashes(fork), 32, store, hbm_hit_tokens=hbm, hash_lookahead=lookahead) <= hbm
    )

    # An appended committed token completes exactly one more hash. Earlier
    # metadata retains the chain of Core hashes used for HBM and cache salts.
    growing = request(tokens[: 24 + lookahead - 1])
    before = pool_hashes(growing).copy()
    growing.append_output_token_ids(tokens[24 + lookahead - 1])
    assert pool_hashes(growing) == [*before, hashes[5]]
    assert growing.block_hashes[5] == seed.block_hashes[5]


def test_plain_hbm_writer_cannot_publish_an_exact_tail():
    class Owner:
        request_id = "req"
        block_hashes = [b"plain"]

    request = Owner()
    sched = object.__new__(KVPoolScheduler)
    sched._pool_hasher = Mock(lookahead=3, return_value=[b"exact"])
    sched._fresh_pool_writers = WeakSet()
    sched._async_pool_prefixes = {}
    sched._pending_pool_tails = {}
    sched._set_pool_writer(request, 0, None)
    assert sched._transfer_hashes(request) == ([b"exact"], 3)
    sched._set_pool_writer(request, 12, None)
    assert sched._transfer_hashes(request) == ([b"plain"], 0)
    load = metadata.LoadSpec(0, 12, can_load=True, pool_hash_lookahead=3)
    assert sched._transfer_hashes(request, load) == ([b"exact"], 3)
    sched._set_pool_writer(request, 12, load)
    assert sched._transfer_hashes(request) == ([b"exact"], 3)
    load.pool_hash_lookahead = 0
    sched._set_pool_writer(request, 12, load)
    assert sched._transfer_hashes(request) == ([b"plain"], 0)
    sched._async_pool_prefixes[request] = 12
    sched._set_pool_writer(request, 12, None)
    assert sched._transfer_hashes(request) == ([b"exact"], 3)
    sched._set_pool_writer(request, 12, None)
    assert sched._transfer_hashes(request) == ([b"plain"], 0)


def test_checkpoint_handoff_waits_for_completed_draft_input():
    sched = object.__new__(KVPoolScheduler)
    sched._pool_hasher = SimpleNamespace(lookahead=3)
    sched._pending_pool_tails = {}
    sched.cache_coordinator = SimpleNamespace(
        mamba_group_ids={1}, hash_block_size=4, lcm_block_size=16, eagle_proof_margin_by_group={}
    )
    sched.grouped_block_size = [16, 16]
    sched.cacheable_group_ids = [0, 1]
    req = metadata.ReqMeta(
        "r",
        completed_token_len=24,
        num_prompt_tokens=32,
        pool_hash_lookahead=3,
        boundary_puts=[metadata.BoundaryPut(1, 7, 24)],
        block_ids_by_group=[[1, 2], [3, 4]],
        block_hashes=[bytes([i]) for i in range(8)],
    )
    assert sched._partial_tail_non_mamba_puts(req) == []
    req.boundary_puts = []
    req.completed_token_len = 26
    assert sched._partial_tail_non_mamba_puts(req) == []
    req.completed_token_len = 27
    assert sched._partial_tail_non_mamba_puts(req) == [metadata.BoundaryPut(0, 2, 24)]
    assert sched._partial_tail_non_mamba_puts(req) == []


def test_known_prompt_hash_does_not_advance_the_normal_save_past_computed_kv():
    hashes = [bytes([i]) for i in range(8)]
    tracker = metadata.RequestTracker("r", 16, allocated_block_ids=[1, 2], num_prompt_tokens=16)
    meta = metadata.ReqMeta.from_request_tracker(
        tracker,
        16,
        block_hashes=hashes,
        hash_block_size=4,
        enable_partial_hash_hits=True,
        pool_hash_lookahead=3,
    )
    assert meta.can_save
    assert meta.save_end_token == tracker.num_saved_tokens == 0
    assert meta.block_hashes == hashes  # The independently handed-off Mamba state still has its key.


def test_exact_get_and_unproved_local_writer_keep_separate_keys():
    class Owner:
        request_id = "r"
        block_hashes = [b"plain"] * 4

    request = Owner()
    sched = object.__new__(KVPoolScheduler)
    sched._pool_hasher = Mock(lookahead=1, return_value=[b"exact"] * 4)
    sched._fresh_pool_writers = WeakSet()
    sched.cache_coordinator = SimpleNamespace(mamba_group_ids={1})
    sched.can_put = True
    tracker = metadata.RequestTracker("r", 16, allocated_block_ids=[1, 2], num_prompt_tokens=16)
    load = metadata.LoadSpec(4, 12, can_load=True, pool_hash_lookahead=1)
    hashes, lookahead = sched._transfer_hashes(request, load)
    get = metadata.ReqMeta.from_request_tracker(
        tracker,
        16,
        load_spec=load,
        block_hashes=hashes,
        hash_block_size=4,
        enable_partial_hash_hits=True,
        pool_hash_lookahead=lookahead,
    )
    assert not get.can_save and get.block_hashes == [b"exact"] * 4
    meta = metadata.AscendConnectorMetadata(preempted_req_ids=set())
    meta.add_request(get)
    sched._request_trackers = {"r": tracker}
    sched._unfinished_requests = {"r": (request, ([], []))}
    sched._handle_boundary_state_offloads({"r": [(1, 3, 12)]}, meta)
    assert len(meta.requests) == 2
    put = meta.requests[1]
    assert put.can_save and put.pool_hash_lookahead == 0 and put.block_hashes == request.block_hashes


def test_exact_lookup_requires_compatible_partial_coordinator():
    worker = object.__new__(KVPoolWorker)
    worker.cache_coordinator = None
    worker.max_model_len = 32
    worker._build_lookup_keys = Mock()
    assert worker.lookup_scheduler(32, [BlockHash(b"hash")], [0], hash_lookahead=1).hit_length == 0
    worker._build_lookup_keys.assert_not_called()


def bare_worker(coord, db, store):
    worker = object.__new__(KVPoolWorker)
    worker.cache_coordinator, worker.token_database, worker.m_store = coord, db, store
    worker.num_kv_cache_groups, worker.hash_block_size = 2, 4
    worker.max_model_len = 32
    worker._expand_lookup_key_variants = lambda key, group, all_ranks: [key]
    return worker


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Core main always supplies the native lookahead hashes")
def test_warm_extension_requires_all_external_pages_or_a_conservative_mixed_hit():
    coord = coordinator.AscendStoreCoordinator(
        groups(), 16, 4, [16, 16], ["default", "default"], use_eagle=True, enable_partial_hash_hits=True
    )
    db = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, g) for g in range(2)], [16, 16], None, hash_block_size=4
    )
    hashes = [BlockHash(bytes([i + 1]) * 8) for i in range(8)]
    store = ByteStore()
    worker = bare_worker(coord, db, store)
    worker._pool_lookahead = 1
    worker._group_pp_ranks = None
    worker.pp_size = worker.dcp_size = 1
    worker.get_group_tp_size = lambda group: 2
    del worker._expand_lookup_key_variants  # Use the real rank-key expansion.

    def keys(group, end):
        key = db._get_key_prefix(group) + hashes[end // 4 - 1].hex()
        replicas = worker._expand_lookup_keys_by_rank([key], group)
        assert len(set(replicas)) == 2
        return replicas

    def lookup():
        return worker._lookup_with_coordinator(32, hashes, [0, 1], True, hbm_hit_tokens=16, hash_lookahead=1)

    ancestor = keys(0, 16)
    tail = keys(0, 24) + keys(1, 24)
    store.values = dict.fromkeys(ancestor + tail)
    result = lookup()
    assert result.hit_length == 24
    assert result.tail_key_boundaries == ((0, 24), (1, 24))
    for missing in [ancestor[1], tail[-1]]:
        store.values = dict.fromkeys(ancestor + tail)
        del store.values[missing]
        assert lookup().hit_length <= 16
    store.values = dict.fromkeys(tail)
    assert lookup().hit_length <= 16
    # With the additional attention block verified, the original mixed path
    # can still extend HBM even after the external ancestor was evicted.
    store.values.update(dict.fromkeys(keys(0, 28)))
    assert lookup().hit_length == 24


@pytest.mark.skipif(not vllm_version_is("0.34.0"), reason="Core main always supplies the native lookahead hashes")
def test_cold_partial_lookup_selects_one_complete_hash_chain(request, monkeypatch):
    size = 4
    lookahead = 2
    init_none_hash(sha256)
    tokens = list(range(32))
    prompt = Request(
        "request", tokens, SamplingParams(max_tokens=1), None, block_hasher=get_request_block_hasher(size, sha256)
    )
    scheduler = object.__new__(KVPoolScheduler)
    scheduler._failed_external_load_req_ids = set()
    scheduler._pool_hasher = PoolBlockHashes(
        SimpleNamespace(cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256")), size, lookahead
    )
    scheduler.enable_partial_hash_hits = True
    scheduler.hash_block_size = size
    scheduler.cacheable_group_ids = scheduler.kv_cache_group_ids = [0, 1]
    scheduler.original_block_size = [16, 16]
    scheduler.cache_transfer_granularity = 16
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        size,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        use_eagle=True,
        enable_partial_hash_hits=True,
    )
    db = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, gid) for gid in range(2)], [16, 16], None, hash_block_size=size
    )
    store = ByteStore()
    worker = bare_worker(coord, db, store)
    worker._pool_lookahead = lookahead
    worker._expand_lookup_key_variants = lambda key, group, all_ranks: [key + "/0", key + "/1"]
    ipc = TemporaryDirectory()
    request.addfinalizer(ipc.cleanup)
    monkeypatch.setenv("VLLM_RPC_BASE_PATH", ipc.name)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={}),
    )
    server = LookupKeyServer(worker, config)
    request.addfinalizer(server.close)
    scheduler.client = LookupKeyClient(config)
    request.addfinalizer(scheduler.client.close)
    exact = scheduler._pool_hasher(prompt)
    # Previously stored pages prove 16 using the legacy next-block check.
    for gid in range(2):
        for length in (4, 8, 12, 16, 20):
            key = db._get_key_prefix(gid) + metadata.block_hash_to_str(prompt.block_hashes[length // size - 1])
            for rank in ("/0", "/1"):
                store.values[key + rank] = b"legacy"
    legacy = scheduler._lookup_external_hit_tokens(prompt, 0)
    assert legacy.hit_length == 16 and legacy.pool_hash_lookahead == 0

    # The exact producer published the first page and the checkpoint at 24.
    for gid in range(2):
        for length in (16, 24):
            key = db._get_key_prefix(gid) + metadata.block_hash_to_str(exact[length // size - 1])
            for rank in ("/0", "/1"):
                store.values[key + rank] = b"qualified"
    qualified = scheduler._lookup_external_hit_tokens(prompt, 0)
    assert qualified.hit_length == 24 and qualified.pool_hash_lookahead == lookahead
    assert qualified.tail_key_boundaries == ((0, 24), (1, 24))
    assert scheduler._lookup_external_hit_tokens(prompt, 16) == qualified
    # Move only the attention payload to a later hash in the same physical
    # page. Each GET must use the selected group's proven key.
    for rank in ("/0", "/1"):
        prefix = db._get_key_prefix(0)
        old = prefix + metadata.block_hash_to_str(exact[24 // size - 1]) + rank
        new = prefix + metadata.block_hash_to_str(exact[28 // size - 1]) + rank
        store.values[new] = store.values.pop(old)
    mixed = scheduler._lookup_external_hit_tokens(prompt, 16)
    assert mixed.hit_length == 24 and mixed.pool_hash_lookahead == lookahead
    assert mixed.tail_key_boundaries == ((0, 28), (1, 24))
    db.cache_coordinator = coord
    for group, end in mixed.tail_key_boundaries:
        [(start, stop, key, digest, block)] = db.process_token_key_strings_with_block_ids(
            mixed.hit_length, exact, [10, 11], mask_num=16, kv_cache_group_id=group, tail_key_boundary=end
        )
        assert (start, stop, digest, block) == (16, 32, exact[end // size - 1], 11)
        assert all(store.values[key + rank] == b"qualified" for rank in ("/0", "/1"))
    # A missing recurrent state on one rank must fall back to the legacy hit.
    missing_key = db._get_key_prefix(1) + metadata.block_hash_to_str(exact[24 // size - 1])
    del store.values[missing_key + "/1"]
    assert scheduler._lookup_external_hit_tokens(prompt, 0) == legacy


@pytest.mark.parametrize("store_job_id", [None, 99])
def test_boundary_save_lookup_and_physical_page_replay(store_job_id):
    lookahead = 2
    coord = coordinator.AscendStoreCoordinator(
        groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        enable_partial_hash_hits=True,
        num_hash_lookahead_tokens=lookahead,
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
    init_none_hash(sha256)
    block_hasher = get_request_block_hasher(4, sha256, lookahead)

    def hash_prompt(tokens):
        return Request(
            request_id="hash-test",
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            block_hasher=block_hasher,
        ).block_hashes

    tokens = list(range(16))
    hashes = hash_prompt(tokens)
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
    worker = bare_worker(coord, db, store)
    # Only the checkpoint at 8 has been published. Its hash covers the two
    # drafter input tokens at offsets 8 and 9, even on a cold worker.
    for fork, expected in ((8, 0), (9, 0), (10, 8)):
        sibling = tokens.copy()
        sibling[fork] += 100
        assert worker.lookup(len(sibling), hash_prompt(sibling), [0, 1]) == expected
    result = worker._lookup_with_coordinator(len(tokens), hashes, [0, 1], True)
    assert result.hit_length == 8
    assert result.tail_key_boundaries == ((0, 8), (1, 8))
    # The worker's token-count API remains an int, even in hash mode.
    assert worker.lookup(len(tokens), hashes, [0, 1]) == 8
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
        use_eagle=vllm_version_is("0.34.0"),
        num_hash_lookahead_tokens=0 if vllm_version_is("0.34.0") else 7,
        eagle_proof_margin_by_group={0: 4} if vllm_version_is("0.34.0") else {},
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
    assert scheduler._partial_tail_non_mamba_puts(req_meta) == (
        release_puts if vllm_version_is("0.34.0") else main_puts
    )


@pytest.mark.parametrize("blocks, expected", [([1, 2, 0], []), ([1, 2], []), ([1, 2, 3], [(0, 3, 44)])])
def test_partial_tail_non_mamba_puts_follow_upstream_eagle_drop(blocks, expected):
    # Like upstream, EAGLE block drop determines the checkpoint even when the
    # attention group itself has no EAGLE proof margin.
    scheduler = object.__new__(KVPoolScheduler)
    scheduler.cache_coordinator = SimpleNamespace(
        mamba_group_ids=[1],
        hash_block_size=4,
        lcm_block_size=16,
        use_eagle=vllm_version_is("0.34.0"),
        num_hash_lookahead_tokens=0 if vllm_version_is("0.34.0") else 5,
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
        actual_keys, addrs, sizes = send.m_store.put.call_args.args
        assert actual_keys == expected_keys
        assert addrs == ([[200]] if requires_exists else [[100], [200]])
        assert sizes == [[16]] * len(expected_keys)
    else:
        send.m_store.put.assert_not_called()
    if not requires_exists:
        send.m_store.exists.assert_not_called()
