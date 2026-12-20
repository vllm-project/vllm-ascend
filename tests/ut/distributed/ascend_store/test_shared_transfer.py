# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real upstream layouts and ordinary ReqMeta, with only device I/O simulated."""

import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import ParallelConfig

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec as MambaSpec
from vllm_ascend.core.kv_cache_compat import LegacyMLAAttentionSpec as MLAAttentionSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    RequestTracker,
    block_hash_to_str,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_layout import PoolObject, PoolRange
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import (
    SharedPoolTransfer,
    _certified_shared_slots,
    _disjoint_buffer_owners,
    _exclusive_group_blocks,
    _SharedSlot,
    shared_pcp_replica_spec,
    validate_shared_pool,
)

from .test_shared_io import MemoryBackend
from .test_shared_layout import attention
from .test_shared_mla import mla


@pytest.mark.parametrize("cancel", [False, True])
def test_pd_live_state_waits_for_copy_before_finish_or_cancel(monkeypatch, cancel):
    from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

    copying, proceed, returned = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    common, _ = transfer(backend, 2, 0, True, True)
    pd = PoolPDWorker(SimpleNamespace(shared_pool=common))
    # These are live source views, as in KDA conv/recurrent and circular tail.
    tensors = [torch.arange(8, dtype=torch.float32) + i * 10 for i in range(3)]
    owners = ("conv", "recurrent", "ring")
    common.layer_bundles["kda"] = owners
    plans = tuple(
        PoolObject(name, tensor.numel() * 4, 1, (PoolRange(name, tensor.data_ptr(), 0, tensor.numel() * 4),))
        for name, tensor in zip(owners, tensors, strict=True)
    )
    pd.tails.append(common.io.begin(plans, writing=True))
    native_copy = backend.batch_copy

    def blocked_copy(*args):
        copying.set()
        assert proceed.wait(5)
        return native_copy(*args)

    monkeypatch.setattr(backend, "batch_copy", blocked_copy)
    errors = []

    def finish():
        try:
            pd.abort() if cancel else pd.finish()
        except Exception as error:
            errors.append(error)
        finally:
            returned.set()

    thread = threading.Thread(target=finish)
    try:
        pd.save_layer("kda")
        assert copying.wait(2)
        thread.start()
        assert not returned.wait(0.1)
        assert backend.leases == set(owners)
        assert not backend.readable
    finally:
        proceed.set()
        if thread.ident is not None:
            thread.join(5)
        common.close()
    assert returned.is_set() and not errors
    assert bool(backend.leases) is cancel
    for name, tensor in zip(owners, tensors, strict=True):
        saved = bytes(backend.objects[name])
        assert saved == tensor.numpy().tobytes()
        tensor.fill_(-1)  # The next step may overwrite only after drain.
        assert bytes(backend.objects[name]) == saved
    assert backend.readable == (set() if cancel else set(owners))


@pytest.mark.parametrize("abort", [False, True])
def test_layerwise_copy_overlaps_compute_but_drains_before_release(monkeypatch, abort):
    entered, allow_copy, drained = threading.Event(), threading.Event(), threading.Event()

    class ReadyEvent:
        def record(self):
            pass

        def synchronize(self):
            entered.set()
            assert allow_copy.wait(5)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=ReadyEvent), raising=False)
    backend = MemoryBackend()
    writer, caches = transfer(backend, 2, 0, True, True)
    request = saved_request()
    request.event_id = 7
    writer.prepare_step(step(request))
    failures = []

    def finish():
        try:
            writer.abort_step() if abort else writer.finish_step()
        except Exception as error:
            failures.append(error)
        finally:
            drained.set()

    thread = threading.Thread(target=finish)
    try:
        for owner in caches:
            writer.save_layer(owner)
        # The forward thread returned while the sender still waits for NPU
        # readiness. Neither publication nor source-release ACK may happen.
        assert entered.wait(2)
        assert backend.leases and not backend.readable
        assert not writer.completed_events
        thread.start()
        assert not drained.wait(0.1)
        assert backend.leases
    finally:
        allow_copy.set()
        if thread.ident is not None:
            thread.join(5)
        writer.close()
    assert drained.is_set() and not failures
    assert bool(backend.leases) is abort
    assert bool(backend.readable) is not abort
    assert writer.completed_events == ({} if abort else {7: 1})


def test_layerwise_failure_drains_pending_tasks_without_publication(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    backend.fail_copy = True
    writer, caches = transfer(backend, 2, 0, True, True)
    writer.prepare_step(step(saved_request()))
    try:
        for owner in caches:
            writer.save_layer(owner)
        writer.finish_step()
    except RuntimeError:
        pass
    else:
        pytest.fail("Failed asynchronous copy was not reported")
    with pytest.raises(RuntimeError):
        writer.close()
    assert not backend.readable and backend.leases  # Failed writes expire by native TTL.
    assert not writer.completed_events
    assert not writer._sender.is_alive()
    assert writer._sender.request_queue.unfinished_tasks == 0


def transfer(
    backend,
    tp,
    rank,
    layerwise,
    source,
    *,
    enforce_eager=True,
    mtp=False,
    kv_role=None,
    prefetch=False,
    parallel_lookup=False,
    store_tp=4,
):
    layout, caches = attention(tp, rank, source=source, chunk=4)
    spec = next(iter(layout.specs.values()))
    if mtp:
        draft_name = "draft.attn"
        values = next(iter(caches.values()))
        caches[draft_name] = tuple(value + 100 if source else value.clone() for value in values)
        specs = {**layout.specs, draft_name: replace(spec, is_draft=True)}
        spec = UniformTypeKVCacheSpecs(block_size=4, kv_cache_specs=specs)
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=enforce_eager),
            speculative_config=SimpleNamespace(method="mtp", draft_model_config=None) if mtp else None,
            kv_transfer_config=SimpleNamespace(
                kv_connector="LayerwisePoolConnector",
                kv_role=kv_role,
                kv_connector_extra_config={
                    "store_tp_size": store_tp,
                    "use_layerwise": layerwise,
                    "shared_pool_prefetch": prefetch,
                    "cache_prefix": "weights-v1",
                    "parallel_prefix_group_lookup": parallel_lookup,
                },
            ),
        ),
        m_store=backend,
        can_put=True,
        cache_transfer_granularity=4,
        kv_cache_config=SimpleNamespace(
            num_blocks=3,
            kv_cache_groups=[
                SimpleNamespace(layer_names=list(caches), kv_cache_spec=spec),
            ],
        ),
        tp_size=tp,
        tp_rank=rank,
        model_name="test-model",
        hash_block_size=2,
        block_size=4,
        dcp_size=1,
        token_database=SimpleNamespace(group_block_len={}),
        _as_cache_tuple=tuple,
    )
    result = SharedPoolTransfer(worker)
    result.register(caches)
    return result, caches


def step(*requests):
    meta = AscendConnectorMetadata(set(), set())
    for request in requests:
        meta.add_request(request)
    return meta


def test_shared_registration_uses_native_memcache_buffer_interface():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend

    backend = MemcacheBackend.__new__(MemcacheBackend)
    backend.store = MagicMock()
    backend._store_initialized = True
    backend._checked_buffer_sizes = {}
    pool, caches = transfer(backend, 1, 0, False, True)
    regions = {
        (tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes())
        for tensors in caches.values()
        for tensor in tensors
    }
    assert sorted(call.args for call in backend.store.register_buffer.call_args_list) == sorted(regions)
    pool.close()
    assert sorted(call.args for call in backend.store.unregister_buffer.call_args_list) == sorted(regions)


def saved_request():
    tracker = RequestTracker(
        req_id="writer",
        token_len=4,
        allocated_block_ids_by_group=[[1]],
        num_prompt_tokens=12,
        prefill_end_tokens=12,
    )
    # This is the first chunk of a longer prefill, not its final chunk.
    return ReqMeta.from_request_tracker(
        tracker,
        4,
        block_hashes=[b"hash2", b"hash4"],
        hash_block_size=2,
        is_last_chunk=False,
    )


@pytest.mark.parametrize("pcp_size", [1, 2, 3])
@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("family", ["gqa", "mla"])
def test_pcp_full_warm_and_pd_tail_plans_have_one_writer(pcp_size, tp, family):
    from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDRequest
    from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

    full, tail = Counter(), Counter()
    references = []
    for pcp_rank in range(pcp_size):
        for rank in range(tp):
            common, caches = transfer(MemoryBackend(), tp, rank, False, True)
            common.worker.pcp_size, common.worker.pcp_rank = pcp_size, pcp_rank
            if family == "mla":
                layout, caches = mla(tp, rank, True)
                common.layouts = {0: layout}
            else:
                layout = common.layouts[0]
            references.append((common, caches))
            request = saved_request()
            plans = common._plans(request, writing=True)
            full.update(plan.key for plan in plans)
            request.shared_pool_prefix_end = 4
            assert common._write_plans(request, set()) == plans
            pd = PoolPDWorker(SimpleNamespace(shared_pool=common))
            partial = PoolPDRequest("p", 3, "prompt", [[1]], [b"h2"])
            tail.update(plan.key for plan in pd._plans(partial, tail_only=True, writing=True))
    # Count every rank's proposed writes BEFORE any object is published, so
    # an existence hit cannot conceal two concurrent writers for one key.
    expected_full = {layout.key(shard, block_hash_to_str(b"hash4")) for shard in range(layout.store_tp)}
    expected_tail = {layout.key(shard, layout.partial_digest("prompt", 3)) for shard in range(layout.store_tp)}
    assert full == Counter({key: 1 for key in expected_full})
    assert tail == Counter({key: 1 for key in expected_tail})
    for common, _ in references:
        common.close()


def test_pcp_replica_election_rejects_state_and_sequence_shards():
    common, _ = transfer(MemoryBackend(), 2, 0, False, True)
    common.worker.pcp_size, common.worker.pcp_rank = 2, 0
    layout, caches = mla(2, 0, True)
    common.worker.dcp_size = 2
    for unsupported in (SimpleNamespace(state=True), layout):
        with pytest.raises(ValueError, match="effective DCP=1"):
            common.owns_write(unsupported, "key")
    common.close()


def test_pd_decode_skips_published_pages_including_private_terminal_draft(monkeypatch):
    writer, _ = transfer(MemoryBackend(), 2, 0, False, True, mtp=True)
    request = ReqMeta(
        "d",
        block_ids_by_group=[[1]],
        block_hashes=[b"hash2", b"hash4"],
        can_save=True,
        save_end_token=4,
        event_id=123,
        published_prompt_end=5,
    )
    begin = MagicMock()
    monkeypatch.setattr(writer.io, "begin", begin)
    writer.prepare_step(step(request))
    begin.assert_not_called()
    assert writer.completed_events == {123: 1}
    writer.finish_step()

    request.block_hashes.append(b"hash6")
    request.draft_key_suffixes = [2, 4]
    assert not writer._plans(request, writing=True)
    request.block_ids_by_group = [[1, 2]]
    request.block_hashes.append(b"hash8")
    request.draft_key_suffixes.extend([6, 8])
    request.save_end_token = 8
    plans = writer._plans(request, writing=True)
    assert plans and all(b"hash4".hex() not in plan.key for plan in plans)
    assert "draft.attn" in {segment.owner for plan in plans for segment in plan.ranges}
    writer.close()


def test_unnamed_layer_save_uses_execution_wait_not_prefetch(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    writer, caches = transfer(MemoryBackend(), 2, 0, True, True)
    writer.prepare_step(step(saved_request()))
    for owner in caches:
        writer.load_layer(owner)
        writer.load_layer("prefetched.other.layer", execution=False)
        assert writer.save_layer("") == owner
    writer.finish_step()
    assert writer._executing_owner is None
    with pytest.raises(RuntimeError, match="preceding layer execution wait"):
        writer.save_layer("")
    writer.close()


def test_unnamed_draft_save_cannot_reuse_previous_target_owner():
    writer, caches = transfer(MemoryBackend(), 2, 0, True, True)
    target = next(iter(caches))
    writer.load_layer(target)
    assert writer.save_layer("") == target
    writer.load_layer("draft.owner")
    assert writer.save_layer("") == "draft.owner"
    with pytest.raises(RuntimeError, match="preceding layer execution wait"):
        writer.save_layer("")
    writer.load_layer(target)
    writer.abort_step()
    with pytest.raises(RuntimeError, match="preceding layer execution wait"):
        writer.save_layer("")
    writer.close()


@pytest.mark.parametrize("kv_role", ["kv_producer", "kv_consumer"])
def test_sparse_state_lookup_requires_an_exact_common_checkpoint(kv_role):
    executor, _ = transfer(MemoryBackend(), 2, 0, False, False, kv_role=kv_role)
    executor.layouts = {
        0: SimpleNamespace(
            chunk_size=4, hash_block_size=4, store_tp=1, state=False, key=lambda shard, digest: "kv:" + digest
        ),
        1: SimpleNamespace(
            chunk_size=4, hash_block_size=4, store_tp=1, state=True, key=lambda shard, digest: "state:" + digest
        ),
    }
    hashes = [b"a", b"b", b"c"]
    keys = {"kv:" + block_hash_to_str(value) for value in hashes}
    keys.add("state:" + block_hash_to_str(hashes[1]))
    executor.worker.m_store.batch_is_readable = lambda requested: [key in keys for key in requested]
    assert executor.lookup(12, hashes) == 8  # Missing state at 4 is legal.
    keys.remove("kv:" + block_hash_to_str(hashes[0]))
    assert executor.lookup(12, hashes) == 0  # Missing attention history is not.
    keys.add("kv:" + block_hash_to_str(hashes[0]))
    executor.worker.cache_transfer_granularity = 12
    assert executor.lookup(12, hashes) == 0  # Do not invent an aligned state.


def test_lookup_only_checks_sparse_checkpoints_at_common_boundaries():
    executor, _ = transfer(MemoryBackend(), 2, 0, False, False, kv_role="kv_producer")
    executor.worker.cache_transfer_granularity = 4

    def layout(name, chunk_size, *, state):
        return SimpleNamespace(
            chunk_size=chunk_size,
            hash_block_size=4,
            store_tp=1,
            state=state,
            key=lambda shard, digest: (name, digest),
        )

    executor.layouts = {
        0: layout("state-a", 8, state=True),
        1: layout("kv", 4, state=False),
        2: layout("state-b", 8, state=True),
    }
    hashes = [bytes([i]) for i in range(6)]
    lookup = MagicMock(side_effect=lambda keys: [key != ("state-b", block_hash_to_str(hashes[5])) for key in keys])
    executor.worker.m_store.batch_is_readable = lookup

    assert executor.lookup(26, hashes) == 16
    assert [call.args[0] for call in lookup.call_args_list] == [
        [("kv", block_hash_to_str(value)) for value in hashes],
        [("state-a", block_hash_to_str(hashes[5]))],
        [("state-b", block_hash_to_str(hashes[5]))],
        [("state-a", block_hash_to_str(hashes[3]))],
        [("state-b", block_hash_to_str(hashes[3]))],
    ]


@pytest.mark.parametrize(
    ("suffixes", "expected"), [([11, 22, 33, 44], 12), ([11, 22], 8), ([11, 99, 33, 44], 4), ([], 0)]
)
def test_group_lookup_requires_contiguous_mtp_and_common_state(suffixes, expected):
    backend = MemoryBackend()
    executor, _ = transfer(backend, 2, 0, False, True, kv_role="kv_producer", mtp=True)
    target = executor.layouts[0]
    draft = executor.draft_layouts[0]
    executor.layouts[1] = SimpleNamespace(
        chunk_size=4, hash_block_size=2, store_tp=2, state=True, key=lambda shard, digest: (shard, digest)
    )
    hashes = [bytes([i]) for i in range(8)]
    for i, suffix in enumerate([11, 22, 33, 44]):
        digest = block_hash_to_str(hashes[2 * i + 1])
        for shard in range(target.store_tp):
            backend.readable.add(target.key(shard, digest))
            backend.readable.add(draft.key(shard, f"mtp2_{digest}_{suffix}"))
        # The final KDA checkpoint is missing one shard.
        backend.readable.add((0, digest))
        if i < 3:
            backend.readable.add((1, digest))
    # Each 4-token layout block uses the last of its two Core hash blocks.
    lookahead = [value for suffix in suffixes for value in (0, suffix)]
    assert executor.lookup(16, hashes, lookahead) == expected


def test_parallel_attention_scans_share_prefix_boundary(monkeypatch):
    backend = MemoryBackend()
    initialized = set()
    monkeypatch.setattr(backend, "set_device", lambda: initialized.add(threading.get_ident()))
    executor, _ = transfer(backend, 2, 0, False, False, kv_role="kv_producer", parallel_lookup=True)
    executor.worker.cache_transfer_granularity = 4

    def layout(name, *, state=False):
        return SimpleNamespace(
            chunk_size=4, hash_block_size=4, store_tp=1, state=state, key=lambda shard, digest: (name, digest)
        )

    executor.layouts = {0: layout("first"), 1: layout("second"), 2: layout("state", state=True)}
    hashes = [b"a", b"b", b"c"]
    overlap = threading.Barrier(2)
    threads = set()
    lock = threading.Lock()

    def readable(keys):
        name, _ = keys[0]
        if name in {"first", "second"}:
            with lock:
                threads.add(threading.get_ident())
            overlap.wait(timeout=3)
        return [key != ("second", block_hash_to_str(hashes[1])) for key in keys]

    executor.worker.m_store.batch_is_readable = readable
    try:
        assert executor.lookup(12, hashes) == 4
        assert len(threads) == 2 and threads == initialized
    finally:
        executor.close()


@pytest.mark.parametrize(("max_blocks", "batch_sizes"), [(0, [130]), (32, [64, 64, 2])])
def test_producer_lookup_batches_blocks_and_requires_every_shard(max_blocks, batch_sizes):
    executor, _ = transfer(MemoryBackend(), 2, 0, False, True, kv_role="kv_producer")
    executor.layouts = {
        0: SimpleNamespace(
            chunk_size=4, hash_block_size=4, store_tp=2, state=False, key=lambda shard, digest: (shard, digest)
        ),
    }
    executor.worker.vllm_config.kv_transfer_config.kv_connector_extra_config["layerwise_max_transfer_blocks"] = (
        max_blocks
    )
    hashes = [i.to_bytes(2, "big") for i in range(65)]
    missing = (1, block_hash_to_str(hashes[34]))
    lookup = MagicMock(side_effect=lambda keys: [key != missing for key in keys])
    executor.worker.m_store.batch_is_readable = lookup

    assert executor.lookup(260, hashes) == 136
    assert [len(call.args[0]) for call in lookup.call_args_list] == batch_sizes

    lookup.reset_mock(side_effect=True)
    lookup.side_effect = lambda keys: [True] * len(keys)
    assert executor.lookup(260, hashes) == 260
    assert [len(call.args[0]) for call in lookup.call_args_list] == batch_sizes


def test_state_plans_skip_null_history_and_load_only_final_checkpoint():
    executor, _ = transfer(MemoryBackend(), 2, 0, False, False)
    layout = SimpleNamespace(
        chunk_size=4,
        hash_block_size=4,
        replicated=False,
        state=True,
        objects=lambda start, block, digest: [(start, block, digest)],
    )
    executor.layouts = {0: layout}
    request = ReqMeta(
        "reader",
        save_start_token=0,
        save_end_token=12,
        block_ids_by_group=[[0, 1, 2]],
        block_hashes=[b"a", b"b", b"c"],
        load_spec=SimpleNamespace(vllm_cached_tokens=0, kvpool_cached_tokens=12),
    )
    assert [p[:2] for p in executor._plans(request, writing=True)] == [(4, 1), (8, 2)]
    assert [p[:2] for p in executor._plans(request, writing=False)] == [(8, 2)]
    # Core moved the middle checkpoint off the live page. It can report
    # the same page again in a later job with no regular save range.
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import BoundaryPut

    request.boundary_puts = [BoundaryPut(0, 7, 8)]
    assert [p[:2] for p in executor._plans(request, writing=True)] == [(4, 7), (8, 2)]
    request.save_start_token = request.save_end_token = 0
    assert [p[:2] for p in executor._plans(request, writing=True)] == [(4, 7)]
    request.block_ids_by_group = [[0, 1, 0]]
    with pytest.raises(ValueError, match="null"):
        executor._plans(request, writing=False)


@pytest.mark.parametrize("writer_tp,reader_tp", [(2, 4), (4, 2)])
@pytest.mark.parametrize("write_layerwise,read_layerwise", [(False, False), (True, False), (False, True), (True, True)])
def test_step_metadata_prefix_lookup_and_partial_hit_restore(
    monkeypatch,
    writer_tp,
    reader_tp,
    write_layerwise,
    read_layerwise,
):
    # CPU tests mock only the device completion fence; data moves through
    # the real generated addresses and object offsets using ctypes.memmove.
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    for rank in range(writer_tp):
        writer, caches = transfer(backend, writer_tp, rank, write_layerwise, True)
        meta = step(saved_request())
        writer.prepare_step(meta)
        writer.start_load(meta)
        if write_layerwise:
            for owner in caches:
                writer.save_layer(owner)
        writer.finish_step()
        writer.close()
    assert len(backend.readable) == 4
    for rank in range(reader_tp):
        reader, caches = transfer(backend, reader_tp, rank, read_layerwise, False)
        assert reader.lookup(4, [b"hash2", b"hash4"]) == 4
        missing = backend.readable.pop()
        assert reader.lookup(4, [b"hash2", b"hash4"]) == 0
        backend.readable.add(missing)
        load = ReqMeta(
            req_id="reader",
            block_ids_by_group=[[2]],
            block_hashes=[b"hash2", b"hash4"],
            can_save=False,
            load_spec=LoadSpec(0, 3, True),
        )
        meta = step(load)
        reader.prepare_step(meta)
        reader.start_load(meta)
        if read_layerwise:
            for owner in caches:
                reader.load_layer(owner)
                reader.load_layer(owner)  # Duplicate readiness hooks are idempotent.
        reader.finish_step()
        _, expected = attention(reader_tp, rank, source=True, chunk=4)
        for owner, tensors in caches.items():
            for actual, wanted in zip(tensors, expected[owner]):
                torch.testing.assert_close(actual[4:6], wanted[2:4], rtol=0, atol=0)
                assert torch.all(actual[:4] == -99)
        reader.close()
    assert not backend.leases
    assert not backend.registered


def test_prefetch_checks_cross_owner_byte_ranges():
    storage = torch.arange(16)
    assert _disjoint_buffer_owners({"first": storage[:8], "second": storage[8:]})
    assert not _disjoint_buffer_owners({"first": storage[:9], "second": storage[8:]})
    assert _disjoint_buffer_owners({"one-owner": (storage[:9], storage[8:])}) == {"one-owner"}
    assert _disjoint_buffer_owners({"first": storage[:9], "second": storage[8:12], "third": storage[12:]}) == {"third"}


@pytest.mark.parametrize("overlay_style", ["positive_layer_stride", "legacy_zero_stride"])
def test_shared_slot_prefetch_requires_distinct_groups_and_exact_page_stride(overlay_style):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import KV_CACHE_BUFFER_ALIGNMENT

    alignment = KV_CACHE_BUFFER_ALIGNMENT
    blocks, stride = 4, 32
    slot_bytes = blocks * stride
    total_bytes = 2 * slot_bytes
    backing = torch.empty(alignment + total_bytes, dtype=torch.uint8)
    offset = -backing.data_ptr() % alignment
    aligned_base = backing[offset:].data_ptr()
    first_0 = backing[offset:].as_strided((blocks, 16), (stride, 1))
    second_0 = backing[offset + 4 :].as_strided((blocks, 16), (stride, 1))
    first_1 = backing[offset + slot_bytes :].as_strided((blocks, 16), (stride, 1))
    second_1 = backing[offset + slot_bytes + 4 :].as_strided((blocks, 16), (stride, 1))
    if overlay_style == "positive_layer_stride":
        kv_cache_tensors = [
            SimpleNamespace(
                layers=["first_0", "first_1"], block_stride=stride, layer_stride=slot_bytes, offset=0, size=total_bytes
            ),
            SimpleNamespace(
                layers=["second_0", "second_1"],
                block_stride=stride,
                layer_stride=slot_bytes,
                offset=0,
                size=total_bytes,
            ),
        ]
    else:
        kv_cache_tensors = [
            SimpleNamespace(
                layers=["first_0", "second_0"], block_stride=stride, layer_stride=0, offset=0, size=total_bytes
            ),
            SimpleNamespace(
                layers=["first_1", "second_1"], block_stride=stride, layer_stride=0, offset=slot_bytes, size=total_bytes
            ),
        ]
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["first_0", "first_1"]),
            SimpleNamespace(layer_names=["second_0", "second_1"]),
        ],
        kv_cache_tensors=kv_cache_tensors,
        num_blocks=blocks,
    )
    caches = {"first_0": first_0, "second_0": second_0, "first_1": first_1, "second_1": second_1}
    assert not _disjoint_buffer_owners(caches)
    slots = _certified_shared_slots(config, caches)
    assert set(slots) == set(caches)
    assert [slots[name].group for name in caches] == [0, 1, 0, 1]
    assert _disjoint_buffer_owners(caches, slots) == set(caches)
    assert slots["first_0"].index == slots["second_0"].index
    assert slots["first_1"].index == slots["second_1"].index
    assert slots["first_1"].index != slots["first_0"].index
    assert slots["first_0"].base == aligned_base
    assert slots["first_1"].base == slots["second_1"].base == aligned_base + slot_bytes
    slot_0 = slots["first_0"]
    slot_1 = slots["first_1"]
    assert slot_0.contains(2, first_0[2].data_ptr(), 16)
    assert not slot_0.contains(2, first_0[1].data_ptr(), 16)
    assert not slot_0.contains(2, first_0[2].data_ptr(), stride + 1)
    assert not slot_0.contains(0, first_0[0].data_ptr(), 16)
    assert slot_1.contains(2, first_1[2].data_ptr(), 16)
    assert not slot_1.contains(2, first_0[2].data_ptr(), 16)

    wrong_stride = backing[offset + 4 :].as_strided((blocks, 16), (stride - 1, 1))
    assert set(_certified_shared_slots(config, {**caches, "second_0": wrong_stride})) == {"first_1", "second_1"}
    config.kv_cache_groups = [SimpleNamespace(layer_names=list(caches))]
    assert not _certified_shared_slots(config, caches)


def test_shared_slot_prefetch_rejects_a_block_live_in_two_groups():
    first = SimpleNamespace(block_ids_by_group=[[1, 2, 0], [3, 0]])
    second = SimpleNamespace(block_ids_by_group=[[1, 4], [5]])
    assert _exclusive_group_blocks([first, second])
    second.block_ids_by_group = [[1, 4], [2, 5]]
    assert not _exclusive_group_blocks([first, second])


def test_shared_slot_prefetch_falls_back_when_plan_page_belongs_to_another_group():
    reader, caches = transfer(MemoryBackend(), 4, 0, True, False, kv_role="kv_producer", prefetch=True)
    owner = next(iter(caches))
    reader._prefetch_groups = (frozenset({owner}),)
    reader._prefetch_shared_slots = {owner: _SharedSlot(index=0, base=1000, stride=64, blocks=8, group=1)}
    part = SimpleNamespace(owner=owner, address=1128, size=16)
    plan = SimpleNamespace(block_id=2, ranges=(part,))
    request = SimpleNamespace(block_ids_by_group=[[2], [3]])
    reader.loads.append((request, SimpleNamespace(plans=(plan,))))
    try:
        reader._start_prefetch([request])
        assert not reader._prefetch_events
        assert reader._receiver is None
    finally:
        reader.loads.clear()
        reader.close()


@pytest.mark.parametrize("fence_failure", [False, True])
def test_prefix_prefetch_waits_per_layer_and_drains_before_release(monkeypatch, fence_failure):
    waiting, proceed, finished = threading.Event(), threading.Event(), threading.Event()

    class DeviceEvent:
        def record(self):
            pass

        def synchronize(self):
            if fence_failure:
                raise RuntimeError("device fence failed")

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    writer, original = transfer(backend, 4, 0, False, True)
    writer.prepare_step(step(saved_request()))
    writer.finish_step()
    writer.close()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=DeviceEvent), raising=False)
    reader, caches = transfer(backend, 4, 0, True, False, kv_role="kv_producer", prefetch=True)
    load = ReqMeta(
        req_id="reader",
        block_ids_by_group=[[2]],
        block_hashes=[b"hash2", b"hash4"],
        can_save=False,
        load_spec=LoadSpec(0, 3, True),
    )
    calls = []
    copy = reader.io.copy

    def blocked(session, owners):
        calls.append(set(owners))
        if len(calls) == 2:
            waiting.set()
            assert proceed.wait(5)
        return copy(session, owners)

    reader.io.copy = blocked
    first, second = list(caches)
    hook = "layer.bundle.hook"
    reader._prefetch_order = reader._prefetch_groups = (frozenset({first, hook}), frozenset({second}))
    errors = []

    def abort():
        try:
            reader.abort_step()
        except Exception as error:
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=abort)
    try:
        reader.start_load(step(load))
        assert reader._prefetch_events
        if fence_failure:
            with pytest.raises(RuntimeError, match="failed during asynchronous transfer"):
                reader.load_layer(first)
            with pytest.raises(RuntimeError, match="Shared pool lease cleanup failed"):
                reader.abort_step()
            assert not calls and not backend.leases
            return

        assert waiting.wait(2)
        assert reader._prefetch_events[hook] is reader._prefetch_events[first]
        reader.load_layer(hook)
        assert calls == [{first, hook}, {second}]
        torch.testing.assert_close(caches[first][0][4:6], original[first][0][2:4], rtol=0, atol=0)
        thread.start()
        assert not finished.wait(0.1)
        assert backend.leases
    finally:
        proceed.set()
        if thread.ident is not None:
            thread.join(5)
        reader.close()
    assert finished.is_set() and not errors
    assert not backend.leases and not backend.registered


def test_prefetch_window_tracks_execution_and_counts_layers_without_loads(monkeypatch):
    class DeviceEvent:
        def record(self):
            pass

        def synchronize(self):
            pass

    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=DeviceEvent), raising=False)
    reader, _ = transfer(MemoryBackend(), 4, 0, True, False, kv_role="kv_producer", prefetch=True)
    owners = ("first", "no-read", "third", "fourth", "fifth", "sixth")
    reader._prefetch_order = reader._prefetch_groups = tuple(frozenset({owner}) for owner in owners)
    request = SimpleNamespace(block_ids_by_group=[])
    plan = PoolObject("test", 80, 0, tuple(PoolRange(owner, 1000, 0, 16) for owner in owners if owner != "no-read"))
    reader.loads.append((request, SimpleNamespace(plans=(plan,))))
    started, resume = threading.Event(), threading.Event()
    calls = []

    def copy(_session, bundle):
        (owner,) = bundle
        if owner == "third":
            started.set()
            assert resume.wait(5)
        calls.append(owner)

    reader.io.copy = copy
    try:
        reader._start_prefetch([request])
        assert started.wait(2)
        assert set(reader._prefetch_events) == {"first", "third"}
        with ThreadPoolExecutor(max_workers=1) as model:
            model.submit(reader.load_layer, "first").result(timeout=2)
        assert calls == ["first"]
        assert set(reader._prefetch_events) == {"first", "third"}
        resume.set()
        reader.load_layer("third", execution=False)
        assert set(reader._prefetch_events) == {"first", "third"}
        reader.load_layer("third")
        assert set(reader._prefetch_events) == {"first", "third", "fourth", "fifth"}
        reader._drain_prefetch()
        assert calls == ["first", "third", "fourth", "fifth"]
        assert not reader._prefetch_events
    finally:
        resume.set()
        reader.loads.clear()
        reader.close()


def test_prefetch_window_stops_at_a_synchronous_demand_load(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    reader, _ = transfer(MemoryBackend(), 4, 0, True, False, kv_role="kv_producer", prefetch=True)
    owners = ("first", "sync", "third", "fourth")
    reader._prefetch_order = tuple(frozenset({owner}) for owner in owners)
    reader._prefetch_groups = tuple(bundle for bundle in reader._prefetch_order if "sync" not in bundle)
    request = SimpleNamespace(block_ids_by_group=[])
    plan = PoolObject("test", 64, 0, tuple(PoolRange(owner, 1000, 0, 16) for owner in owners))
    reader.loads.append((request, SimpleNamespace(plans=(plan,))))
    calls = []
    reader.io.copy = lambda _session, bundle: calls.append(next(iter(bundle)))
    try:
        reader._start_prefetch([request])
        reader.load_layer("first")
        assert set(reader._prefetch_events) == {"first"}
        reader.load_layer("sync")
        reader.load_layer("fourth")
        assert calls == list(owners)
    finally:
        reader.loads.clear()
        reader.close()


def test_prefetch_and_sync_fallback_serialize_the_read_session(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    writer, original = transfer(backend, 4, 0, False, True)
    writer.prepare_step(step(saved_request()))
    writer.finish_step()
    writer.close()
    reader, caches = transfer(backend, 4, 0, True, False, kv_role="kv_producer", prefetch=True)
    first, second = caches
    reader._prefetch_groups = (frozenset({first}),)
    load = ReqMeta(
        req_id="reader",
        block_ids_by_group=[[2]],
        block_hashes=[b"hash2", b"hash4"],
        can_save=False,
        load_spec=LoadSpec(0, 3, True),
    )
    copy = reader.io.copy
    entered, proceed, fallback = threading.Event(), threading.Event(), threading.Event()

    def read(session, owners):
        if owners == {first}:
            entered.set()
            assert proceed.wait(5)
        else:
            assert owners == {second}
            fallback.set()
        return copy(session, owners)

    reader.io.copy = read
    with ThreadPoolExecutor(max_workers=1) as sync:
        try:
            reader.start_load(step(load))
            assert entered.wait(2)
            result = sync.submit(reader.load_layer, second)
            assert not fallback.wait(0.1)
            proceed.set()
            result.result(timeout=2)
            reader.finish_step()
            for owner in caches:
                torch.testing.assert_close(caches[owner][0][4:6], original[owner][0][2:4], rtol=0, atol=0)
        finally:
            proceed.set()
            reader.close()
    assert not backend.leases and not backend.registered


def test_graph_step_copies_and_publishes_without_layer_callbacks(monkeypatch):
    event = MagicMock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=lambda: event), raising=False)
    backend = MemoryBackend()
    for rank in range(2):
        writer, _ = transfer(backend, 2, rank, True, True, enforce_eager=False)
        writer.prepare_step(step(saved_request()))
        writer.finish_step()
        writer.close()
    assert len(backend.readable) == 4
    assert event.synchronize.call_count == 2

    reader, caches = transfer(backend, 2, 0, True, False, enforce_eager=False)
    meta = step(
        ReqMeta(
            req_id="graph-reader",
            block_ids_by_group=[[2]],
            block_hashes=[b"hash2", b"hash4"],
            can_save=False,
            load_spec=LoadSpec(0, 3, True),
        )
    )
    reader.prepare_step(meta)
    reader.start_load(meta)
    # A replay consumes the restored bytes before finish_step runs.
    _, expected = attention(2, 0, source=True, chunk=4)
    for owner, tensors in caches.items():
        for actual, wanted in zip(tensors, expected[owner]):
            torch.testing.assert_close(actual[4:6], wanted[2:4], rtol=0, atol=0)
    reader.finish_step()
    reader.close()
    assert not backend.leases


def test_save_range_skips_previous_chunks_and_uncommitted_hashes():
    worker, _ = transfer(MemoryBackend(), 2, 0, False, True)
    request = ReqMeta(
        req_id="next-chunk",
        block_ids_by_group=[[1, 2]],
        block_hashes=[b"h2", b"h4", b"h6", b"h8"],
        can_save=True,
        save_start_token=4,
        save_end_token=8,
    )
    plans = worker._plans(request, writing=True)
    assert len(plans) == 2 and all(plan.block_id == 2 for plan in plans)
    request.block_hashes = request.block_hashes[:3]
    with pytest.raises(ValueError, match="committed prefix hash"):
        worker._plans(request, writing=True)


@pytest.mark.parametrize("concurrent_publish", [False, True])
def test_warm_write_skips_address_planning_for_readable_chunks(monkeypatch, concurrent_publish):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    writer, _ = transfer(backend, 2, 0, False, True)
    layout = writer.layouts[0]
    request = saved_request()
    assert request.load_spec is None
    request.shared_pool_prefix_end = 4
    request.save_end_token = 8
    request.block_ids_by_group = [[1, 2]]
    request.block_hashes = [b"hash2", b"hash4", b"hash6", b"hash8"]
    existing = {item.key for item in layout.objects(0, 1, block_hash_to_str(b"hash4"))}
    expected = {item.key for item in layout.objects(4, 2, block_hash_to_str(b"hash8"))}
    backend.readable.update(existing)
    addresses = MagicMock(wraps=layout.objects)
    monkeypatch.setattr(layout, "objects", addresses)
    original_readable = backend.batch_is_readable

    def readable(keys):
        if concurrent_publish and set(keys) == expected:
            backend.readable.update(expected)
        return original_readable(keys)

    monkeypatch.setattr(backend, "batch_is_readable", readable)
    writer.prepare_step(step(request))
    addresses.assert_called_once_with(4, 2, block_hash_to_str(b"hash8"))
    assert set(backend.objects) == (set() if concurrent_publish else expected)
    writer.finish_step()
    assert backend.readable == existing | expected
    writer.close()
    assert not backend.leases


def test_layerwise_missing_owner_cannot_publish(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=MagicMock), raising=False)
    backend = MemoryBackend()
    writer, caches = transfer(backend, 2, 0, True, True)
    writer.prepare_step(step(saved_request()))
    writer.save_layer(next(iter(caches)))
    with pytest.raises(RuntimeError, match="partially copied"):
        writer.finish_step()
    assert not backend.readable and backend.leases  # Failed writes expire by native TTL.


def test_supported_contract_and_fail_fast_on_unsupported_features():
    layout, _ = attention(2, 0, source=False, chunk=4)
    spec = next(iter(layout.specs.values()))
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "store_tp_size": 4,
                "cache_prefix": "weights-v1",
                "backend": "memcache",
            }
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        model_config=SimpleNamespace(enforce_eager=True),
        speculative_config=None,
        kv_events_config=None,
    )
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["layer.0"])])
    validate_shared_pool(config, cache_config)
    for field in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size"):
        setattr(config.parallel_config, field, 2)
        with pytest.raises(ValueError, match="Shared pool"):
            validate_shared_pool(config, cache_config)
        setattr(config.parallel_config, field, 1)
    config.model_config.enforce_eager = False
    validate_shared_pool(config, cache_config)
    for changed in (replace(spec, non_causal=True), replace(spec, tokens_per_state=2)):
        cache_config.kv_cache_groups[0].kv_cache_spec = changed
        with pytest.raises(ValueError):
            validate_shared_pool(config, cache_config)
    cache_config.kv_cache_groups[0].kv_cache_spec = spec
    config.speculative_config = SimpleNamespace(uses_target_hidden_states=True)
    # Adding a default-false field is insufficient: grouping may have lost
    # every draft marker, leaving draft caches silently treated as target KV.
    with pytest.raises(ValueError, match="ownership"):
        validate_shared_pool(config, cache_config)
    cache_config.kv_cache_groups.append(
        SimpleNamespace(kv_cache_spec=replace(spec, is_draft=True), layer_names=["draft.layer.0"])
    )
    validate_shared_pool(config, cache_config)
    cache_config.kv_cache_groups.pop()
    # Speculators without a draft model (e.g. n-gram) have no draft KV owners.
    config.speculative_config = SimpleNamespace(uses_target_hidden_states=False)
    validate_shared_pool(config, cache_config)
    config.speculative_config = None
    config.kv_transfer_config.kv_connector_extra_config["store_tp_size"] = 2
    state_spec = MambaSpec(
        block_size=640,
        shapes=((3, 3072), (8, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_cache_mode="align",
    )
    cache_config.kv_cache_groups[0].kv_cache_spec = state_spec
    validate_shared_pool(config, cache_config)
    for invalid in (replace(state_spec, mamba_cache_mode="none"), replace(state_spec, shapes=((3, 3072),))):
        cache_config.kv_cache_groups[0].kv_cache_spec = invalid
        with pytest.raises(ValueError, match="aligned committed"):
            validate_shared_pool(config, cache_config)
    cache_config.kv_cache_groups[0].kv_cache_spec = MLAAttentionSpec(
        block_size=640,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    validate_shared_pool(config, cache_config)


def producer_pcp_config(spec):
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="LayerwisePoolConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"store_tp_size": 4, "cache_prefix": "weights-v1", "backend": "memcache"},
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            distributed_executor_backend="mp",
        ),
        model_config=SimpleNamespace(enforce_eager=True),
        speculative_config=None,
        kv_events_config=None,
    )
    cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["target"], kv_cache_spec=spec)])
    return config, cache


@pytest.mark.parametrize("family", ["gqa", "mla"])
@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
def test_pcp_plain_attention_retains_component_guards(family, role):
    spec_type = FullAttentionSpec if family == "gqa" else AscendMLAAttentionSpec
    spec = spec_type(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    assert shared_pcp_replica_spec(spec)
    config, cache = producer_pcp_config(spec)
    config.kv_transfer_config.kv_role = role
    assert config.parallel_config.pcp_shard_decode_requests
    if role == "kv_consumer":
        with pytest.raises(ValueError, match="decode requires PCP=1"):
            validate_shared_pool(config, cache)
        return
    validate_shared_pool(config, cache)
    assert replace(config.parallel_config).pcp_shard_decode_requests
    non_causal_field = "non_causal" if family == "gqa" else "non_causal_multi_token_decode"
    for changed in (
        replace(spec, is_draft=True),
        replace(spec, tokens_per_state=2),
        replace(spec, dtype=torch.int8),
        replace(spec, **{non_causal_field: True}),
    ):
        assert not shared_pcp_replica_spec(changed)
        cache.kv_cache_groups[0].kv_cache_spec = changed
        with pytest.raises(ValueError, match="supported GLM"):
            validate_shared_pool(config, cache)


def test_producer_pcp_excludes_special_mla_formats_and_unknown_spec_types():
    spec = AscendMLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    for field, value in (
        ("scale_dim", 1),
        ("model_version", "special"),
        ("indexes_kv_by_block_stride", True),
        ("cache_sparse_sfa_c8", True),
        ("cache_sparse_sfa_turboquant", True),
        ("cache_sparse_sfa_hif8", True),
        ("store_on_host", True),
    ):
        assert not shared_pcp_replica_spec(replace(spec, **{field: value}))
    indexer = AscendSFAIndexerCacheSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    assert not shared_pcp_replica_spec(indexer)

    class UnknownMLASpec(AscendMLAAttentionSpec):
        pass

    assert not shared_pcp_replica_spec(UnknownMLASpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("kv_transfer_config", "kv_connector", "AscendStoreConnector"),
        ("kv_transfer_config", "kv_role", "kv_both"),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "distributed_executor_backend", "ray"),
        ("parallel_config", "enable_fault_tolerance", True),
        ("model_config", "enforce_eager", False),
    ],
)
def test_producer_pcp_rejects_unvalidated_execution_modes(section, field, value):
    spec = FullAttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16)
    config, cache = producer_pcp_config(spec)
    setattr(getattr(config, section), field, value)
    with pytest.raises(ValueError):
        validate_shared_pool(config, cache)


def test_producer_pcp_rejects_non_mtp_speculation_and_store_tp_times_pcp():
    spec = FullAttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16)
    config, cache = producer_pcp_config(spec)
    config.speculative_config = SimpleNamespace(use_eagle=lambda: False)
    with pytest.raises(ValueError, match="non-MTP"):
        validate_shared_pool(config, cache)
    config.speculative_config = None
    config.kv_transfer_config.kv_connector_extra_config["store_tp_size"] = 8
    with pytest.raises(ValueError, match="equal to producer TP"):
        validate_shared_pool(config, cache)


def test_producer_pcp_inspects_each_owner_instead_of_a_group_representative():
    spec = FullAttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.float16)
    config, cache = producer_pcp_config(spec)
    group = cache.kv_cache_groups[0]
    group.layer_names = ["target", "special"]
    group.kv_cache_spec = UniformTypeKVCacheSpecs(
        block_size=4, kv_cache_specs={"target": spec, "special": replace(spec, non_causal=True)}
    )
    # Scheduler projections cannot certify worker geometry. Worker registration
    # must inspect every owner before any native client is constructed.
    validate_shared_pool(config, cache, worker=False)
    with pytest.raises(ValueError, match="supported GLM"):
        validate_shared_pool(config, cache)
    group.kv_cache_spec = spec
    group.host_resident = True
    with pytest.raises(ValueError, match="host-resident"):
        validate_shared_pool(config, cache)


@pytest.mark.parametrize("family", ["gqa", "mla"])
def test_registered_plain_attention_schema_is_independent_of_pcp_and_consumer_tp(family):
    from vllm.v1.request import RequestStatus

    from vllm_ascend.distributed.kv_transfer.pd_pool.parallel import PoolPDParallelConfig
    from vllm_ascend.distributed.kv_transfer.pd_pool.scheduler import PoolPDScheduler

    transfers = []
    try:
        descriptions = []
        keys = []
        for tp, pcp in ((4, 1), (4, 2), (4, 3), (2, 1)):
            common, _ = transfer(MemoryBackend(), tp, 0, True, True)
            if family == "mla":
                _, caches = mla(tp, 0, True)
                caches = {name: values for name, values in caches.items() if not name.endswith("indexer")}
                worker = common.worker
                common.close()
                spec = AscendMLAAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=8,
                    dtype=torch.float32,
                    kv_lora_rank=5,
                    qk_rope_head_dim=3,
                )
                worker.kv_cache_config.kv_cache_groups = [SimpleNamespace(layer_names=list(caches), kv_cache_spec=spec)]
                common = SharedPoolTransfer(worker)
                common.register(caches)
            transfers.append(common)
            common.worker.pcp_size, common.worker.pcp_rank = pcp, 0
            common.worker.vllm_config.parallel_config = SimpleNamespace(decode_context_parallel_size=1)
            descriptions.append(common.describe_groups())
            keys.append(common.layouts[0].objects(0, 1, "same-prefix")[0].key)
        assert all(item["pcp_compatible"] for item in descriptions)
        assert len({item["handoff_schema"] for item in descriptions}) == 1
        assert len(set(keys)) == 1
        consumer = PoolPDScheduler(
            MagicMock(),
            local_tp=2,
            store_tp=4,
            handoff_schema=descriptions[-1]["handoff_schema"],
            pcp_handoff_schema=descriptions[-1]["pcp_handoff_schema"],
            pcp_compatible=descriptions[-1]["pcp_compatible"],
        )
        for pcp, description in zip((1, 2, 3), descriptions[:3], strict=True):
            source = PoolPDParallelConfig(tp_size=4, pcp_size=pcp)
            producer = PoolPDScheduler(
                MagicMock(),
                local_tp=4,
                parallel_config=source,
                handoff_schema=description["handoff_schema"],
                pcp_handoff_schema=description["pcp_handoff_schema"],
                pcp_compatible=description["pcp_compatible"],
            )
            req = SimpleNamespace(
                request_id=f"pcp{pcp}",
                prompt_token_ids=list(range(7)),
                kv_transfer_params={"do_remote_decode": True},
                status=RequestStatus.FINISHED_LENGTH_CAPPED,
            )
            producer.tail_scheduled.add(req.request_id)
            _, req.kv_transfer_params = producer.request_finished(req, [[1, 2]])
            assert consumer.get_num_new_matched_tokens(req, 0) == (6, True)
            assert consumer.producer_parallel[req.request_id] == source
        common.worker.vllm_config.parallel_config.decode_context_parallel_size = 2
        assert not common.describe_groups()["pcp_compatible"]
    finally:
        for common in transfers:
            common.close()


def test_cpu_gqa_replica_ownership_uses_target_and_draft_architectures():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import _head_ownership

    target = FullAttentionSpec(block_size=4, num_kv_heads=1, head_size=2, dtype=torch.float32)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
        model_config=SimpleNamespace(model_arch_config=SimpleNamespace(total_num_kv_heads=4, per_layer_overrides=None)),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                model_arch_config=SimpleNamespace(total_num_kv_heads=2, per_layer_overrides=None)
            )
        ),
    )
    owners = _head_ownership({"target": target, "draft": replace(target, is_draft=True)}, config)
    assert [spec.max_tp_shards for spec in owners.values()] == [4, 2]
    explicit = replace(target, max_tp_shards=1)
    assert _head_ownership({"explicit": explicit}, config)["explicit"] is explicit
    with pytest.raises(ValueError, match="ownership disagrees"):
        _head_ownership({"target": replace(target, num_kv_heads=2)}, config)
