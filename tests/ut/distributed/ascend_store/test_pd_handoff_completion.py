# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections import Counter
from types import SimpleNamespace

import pytest

from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases, pin
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDRequest
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_shared_io import MemoryBackend


def request(token="a"):
    return PoolPDRequest(
        "d", 5, "prompt", [[]], [b"h2", b"h4"], handoff_id=token * 32, handoff_deadline=time.time() + 60
    )


@pytest.mark.parametrize("consumer_tp", [1, 2, 4, 8])
@pytest.mark.parametrize("shards", [1, 2, 4, 8])
def test_each_consumer_releases_its_logical_share_including_local_hits(consumer_tp, shards):
    # Replicated MLA and GQA, partitioned heads, and every divisible P8/D topology.
    backend = MemoryBackend()
    req = request()
    req.local_tokens = 5

    def worker(tp, rank):
        local_shards = min(tp, shards)
        logical_rank = rank // (tp // local_shards)
        owned = range(logical_rank * shards // local_shards, (logical_rank + 1) * shards // local_shards)
        layout = SimpleNamespace(
            store_tp=shards,
            writer_rank=rank % (tp // local_shards),
            replicated=tp > shards,
            state=False,
            chunk_size=4,
            hash_block_size=2,
            object_keys=lambda digest: tuple(f"{shard}@{digest}" for shard in owned),
            partial_digest=lambda digest, count: f"partial_{count}_{digest}",
        )
        common = SimpleNamespace(
            io=SimpleNamespace(backend=backend),
            request_state_layouts=lambda: (),
            prefix_layouts=lambda: [(0, layout, False)],
        )
        result = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_size=tp))
        result.handoff_store_tp = 8
        return result

    produced = Counter()
    for rank in range(8):
        keys = worker(8, rank)._plans(req, tail_only=False, writing=True, keys_only=True)
        produced.update(keys)
        backend.readable.update(keys)
        pin(backend, keys, 90000)
    assert produced and backend.soft_pins == produced
    consumed = Counter()
    for rank in range(consumer_tp):
        consumer = worker(consumer_tp, rank)
        keys = consumer._plans(req, tail_only=False, writing=False, keys_only=True)
        consumed.update(keys)
        consumer._release_handoff(req)
        expected = produced - consumed
        assert backend.soft_pins == expected
        consumer._release_handoff(req)  # A duplicate callback must not steal another rank's share.
        assert backend.soft_pins == expected
    assert consumed == produced and not backend.soft_pins


def test_shared_object_keeps_other_request_reference():
    backend = MemoryBackend()
    backend.readable.add("key")
    pin(backend, ["key", "key"], 90000)
    release = HandoffReleases(backend)
    release.release(request(), ["key"])
    release.release(request(), ["key"])
    assert backend.soft_pins == {"key": 1}
    release.release(request("b"), ["key"])
    assert not backend.soft_pins and backend.readable == {"key"}


@pytest.mark.parametrize("malformed", [False, True])
def test_partial_pin_failure_rolls_back_only_confirmed_successes(monkeypatch, malformed):
    backend = MemoryBackend()
    backend.readable.add("key")
    pin(backend, ["key"], 90000)
    native = backend.soft_pin_add

    def partial(keys, ttl):
        statuses = native(keys, ttl)
        return statuses[:1] if malformed else statuses

    monkeypatch.setattr(backend, "soft_pin_add", partial)
    with pytest.raises(RuntimeError, match="soft pin failed"):
        pin(backend, ["key", "missing"], 90000)
    assert backend.soft_pins == {"key": 1}


def test_ambiguous_release_is_not_retried(monkeypatch):
    backend = MemoryBackend()
    backend.readable.add("key")
    pin(backend, ["key", "key"], 90000)
    native = backend.soft_pin_dec
    calls = []

    def lost_reply(keys):
        calls.append(keys)
        native(keys)
        raise RuntimeError("lost reply")

    monkeypatch.setattr(backend, "soft_pin_dec", lost_reply)
    releases = HandoffReleases(backend)
    releases.release(request(), ["key"])
    releases.release(request(), ["key"])
    assert len(calls) == 1 and backend.soft_pins == {"key": 1}


def test_expired_handoff_does_not_release_recreated_pin():
    backend = MemoryBackend()
    backend.readable.add("key")
    pin(backend, ["key"], 90000)
    expired = request()
    expired.handoff_deadline = time.time() - 1
    HandoffReleases(backend).release(expired, ["key"])
    assert backend.soft_pins == {"key": 1}


@pytest.mark.parametrize("fail_copy", [False, True])
def test_unpin_runs_only_after_native_read_returns(monkeypatch, fail_copy):
    import ctypes

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_io import MemcacheStoreLayoutIO

    from .test_shared_io import plan

    backend = MemoryBackend()
    io = MemcacheStoreLayoutIO(backend)
    source = ctypes.create_string_buffer(b"abcdefgh", 8)
    destination = ctypes.create_string_buffer(8)
    write = io.begin([plan(source)], writing=True)
    io.copy(write)
    io.finish(write)
    pin(backend, ["shared-key"], 90000)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=SimpleNamespace(io=io)))
    monkeypatch.setattr(
        worker, "_plans", lambda *a, keys_only=False, **kw: ["shared-key"] if keys_only else [plan(destination)]
    )
    monkeypatch.setattr(backend, "batch_add_lease", lambda *a: pytest.fail("D acquired a framework read lease"))
    monkeypatch.setattr(backend, "batch_remove_lease", lambda *a: pytest.fail("D released a framework read lease"))
    native = backend.batch_copy

    def copy(*args):
        assert backend.soft_pins == {"shared-key": 1} and not backend.leases
        return -1 if fail_copy else native(*args)

    monkeypatch.setattr(backend, "batch_copy", copy)
    if fail_copy:
        with pytest.raises(RuntimeError, match="key read failed"):
            worker._restore(request())
        assert backend.soft_pins == {"shared-key": 1}
    else:
        worker._restore(request())
        assert not backend.soft_pins and destination.raw == source.raw
    assert not backend.leases
