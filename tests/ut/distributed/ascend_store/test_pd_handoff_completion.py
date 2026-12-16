# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import ParallelConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import ReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer
from vllm_ascend.distributed.kv_transfer.pd_pool.handoff import HandoffReleases, handoff_reference_count, pin
from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDMetadata, PoolPDRequest
from vllm_ascend.distributed.kv_transfer.pd_pool.parallel import PoolPDParallelConfig
from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

from .test_shared_io import MemoryBackend
from .test_shared_mla import mla
from .test_shared_transfer import step, transfer


def request(token="a"):
    return PoolPDRequest("d", 5, "prompt", [[]], [b"h2", b"h4"], handoff_id=token * 32)


@pytest.mark.parametrize("consumer_tp", [1, 2, 4, 8])
@pytest.mark.parametrize("shards", [1, 2, 4, 8])
@pytest.mark.parametrize("producer_pcp", [1, 2, 3])
def test_each_consumer_releases_its_logical_share_including_local_hits(consumer_tp, shards, producer_pcp):
    # Replicated MLA and GQA, partitioned heads, and every divisible P8/D topology.
    backend = MemoryBackend()
    req = request()
    req.local_tokens = 5

    def worker(tp, rank, pcp_size=1, pcp_rank=0):
        local_shards = min(tp, shards)
        logical_rank = rank // (tp // local_shards)
        owned = range(logical_rank * shards // local_shards, (logical_rank + 1) * shards // local_shards)
        layout = SimpleNamespace(
            store_tp=shards,
            local_tp=local_shards,
            writer_rank=rank % (tp // local_shards),
            replicated=tp > shards,
            state=False,
            specs={},
            chunk_size=4,
            hash_block_size=2,
            object_keys=lambda digest: tuple(f"{shard}@{digest}" for shard in owned),
            partial_digest=lambda digest, count: f"partial_{count}_{digest}",
        )
        common = object.__new__(SharedPoolTransfer)
        common.worker = SimpleNamespace(tp_size=tp, pcp_size=pcp_size, pcp_rank=pcp_rank, dcp_size=1)
        common.io = SimpleNamespace(backend=backend)
        common.request_state_layouts = lambda: ()
        common.prefix_layouts = lambda store_tp=None: [(0, layout, False)]
        result = PoolPDWorker(SimpleNamespace(shared_pool=common, tp_size=tp))
        result.handoff_store_tp = 8
        return result

    produced: Counter[str] = Counter()
    for pcp_rank in range(producer_pcp):
        for rank in range(8):
            keys = worker(8, rank, producer_pcp, pcp_rank)._plans(req, tail_only=False, writing=True, keys_only=True)
            produced.update(keys)
            backend.readable.update(keys)
            pin(backend, keys, 90000)
    assert produced and backend.soft_pins == produced
    assert set(produced.values()) == {8 // shards}
    consumed: Counter[str] = Counter()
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


@pytest.mark.parametrize("sizes", [(0, 1, None), (8, True, None), (8, 3, None), (8, 1, 3), (4, 1, 8)])
def test_invalid_handoff_reference_budget_is_rejected(sizes):
    store_tp, shards, consumer_tp = sizes
    with pytest.raises(ValueError, match="handoff"):
        handoff_reference_count(store_tp, shards, consumer_tp=consumer_tp)


def test_consumer_pcp_does_not_release_before_global_completion(monkeypatch):
    common = SimpleNamespace(worker=SimpleNamespace(pcp_size=2), io=SimpleNamespace(backend=MemoryBackend()))
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
    backend = common.io.backend
    backend.readable.add("state")
    pin(backend, ["state"], 90000)
    monkeypatch.setattr(worker, "_plans", lambda *a, **kw: ("state",))
    worker._release_handoff(request())
    assert backend.soft_pins == {"state": 1}
    worker._release_handoff(request(), completed=True)
    worker._release_handoff(request(), completed=True)
    assert not backend.soft_pins


def _handoff_producers(backend, pcp_size):
    handoff = PoolPDRequest("p", 7, "prompt", [[1, 2]], [b"h2", b"h4", b"h6"], handoff_ttl_s=60, handoff_id="c" * 32)
    workers, owned = [], []
    for pcp_rank in range(pcp_size):
        for tp_rank in range(4):
            common, _ = transfer(backend, 4, tp_rank, False, True)
            common.worker.pcp_size, common.worker.pcp_rank = pcp_size, pcp_rank
            worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
            worker.handoff_store_tp = 4
            worker.handoff_requests = [handoff]
            workers.append(worker)
            owned.append(set(worker._plans(handoff, tail_only=False, writing=True, keys_only=True)))
    return workers, owned


@pytest.mark.parametrize("pcp_size", [1, 2, 3])
@pytest.mark.parametrize("missing_kind", ["full", "tail"])
def test_handoff_rejects_missing_owned_objects_with_mock_soft_pins(monkeypatch, pcp_size, missing_kind):
    backend = MemoryBackend()
    # Match the native backend's temporary soft-pin stub: it cannot detect misses.
    monkeypatch.setattr(backend, "soft_pin_add", lambda keys, ttl: [0] * len(keys))
    workers, owned = _handoff_producers(backend, pcp_size)
    keys = set().union(*owned)
    missing = next(key for key in keys if ("partial_" in key) == (missing_kind == "tail"))
    backend.readable.update(keys - {missing})  # Warm hits plus one skipped/evicted object.
    owners = [worker for worker, local_keys in zip(workers, owned, strict=True) if missing in local_keys]
    assert len(owners) == 1
    try:
        for worker in workers:
            if worker is owners[0]:
                with pytest.raises(RuntimeError, match="handoff contains unreadable objects"):
                    worker.finish()
            else:
                worker.finish()  # A replica must check only its own elected keys.
            assert not worker.handoff_requests and not worker.tails
    finally:
        for worker in workers:
            worker.transfer.close()


@pytest.mark.parametrize("response", [[True], [True, False], RuntimeError("readability RPC failed")])
def test_handoff_readability_failure_precedes_pin(monkeypatch, response):
    backend = MemoryBackend()
    common, _ = transfer(backend, 4, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
    worker.handoff_requests = [request()]
    monkeypatch.setattr(worker, "_plans", lambda *a, **kw: ("first", "second"))
    monkeypatch.setattr(backend, "soft_pin_add", lambda *a: pytest.fail("pinned an unverified handoff"))

    def query(keys):
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(backend, "batch_is_readable", query)
    try:
        with pytest.raises(RuntimeError):
            worker.finish()
        assert not worker.handoff_requests
    finally:
        common.close()


def test_handoff_checks_unique_keys_but_preserves_reference_shares(monkeypatch):
    backend = MemoryBackend()
    backend.readable.add("mla")
    common, _ = transfer(backend, 4, 0, False, True)
    worker = PoolPDWorker(SimpleNamespace(shared_pool=common))
    worker.handoff_requests = [replace(request(), handoff_ttl_s=60)]
    queries = []
    monkeypatch.setattr(worker, "_plans", lambda *a, **kw: ("mla",) * 4)
    monkeypatch.setattr(backend, "batch_is_readable", lambda keys: queries.append(keys) or [True] * len(keys))
    try:
        worker.finish()
        assert queries == [["mla"]] and backend.soft_pins == {"mla": 4}
    finally:
        common.close()


class _WorkerResponseQueue:
    def __init__(self):
        self.response = Future()

    def readable(self):
        return self.response.done()

    def dequeue(self, timeout=None):
        return self.response.result(timeout)


def _collect_worker_outputs(worker_count):
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    queues = [_WorkerResponseQueue() for _ in range(worker_count)]
    messages = []
    executor = SimpleNamespace(
        rpc_broadcast_mq=SimpleNamespace(enqueue=messages.append),
        response_mqs=queues,
        futures_queue=deque(),
        is_failed=False,
        vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_fault_tolerance=False)),
    )
    future = MultiprocExecutor.collective_rpc(
        executor,
        "execute_model",
        unique_reply_rank=0,
        non_block=True,
        kv_output_aggregator=KVOutputAggregator(worker_count),
    )
    assert messages[0][-1] is None  # Even with output rank 0, every worker must reply.
    return future, queues


@pytest.mark.parametrize("pcp_size", [2, 3])
@pytest.mark.parametrize("fail_last", [False, True])
def test_core_waits_for_last_pcp_writer_before_returning_handoff_step(monkeypatch, pcp_size, fail_last):
    from vllm.v1.executor.multiproc_executor import WorkerProc
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    backend = MemoryBackend()
    workers, owned = _handoff_producers(backend, pcp_size)
    backend.readable.update(set().union(*owned))
    # Delay an elected owner outside PCP rank 0, rather than an idle replica.
    delayed = next(index for index in range(4, len(workers)) if owned[index])
    future, queues = _collect_worker_outputs(len(workers))
    success, failure = WorkerProc.ResponseStatus.SUCCESS, WorkerProc.ResponseStatus.FAILURE
    try:
        for index, worker in enumerate(workers):
            if index != delayed:
                worker.finish()
                output = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
                queues[index].response.set_result((success, output))
        assert not future.poll() and not future.done()
        if fail_last:
            backend.readable.remove(next(iter(owned[delayed])))
            with pytest.raises(RuntimeError, match="unreadable objects"):
                workers[delayed].finish()
            queues[delayed].response.set_result((failure, "handoff publication failed"))
            assert future.poll()
            with pytest.raises(RuntimeError, match="Worker failed"):
                future.result()
        else:
            workers[delayed].finish()
            output = ModelRunnerOutput.with_kv_conn_output_only(KVConnectorOutput())
            queues[delayed].response.set_result((success, output))
            assert future.poll() and future.result() is not None
        assert not workers[delayed].handoff_requests
    finally:
        for worker in workers:
            worker.transfer.close()


@pytest.mark.parametrize("producer_pcp", [2, 3])
@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize("family", ["gqa", "mla"])
def test_pcp_publication_lookup_restore_and_reference_drain(monkeypatch, producer_pcp, layerwise, family):
    """Exercise one full/tail publication and two independently pinned handoffs."""
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Event=lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None)),
        raising=False,
    )
    backend = MemoryBackend()
    references = []
    producers = []

    def create(tp, rank, source):
        common, caches = transfer(backend, tp, rank, layerwise, source)
        if family == "mla":
            layout, caches = mla(tp, rank, source)
            worker = common.worker
            common.close()
            worker.kv_cache_config.kv_cache_groups = [
                SimpleNamespace(layer_names=list(caches), kv_cache_spec=next(iter(layout.specs.values())))
            ]
            common = SharedPoolTransfer(worker)
            common.register(caches)
        if source:
            for tensors in caches.values():
                for value in tensors:
                    value[4:6] = value[2:4] + 11
        references.append((common, caches))
        return common, caches

    source = PoolPDParallelConfig(tp_size=4, pcp_size=producer_pcp)
    handoff = PoolPDRequest(
        "p",
        7,
        "prompt",
        [[1, 2]],
        [b"h2", b"h4", b"h6"],
        handoff_ttl_s=60,
        handoff_id="a" * 32,
        producer_parallel=source,
    )
    for pcp_rank in range(producer_pcp):
        for rank in range(4):
            common, caches = create(4, rank, True)
            common.worker.pcp_size, common.worker.pcp_rank = producer_pcp, pcp_rank
            producer = PoolPDWorker(SimpleNamespace(shared_pool=common))
            producer.handoff_store_tp = 4
            full = ReqMeta(
                "p", block_ids_by_group=[[1, 2]], block_hashes=handoff.block_hashes, can_save=True, save_end_token=4
            )
            producer.prepare(PoolPDMetadata(step(full), tails=[handoff]))
            if layerwise:
                for owner in caches:
                    producer.save_layer(owner)
            producer.finish()
            producers.append(producer)
    layout = common.layouts[0]
    produced = Counter(backend.soft_pins)
    assert len(produced) == 2 * layout.store_tp  # One full and one partial object per head shard.
    assert set(produced.values()) == {4 // layout.store_tp}
    assert common.lookup(7, handoff.block_hashes) == 4
    missing = next(key for key in produced if "partial_" not in key)
    backend.readable.remove(missing)
    assert common.lookup(7, handoff.block_hashes) == 0
    backend.readable.add(missing)
    second_handoff = replace(handoff, request_id="p2", handoff_id="b" * 32)
    for producer in producers:
        producer.handoff_requests = [second_handoff]
        producer._protect_handoffs()
        producer.handoff_requests.clear()
    # A new handoff to an already published object needs independent pins,
    # even though it performs no new payload copy.
    assert backend.soft_pins == produced + produced
    consumed = Counter()
    consumers = []
    for rank in range(2):
        common, _ = create(2, rank, False)
        expected, _ = create(2, rank, True)
        consumer = PoolPDWorker(SimpleNamespace(shared_pool=common))
        consumer.handoff_store_tp = 4
        consumed.update(consumer._plans(handoff, tail_only=False, writing=False, keys_only=True))
        consumer._restore(handoff)
        wanted_pins = produced + produced - consumed
        assert backend.soft_pins == wanted_pins
        consumer._release_handoff(handoff)
        assert backend.soft_pins == wanted_pins
        consumers.append(consumer)
        for owner, components in common.layouts[0].component_views.items():
            for (_, actual), (_, wanted) in zip(components, expected.layouts[0].component_views[owner], strict=True):
                torch.testing.assert_close(actual[1], wanted[1], rtol=0, atol=0)
                actual_tail = actual[2].permute(1, 0, 2, 3).reshape(actual.shape[2], 4, -1)
                expected_tail = wanted[2].permute(1, 0, 2, 3).reshape(wanted.shape[2], 4, -1)
                torch.testing.assert_close(actual_tail[:, :3], expected_tail[:, :3], rtol=0, atol=0)
                assert torch.all(actual_tail[:, 3:] == (-7 if family == "mla" else -99))
    assert consumed == produced and backend.soft_pins == produced
    for consumer in consumers:
        consumer._release_handoff(second_handoff)
    assert not backend.soft_pins and not backend.leases
    for common, _ in references:
        common.close()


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


def glm_pcp_transfer(
    backend,
    tp,
    rank,
    pcp,
    pcp_rank,
    source,
    layerwise,
    *,
    kv_dtype,
    mtp=False,
    orientation="SD",
    num_blocks=4,
    store_tp=None,
):
    """GLM's concrete spec families and registered padded CPU views.

    Reduced dimensions keep this a byte-mapping test. No model, attention op,
    collective or native MemCache implementation is simulated as having run.
    """
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
    from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec, AscendMLAAttentionSpec
    from vllm_ascend.models.glm5next.cache_views import view_compressed_indexer_cache
    from vllm_ascend.utils import vllm_version_is

    common, _ = transfer(backend, tp, rank, layerwise, source)
    worker = common.worker
    common.close()
    config = worker.vllm_config
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        distributed_executor_backend="mp",
    )
    config.speculative_config = (
        SimpleNamespace(method="mtp", num_speculative_tokens=3, use_eagle=lambda: True) if mtp else None
    )
    config.compilation_config = SimpleNamespace(static_forward_context={})
    config.kv_events_config = None
    config.kv_transfer_config.kv_role = "kv_producer" if source else "kv_consumer"
    config.kv_transfer_config.kv_connector_extra_config["backend"] = "memcache"
    if store_tp is not None:
        config.kv_transfer_config.kv_connector_extra_config["store_tp_size"] = store_tp
    worker.pcp_size, worker.pcp_rank = pcp, pcp_rank
    blocks, caches, groups = num_blocks, {}, []

    def add(name, spec, tensors, draft=False):
        caches[name] = tensors
        groups.append(SimpleNamespace(layer_names=[name], kv_cache_spec=spec))
        config.compilation_config.static_forward_context[name] = SimpleNamespace(is_draft_layer=draft)

    def attention_caches(prefix, draft=False):
        main_dtype = torch.float8_e4m3fn if kv_dtype == torch.float8_e4m3fn else torch.bfloat16
        main = AscendMLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=8,
            dtype=main_dtype,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
            is_draft=draft,
        )
        backing = torch.full((blocks * 2, 20), -9, dtype=torch.bfloat16).to(main.dtype)
        view = backing.as_strided((blocks * 2, 2, 1, 8), (20, 8, 8, 1))
        if source:
            view.copy_(torch.arange(view.numel()).reshape(view.shape).to(main.dtype))
        empty_rope = view[..., :0]
        add(prefix + ".attn", main, (view, empty_rope), draft)
        indexer = AscendMLAAttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=3,
            dtype=kv_dtype,
            model_version="glm5_next",
            indexes_kv_by_block_stride=True,
            tokens_per_state=4,
            scale_dim=0 if kv_dtype == torch.bfloat16 else 1,
            scale_dtype=torch.float32 if kv_dtype == torch.float8_e4m3fn else torch.float16,
            # The unscaled BF16 view must exactly fill its slot. Only the
            # quantized data/scale path supports padded kernel pages here.
            page_size_padded=None if kv_dtype == torch.bfloat16 else 32,
            is_draft=draft,
        )
        raw = torch.full((blocks * indexer.page_size_bytes,), 0xA5, dtype=torch.uint8)
        views = view_compressed_indexer_cache(
            prefix + ".indexer",
            indexer,
            raw,
            SimpleNamespace(get_kv_cache_shape=lambda b, t, h, d: (b, t, h, d)),
            4,
        )
        if source:
            for i, value in enumerate(views):
                value.copy_((torch.arange(value.numel()).reshape(value.shape) + i + 1).to(value.dtype))
        add(prefix + ".indexer", indexer, views, draft)
        ring_capacity = 7 if mtp else 4
        tail = AscendIndexerKPoolTailSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=3,
            dtype=torch.float32,
            sliding_window=4,
            compress_ratio=4,
            ring_capacity=ring_capacity,
        )
        ring_backing = torch.full((blocks, ring_capacity * 6 + 8), -9.0)
        ring = ring_backing.as_strided((blocks, ring_capacity, 6), (ring_capacity * 6 + 8, 6, 1))
        if source:
            ring.copy_(torch.arange(ring.numel()).reshape(ring.shape))
        add(prefix + ".tail", tail, (ring,), draft)

    attention_caches("model.layers.0")
    # KDA uses TP-major, PCP-minor head order. 24 heads exercise PCP2/3
    # with P TP4 and D TP1/2/4, without fractional heads.
    parallel_size, parallel_rank = tp * pcp, rank * pcp + pcp_rank
    heads, dim, rows = 24 // parallel_size, 2, 6 if mtp else 3
    width = 3 * heads * dim
    conv_shape = (rows, width) if orientation == "SD" else (width, rows)
    spec = LegacyMambaSpec(
        block_size=4,
        shapes=(conv_shape, (heads, dim, dim)),
        dtypes=(torch.bfloat16, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="align",
    )
    if not vllm_version_is("0.34.0"):
        from vllm.model_executor.layers.mamba.mamba_utils import create_conv_temporal_state_spec

        spec = create_conv_temporal_state_spec(spec, {key: heads * dim for key in ("q", "k", "v")})
    size, stride = spec.state_content_size_bytes, spec.state_content_size_bytes + 64
    backing = torch.full((blocks * stride,), 0xA5, dtype=torch.uint8)
    conv = torch.empty(0, dtype=torch.bfloat16).set_(
        backing.untyped_storage(),
        0,
        (blocks, *conv_shape),
        (stride // 2, conv_shape[1], 1),
    )
    recurrent = torch.empty(0, dtype=torch.float32).set_(
        backing.untyped_storage(),
        rows * width * 2 // 4,
        (blocks, heads, dim, dim),
        (stride // 4, dim * dim, dim, 1),
    )
    if source:
        projection = torch.cat(
            [torch.arange(parallel_rank * heads * dim, (parallel_rank + 1) * heads * dim) + 100 * i for i in range(3)]
        )
        history = projection[None, :] + torch.arange(rows)[:, None]
        values = torch.arange(parallel_rank * heads * dim * dim, (parallel_rank + 1) * heads * dim * dim)
        for block in range(blocks):
            conv[block].copy_((history if orientation == "SD" else history.T) + block * 10)
            recurrent[block].copy_(values.reshape(heads, dim, dim) + block * 10)
    add("model.layers.1.kda", spec, (conv, recurrent))
    if mtp:
        attention_caches("draft.layers.2", True)
    worker.kv_cache_config = SimpleNamespace(num_blocks=blocks, kv_cache_groups=groups)
    common = SharedPoolTransfer(worker)
    common.register(caches)
    # Preserve the backing to inspect untouched allocator padding in tests.
    return common, caches, backing.reshape(blocks, stride)[:, size:]


@pytest.mark.parametrize("producer_pcp,consumer_tp", [(2, 1), (2, 2), (3, 2), (3, 4)])
@pytest.mark.parametrize("cache_end", [4, 5, 7, 8, 9])
@pytest.mark.parametrize(
    "layerwise,mtp,kv_dtype,orientation",
    [
        (False, False, torch.bfloat16, "SD"),
        (True, False, torch.int8, "DS"),
        (True, True, torch.float8_e4m3fn, "SD"),
    ],
)
def test_glm_pcp_all_cache_components_restore_and_drain(
    monkeypatch,
    producer_pcp,
    consumer_tp,
    cache_end,
    layerwise,
    mtp,
    kv_dtype,
    orientation,
):
    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import validate_shared_pool

    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", orientation)
    get_conv_state_layout.cache_clear()
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(Event=lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None))
    )
    backend, commons, schemas = MemoryBackend(), [], set()
    producers, consumers = [], []
    source = PoolPDParallelConfig(4, producer_pcp)
    hashes = [bytes([i]) for i in range(1, 9)]
    request = PoolPDRequest(
        "p",
        cache_end + 1,
        "original",
        [[1, 2, 3], [1, 2, 3], [1], [1, 2, 3]] + ([[1, 2, 3], [1, 2, 3], [1]] if mtp else []),
        hashes,
        cache_tokens=cache_end,
        handoff_ttl_s=60,
        handoff_id="c" * 32,
        producer_parallel=source,
    )
    try:
        for pcp_rank in range(producer_pcp):
            for rank in range(4):
                common, caches, padding = glm_pcp_transfer(
                    backend,
                    4,
                    rank,
                    producer_pcp,
                    pcp_rank,
                    True,
                    layerwise,
                    kv_dtype=kv_dtype,
                    mtp=mtp,
                    orientation=orientation,
                )
                commons.append(common)
                validate_shared_pool(common.worker.vllm_config, common.worker.kv_cache_config)
                manifest = common.describe_groups()
                assert manifest["pcp_compatible"] and not manifest["pcp_replica_compatible"]
                state_component = next(item for item in manifest["components"] if item["kind"] == "recurrent")
                assert state_component["pcp_ownership"] == "head_state"
                assert state_component["head_shards"] == 4 * producer_pcp
                assert state_component["global_state_heads"] == 24
                schemas.add(manifest["pcp_handoff_schema"])
                writer = PoolPDWorker(SimpleNamespace(shared_pool=common))
                writer.handoff_store_tp = 4
                full = ReqMeta(
                    "p",
                    block_ids_by_group=request.block_ids,
                    block_hashes=hashes,
                    can_save=True,
                    save_end_token=cache_end // 4 * 4,
                )
                writer.prepare(PoolPDMetadata(step(full), tails=[request]))
                if layerwise:
                    for owner in caches:
                        writer.save_layer(owner)
                writer.finish()
                producers.append(writer)
                assert torch.all(padding == 0xA5)
        pinned = Counter(backend.soft_pins)
        state_keys = [key for key in pinned if "shared_v1_state_" in key]
        assert len(state_keys) == 4 * producer_pcp
        assert {pinned[key] for key in state_keys} == {1}
        assert all(len(value) > 0 for value in backend.objects.values())
        second = replace(request, request_id="p2", handoff_id="d" * 32)
        for writer in producers:
            writer.handoff_requests = [second]
            writer._protect_handoffs()
            writer.handoff_requests.clear()
        assert backend.soft_pins == pinned + pinned
        for rank in range(consumer_tp):
            consumer, actual, padding = glm_pcp_transfer(
                backend,
                consumer_tp,
                rank,
                1,
                0,
                False,
                layerwise,
                kv_dtype=kv_dtype,
                mtp=mtp,
                orientation=orientation,
            )
            expected, wanted, _ = glm_pcp_transfer(
                backend,
                consumer_tp,
                rank,
                1,
                0,
                True,
                layerwise,
                kv_dtype=kv_dtype,
                mtp=mtp,
                orientation=orientation,
            )
            commons.extend((consumer, expected))
            assert consumer.describe_groups()["pcp_handoff_schema"] in schemas
            receiver = PoolPDWorker(SimpleNamespace(shared_pool=consumer))
            consumers.append(receiver)
            receiver.handoff_store_tp = 4
            incoming = replace(request, block_ids=[list(ids) for ids in request.block_ids])
            incoming.block_ids[2] = [2]
            if mtp:
                incoming.block_ids[6] = [2]
            if rank == consumer_tp - 1:
                missing = state_keys[-1]
                backend.readable.remove(missing)
                protected = backend.soft_pins
                with pytest.raises(RuntimeError, match="key read failed"):
                    receiver._restore(incoming)
                assert backend.soft_pins == protected
                backend.readable.add(missing)
            receiver._restore(incoming)
            receiver._release_handoff(incoming)  # Duplicate completion cannot unpin twice.
            for name, tensors in actual.items():
                if name.endswith("kda"):
                    block = (cache_end - 1) // 4 + 1
                    for value, reference in zip(tensors, wanted[name], strict=True):
                        torch.testing.assert_close(value[block], reference[block], rtol=0, atol=0)
                elif name.endswith("tail"):
                    torch.testing.assert_close(tensors[0][2], wanted[name][0][1], rtol=0, atol=0)
                else:
                    ratio = 4 if name.endswith("indexer") else 1
                    for value, reference in zip(tensors, wanted[name], strict=True):
                        if not value.numel():
                            continue
                        for token in range(cache_end // ratio):
                            block, row = divmod(token, 4 // ratio)
                            kernel, offset = divmod(row, value.shape[1])
                            page = (block + 1) * (4 // ratio // value.shape[1]) + kernel
                            assert torch.equal(
                                value[page, offset].view(torch.uint8), reference[page, offset].view(torch.uint8)
                            )
            assert torch.all(padding == 0xA5)
        assert len(schemas) == 1
        assert backend.soft_pins == pinned
        local_hit = replace(second, local_tokens=cache_end, block_ids=[[] for _ in request.block_ids])
        for receiver in consumers:
            receiver._restore(local_hit)
            receiver._release_handoff(local_hit)
        assert not backend.soft_pins and not backend.leases
    finally:
        for common in commons:
            common.close()
        get_conv_state_layout.cache_clear()


def test_glm_pcp_state_bindings_are_per_source_and_keep_local_registration(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout

    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()
    common, _, _ = glm_pcp_transfer(
        MemoryBackend(),
        2,
        0,
        1,
        0,
        False,
        False,
        kv_dtype=torch.bfloat16,
    )
    try:
        local = common.layouts[3]
        two = common.state_layout_for_source(local, PoolPDParallelConfig(4, 2))
        three = common.state_layout_for_source(local, PoolPDParallelConfig(4, 3))
        assert (local.store_tp, two.store_tp, three.store_tp) == (4, 8, 12)
        assert (len(two.local_shards), len(three.local_shards)) == (4, 6)
        assert common.layouts[3] is local
        assert common.state_layout_for_source(local, PoolPDParallelConfig(4, 2)) is two
        assert common.state_layout_for_source(local, PoolPDParallelConfig(4)) is local
        assert two.global_state_schema() == three.global_state_schema() == local.global_state_schema()
        for name in local.registered_caches:
            for original, bound in zip(local.registered_caches[name], two.registered_caches[name], strict=True):
                assert original is bound
        with pytest.raises(ValueError, match="global state head"):
            common.state_layout_for_source(local, PoolPDParallelConfig(4, 5))
    finally:
        common.close()
        get_conv_state_layout.cache_clear()


@pytest.mark.parametrize("layerwise,mtp,local_hit", [(False, False, False), (True, True, True)])
def test_glm_pcp_connector_registration_handoff_and_mixed_source_completion(
    tmp_path, monkeypatch, layerwise, mtp, local_hit
):
    """Integrate the real PD facade, registration RPC and two source PCP sizes.

    Native worker construction and the ordinary allocation planner are replaced
    with CPU fixtures. PD scheduling, Core Request truncation, JSON handoff,
    MP-style metadata pickle, shared descriptors and copies run their real code.
    This does not start workers, a proxy, model code or a native MemCache client.
    """
    import ctypes
    import json
    import pickle
    from types import MethodType
    from unittest.mock import MagicMock

    from vllm import SamplingParams
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.model_executor.layers.mamba.mamba_utils import get_conv_state_layout
    from vllm.v1.request import Request, RequestStatus

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import lookup_key
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker
    from vllm_ascend.distributed.kv_transfer.pd_pool import connector as facade
    from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import prompt_digest

    monkeypatch.setenv("VLLM_SSM_CONV_STATE_LAYOUT", "SD")
    get_conv_state_layout.cache_clear()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(Event=lambda: SimpleNamespace(record=lambda: None, synchronize=lambda: None)),
        raising=False,
    )
    monkeypatch.setattr(
        lookup_key,
        "get_zmq_rpc_path_lookup",
        lambda config: f"ipc://{tmp_path}/{config.kv_transfer_config.engine_id}",
    )
    # Physical geometry is supplied by the fixture; resolving Core allocator
    # geometry is covered separately and does not require a device here.
    monkeypatch.setattr(facade, "resolve_kv_cache_block_sizes", lambda *_: (4, 2))
    backend, pools, connectors = MemoryBackend(), {}, []

    def worker_pool(config, use_layerwise, cache_config):
        assert use_layerwise is False  # Never enter legacy LayerwiseKVPoolWorker.
        pool = pools[id(config)]
        assert pool.kv_cache_config is cache_config
        return pool

    def scheduler_pool(config, use_layerwise, cache_config):
        assert use_layerwise is False
        pool = MagicMock()
        pool.shared_groups = lookup_key.get_shared_groups(config, cache_config)
        pool.hash_block_size, pool.shared_mtp_lookahead = 2, 3 if mtp else 0
        pool.client = None
        pool.get_num_new_matched_tokens.return_value = (0, False)
        pool.build_connector_meta.return_value = step()
        return pool

    monkeypatch.setattr(facade, "KVPoolWorker", worker_pool)
    monkeypatch.setattr(facade, "KVPoolScheduler", scheduler_pool)

    def create_worker(tp, rank, pcp, pcp_rank, source):
        initial, caches, _ = glm_pcp_transfer(
            backend, tp, rank, pcp, pcp_rank, source, layerwise, kv_dtype=torch.int8, mtp=mtp, num_blocks=7
        )
        pool = initial.worker
        initial.close()
        config = pool.vllm_config
        pool.kv_role = config.kv_transfer_config.kv_role
        config.parallel_config.rank = pcp_rank * tp + rank
        config.parallel_config.cp_kv_cache_interleave_size = 1
        config.num_hash_lookahead_tokens = 3 if mtp else 0
        config.kv_transfer_config.engine_id = f"p{pcp}" if source else "d"
        config.kv_transfer_config.kv_connector_extra_config["background_pd_receive"] = layerwise
        pool.shared_pool = SharedPoolTransfer(pool)
        pool.register_kv_caches = MethodType(BaseKVPoolWorker.register_kv_caches, pool)
        pool.build_connector_worker_meta = MethodType(BaseKVPoolWorker.build_connector_worker_meta, pool)
        pool.shutdown = pool.shared_pool.close
        pools[id(config)] = pool
        connector = facade.LayerwisePoolConnector(config, KVConnectorRole.WORKER, pool.kv_cache_config)
        connectors.append(connector)
        connector.register_kv_caches(caches)
        return connector, caches

    def create_scheduler(worker):
        pool = worker.worker.pool
        connector = facade.LayerwisePoolConnector(pool.vllm_config, KVConnectorRole.SCHEDULER, pool.kv_cache_config)
        connectors.append(connector)
        return connector

    def core_request(rid, params):
        req = Request(
            rid,
            prompt_token_ids=list(range(8)),
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
        )
        req.kv_transfer_params = params
        req.block_hashes.extend(bytes([i]) for i in range(1, 5))
        return req

    def blocks_at(offset):
        return [[1 + offset, 2 + offset], [1 + offset, 2 + offset], [1 + offset], [1 + offset, 2 + offset]] + (
            [[1 + offset, 2 + offset], [1 + offset, 2 + offset], [1 + offset]] if mtp else []
        )

    def output(scheduled=None, blocks=None):
        return SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids=set(),
            num_scheduled_tokens=scheduled or {},
            kv_connector_block_state=SimpleNamespace(get_block_ids=lambda _: blocks),
        )

    try:
        handoffs, hashes = [], []
        for pcp in (2, 3):
            writers = [create_worker(4, rank, pcp, cp_rank, True) for cp_rank in range(pcp) for rank in range(4)]
            producer = create_scheduler(writers[0][0])
            req = core_request(f"p{pcp}", {"do_remote_decode": True})
            original_digest = prompt_digest(req)
            producer.on_new_request(req)
            assert list(req.prompt_token_ids) == list(range(7))
            producer.get_num_new_matched_tokens(req, 0)
            full = ReqMeta(
                req.request_id,
                block_ids_by_group=blocks_at(0),
                block_hashes=req.block_hashes,
                can_save=True,
                save_end_token=4,
                event_id=pcp,
            )
            producer.scheduler.pool.build_connector_meta.return_value = step(full)
            metadata = producer.build_connector_meta(output({req.request_id: 7}, blocks_at(0)))
            assert metadata.tails[0].prompt_tokens == 8 and metadata.tails[0].cache_tokens == 7
            assert metadata.tails[0].prompt_digest == original_digest
            assert metadata.tails[0].producer_parallel == PoolPDParallelConfig(4, pcp)
            ack = None
            for connector, caches in writers:
                connector.bind_connector_metadata(pickle.loads(pickle.dumps(metadata)))
                connector.start_load_kv(None)
                for owner in caches:
                    connector.wait_for_layer_load(owner)
                    connector.save_kv_layer(owner, None, None)
                connector.wait_for_save()
                part = connector.build_connector_worker_meta()
                assert part is not None
                ack = part if ack is None else ack.aggregate(part)
                connector.clear_connector_metadata()
            assert ack.completed_events == {pcp: 4 * pcp}
            req.status = RequestStatus.FINISHED_LENGTH_CAPPED
            _, wire = producer.request_finished_all_groups(req, blocks_at(0))
            handoffs.append(json.loads(json.dumps(wire)))
            hashes.append(list(req.block_hashes))

        assert handoffs[0]["pool_pd_pcp_schema"] == handoffs[1]["pool_pd_pcp_schema"]
        assert handoffs[0]["pool_pd_schema"] != handoffs[1]["pool_pd_schema"]
        assert handoffs[0]["pool_pd_handoff_id"] != handoffs[1]["pool_pd_handoff_id"]
        readers = [create_worker(2, rank, 1, 0, False)[0] for rank in range(2)]
        decoder = create_scheduler(readers[0])
        assert decoder.scheduler.pcp_handoff_schema == handoffs[0]["pool_pd_pcp_schema"]
        assert decoder.target_groups == tuple(range(7 if mtp else 4))
        assert 2 not in decoder.prefix_groups  # Transient ring is not an ordinary prefix hit.
        bad = core_request("bad", {**handoffs[0], "pool_pd_pcp_schema": "0" * 64})
        with pytest.raises(ValueError, match="matching registered"):
            decoder.get_num_new_matched_tokens(bad, 0)
        assert not decoder.scheduler.matches and not decoder.scheduler.receives
        for index, wire in enumerate(handoffs):
            req = core_request(f"d{index}", json.loads(json.dumps(wire)))
            req.block_hashes[:] = hashes[index]
            local = 7 if local_hit and index else 0
            assert decoder.get_num_new_matched_tokens(req, local) == (7 - local, not local)
            blocks = blocks_at(2 * index) if not local else [[] for _ in blocks_at(0)]
            allocated = SimpleNamespace(
                get_block_ids=lambda blocks=blocks: blocks,
                get_unhashed_block_ids_all_groups=lambda blocks=blocks: blocks,
            )
            decoder.update_state_after_alloc(req, allocated, 7 - local)
            assert decoder.get_loaded_kv_cache_group_ids(req) == (
                decoder.prefix_groups if local else decoder.target_groups
            )
            req.kv_transfer_params["pool_pd_parallel"]["pcp_size"] = 99
        metadata = decoder.build_connector_meta(output())
        requests = sorted(metadata.receives + metadata.releases, key=lambda req: req.request_id)
        assert [req.producer_parallel.pcp_size for req in requests] == [2, 3]
        assert not decoder.scheduler.receives and not decoder.scheduler.releases
        for reader in readers:
            delivered = pickle.loads(pickle.dumps(metadata))
            reader.bind_connector_metadata(delivered)
            reader.start_load_kv(None)
            for future in reader.worker.receives.values():
                future.result(timeout=5)
            reader.wait_for_save()
            result = reader.get_transfer_results(set())
            assert result.finished_recving == {req.request_id for req in metadata.receives}
            assert not result.failed_recving
            assert reader.get_finished(set()) == (set(), set())
            for req in delivered.receives:
                for plan in reader.worker._plans(req, tail_only=False, writing=False):
                    payload = bytes(backend.objects[plan.key])
                    for part in plan.ranges:
                        assert (
                            ctypes.string_at(part.address, part.size) == payload[part.offset : part.offset + part.size]
                        )
            state = reader.worker.transfer.layouts[3]
            assert (state.store_tp, state.local_tp) == (4, 2)
            assert {size for _, size in reader.worker.transfer._source_state_layouts} == {8, 12}
            reader.clear_connector_metadata()
        assert not backend.soft_pins and not backend.leases
    finally:
        for connector in reversed(connectors):
            connector.shutdown()
        get_conv_state_layout.cache_clear()
    assert not backend.registered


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
