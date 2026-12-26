# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""vLLM v0.27.1 contract tests for native NPU KV offloading."""

import inspect
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu as cpu_npu_mod
import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu as npu_mod
import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnectorWorker,
)


def test_npu_worker_routes_store_and_load_by_direction() -> None:
    calls = []

    class FakeHandler:
        def __init__(self, direction):
            self.direction = direction

        def transfer_async(self, job_id, src_spec, dst_spec):
            calls.append((self.direction, job_id, src_spec, dst_spec))
            return True

    worker = npu_mod.NPUOffloadingWorker.__new__(npu_mod.NPUOffloadingWorker)
    worker._store_handler = FakeHandler("store")  # type: ignore[assignment]
    worker._load_handler = FakeHandler("load")  # type: ignore[assignment]

    assert worker.submit_store(1, "npu", "cpu")
    assert worker.submit_load(2, "cpu", "npu")
    assert calls == [
        ("store", 1, "npu", "cpu"),
        ("load", 2, "cpu", "npu"),
    ]


def test_npu_worker_routes_expedited_load_and_lifecycle_methods() -> None:
    calls: list[tuple[Any, ...]] = []

    class FakeHandler:
        def __init__(self, name: str, finished: list[str]):
            self.name = name
            self._finished = finished

        def transfer_async(self, job_id, src_spec, dst_spec):
            calls.append(("transfer", self.name, job_id, src_spec, dst_spec))
            return True

        def get_finished(self):
            calls.append(("get_finished", self.name))
            return list(self._finished)

        def wait(self, job_ids):
            calls.append(("wait", self.name, set(job_ids)))

        def make_compute_wait(self, job_ids):
            calls.append(("make_compute_wait", self.name, set(job_ids)))

        def shutdown(self):
            calls.append(("shutdown", self.name))

    worker = npu_mod.NPUOffloadingWorker.__new__(npu_mod.NPUOffloadingWorker)
    worker._store_handler = FakeHandler("store", ["s1"])  # type: ignore[assignment]
    worker._load_handler = FakeHandler("load", ["l1"])  # type: ignore[assignment]
    worker._expedited_load_handler = FakeHandler("expedited", ["e1"])  # type: ignore[assignment]
    worker._mmap_region = None
    worker._pinned_tensors = []
    worker._pinned_registration = None

    assert worker.submit_load(2, "cpu", "npu", expedited=False)
    assert worker.submit_load(3, "cpu", "npu", expedited=True)
    assert worker.get_finished() == ["s1", "l1", "e1"]
    worker.wait({3})
    worker.make_compute_wait({3})
    worker.shutdown()

    assert calls == [
        ("transfer", "load", 2, "cpu", "npu"),
        ("transfer", "expedited", 3, "cpu", "npu"),
        ("get_finished", "store"),
        ("get_finished", "load"),
        ("get_finished", "expedited"),
        ("wait", "store", {3}),
        ("wait", "load", {3}),
        ("wait", "expedited", {3}),
        ("make_compute_wait", "store", {3}),
        ("make_compute_wait", "load", {3}),
        ("make_compute_wait", "expedited", {3}),
        ("shutdown", "store"),
        ("shutdown", "load"),
        ("shutdown", "expedited"),
    ]


def test_npu_worker_expedited_load_does_not_serialize_behind_regular_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    created_streams: list[Any] = []
    created_events: list[Any] = []

    class FakeStream:
        def __init__(self) -> None:
            self.waited_events: list[Any] = []
            self.waited_streams: list[Any] = []
            self.synced = False
            created_streams.append(self)

        def wait_event(self, event: Any) -> None:
            self.waited_events.append(event)

        def wait_stream(self, stream: Any) -> None:
            self.waited_streams.append(stream)

        def synchronize(self) -> None:
            self.synced = True

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.done = False
            self.synced = False
            self.recorded_stream: Any = None
            created_events.append(self)

        def record(self, stream: Any) -> None:
            self.recorded_stream = stream

        def query(self) -> bool:
            return self.done

        def synchronize(self) -> None:
            self.synced = True
            self.done = True

        def elapsed_time(self, other: Any) -> float:
            return 1.5

    def _make_handler() -> cpu_npu_mod.SingleDirectionNPUOffloadingHandler:
        handler = cpu_npu_mod.SingleDirectionNPUOffloadingHandler.__new__(
            cpu_npu_mod.SingleDirectionNPUOffloadingHandler
        )
        handler.src_tensors = []
        handler.dst_tensors = []
        handler.npu_to_cpu = False
        handler.kv_cache_groups_data_refs = []
        handler.src_blocks_per_chunk = 1
        handler.dst_blocks_per_chunk = 1
        handler.direction = cpu_npu_mod.DIRECTION_H2D
        handler._transfers_by_id = {}
        handler._transfers = cpu_npu_mod.deque()
        handler._stream_pool = []
        handler._event_pool = []
        handler._buffer_pool = []
        monkeypatch.setattr(
            handler,
            "_pointer_descriptors",
            lambda _dev, _cpu: (
                torch.zeros(1, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int64),
                torch.tensor([64], dtype=torch.int64),
                1,
                64,
            ),
        )
        return handler

    monkeypatch.setattr(cpu_npu_mod.torch.npu, "Stream", FakeStream)
    monkeypatch.setattr(cpu_npu_mod.torch.npu, "Event", FakeEvent)
    monkeypatch.setattr(cpu_npu_mod.torch.npu, "stream", lambda _s: nullcontext())
    swap_calls: list[int] = []
    fake_ops = SimpleNamespace(swap_blocks_batch=lambda src, dst, sizes, direction: swap_calls.append(direction))
    monkeypatch.setattr(cpu_npu_mod.torch.ops, "_C_ascend", fake_ops, raising=False)

    worker = cpu_npu_mod.NPUOffloadingWorker.__new__(cpu_npu_mod.NPUOffloadingWorker)
    worker._store_handler = SimpleNamespace(
        get_finished=lambda: [],
        wait=lambda _ids: None,
        make_compute_wait=lambda _ids: None,
        shutdown=lambda: None,
    )  # type: ignore[assignment]
    worker._load_handler = _make_handler()
    worker._expedited_load_handler = _make_handler()

    # Submit an in-flight regular load, then two expedited loads.
    assert worker.submit_load(10, "cpu", "npu", expedited=False)
    assert worker.submit_load(11, "cpu", "npu", expedited=True)
    assert worker.submit_load(12, "cpu", "npu", expedited=True)
    assert swap_calls == [cpu_npu_mod.DIRECTION_H2D] * 3

    regular_transfer = worker._load_handler._transfers_by_id[10]
    exp_transfer_1 = worker._expedited_load_handler._transfers_by_id[11]
    exp_transfer_2 = worker._expedited_load_handler._transfers_by_id[12]

    # Expedited load runs on its own stream without waiting for the regular load.
    assert exp_transfer_1.stream is not regular_transfer.stream
    assert exp_transfer_1.stream.waited_events == []
    assert exp_transfer_1.stream.waited_streams == []
    # Subsequent expedited loads still preserve intra-channel ordering.
    assert exp_transfer_2.stream.waited_events == [exp_transfer_1.end_event]

    # Waiting on the expedited job synchronizes only the expedited transfer.
    worker.wait({11})
    assert exp_transfer_1.end_event.synced is True
    assert regular_transfer.end_event.synced is False

    # Completed expedited job is reported even while the regular load is pending.
    finished = worker.get_finished()
    assert [res.job_id for res in finished] == [11]
    assert finished[0].success is True


def test_npu_worker_releases_handlers_before_mmap() -> None:
    calls = []

    class FakeHandler:
        def __init__(self, name):
            self.name = name

        def shutdown(self):
            calls.append(self.name)

    class FakeRegion:
        _created_for_peers = False

        def cleanup(self):
            calls.append("mmap")

    worker = npu_mod.NPUOffloadingWorker.__new__(npu_mod.NPUOffloadingWorker)
    worker._store_handler = FakeHandler("store")  # type: ignore[assignment]
    worker._load_handler = FakeHandler("load")  # type: ignore[assignment]
    worker._mmap_region = FakeRegion()
    worker._pinned_tensors = []
    worker._pinned_registration = None

    worker.shutdown()

    assert calls == ["store", "load", "mmap"]
    assert worker._mmap_region is None


@pytest.mark.parametrize("view_method", ["create_next_worker_view", "create_next_view"])
def test_npu_worker_supports_shared_region_view_apis(
    monkeypatch: pytest.MonkeyPatch,
    view_method: str,
) -> None:
    created_page_sizes = []
    captured_cpu_tensors = []

    class FakeRegion:
        _created_for_peers = False

        def cleanup(self):
            pass

    def create_view(self, page_size_bytes):
        created_page_sizes.append(page_size_bytes)
        return torch.empty((3, page_size_bytes), dtype=torch.int8)

    monkeypatch.setattr(FakeRegion, view_method, create_view, raising=False)

    class FakeHandler:
        def __init__(self, **kwargs):
            captured_cpu_tensors.append(kwargs["cpu_tensors"])

        def shutdown(self):
            pass

    monkeypatch.setattr(
        cpu_npu_mod,
        "SingleDirectionNPUOffloadingHandler",
        FakeHandler,
    )
    kv_caches = SimpleNamespace(
        tensors=[
            SimpleNamespace(
                page_size_bytes=4,
                tensor=torch.empty((6, 4), dtype=torch.int8),
            )
        ],
        group_data_refs=[],
    )

    worker = cpu_npu_mod.NPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=2,
        num_cpu_blocks=3,
        mmap_region=FakeRegion(),
        pin_shared_mmap=False,
    )

    assert created_page_sizes == [8]
    assert len(captured_cpu_tensors) == 3
    assert captured_cpu_tensors[0][0] is captured_cpu_tensors[1][0] is captured_cpu_tensors[2][0]
    assert captured_cpu_tensors[0][0].shape == (3, 8)
    worker.shutdown()


@pytest.mark.parametrize("pin_available,expected", [(True, [True]), (False, [])])
def test_npu_worker_marks_pinned_allocator_for_migration_skip(
    monkeypatch: pytest.MonkeyPatch,
    pin_available: bool,
    expected: list[bool],
) -> None:
    marked = []

    class FakeHandler:
        def __init__(self, **kwargs):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: pin_available)
    monkeypatch.setattr(cpu_npu_mod, "register_pinned_host_memory", lambda: marked.append(True))
    monkeypatch.setattr(cpu_npu_mod, "SingleDirectionNPUOffloadingHandler", FakeHandler)
    real_zeros = torch.zeros

    def cpu_zeros(shape, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_zeros(shape, **kwargs)

    monkeypatch.setattr(cpu_npu_mod.torch, "zeros", cpu_zeros)
    kv_caches = SimpleNamespace(
        tensors=[
            SimpleNamespace(
                page_size_bytes=4,
                tensor=torch.empty((6, 4), dtype=torch.int8),
            )
        ],
        group_data_refs=[],
    )

    worker = cpu_npu_mod.NPUOffloadingWorker(
        kv_caches=kv_caches,
        blocks_per_chunk=2,
        num_cpu_blocks=3,
    )

    assert marked == expected
    worker.shutdown()


def test_npu_worker_cleans_shared_region_for_unsupported_view_api() -> None:
    class FakeRegion:
        _created_for_peers = False
        cleaned = False

        def cleanup(self):
            self.cleaned = True

    region = FakeRegion()
    kv_caches = SimpleNamespace(tensors=[], group_data_refs=[])

    with pytest.raises(AttributeError, match="create_next_view"):
        cpu_npu_mod.NPUOffloadingWorker(
            kv_caches=kv_caches,
            blocks_per_chunk=2,
            num_cpu_blocks=3,
            mmap_region=region,
        )

    assert region.cleaned


def test_cpu_spec_uses_v027_blocks_per_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = {}

    def fake_worker(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(npu_mod, "NPUOffloadingWorker", fake_worker)
    spec = npu_mod.NPUOffloadingSpec.__new__(npu_mod.NPUOffloadingSpec)
    spec.blocks_per_chunk = 4
    spec.num_chunks = 17

    spec.create_worker(object())

    assert captured["blocks_per_chunk"] == 4
    assert captured["num_cpu_blocks"] == 17
    assert "mmap_region" not in captured


def test_only_tiering_spec_overrides_shared_region_capability() -> None:
    tiering_spec = npu_mod.NPUTieringOffloadingSpec.__new__(npu_mod.NPUTieringOffloadingSpec)

    assert "_uses_shared_region" not in npu_mod.NPUOffloadingSpec.__dict__
    assert tiering_spec._uses_shared_region()


@pytest.mark.parametrize(
    ("replicated_layout", "device", "world_size", "worker_rank", "expected_rank"),
    [
        (False, 0, 2, 0, 0),
        (False, 1, 2, 1, 1),
        (False, 1, 2, 0, 0),
        (False, 3, 2, 1, 1),
        (False, 0, 2, 1, 1),
        (False, 1, 8, 5, 5),
        (True, 3, 2, 1, 0),
    ],
)
def test_tiering_worker_matches_v027_shared_region_contract(
    monkeypatch: pytest.MonkeyPatch,
    replicated_layout: bool,
    device: int,
    world_size: int,
    worker_rank: int,
    expected_rank: int,
) -> None:
    captured: dict = {}

    class FakeRegion:
        def __init__(self, **kwargs):
            inspect.signature(SharedOffloadRegion.__init__).bind(self, **kwargs)
            captured.update(kwargs)
            captured["region"] = self

    sentinel_worker = object()

    def fake_worker(**kwargs):
        captured["worker_kwargs"] = kwargs
        return sentinel_worker

    monkeypatch.setattr(npu_mod, "SharedOffloadRegion", FakeRegion)
    monkeypatch.setattr(npu_mod, "NPUOffloadingWorker", fake_worker)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_device=lambda: device),
        raising=False,
    )

    spec = npu_mod.NPUTieringOffloadingSpec.__new__(npu_mod.NPUTieringOffloadingSpec)
    spec.config = SimpleNamespace(
        parallel=SimpleNamespace(world_size=world_size, rank=worker_rank),
    )
    barrier_calls = []
    monkeypatch.setattr(npu_mod.cpu_spec, "_all_workers_barrier", lambda: barrier_calls.append(True))
    spec._engine_id = "engine-dp0"
    spec.extra_config = {}
    spec.replicated_layout = replicated_layout
    spec.cpu_page_size_per_worker = 64
    spec.num_chunks = 10
    spec.blocks_per_chunk = 2
    spec.kv_bytes_per_chunk = 4096
    kv_caches = object()

    result = spec.create_worker(kv_caches=kv_caches)

    assert result is sentinel_worker
    assert captured["engine_id"] == "engine-dp0"
    assert captured["num_chunks"] == 10
    assert captured["rank"] == expected_rank
    assert captured["kv_bytes_per_chunk"] == 4096
    assert captured["cpu_page_size"] == 64
    assert "barrier" not in captured
    assert barrier_calls == [True]
    num_segments = getattr(npu_mod.cpu_spec, "REGION_SEGMENTS", getattr(npu_mod.cpu_spec, "_REGION_SEGMENTS", None))
    if num_segments is not None:
        assert captured["num_segments"] == num_segments
        assert captured["populate_shard"] == ((worker_rank, world_size) if replicated_layout else None)
    else:
        assert "num_segments" not in captured
        assert "populate_shard" not in captured
    assert captured["worker_kwargs"] == {
        "kv_caches": kv_caches,
        "blocks_per_chunk": 2,
        "num_cpu_blocks": 10,
        "mmap_region": captured["region"],
        "pin_shared_mmap": False,
        "worker_slot_only": not replicated_layout,
    }


def _make_layout_worker(kv_cache_config, monkeypatch: pytest.MonkeyPatch):
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = kv_cache_config
    worker.vllm_config = object()
    captured: list[Any] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})
    return worker, captured


def test_upstream_compatible_layout_uses_upstream_canonicalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.self_attn"
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    worker, _ = _make_layout_worker(
        SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
            kv_cache_tensors=[],
            # The connector offloads the groups vLLM selects, not all of them.
            prefix_cacheable_group_ids=(0,),
            hisparse_host_num_blocks=None,
        ),
        monkeypatch,
    )
    calls = []

    def capture_upstream(self, kv_caches):
        calls.append(kv_caches)

    monkeypatch.setattr(
        OffloadingConnectorWorker,
        "register_kv_caches",
        capture_upstream,
    )
    caches = {layer_name: torch.empty((4, 2, 1, 6), dtype=torch.bfloat16)}

    worker.register_kv_caches(caches)

    assert calls == [caches]


def test_split_attention_cache_is_zero_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.self_attn"
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    worker, captured = _make_layout_worker(
        SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
            kv_cache_tensors=[],
            # The connector offloads the groups vLLM selects, not all of them.
            prefix_cacheable_group_ids=(0,),
            hisparse_host_num_blocks=None,
        ),
        monkeypatch,
    )
    key = torch.empty((4, 2, 1, 3), dtype=torch.bfloat16)
    value = torch.empty((4, 2, 1, 3), dtype=torch.bfloat16)

    worker.register_kv_caches({layer_name: (key, value)})

    canonical = captured[0]
    assert [tensor.tensor.shape for tensor in canonical.tensors] == [
        (4, 12),
        (4, 12),
    ]
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [
        12,
        12,
    ]
    assert all(ref.mapping is None for ref in canonical.group_data_refs[0])
    assert canonical.tensors[0].tensor.data_ptr() == key.data_ptr()
    assert canonical.tensors[1].tensor.data_ptr() == value.data_ptr()
