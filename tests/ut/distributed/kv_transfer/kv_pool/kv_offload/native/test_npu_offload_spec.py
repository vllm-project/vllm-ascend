# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""vLLM v0.27.1 contract tests for native NPU KV offloading."""

import ctypes
import inspect
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.kv_offload.base import BlockIDsLoadStoreSpec, DevicePointers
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


def test_shared_region_capability_gating() -> None:
    tiering_spec = npu_mod.NPUTieringOffloadingSpec.__new__(npu_mod.NPUTieringOffloadingSpec)
    assert tiering_spec._uses_shared_region()

    cpu_spec = npu_mod.NPUOffloadingSpec.__new__(npu_mod.NPUOffloadingSpec)
    cpu_spec.config = SimpleNamespace(replicated_layout=True)
    cpu_spec.extra_config = {}
    assert not cpu_spec._uses_shared_region()

    cpu_spec.extra_config = {"pin_shared_mmap": False}
    assert not cpu_spec._uses_shared_region()

    cpu_spec.extra_config = {"pin_shared_mmap": True}
    assert cpu_spec._uses_shared_region()

    cpu_spec.config = SimpleNamespace(replicated_layout=False)
    assert not cpu_spec._uses_shared_region()


def test_cpu_spec_replicated_layout_single_copy_budget_and_config_validation() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import validate_extra_config
    from vllm.v1.kv_offload.config import (
        OffloadingCacheConfig,
        OffloadingConfig,
        OffloadingGroupConfig,
        OffloadingModelConfig,
        OffloadingParallelConfig,
    )

    page_size = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT

    def _make_mla_config(extra_config: dict[str, Any], *, replicated: bool) -> OffloadingConfig:
        return OffloadingConfig(
            groups=(
                OffloadingGroupConfig(
                    tokens_per_block=16,
                    layer_names=("model.layers.0.self_attn",),
                    group_id=0,
                ),
            ),
            worker_kv_bytes_per_block=page_size,
            enable_kv_cache_events=False,
            extra_config=extra_config,
            engine_id="mla-tp8",
            model=OffloadingModelConfig(name="deepseek-mla", dtype="bfloat16"),
            cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
            parallel=OffloadingParallelConfig(
                rank=0,
                world_size=8,
                local_world_size=8,
                tp_size=8,
                pp_size=1,
                pcp_size=1,
                dcp_size=1,
                data_parallel_index=0,
                data_parallel_size=1,
                data_parallel_rank_local=None,
                is_parallelism_agnostic=False,
            ),
            replicated_layout=replicated,
        )

    budget = 16 * page_size
    opt_in_extra = {
        "spec_name": "NPUOffloadingSpec",
        "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
        "cpu_bytes_to_use": budget,
        "pin_shared_mmap": True,
    }
    opt_in_cfg = _make_mla_config(opt_in_extra, replicated=True)
    validate_extra_config(opt_in_cfg)
    with pytest.raises(ValueError, match="pin_shared_typo"):
        validate_extra_config(_make_mla_config({**opt_in_extra, "pin_shared_typo": True}, replicated=True))

    replicated_spec = npu_mod.NPUOffloadingSpec(opt_in_cfg)
    default_spec = npu_mod.NPUOffloadingSpec(_make_mla_config({"cpu_bytes_to_use": budget}, replicated=True))
    non_replicated_spec = npu_mod.NPUOffloadingSpec(_make_mla_config(opt_in_extra, replicated=False))

    assert replicated_spec.replicated_layout is True
    assert replicated_spec.num_chunks == 16
    assert default_spec.replicated_layout is False
    assert default_spec.num_chunks == 2
    assert non_replicated_spec.replicated_layout is False
    assert non_replicated_spec.num_chunks == 2


@pytest.mark.parametrize(
    ("world_size", "local_world_size", "worker_rank", "expected_shard", "expected_unlink_owner"),
    [
        (8, 8, 0, (0, 8), True),
        (8, 8, 5, (5, 8), False),
        (8, 4, 4, (0, 4), True),
        (8, 4, 6, (2, 4), False),
        (1, 1, 0, None, True),
    ],
)
def test_cpu_spec_replicated_create_worker_contract(
    monkeypatch: pytest.MonkeyPatch,
    world_size: int,
    local_world_size: int,
    worker_rank: int,
    expected_shard: tuple[int, int] | None,
    expected_unlink_owner: bool,
) -> None:
    captured: dict[str, Any] = {}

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

    spec = npu_mod.NPUOffloadingSpec.__new__(npu_mod.NPUOffloadingSpec)
    spec.config = SimpleNamespace(
        engine_id="engine-mla",
        parallel=SimpleNamespace(world_size=world_size, local_world_size=local_world_size, rank=worker_rank),
    )
    spec.extra_config = {"pin_shared_mmap": True}
    spec.replicated_layout = True
    spec.cpu_page_size_per_worker = 4096
    spec.kv_bytes_per_chunk = 4096
    spec.num_chunks = 10
    spec.blocks_per_chunk = 2
    kv_caches = object()

    result = spec.create_worker(kv_caches=kv_caches)

    assert result is sentinel_worker
    assert captured["engine_id"] == "engine-mla"
    assert captured["num_chunks"] == 10
    assert captured["rank"] == 0
    assert captured["kv_bytes_per_chunk"] == 4096
    assert captured["cpu_page_size"] == 4096
    assert captured["barrier"] is npu_mod.cpu_spec._all_workers_barrier
    num_segments = getattr(npu_mod.cpu_spec, "REGION_SEGMENTS", getattr(npu_mod.cpu_spec, "_REGION_SEGMENTS", None))
    if num_segments is not None:
        assert captured["num_segments"] == num_segments
        assert captured["populate_shard"] == expected_shard
    if not npu_mod.vllm_version_is("0.36.0"):
        assert captured["unlink_owner"] is expected_unlink_owner
    assert captured["worker_kwargs"] == {
        "kv_caches": kv_caches,
        "blocks_per_chunk": 2,
        "num_cpu_blocks": 10,
        "mmap_region": captured["region"],
        "pin_shared_mmap": True,
        "worker_slot_only": False,
        "require_pinned_mmap": True,
    }


def test_cpu_spec_replicated_zero_chunks_falls_back_to_tensor_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    region_calls: list[Any] = []
    monkeypatch.setattr(npu_mod, "SharedOffloadRegion", lambda **kwargs: region_calls.append(kwargs))
    monkeypatch.setattr(npu_mod, "NPUOffloadingWorker", lambda **kwargs: captured.update(kwargs) or object())

    spec = npu_mod.NPUOffloadingSpec.__new__(npu_mod.NPUOffloadingSpec)
    spec.replicated_layout = True
    spec.blocks_per_chunk = 2
    spec.num_chunks = 0

    spec.create_worker(object())

    assert region_calls == []
    assert "mmap_region" not in captured
    assert captured["num_cpu_blocks"] == 0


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


def test_hybrid_overlapping_page_reproduces_reported_worker_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    page_size, state_size = 25952256, 98304
    attention_spec = AttentionSpec(
        block_size=1, num_kv_heads=1, head_size=1, dtype=torch.int8, page_size_padded=page_size
    )
    mamba_spec = MambaSpec(
        block_size=1,
        shapes=((state_size,),),
        dtypes=(torch.int8,),
        page_size_padded=page_size,
    )
    config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention_spec)}),
            KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba_spec, enable_prefix_caching=True)}),
        ],
    )
    worker, captured = _make_layout_worker(config, monkeypatch)
    backing = torch.empty((1, page_size), dtype=torch.int8)

    worker.register_kv_caches({"attention": backing, "mamba": (backing[:, :state_size],)})

    region = SharedOffloadRegion.__new__(SharedOffloadRegion)
    region.rank = 0
    region.num_chunks = 1
    region._base = torch.empty(page_size, dtype=torch.int8)
    region._row_stride = page_size
    region._worker_offset = 0
    region._worker_area_end = page_size
    region._views = []
    for tensor in captured[0].tensors:
        region.create_next_worker_view(tensor.page_size_bytes)
    assert region._worker_offset == page_size
    assert [sum(ref.page_size_bytes for ref in refs) for refs in captured[0].group_data_refs] == [2, state_size]


@pytest.mark.parametrize("blocks_per_chunk", [1, 3, 8])
@pytest.mark.parametrize("group_sizes", [(2, 2), (2, 0), (0, 2)])
@pytest.mark.parametrize("kernel_blocks_per_page", [1, 2])
def test_overlapping_groups_round_trip_with_real_transfer_descriptors(
    monkeypatch: pytest.MonkeyPatch, blocks_per_chunk: int, group_sizes: tuple[int, int], kernel_blocks_per_page: int
) -> None:
    attention_spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=3, dtype=torch.int8)
    mamba_spec = MambaSpec(
        block_size=2,
        shapes=((3,), (4,)),
        dtypes=(torch.int8, torch.int8),
        page_size_padded=12,
    )
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention_spec)}),
            KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba_spec, enable_prefix_caching=True)}),
        ],
    )
    connector, captured = _make_layout_worker(config, monkeypatch)
    backing = torch.arange(48, dtype=torch.int8).view(4, 12)
    original = backing.clone()
    kernel_slots = backing.view(-1, 12 // kernel_blocks_per_page)
    key, value = kernel_slots.chunk(2, dim=1)
    connector.register_kv_caches({"attention": (key, value), "mamba": (backing[:, 2:5], backing[:, 5:9])})
    canonical = captured[0]
    # Attention needs only the boundaries introduced by the coalesced GDN overlay.
    assert [len(refs) for refs in canonical.group_data_refs] == [3, 1]
    npu_tensors = [cache.tensor for cache in canonical.tensors]
    row_bytes = 12 * blocks_per_chunk
    host = torch.full((4, row_bytes + 13), -1, dtype=torch.int8)
    cpu_tensors = []
    offset = 0
    for cache in canonical.tensors:
        width = cache.page_size_bytes * blocks_per_chunk
        cpu_tensors.append(host[:, offset : offset + width])
        offset += width
    assert offset == row_bytes
    fake_npu = MagicMock()
    fake_npu.stream.side_effect = lambda stream: nullcontext()
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: False)
    copied = []

    def memcpy(src, dst, sizes, direction):
        for source, destination, size in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(destination, source, size)
        copied.append((len(sizes), int(sizes.sum())))

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", memcpy, raising=False)
    ptrs: list[int] = []
    sizes: list[int] = []
    group_blocks = ([0, 2] if group_sizes[0] else [], [1, 3] if group_sizes[1] else [])
    for blocks, refs in zip(group_blocks, canonical.group_data_refs):
        if not blocks:
            continue
        for ref in refs:
            tensor = npu_tensors[ref.tensor_idx]
            stride = tensor.stride(0) * tensor.element_size()
            base = tensor.data_ptr()
            for block_id in blocks:
                ptrs.append(base + block_id * stride)
                sizes.append(ref.page_size_bytes)
    device_ptrs = DevicePointers(
        ptrs=np.array(ptrs, dtype=np.uint64),
        sizes=np.array(sizes, dtype=np.uint64),
        group_block_counts=group_sizes,
        group_data_ref_counts=tuple(len(refs) for refs in canonical.group_data_refs),
        block_indices=(0, 1),
    )
    cpu_ids: list[int] = []
    for count, block_index in zip(group_sizes, (0, 1)):
        if count:
            chunks = (count + block_index % blocks_per_chunk + blocks_per_chunk - 1) // blocks_per_chunk
            cpu_ids.extend(range(len(cpu_ids), len(cpu_ids) + chunks))
    cpu_spec = BlockIDsLoadStoreSpec(cpu_ids)

    def handler(store):
        obj = cpu_npu_mod.SingleDirectionNPUOffloadingHandler.__new__(cpu_npu_mod.SingleDirectionNPUOffloadingHandler)
        obj.src_tensors, obj.dst_tensors = (npu_tensors, cpu_tensors) if store else (cpu_tensors, npu_tensors)
        obj.npu_to_cpu = store
        obj.src_blocks_per_chunk, obj.dst_blocks_per_chunk = (1, blocks_per_chunk) if store else (blocks_per_chunk, 1)
        obj.direction = cpu_npu_mod.DIRECTION_D2H if store else cpu_npu_mod.DIRECTION_H2D
        obj.kv_cache_groups_data_refs = canonical.group_data_refs
        obj._buffer_pool, obj._stream_pool, obj._event_pool = [], [], []
        obj._transfers, obj._transfers_by_id = deque(), {}
        return obj

    assert handler(True).transfer_async(1, device_ptrs, cpu_spec)
    if group_sizes[0]:
        backing[[0, 2]] = 0
    if group_sizes[1]:
        backing[1, 2:9] = 0
        backing[3, 2:9] = 0
    assert handler(False).transfer_async(2, cpu_spec, device_ptrs)
    torch.testing.assert_close(backing, original)
    expected_descriptors = sum(count * len(refs) for count, refs in zip(group_sizes, canonical.group_data_refs))
    expected_bytes = group_sizes[0] * 12 + group_sizes[1] * 7
    assert copied == [(expected_descriptors, expected_bytes)] * 2
    assert torch.all(host[:, row_bytes:] == -1)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("overlaid", [False, True])
@pytest.mark.parametrize("scratch_position", [0, 1, 2])
@pytest.mark.parametrize("blocks_per_chunk", [1, 3])
def test_hybrid_registration_excludes_scratch_from_shared_region(
    monkeypatch: pytest.MonkeyPatch,
    scratch_position: int,
    blocks_per_chunk: int,
    overlaid: bool,
    rank: int,
) -> None:
    """Capacity and group refs must match the scheduler with MTP enabled."""
    num_blocks, num_chunks = 4, 2
    attention_spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=3, dtype=torch.int8)
    mamba_spec = MambaSpec(
        block_size=2,
        shapes=((2,), (3,)),
        dtypes=(torch.int8, torch.int8),
    )
    scratch_spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=3, dtype=torch.int8)
    groups = [
        KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(attention_spec)}),
        KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba_spec, enable_prefix_caching=True)}),
    ]
    groups.insert(
        scratch_position,
        KVCacheGroup.from_layers({"scratch": CircularBufferManager.layer_config(scratch_spec)}),
    )
    groups.append(
        KVCacheGroup(
            kv_cache_specs={"local": attention_spec},
            manager_config=FullAttentionManager.config(),
            block_size=attention_spec.block_size,
            enable_kv_transfer=False,
        )
    )
    config = KVCacheConfig(num_blocks=num_blocks, kv_cache_groups=groups, kv_cache_tensors=[])
    connector, captured = _make_layout_worker(config, monkeypatch)
    attention = torch.arange(num_blocks * 12, dtype=torch.int8).view(num_blocks, 12)
    caches = {
        "attention": (attention[:, :6], attention[:, 6:]),
        "mamba": (torch.ones((num_blocks, 2), dtype=torch.int8), torch.ones((num_blocks, 3), dtype=torch.int8)),
        "scratch": (torch.empty((num_blocks, 6), dtype=torch.int8),) * 2,
        "local": (torch.empty((num_blocks, 6), dtype=torch.int8),) * 2,
    }

    if overlaid:
        caches["mamba"] = (attention[:, :2], attention[:, 2:5])

    connector.register_kv_caches(caches)

    canonical = captured[0]
    # Exercise upstream's real worker-slot bound, without allocating /dev/shm
    # or requiring NPU DMA. Only eligible groups fit in this slot.
    payload_size = attention_spec.page_size_bytes
    if not overlaid:
        payload_size += mamba_spec.page_size_bytes
    page_size = payload_size * blocks_per_chunk
    region = SharedOffloadRegion.__new__(SharedOffloadRegion)
    region.rank = rank
    region.num_chunks = num_chunks
    region._row_stride = 2 * page_size + 7
    region._worker_offset = rank * page_size
    region._worker_area_end = (rank + 1) * page_size
    region._base = torch.full((num_chunks * region._row_stride,), -1, dtype=torch.int8)
    region._views = []
    region._created_for_peers = False
    monkeypatch.setattr(region, "cleanup", lambda: None)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: False)
    handlers = []

    class FakeHandler:
        def __init__(self, **kwargs):
            self.cpu_tensors = kwargs["cpu_tensors"]
            handlers.append(self)

        def shutdown(self):
            pass

    monkeypatch.setattr(cpu_npu_mod, "SingleDirectionNPUOffloadingHandler", FakeHandler)
    worker = cpu_npu_mod.NPUOffloadingWorker(canonical, blocks_per_chunk, num_chunks, region)
    assert region._worker_offset == region._worker_area_end
    expected_attention_sizes = [5, 7] if overlaid else [12]
    expected_mamba_sizes = [5] if overlaid else [2, 3]
    assert [[ref.page_size_bytes for ref in refs] for refs in canonical.group_data_refs] == [
        expected_attention_sizes,
        expected_mamba_sizes,
    ]
    for npu_cache, cpu_tensor in zip(canonical.tensors, handlers[0].cpu_tensors):
        original = npu_cache.tensor[2].clone()
        size = npu_cache.page_size_bytes
        cpu_tensor[1, :size].copy_(original)
        npu_cache.tensor[2].zero_()
        npu_cache.tensor[2].copy_(cpu_tensor[1, :size])
        torch.testing.assert_close(npu_cache.tensor[2], original)
    for refs, layer_name in zip(canonical.group_data_refs, ("attention", "mamba")):
        payload = torch.cat([canonical.tensors[ref.tensor_idx].tensor[:, : ref.page_size_bytes] for ref in refs], dim=1)
        expected = torch.cat(caches[layer_name], dim=1)
        torch.testing.assert_close(payload, expected)
    # Other workers' slots and row padding must remain untouched.
    rows = region._base.view(num_chunks, -1)
    assert torch.all(rows[:, : rank * page_size] == -1)
    assert torch.all(rows[:, (rank + 1) * page_size :] == -1)
    worker.shutdown()


def test_excluded_split_cache_does_not_trigger_layout_adaptation(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=3, dtype=torch.int8)
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"attention": FullAttentionManager.layer_config(spec)}),
            KVCacheGroup(
                kv_cache_specs={"local": spec},
                manager_config=FullAttentionManager.config(),
                block_size=spec.block_size,
                enable_kv_transfer=False,
            ),
        ],
    )
    worker, _ = _make_layout_worker(config, monkeypatch)
    calls = []
    monkeypatch.setattr(OffloadingConnectorWorker, "register_kv_caches", lambda self, caches: calls.append(caches))
    caches = {"attention": torch.empty((4, 12), dtype=torch.int8), "local": (torch.empty((4, 6)),) * 2}

    worker.register_kv_caches(caches)

    assert calls == [caches]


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
        KVCacheConfig(
            num_blocks=4,
            kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
            kv_cache_tensors=[],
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
        KVCacheConfig(
            num_blocks=4,
            kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
            kv_cache_tensors=[],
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
