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
from vllm.v1.kv_cache_interface import KVCacheTensor
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu as cpu_npu_mod
import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu as npu_mod
import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnectorWorker,
)
from vllm_ascend.utils import vllm_version_is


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


def test_npu_worker_releases_handlers_before_mmap() -> None:
    calls = []

    class FakeHandler:
        def __init__(self, name):
            self.name = name

        def shutdown(self):
            calls.append(self.name)

    class FakeRegion:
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
    assert len(captured_cpu_tensors) == 2
    assert captured_cpu_tensors[0][0] is captured_cpu_tensors[1][0]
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
    spec = FullAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    # Packed pages use a physical block stride larger than the logical page.
    row_stride_elements = 16
    element_size = torch.empty((), dtype=torch.bfloat16).element_size()
    block_stride_bytes = row_stride_elements * element_size
    backing = torch.empty(1 + 4 * row_stride_elements, dtype=torch.bfloat16)
    layer_cache = torch.as_strided(
        backing,
        (4, 2, 1, 6),
        (row_stride_elements, 6, 6, 1),
        storage_offset=1,
    )
    worker, captured = _make_layout_worker(
        SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[SimpleNamespace(layer_names=[layer_name], kv_cache_spec=spec)],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=backing.numel() * element_size,
                    layers=[layer_name],
                    offset=0,
                    layer_stride=4 * block_stride_bytes,
                    block_stride=block_stride_bytes,
                )
            ],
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
    caches = {layer_name: layer_cache}

    worker.register_kv_caches(caches)

    if vllm_version_is("0.35.0"):
        assert calls == [caches]
    else:
        assert calls == []
        assert len(captured) == 1
        canonical = captured[0]
        tensor = canonical.tensors[0].tensor
        assert tensor.shape == (4, spec.page_size_bytes)
        assert tensor.data_ptr() == layer_cache.data_ptr()
        assert tensor.stride(0) == block_stride_bytes


def test_kernel_block_split_attention_cache_is_canonicalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.self_attn"
    spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    page_size_bytes = spec.page_size_bytes
    worker, captured = _make_layout_worker(
        SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=2 * 4 * page_size_bytes,
                    layers=[layer_name],
                    offset=0,
                    layer_stride=4 * page_size_bytes,
                    block_stride=page_size_bytes,
                )
            ],
            # The connector offloads the groups vLLM selects, not all of them.
            prefix_cacheable_group_ids=(0,),
            hisparse_host_num_blocks=None,
        ),
        monkeypatch,
    )
    # Each manager block splits into two 2-token kernel blocks.
    key = torch.empty((8, 2, 1, 3), dtype=torch.bfloat16)
    value = torch.empty((8, 2, 1, 3), dtype=torch.bfloat16)

    worker.register_kv_caches({layer_name: (key, value)})

    canonical = captured[0]
    assert [tensor.tensor.shape for tensor in canonical.tensors] == [
        (4, page_size_bytes // 2),
        (4, page_size_bytes // 2),
    ]
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [
        page_size_bytes // 2,
        page_size_bytes // 2,
    ]
    assert canonical.tensors[0].tensor.data_ptr() == key.data_ptr()
    assert canonical.tensors[1].tensor.data_ptr() == value.data_ptr()
    assert canonical.tensors[0].tensor.stride(0) == page_size_bytes // 2
    assert canonical.tensors[1].tensor.stride(0) == page_size_bytes // 2


def test_split_attention_cache_is_zero_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.self_attn"
    spec = FullAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    worker, captured = _make_layout_worker(
        SimpleNamespace(
            num_blocks=4,
            kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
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
