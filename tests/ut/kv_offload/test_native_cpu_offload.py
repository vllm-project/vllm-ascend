# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.math_utils import round_up
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_offload.base import CanonicalKVCaches, GPULoadStoreSpec, OffloadingWorker
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.factory import OffloadingSpecFactory
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import (
    NPUOffloadingWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu import NPUOffloadingSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnector,
    AscendOffloadingConnectorWorker,
    _canonicalize_cache_components,
)
from vllm_ascend.utils import vllm_version_is


def _make_config(extra_config: dict[str, object]) -> OffloadingConfig:
    parallel_kwargs = {} if vllm_version_is("0.34.0") else {"local_world_size": 2}
    return OffloadingConfig(
        groups=(
            OffloadingGroupConfig(
                tokens_per_block=16,
                layer_names=("model.layers.0.self_attn",),
                # vLLM main added the originating KV cache group index.
                group_id=0,
            ),
        ),
        worker_kv_bytes_per_block=64,
        enable_kv_cache_events=False,
        extra_config=extra_config,
        engine_id="test-engine",
        model=OffloadingModelConfig(
            name="test-model",
            dtype="bfloat16",
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=16,
            blocks_per_chunk=2,
        ),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=2,
            tp_size=2,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            is_parallelism_agnostic=True,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            **parallel_kwargs,
        ),
    )


def test_npu_offloading_spec_uses_upstream_cpu_manager() -> None:
    bytes_per_chunk = 64 * 2 * 2
    aligned_bytes_per_chunk = round_up(
        bytes_per_chunk,
        NPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT,
    )
    spec = NPUOffloadingSpec(_make_config({"cpu_bytes_to_use": 10 * aligned_bytes_per_chunk}))

    assert spec.num_chunks == 10
    assert isinstance(spec.get_manager(), CPUOffloadingManager)


def test_npu_offloading_spec_loads_through_vllm_factory() -> None:
    spec_cls = OffloadingSpecFactory.get_spec_cls(
        {
            "spec_name": "NPUOffloadingSpec",
            "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
        }
    )

    assert spec_cls is NPUOffloadingSpec


def test_npu_worker_reuses_upstream_worker_protocol() -> None:
    assert issubclass(NPUOffloadingWorker, OffloadingWorker)


def test_npu_spec_caches_worker_without_upstream_platform_gate(monkeypatch) -> None:
    spec = NPUOffloadingSpec(_make_config({"cpu_bytes_to_use": 1024}))
    worker = object()
    create_calls = 0

    def create_worker(kv_caches):
        nonlocal create_calls
        create_calls += 1
        return worker

    monkeypatch.setattr(spec, "create_worker", create_worker)
    kv_caches = object()

    assert spec.get_worker(kv_caches) is worker
    assert spec.get_worker(kv_caches) is worker
    assert create_calls == 1


def test_ascend_connector_replaces_worker_with_current_vllm_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_config = object()
    kv_cache_config = object()
    spec = SimpleNamespace(
        replicated_layout=False,
        async_init=False,
        config=SimpleNamespace(parallel=SimpleNamespace(rank=0)),
    )

    def fake_upstream_init(
        self,
        init_vllm_config,
        role,
        init_kv_cache_config,
    ) -> None:
        assert init_vllm_config is vllm_config
        assert role == KVConnectorRole.WORKER
        assert init_kv_cache_config is kv_cache_config
        self.connector_worker = SimpleNamespace(spec=spec)

    monkeypatch.setattr(OffloadingConnector, "__init__", fake_upstream_init)

    connector = AscendOffloadingConnector(
        vllm_config,
        KVConnectorRole.WORKER,
        kv_cache_config,
    )

    assert isinstance(connector.connector_worker, AscendOffloadingConnectorWorker)
    assert connector.connector_worker.spec is spec
    assert connector.connector_worker.vllm_config is vllm_config
    assert connector.connector_worker.kv_cache_config is kv_cache_config


def test_split_kv_cache_is_canonicalized_without_copy() -> None:
    key = torch.empty((4, 2, 3), dtype=torch.bfloat16)
    value = torch.empty((4, 2, 3), dtype=torch.bfloat16)

    views = _canonicalize_cache_components(
        (key, value),
        num_blocks=4,
        unpadded_page_size_bytes=24,
    )

    assert len(views) == 2
    assert [view.shape for view, _ in views] == [(4, 12), (4, 12)]
    assert [copy_size for _, copy_size in views] == [12, 12]
    assert views[0][0].data_ptr() == key.data_ptr()
    assert views[1][0].data_ptr() == value.data_ptr()


def test_split_kv_cache_preserves_logical_kernel_order() -> None:
    key = torch.empty((8, 2), dtype=torch.int8)
    value = torch.empty((8, 2), dtype=torch.int8)

    views = _canonicalize_cache_components(
        (key, value),
        num_blocks=4,
        unpadded_page_size_bytes=8,
    )

    assert [view.data_ptr() for view, _ in views] == [
        part[index].data_ptr() for index in range(2) for part in (key, value)
    ]
    assert [copy_size for _, copy_size in views] == [2] * 4


def test_split_cache_decomposes_gapped_components() -> None:
    kv = torch.arange(24, dtype=torch.int8).reshape(4, 6)
    scale = torch.arange(8, dtype=torch.int8).reshape(4, 2)[:, :1]
    parts = (kv[:, :2], kv[:, 3:5], scale)

    views = _canonicalize_cache_components(parts, num_blocks=2, unpadded_page_size_bytes=10)

    assert [copy_size for _, copy_size in views] == [2, 2, 1] * 2
    expected_views = [part[index::2] for index in range(2) for part in parts]
    for (view, _), part in zip(views, expected_views, strict=True):
        assert view.data_ptr() == part.data_ptr()
        torch.testing.assert_close(view, part)


def test_extra_physical_blocks_do_not_hide_separate_value_cache() -> None:
    key = torch.empty((10, 2), dtype=torch.int8)
    value = torch.empty((10, 2), dtype=torch.int8)

    views = _canonicalize_cache_components(
        (key, value),
        num_blocks=4,
        unpadded_page_size_bytes=4,
    )

    assert len(views) == 2
    assert [view.shape for view, _ in views] == [(4, 2), (4, 2)]
    assert views[0][0].data_ptr() == key.data_ptr()
    assert views[1][0].data_ptr() == value.data_ptr()


def test_split_kv_cache_prefers_complete_overlapping_view() -> None:
    full = torch.empty((4, 8), dtype=torch.int8)
    key = full[:, :4]
    scale = full[:, 4:]

    views = _canonicalize_cache_components(
        (key, scale, full),
        num_blocks=4,
        unpadded_page_size_bytes=8,
    )

    assert len(views) == 1
    assert views[0][0].data_ptr() == full.data_ptr()
    assert views[0][0].shape == (4, 8)
    assert views[0][1] == 8


@pytest.mark.parametrize("separate_storage", [False, True])
def test_logical_page_roundtrip_across_layouts(separate_storage: bool) -> None:
    # Same logical page in two encodings. The destination reverses the physical
    # component order and puts holes inside a component and between kernel rows.
    num_blocks, kernels = 3, 2
    source = torch.arange(num_blocks * kernels * 6, dtype=torch.int16).view(-1, 6)
    source_parts = (source[:, :4].view(-1, 2, 2), source[:, 4:])
    first = torch.full((num_blocks * kernels, 15), -1, dtype=source.dtype)
    second = torch.full_like(first, -1) if separate_storage else first
    left = first[:, 4:12:2].view(-1, 2, 2).transpose(1, 2)
    right = second[:, 1:3]
    size = kernels * 6 * source.element_size()
    src = _canonicalize_cache_components(source_parts, num_blocks, size)
    dst = _canonicalize_cache_components((left, right), num_blocks, size)
    assert len(src) == 1
    packed = torch.cat([view[2, :length] for view, length in src])
    torch.testing.assert_close(packed, source[4:6].reshape(-1).view(torch.int8))
    offset = 0
    for view, length in dst:
        view[1, :length].copy_(packed[offset : offset + length])
        offset += length
    assert offset == size
    expected_first = torch.full_like(first, -1)
    expected_second = torch.full_like(second, -1) if separate_storage else expected_first
    expected_first[2:4, 4:12:2] = source[4:6, :4].view(-1, 2, 2).transpose(1, 2).reshape(2, 4)
    expected_second[2:4, 1:3] = source[4:6, 4:]
    torch.testing.assert_close(first, expected_first)
    torch.testing.assert_close(second, expected_second)


def test_rejects_overlap_in_later_manager_pages() -> None:
    raw = torch.zeros(32, dtype=torch.int8)
    left = raw.as_strided((3, 2), (8, 1), 0)
    right = raw.as_strided((3, 2), (5, 1), 3)
    with pytest.raises(ValueError, match="Overlapping KV cache payload"):
        _canonicalize_cache_components((left, right), num_blocks=3, unpadded_page_size_bytes=4)


def test_rejects_overlap_inside_a_strided_component() -> None:
    rows = torch.empty((4, 4), dtype=torch.int8)
    with pytest.raises(ValueError, match="Overlapping KV cache payload"):
        _canonicalize_cache_components((rows[:, ::2], rows[:, 2:]), num_blocks=2, unpadded_page_size_bytes=8)


def test_ascend_connector_worker_accepts_separate_kv_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.self_attn"
    spec = FullAttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
        kv_cache_tensors=[],
        # The connector offloads the groups vLLM selects, not all of them.
        prefix_cacheable_group_ids=(0,),
        hisparse_host_num_blocks=None,
    )
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = kv_cache_config
    worker.vllm_config = object()
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})

    worker.register_kv_caches(
        {
            layer_name: (
                torch.empty((4, 2, 1, 3), dtype=torch.bfloat16),
                torch.empty((4, 2, 1, 3), dtype=torch.bfloat16),
            )
        }
    )

    assert len(captured) == 1
    canonical = captured[0]
    assert len(canonical.tensors) == 2
    assert [tensor.tensor.shape for tensor in canonical.tensors] == [
        (4, 12),
        (4, 12),
    ]
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [
        12,
        12,
    ]


@pytest.mark.parametrize(
    "kernel_padding, padded_spec, gap_before_value",
    [(0, False, 0), (4, False, 0), (4, True, 0), (4, True, 2), (4, True, -2)],
)
def test_ascend_connector_worker_registers_interleaved_kv_components(
    monkeypatch: pytest.MonkeyPatch, kernel_padding: int, padded_spec: bool, gap_before_value: int
) -> None:
    layer_name = "model.layers.0.self_attn"
    num_blocks, blocks_per_page, kernel_block_size = 3, 7, 2
    component_bytes = kernel_block_size * torch.bfloat16.itemsize
    kernel_stride = 2 * component_bytes + kernel_padding
    spec = FullAttentionSpec(
        block_size=blocks_per_page * kernel_block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.bfloat16,
        page_size_padded=blocks_per_page * kernel_stride if padded_spec else None,
    )
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_groups=[KVCacheGroupSpec([layer_name], spec)],
        kv_cache_tensors=[],
        prefix_cacheable_group_ids=(0,),
        hisparse_host_num_blocks=None,
    )
    worker.vllm_config = object()
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})

    byte_offset = 4
    raw = torch.arange(byte_offset + num_blocks * blocks_per_page * kernel_stride).to(torch.int8)
    rows = raw[byte_offset:].view(-1, kernel_stride)
    key = rows[:, :component_bytes].view(spec.dtype).view(-1, kernel_block_size, 1, 1)
    value_offset = component_bytes + gap_before_value
    value_bytes = slice(value_offset, value_offset + component_bytes)
    value = rows[:, value_bytes].view(spec.dtype).view_as(key)
    caches = {layer_name: (key, value)}
    if gap_before_value < 0:
        with pytest.raises(ValueError, match="Overlapping KV cache payload"):
            worker.register_kv_caches(caches)
        assert not captured
        return

    worker.register_kv_caches(caches)

    (canonical,) = captured
    (refs,) = canonical.group_data_refs
    page_stride = blocks_per_page * kernel_stride
    pages = rows.view(num_blocks, blocks_per_page, kernel_stride)
    restored_page = pages[1].clone()
    restored_page[:, :component_bytes].copy_(pages[0, :, :component_bytes])
    restored_page[:, value_bytes].copy_(pages[0, :, value_bytes])
    if kernel_padding and gap_before_value == 0:
        expected_regions = [(key.data_ptr() + i * kernel_stride, 2 * component_bytes) for i in range(blocks_per_page)]
    elif kernel_padding:
        expected_regions = [
            (component.data_ptr() + kernel_index * kernel_stride, component_bytes)
            for kernel_index in range(blocks_per_page)
            for component in (key, value)
        ]
    else:
        expected_regions = [(key.data_ptr(), spec.unpadded_page_size_bytes)]

    assert len(refs) == len(canonical.tensors) == len(expected_regions)
    for ref, (base_ptr, copy_size) in zip(refs, expected_regions, strict=True):
        registered = canonical.tensors[ref.tensor_idx]
        view = registered.tensor
        assert ref.page_size_bytes == registered.page_size_bytes == copy_size
        assert view.shape == (num_blocks, copy_size)
        assert view.stride() == (page_stride, 1)
        assert view.data_ptr() == base_ptr
        view[1].copy_(view[0])

    pointers = resolve_device_pointers(GPULoadStoreSpec([1], (1,), (0,)), canonical)
    assert pointers.ptrs.tolist() == [base_ptr + page_stride for base_ptr, _ in expected_regions]
    assert pointers.sizes.tolist() == [copy_size for _, copy_size in expected_regions]
    torch.testing.assert_close(pages[1], restored_page)


def test_ascend_connector_worker_accepts_aligned_mamba_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.mixer"
    spec = MambaSpec(
        block_size=1,
        shapes=((2,), (3,)),
        dtypes=(torch.int8, torch.int8),
        page_size_padded=8,
    )
    kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[SimpleNamespace(layer_names=[layer_name], kv_cache_spec=spec)],
        kv_cache_tensors=[],
        # The connector offloads the groups vLLM selects, not all of them.
        prefix_cacheable_group_ids=(0,),
        hisparse_host_num_blocks=None,
    )
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = kv_cache_config
    worker.vllm_config = object()
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})

    raw = torch.empty(1 + 4 * 2 + 4 * 3, dtype=torch.int8)
    first_state = raw[1:9].view(4, 2)
    second_state = raw[9:21].view(4, 3)
    worker.register_kv_caches({layer_name: [first_state, second_state]})

    assert len(captured) == 1
    canonical = captured[0]
    assert [tensor.tensor.shape for tensor in canonical.tensors] == [
        (4, 2),
        (4, 3),
    ]
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [
        2,
        3,
    ]
    assert canonical.tensors[0].tensor.data_ptr() == first_state.data_ptr()
    assert canonical.tensors[1].tensor.data_ptr() == second_state.data_ptr()


def test_offloading_connector_is_registered_with_ascend_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_ascend.distributed.kv_transfer import register_connector

    registrations: dict[str, tuple[str, str]] = {}

    def capture_registration(
        cls,
        name: str,
        module_path: str,
        class_name: str,
    ) -> None:
        registrations[name] = (module_path, class_name)

    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    monkeypatch.setattr(OffloadingSpecFactory, "_registry", {})
    monkeypatch.setattr(
        KVConnectorFactory,
        "register_connector",
        classmethod(capture_registration),
    )
    register_connector()

    assert registrations["OffloadingConnector"] == (
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector",
        "AscendOffloadingConnector",
    )
    assert set(OffloadingSpecFactory._registry) == {
        "CPUOffloadingSpec",
        "TieringOffloadingSpec",
    }
