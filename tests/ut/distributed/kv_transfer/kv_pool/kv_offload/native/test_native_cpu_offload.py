# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import ctypes
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.utils.math_utils import round_up
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.kv_offload.base import CanonicalKVCacheRef, CanonicalKVCaches, DevicePointers, OffloadingWorker
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu as cpu_npu_mod
import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import (
    NPUOffloadingWorker,
    SingleDirectionNPUOffloadingHandler,
    _coalesce_descriptors,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu import (
    NPUOffloadingSpec,
    NPUTieringOffloadingSpec,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnector,
    AscendOffloadingConnectorWorker,
    _canonicalize_split_cache,
    _coalesce_interleaved_slots,
)
from vllm_ascend.utils import vllm_version_is


def _make_config(extra_config: dict[str, object]) -> OffloadingConfig:
    parallel_kwargs = {"local_world_size": 2}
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
            **({} if vllm_version_is("0.36.0") else {"hash_algo": "sha256"}),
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
    manager = spec.get_manager() if vllm_version_is("0.36.0") else spec.get_manager(None)
    assert isinstance(manager, CPUOffloadingManager)


def test_npu_offloading_spec_loads_through_vllm_factory() -> None:
    spec_cls = OffloadingSpecFactory.get_spec_cls(
        {
            "spec_name": "NPUOffloadingSpec",
            "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
        }
    )

    assert spec_cls is NPUOffloadingSpec


def test_npu_tiering_validates_shared_mmap_option() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import validate_extra_config

    options = {
        "spec_name": "NPUTieringOffloadingSpec",
        "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
        "pin_shared_mmap": True,
        "secondary_tiers": [],
    }
    config = _make_config(options)
    validate_extra_config(config)
    if not vllm_version_is("0.36.0"):
        # TP ranks can share a canonical KV row even when DCP is disabled.
        for dcp_size, replicas in ((1, 1), (1, 4), (2, 2)):
            parallel = replace(config.parallel, world_size=4, local_world_size=4, tp_size=4, dcp_size=dcp_size)
            compact = replace(config, parallel=parallel, canonical_layout=True, canonical_kv_replicas=replicas)
            with pytest.raises(ValueError, match="canonical_layout"):
                NPUTieringOffloadingSpec(compact)
    with pytest.raises(ValueError, match="pin_shared_typo"):
        validate_extra_config(_make_config({**options, "pin_shared_typo": True}))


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


@pytest.mark.parametrize("sync_load_budget_bytes", [0, 1 << 20])
@pytest.mark.parametrize("has_mamba", [False, True])
def test_ascend_connector_replaces_worker_with_current_vllm_config(
    monkeypatch: pytest.MonkeyPatch,
    sync_load_budget_bytes: int,
    has_mamba: bool,
) -> None:
    vllm_config = object()
    groups = []
    if has_mamba:
        mamba_spec = MambaSpec(block_size=2, shapes=((2,),), dtypes=(torch.int8,))
        groups.append(
            KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba_spec, enable_prefix_caching=True)})
        )
    kv_cache_config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=groups)
    spec = SimpleNamespace(
        replicated_layout=False,
        async_init=False,
        config=SimpleNamespace(parallel=SimpleNamespace(rank=0)),
        extra_config={"sync_load_budget_bytes": sync_load_budget_bytes},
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
    assert connector.requires_mamba_state_copy_after_load is (has_mamba and sync_load_budget_bytes > 0)


def test_split_kv_cache_is_canonicalized_without_copy() -> None:
    key = torch.empty((4, 2, 3), dtype=torch.bfloat16)
    value = torch.empty((4, 2, 3), dtype=torch.bfloat16)

    views = _canonicalize_split_cache(
        (key, value),
        num_blocks=4,
        unpadded_page_size_bytes=24,
    )

    assert len(views) == 2
    assert [view.shape for view, _ in views] == [(4, 12), (4, 12)]
    assert [copy_size for _, copy_size in views] == [12, 12]
    assert views[0][0].data_ptr() == key.data_ptr()
    assert views[1][0].data_ptr() == value.data_ptr()


def test_split_kv_cache_coalesces_kernel_blocks() -> None:
    key = torch.empty((8, 2), dtype=torch.int8)
    value = torch.empty((8, 2), dtype=torch.int8)

    views = _canonicalize_split_cache(
        (key, value),
        num_blocks=4,
        unpadded_page_size_bytes=8,
        coalesce_interleaved=True,
    )

    assert [view.shape for view, _ in views] == [(4, 4), (4, 4)]
    assert [copy_size for _, copy_size in views] == [4, 4]


@pytest.mark.parametrize("reverse_order", [False, True])
def test_split_kv_cache_coalesces_interleaved_kernel_blocks(reverse_order: bool) -> None:
    num_blocks = 2
    kernel_blocks_per_page = 3
    kernel_block_size = 4
    num_heads = 1
    head_size = 2
    dtype = torch.bfloat16
    hidden_size = kernel_block_size * num_heads * head_size
    slot_bytes = 2 * hidden_size * dtype.itemsize
    page_bytes = kernel_blocks_per_page * slot_bytes
    total_kernel_blocks = num_blocks * kernel_blocks_per_page

    raw = torch.arange(num_blocks * page_bytes, dtype=torch.uint8)
    typed = raw.view(dtype)
    key = typed.as_strided(
        (total_kernel_blocks, kernel_block_size, num_heads, head_size),
        (slot_bytes // dtype.itemsize, head_size, head_size, 1),
        0,
    )
    value = typed.as_strided(
        (total_kernel_blocks, kernel_block_size, num_heads, head_size),
        (slot_bytes // dtype.itemsize, head_size, head_size, 1),
        hidden_size,
    )

    views = _canonicalize_split_cache(
        (value, key) if reverse_order else (key, value),
        num_blocks=num_blocks,
        unpadded_page_size_bytes=page_bytes,
    )

    assert len(views) == 1
    view, copy_size = views[0]
    assert copy_size == page_bytes
    assert tuple(view.shape) == (num_blocks, page_bytes)
    assert tuple(view.stride()) == (page_bytes, 1)
    assert view.data_ptr() == key.data_ptr()
    assert view.dtype == torch.int8
    assert torch.equal(view, raw.view(num_blocks, page_bytes).view(torch.int8))


@pytest.mark.parametrize(
    "case",
    [
        "gap_between_parts",
        "separate_storages",
        "non_positive_num_blocks",
        "storage_bounds_exceeded",
    ],
)
def test_coalesce_interleaved_slots_rejects_unsafe_layouts(case: str) -> None:
    num_blocks = 2
    factor = 2
    total_kernel_blocks = num_blocks * factor
    part_bytes = 4
    slot_bytes = 2 * part_bytes
    page_bytes = factor * slot_bytes

    raw = torch.empty(num_blocks * page_bytes, dtype=torch.int8)
    key = raw.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), 0)
    value = raw.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), part_bytes)

    if case == "gap_between_parts":
        gapped = torch.empty(num_blocks * page_bytes + 2, dtype=torch.int8)
        key = gapped.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), 0)
        value = gapped.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), part_bytes + 2)
    elif case == "separate_storages":
        other = torch.empty(num_blocks * page_bytes, dtype=torch.int8)
        value = other.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), part_bytes)
    elif case == "non_positive_num_blocks":
        num_blocks = 0
    elif case == "storage_bounds_exceeded":
        short = torch.empty(num_blocks * page_bytes - 2, dtype=torch.int8)
        key = short.as_strided((total_kernel_blocks, 2), (slot_bytes, 1), 0)
        value = short.as_strided((total_kernel_blocks, 2), (slot_bytes, 1), part_bytes)

    assert _coalesce_interleaved_slots(((key, part_bytes), (value, part_bytes)), num_blocks, factor) is None


@pytest.mark.parametrize("factor", [1, 2, 4])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
def test_ascend_connector_round_trips_interleaved_kernel_blocks(
    monkeypatch: pytest.MonkeyPatch,
    factor: int,
    padded: bool,
    dtype: torch.dtype,
) -> None:
    """Manager-page transfers preserve K/V, padding, and unselected pages."""
    layer_name = "model.layers.0.self_attn"
    num_blocks = 4
    # Prefix storage and one extra manager page exercise offsets and capacity
    # beyond the cache manager's minimum number of blocks.
    slot_elements = 6 if padded else 4
    raw = torch.arange(1 + (num_blocks + 1) * factor * slot_elements, dtype=torch.int64).to(dtype)
    slots = raw[1:].view(-1, slot_elements)
    key, value = slots[:, :2], slots[:, 2:4]
    original = raw.clone()
    spec = AttentionSpec(
        block_size=factor,
        num_kv_heads=1,
        head_size=2,
        dtype=dtype,
    )
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
        kv_cache_tensors=[],
    )
    worker.vllm_config = object()
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})

    worker.register_kv_caches({layer_name: (key, value)})

    canonical = captured[0]
    refs = canonical.group_data_refs[0]
    assert sum(ref.page_size_bytes for ref in refs) == spec.unpadded_page_size_bytes
    expected_refs = factor if padded else 1
    expected_ref_bytes = spec.unpadded_page_size_bytes // expected_refs
    assert len(refs) == expected_refs
    blocks = torch.tensor([3, 1])
    saved = []
    for ref in refs:
        view = canonical.tensors[ref.tensor_idx].tensor
        assert view.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
        assert view.shape == (num_blocks, expected_ref_bytes)
        assert view.stride() == (factor * slot_elements * raw.element_size(), 1)
        assert ref.mapping is None
        saved.append(view[blocks].clone())
        view[blocks] = 0

    expected = original.clone()
    expected_slots = expected[1:].view(-1, slot_elements)
    for block in blocks.tolist():
        expected_slots[block * factor : (block + 1) * factor, :4] = 0
    assert torch.equal(raw.view(torch.int8), expected.view(torch.int8))

    for ref, data in zip(refs, saved):
        canonical.tensors[ref.tensor_idx].tensor[blocks] = data
    assert torch.equal(raw.view(torch.int8), original.view(torch.int8))


def test_interleaved_cache_keeps_gaps_between_components() -> None:
    slots = torch.arange(40, dtype=torch.int8).view(8, 5)
    key, value = slots[:, :2], slots[:, 3:]

    views = _canonicalize_split_cache((key, value), num_blocks=4, unpadded_page_size_bytes=8, coalesce_interleaved=True)

    expected = (key[::2], key[1::2], value[::2], value[1::2])
    assert len(views) == len(expected)
    for (view, size), component in zip(views, expected):
        assert size == 2
        torch.testing.assert_close(view, component)


def test_extra_physical_blocks_do_not_hide_separate_value_cache() -> None:
    key = torch.empty((10, 2), dtype=torch.int8)
    value = torch.empty((10, 2), dtype=torch.int8)

    views = _canonicalize_split_cache(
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

    views = _canonicalize_split_cache(
        (key, scale, full),
        num_blocks=4,
        unpadded_page_size_bytes=8,
        coalesce_interleaved=True,
    )

    assert len(views) == 1
    assert views[0][0].data_ptr() == full.data_ptr()
    assert views[0][0].shape == (4, 8)
    assert views[0][1] == 8


@pytest.mark.parametrize("component_strides", [(6, 1), (8, 4)])
def test_mrv2_overlapping_view_must_cover_the_whole_component(
    component_strides: tuple[int, int],
) -> None:
    backing = torch.empty(32, dtype=torch.int8)
    full = backing.view(4, 8)[:, :4]
    # The component starts inside the full view, but its later rows or
    # non-contiguous payload reach bytes outside of that view.
    component = torch.as_strided(backing, (4, 2), component_strides, storage_offset=1)

    with pytest.raises(ValueError, match="components do not cover one logical page"):
        _canonicalize_split_cache(
            (full, component), num_blocks=4, unpadded_page_size_bytes=4, coalesce_interleaved=True
        )


@pytest.mark.parametrize("factor", [1, 2])
def test_split_kv_cache_rejects_noncontiguous_block_payload(factor: int) -> None:
    key = torch.empty((4 * factor, 2, 3), dtype=torch.int8).transpose(1, 2)
    value = torch.empty((4 * factor, 3, 2), dtype=torch.int8)

    with pytest.raises(ValueError, match="block payload is non-contiguous"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=4,
            unpadded_page_size_bytes=12 * factor,
        )


def test_interleaved_cache_rejects_noncontiguous_payload_before_coalescing() -> None:
    slots = torch.empty((8, 12), dtype=torch.int8)
    key = slots[:, :6].view(8, 2, 3).transpose(1, 2)
    value = slots[:, 6:]

    with pytest.raises(ValueError, match="block payload is non-contiguous"):
        _canonicalize_split_cache((key, value), num_blocks=4, unpadded_page_size_bytes=24, coalesce_interleaved=True)


def test_ascend_connector_worker_accepts_separate_kv_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer_name = "model.layers.0.self_attn"
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=3,
        dtype=torch.bfloat16,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
        kv_cache_tensors=[],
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
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_groups=[
            KVCacheGroup.from_layers({layer_name: MambaManager.layer_config(spec, enable_prefix_caching=True)})
        ],
        kv_cache_tensors=[],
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
    worker.register_kv_caches({layer_name: (first_state, second_state)})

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


def test_ascend_offloading_connector_layout_requirement() -> None:
    standard_cfg = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))
    hisparse_cfg = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=object()))
    assert AscendOffloadingConnector.get_required_kvcache_layout(standard_cfg) is None  # type: ignore[arg-type]
    assert AscendOffloadingConnector.get_required_kvcache_layout(hisparse_cfg) == "BLHNC"  # type: ignore[arg-type]


def _pattern_int8(shape: tuple[int, ...], offset: int) -> torch.Tensor:
    total = 1
    for dim in shape:
        total *= dim
    return (((torch.arange(total, dtype=torch.int32) + offset) % 251) - 125).to(torch.int8).view(shape)


def _make_fake_npu_view(backing: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(
        ndim=backing.ndim,
        dtype=backing.dtype,
        shape=backing.shape,
        device=SimpleNamespace(type="npu"),
    )


def _setup_memmove_dma(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[list[int], list[int], list[int], int]]:
    npu = MagicMock()
    npu.Stream.side_effect = Mock

    def make_event(**_):
        event = Mock()
        event.query.return_value = True
        event.elapsed_time.return_value = 1.0
        return event

    npu.Event.side_effect = make_event
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(cpu_npu_mod, "is_pin_memory_available", lambda: False)
    recorded: list[tuple[list[int], list[int], list[int], int]] = []

    def memmove_batch(
        src_ptrs: torch.Tensor,
        dst_ptrs: torch.Tensor,
        sizes: torch.Tensor,
        direction: int,
    ) -> None:
        src_list = src_ptrs.tolist()
        dst_list = dst_ptrs.tolist()
        size_list = sizes.tolist()
        recorded.append((src_list, dst_list, size_list, direction))
        for src_addr, dst_addr, nbytes in zip(src_list, dst_list, size_list):
            ctypes.memmove(dst_addr, src_addr, nbytes)

    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", memmove_batch, raising=False)
    return recorded


@pytest.mark.parametrize("npu_to_cpu", [True, False], ids=["d2h", "h2d"])
@pytest.mark.parametrize(
    ("gpu_blocks", "cpu_chunks", "blocks_per_chunk", "block_idx", "expected_sizes_per_ref"),
    [
        # Full contiguous span across 4 blocks merges into 1 op per tensor.
        ([0, 1, 2, 3], [0, 1, 2, 3], 1, 0, [64]),
        # Mixed contiguous runs + isolated block + reversed pair stay exact.
        ([0, 1, 2, 5, 7, 6], [0, 1, 2, 4, 6, 7], 1, 0, [48, 16, 16, 16]),
        # Disjoint / non-contiguous blocks stay separate (fast path).
        ([0, 2, 4], [0, 2, 4], 1, 0, [16, 16, 16]),
        # Multi-sub-block chunks coalesce within each chunk even when chunk IDs are fragmented,
        # and respect partial-chunk skip_count at the leading edge.
        ([1, 2, 3, 4, 5], [3, 1], 4, 1, [48, 32]),
    ],
    ids=["contiguous", "mixed_runs", "disjoint", "chunked_partial_skip"],
)
def test_native_handler_coalesces_dma_descriptors_byte_exact(
    monkeypatch: pytest.MonkeyPatch,
    npu_to_cpu: bool,
    gpu_blocks: list[int],
    cpu_chunks: list[int],
    blocks_per_chunk: int,
    block_idx: int,
    expected_sizes_per_ref: list[int],
) -> None:
    recorded = _setup_memmove_dma(monkeypatch)
    page_bytes = 16
    num_gpu_blocks = 8
    num_cpu_chunks = 8

    npu_backings = [_pattern_int8((num_gpu_blocks, page_bytes), 10 + idx * 71) for idx in range(2)]
    cpu_tensors = [torch.full((num_cpu_chunks, page_bytes * blocks_per_chunk), -7, dtype=torch.int8) for _ in range(2)]
    if not npu_to_cpu:
        for idx, cpu_t in enumerate(cpu_tensors):
            cpu_t.copy_(_pattern_int8(tuple(cpu_t.shape), 40 + idx * 89))
        for npu_t in npu_backings:
            npu_t.fill_(-9)

    refs = [CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page_bytes) for i in range(2)]
    handler = SingleDirectionNPUOffloadingHandler(
        npu_tensors=[_make_fake_npu_view(t) for t in npu_backings],  # type: ignore[misc]
        cpu_tensors=cpu_tensors,
        blocks_per_chunk=blocks_per_chunk,
        kv_cache_groups_data_refs=[refs],
        npu_to_cpu=npu_to_cpu,
    )

    ptrs = np.concatenate([np.array([t[b].data_ptr() for b in gpu_blocks], dtype=np.uint64) for t in npu_backings])
    sizes: np.ndarray = np.full(len(ptrs), page_bytes, dtype=np.uint64)
    device_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=(len(gpu_blocks),),
        group_data_ref_counts=(2,),
        block_indices=(block_idx,),
    )
    cpu_spec = CPULoadStoreSpec(cpu_chunks)
    src_spec, dst_spec = (device_ptrs, cpu_spec) if npu_to_cpu else (cpu_spec, device_ptrs)

    expected_dst = [t.clone() for t in (cpu_tensors if npu_to_cpu else npu_backings)]
    skip = block_idx % blocks_per_chunk
    sub_slots = [(c, s) for c in cpu_chunks for s in range(blocks_per_chunk)][skip : skip + len(gpu_blocks)]
    for t_idx in range(2):
        for g_blk, (c_blk, sub) in zip(gpu_blocks, sub_slots):
            cpu_slice = slice(sub * page_bytes, (sub + 1) * page_bytes)
            if npu_to_cpu:
                expected_dst[t_idx][c_blk, cpu_slice].copy_(npu_backings[t_idx][g_blk])
            else:
                expected_dst[t_idx][g_blk].copy_(cpu_tensors[t_idx][c_blk, cpu_slice])

    assert handler.transfer_async(1, src_spec, dst_spec)
    assert len(recorded) == 1
    assert recorded[0][2] == expected_sizes_per_ref * 2

    (result,) = handler.get_finished()
    assert result.success
    assert result.transfer_size == len(gpu_blocks) * page_bytes * 2

    actual_dst = cpu_tensors if npu_to_cpu else npu_backings
    for actual, expected in zip(actual_dst, expected_dst):
        assert torch.equal(actual, expected)


def test_native_handler_hybrid_groups_and_strided_rows_coalesce_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded = _setup_memmove_dma(monkeypatch)
    # Group 0: contiguous 32-byte rows; Group 1: strided 16-byte payload inside 32-byte rows.
    g0_npu = _pattern_int8((4, 32), 1)
    g1_slab = _pattern_int8((4, 32), 131)
    g1_npu = g1_slab[:, :16]
    g0_cpu = torch.zeros((4, 32), dtype=torch.int8)
    g1_cpu = torch.zeros((4, 16), dtype=torch.int8)

    handler = SingleDirectionNPUOffloadingHandler(
        npu_tensors=[_make_fake_npu_view(g0_npu), _make_fake_npu_view(g1_npu)],  # type: ignore[misc]
        cpu_tensors=[g0_cpu, g1_cpu],
        blocks_per_chunk=1,
        kv_cache_groups_data_refs=[
            [CanonicalKVCacheRef(tensor_idx=0, page_size_bytes=32)],
            [CanonicalKVCacheRef(tensor_idx=1, page_size_bytes=16)],
        ],
        npu_to_cpu=True,
    )
    ptrs = np.array(
        [g0_npu[i].data_ptr() for i in range(4)] + [g1_npu[i].data_ptr() for i in range(4)],
        dtype=np.uint64,
    )
    sizes = np.array([32] * 4 + [16] * 4, dtype=np.uint64)
    device_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=(4, 4),
        group_data_ref_counts=(1, 1),
        block_indices=(0, 0),
    )
    assert handler.transfer_async(7, device_ptrs, CPULoadStoreSpec([0, 1, 2, 3, 0, 1, 2, 3]))
    # Group 0 merges 4 -> 1 (128B); Group 1 has 32B device stride > 16B size so stays 4 x 16B.
    assert recorded[0][2] == [128, 16, 16, 16, 16]
    assert torch.equal(g0_cpu, g0_npu)
    assert torch.equal(g1_cpu, g1_npu)


@pytest.mark.parametrize(
    ("src_u64", "dst_u64", "sizes_i64", "expected_n", "expected_sizes"),
    [
        # Empty and single-element fast paths.
        ([], [], [], 0, []),
        ([0x1000], [0x2000], [16], 1, [16]),
        # Crossing the signed int64 boundary (2^63 - 16 -> 2^63) merges safely via uint64 view.
        ([(1 << 63) - 16, 1 << 63], [0x2000, 0x2010], [16, 32], 1, [48]),
        # Uint64 address wraparound (2^64 - 16 -> 0) must never merge.
        ([(1 << 64) - 16, 0], [0x2000, 0x2010], [16, 16], 2, [16, 16]),
        # Merged span exceeding int64 max (2^62 + 2^62 = 2^63) bails out without mutation.
        ([0, 1 << 62], [0, 1 << 62], [1 << 62, 1 << 62], 2, [1 << 62, 1 << 62]),
        # Zero-sized and negative-sized descriptors must not merge.
        ([0x1000, 0x1000], [0x2000, 0x2000], [0, 16], 2, [0, 16]),
        ([0x1000, 0x1000 - 1, 0x2000, 0x2010], [0x3000, 0x3000 - 1, 0x4000, 0x4010], [-1, 16, 16, 16], 3, [-1, 16, 32]),
    ],
    ids=[
        "empty",
        "single",
        "cross_int64_sign",
        "u64_wrap_guard",
        "int64_sum_overflow_guard",
        "zero_size_guard",
        "negative_size_with_valid_run",
    ],
)
def test_coalesce_descriptors_boundary_and_overflow_safety(
    src_u64: list[int],
    dst_u64: list[int],
    sizes_i64: list[int],
    expected_n: int,
    expected_sizes: list[int],
) -> None:
    src = np.array(src_u64, dtype=np.uint64).view(np.int64)
    dst = np.array(dst_u64, dtype=np.uint64).view(np.int64)
    sizes = np.array(sizes_i64, dtype=np.int64)
    orig_src = src.copy()
    orig_dst = dst.copy()

    n = _coalesce_descriptors(src, dst, sizes)

    assert n == expected_n
    assert sizes[:n].tolist() == expected_sizes
    if n == len(sizes_i64):
        assert np.array_equal(src, orig_src)
        assert np.array_equal(dst, orig_dst)
    else:
        assert src[0] == orig_src[0]
        assert dst[0] == orig_dst[0]


@pytest.mark.parametrize("npu_to_cpu", [True, False], ids=["d2h", "h2d"])
def test_native_handler_does_not_coalesce_across_ref_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    npu_to_cpu: bool,
) -> None:
    recorded = _setup_memmove_dma(monkeypatch)
    page_bytes = 16
    num_blocks = 4

    # Place two distinct refs back-to-back in both NPU and CPU virtual memory.
    npu_slab = _pattern_int8((num_blocks * 2, page_bytes), 17)
    cpu_slab = torch.full((num_blocks * 2, page_bytes), -5, dtype=torch.int8)
    if not npu_to_cpu:
        cpu_slab.copy_(_pattern_int8((num_blocks * 2, page_bytes), 73))
        npu_slab.fill_(-9)

    npu_refs = [npu_slab[:num_blocks], npu_slab[num_blocks:]]
    cpu_refs = [cpu_slab[:num_blocks], cpu_slab[num_blocks:]]
    assert npu_refs[0][num_blocks - 1].data_ptr() + page_bytes == npu_refs[1][0].data_ptr()
    assert cpu_refs[0][num_blocks - 1].data_ptr() + page_bytes == cpu_refs[1][0].data_ptr()

    handler = SingleDirectionNPUOffloadingHandler(
        npu_tensors=[_make_fake_npu_view(t) for t in npu_refs],  # type: ignore[misc]
        cpu_tensors=cpu_refs,
        blocks_per_chunk=1,
        kv_cache_groups_data_refs=[[CanonicalKVCacheRef(tensor_idx=i, page_size_bytes=page_bytes) for i in range(2)]],
        npu_to_cpu=npu_to_cpu,
    )
    ptrs = np.concatenate([np.array([t[i].data_ptr() for i in range(num_blocks)], dtype=np.uint64) for t in npu_refs])
    sizes: np.ndarray = np.full(len(ptrs), page_bytes, dtype=np.uint64)
    device_ptrs = DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=(num_blocks,),
        group_data_ref_counts=(2,),
        block_indices=(0,),
    )
    cpu_spec = CPULoadStoreSpec(list(range(num_blocks)))
    src_spec, dst_spec = (device_ptrs, cpu_spec) if npu_to_cpu else (cpu_spec, device_ptrs)

    assert handler.transfer_async(9, src_spec, dst_spec)
    # Each ref coalesces its 4 contiguous blocks into 64B, but never merges across ref0 -> ref1.
    assert recorded[0][2] == [64, 64]
    assert torch.equal(cpu_slab, npu_slab)
