# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import replace
from types import SimpleNamespace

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
from vllm.v1.kv_offload.base import CanonicalKVCaches, OffloadingWorker
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector as connector_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu import (
    NPUOffloadingWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu import (
    NPUOffloadingSpec,
    NPUTieringOffloadingSpec,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnector,
    AscendOffloadingConnectorWorker,
    _attention_block_view,
    _canonicalize_split_cache,
    _coalesce_interleaved_slots,
    _padded_state_page_bounds,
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


def test_adjacent_kv_pair_is_one_zero_copy_page() -> None:
    num_blocks, pairs_per_block = 2, 13
    pair_bytes = 131072
    raw = torch.empty(num_blocks * pairs_per_block * pair_bytes, dtype=torch.int8)
    key = raw.as_strided((num_blocks * pairs_per_block, 65536), (pair_bytes, 1))
    value = raw.as_strided((num_blocks * pairs_per_block, 65536), (pair_bytes, 1), 65536)

    views = _canonicalize_split_cache(
        (key, value),
        num_blocks=num_blocks,
        unpadded_page_size_bytes=pairs_per_block * pair_bytes,
    )

    assert len(views) == 1
    view, copied = views[0]
    assert view.shape == (num_blocks, pairs_per_block * pair_bytes)
    assert view.stride() == (pairs_per_block * pair_bytes, 1)
    assert copied == pairs_per_block * pair_bytes
    assert view.data_ptr() == key.data_ptr()
    for block in range(num_blocks):
        for pair in range(pairs_per_block):
            kernel_page = block * pairs_per_block + pair
            expected = torch.cat((key[kernel_page], value[kernel_page]))
            actual = view[block, pair * pair_bytes : (pair + 1) * pair_bytes]
            assert torch.equal(actual, expected)


def test_adjacent_kv_pair_rejects_noncontiguous_payload() -> None:
    raw = torch.empty(16, dtype=torch.int8)
    key = raw.as_strided((2, 2, 2), (8, 1, 2))
    value = raw.as_strided((2, 2, 2), (8, 1, 2), 4)

    with pytest.raises(ValueError, match="block payload is non-contiguous"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=2,
            unpadded_page_size_bytes=8,
        )


def test_adjacent_kv_pair_rejects_out_of_bounds_storage() -> None:
    raw = torch.empty(16, dtype=torch.int8)
    key = raw.as_strided((2, 4), (8, 1))
    value = raw.as_strided((2, 4), (8, 1), 4)
    raw.untyped_storage().resize_(8)

    with pytest.raises(ValueError, match="exceeds its backing storage"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=2,
            unpadded_page_size_bytes=8,
        )


def test_adjacent_kv_pair_rejects_too_few_physical_pages() -> None:
    raw = torch.empty(32, dtype=torch.int8)
    key = raw.as_strided((2, 4), (8, 1))
    value = raw.as_strided((2, 4), (8, 1), 4)

    with pytest.raises(ValueError, match="too few physical pages"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=3,
            unpadded_page_size_bytes=8,
        )


def test_adjacent_kv_pair_rejects_non_divisible_page_size() -> None:
    raw = torch.empty(32, dtype=torch.int8)
    key = raw.as_strided((2, 4), (8, 1))
    value = raw.as_strided((2, 4), (8, 1), 4)

    with pytest.raises(ValueError, match="do not cover one logical page"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=2,
            unpadded_page_size_bytes=12,
        )


def test_padded_state_page_accepts_nonzero_storage_offset() -> None:
    # Prefix state regions before GDN are legal; absolute pointer alignment is not.
    raw = torch.empty(7 + 4 * 8, dtype=torch.int8)
    first = raw.as_strided((4, 2), (8, 1), storage_offset=7)
    second = raw.as_strided((4, 3), (8, 1), storage_offset=9)

    assert _padded_state_page_bounds((first, second), 4, 8) == 7


def test_padded_state_page_rejects_internal_gap() -> None:
    raw = torch.arange(32, dtype=torch.int8).view(4, 8)
    first = raw[:, :2]
    second = raw[:, 4:7]
    assert _padded_state_page_bounds((first, second), 4, 8) is None


def test_padded_state_page_rejects_non_contiguous_inner_strides() -> None:
    raw = torch.empty(4 * 8, dtype=torch.int8)
    transposed = raw.as_strided((4, 2, 2), (8, 1, 2))
    second = raw.as_strided((4, 2), (8, 1), storage_offset=4)
    assert _padded_state_page_bounds((transposed, second), 4, 8) is None


def test_padded_state_page_rejects_empty_requests() -> None:
    raw = torch.empty(4 * 8, dtype=torch.int8)
    first = raw.as_strided((4, 2), (8, 1))
    second = raw.as_strided((4, 3), (8, 1), storage_offset=2)
    scalar = raw.as_strided((), ())
    assert _padded_state_page_bounds((first, second), 0, 8) is None
    assert _padded_state_page_bounds((scalar, second), 4, 8) is None


def test_padded_state_page_rejects_overlap_and_out_of_bounds() -> None:
    raw = torch.empty(4 * 8, dtype=torch.int8)
    first = raw.as_strided((4, 4), (8, 1))
    overlapping = raw.as_strided((4, 5), (8, 1), storage_offset=3)
    assert _padded_state_page_bounds((first, overlapping), 4, 8) is None

    short_raw = torch.empty(3 * 8 + 7, dtype=torch.int8)
    first = short_raw.as_strided((4, 2), (8, 1))
    second = short_raw.as_strided((4, 3), (8, 1), storage_offset=2)
    assert _padded_state_page_bounds((first, second), 4, 8) is None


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


@pytest.mark.parametrize("state_type", [tuple, list])
def test_ascend_connector_worker_accepts_aligned_mamba_states(
    monkeypatch: pytest.MonkeyPatch,
    state_type: type,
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
    worker.register_kv_caches({layer_name: state_type((first_state, second_state))})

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


def test_ascend_connector_worker_accepts_bounded_padded_mamba_states(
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

    raw = torch.empty(7 + 4 * 8, dtype=torch.int8)
    first_state = raw.as_strided((4, 2), (8, 1), storage_offset=7)
    second_state = raw.as_strided((4, 3), (8, 1), storage_offset=9)
    worker.register_kv_caches({layer_name: (first_state, second_state)})

    canonical = captured[0]
    assert [tensor.tensor.shape for tensor in canonical.tensors] == [(4, 8)]
    assert [tensor.page_size_bytes for tensor in canonical.tensors] == [8]
    assert [ref.page_size_bytes for ref in canonical.group_data_refs[0]] == [5]
    assert canonical.tensors[0].tensor.data_ptr() == first_state.data_ptr()


def test_ascend_connector_worker_splits_gapped_padded_mamba_states(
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

    raw = torch.arange(4 * 8, dtype=torch.int8)
    first_state = raw.as_strided((4, 2), (8, 1))
    second_state = raw.as_strided((4, 3), (8, 1), storage_offset=4)
    worker.register_kv_caches({layer_name: (first_state, second_state)})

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
    assert torch.equal(canonical.tensors[0].tensor, first_state)
    assert torch.equal(canonical.tensors[1].tensor, second_state)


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


def test_ascend_connector_worker_registers_packed_kernel_page_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single-tensor cache whose dim 0 counts kernel pages must register the
    unpadded manager page and the manager-block stride.

    Qwen4 QSA keeps its compressed keys in one tensor whose dim 0 counts
    *kernel* pages: one manager block spans ``kernel_pages`` adjacent kernel
    pages, and the spec's ``page_size_bytes`` is padded up to the shared hybrid
    page while the tensor only holds ``unpadded_page_size_bytes`` per block.
    Registering ``stride(0)`` as the manager stride, or the padded page as the
    row width, makes manager block b address bytes ``b * kernel_page_bytes``
    while it physically lives at ``b * kernel_pages * kernel_page_bytes``, so
    every offloaded block past the first round-trips through the wrong bytes.

    A tuple cache is registered alongside it here. The gate also recognizes
    packed single-tensor caches on their own so they cannot fall through to
    vLLM's generic registration.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    main_layer = "model.layers.0.self_attn.attn"
    comp_layer = "model.layers.0.self_attn.attn_compressed"
    num_blocks, kernel_pages, kernel_page_bytes = 3, 13, 8192
    unpadded_page_bytes = kernel_pages * kernel_page_bytes
    # The hybrid pool pads every attention page up to the shared page.
    padded_page_bytes = 2 * unpadded_page_bytes

    comp_spec = MLAAttentionSpec(
        block_size=1664,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    assert comp_spec.unpadded_page_size_bytes == unpadded_page_bytes
    object.__setattr__(comp_spec, "page_size_padded", padded_page_bytes)
    assert comp_spec.page_size_bytes == padded_page_bytes

    main_spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.uint8)
    main_page_bytes = main_spec.page_size_bytes
    assert main_page_bytes % 2 == 0
    main_part_bytes = main_page_bytes // 2

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=[
            KVCacheGroup.from_layers({main_layer: FullAttentionManager.layer_config(main_spec)}),
            KVCacheGroup.from_layers({comp_layer: FullAttentionManager.layer_config(comp_spec)}),
        ],
        kv_cache_tensors=[],
    )
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = kv_cache_config
    worker.vllm_config = object()
    worker.spec = SimpleNamespace(
        config=SimpleNamespace(worker_kv_bytes_per_block=unpadded_page_bytes + main_page_bytes)
    )
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})

    main_raw = torch.zeros(num_blocks * main_page_bytes, dtype=torch.int8)
    main_k = main_raw.as_strided((num_blocks, main_part_bytes), (main_page_bytes, 1), 0)
    main_v = main_raw.as_strided((num_blocks, main_part_bytes), (main_page_bytes, 1), main_part_bytes)

    # Flat slab where kernel page p owns bytes [p * kernel_page_bytes, +kernel_page_bytes).
    comp_raw = (torch.arange(num_blocks * unpadded_page_bytes, dtype=torch.int32) % 251).to(torch.int8)
    comp_cache = comp_raw.as_strided(
        (num_blocks * kernel_pages, kernel_page_bytes),
        (kernel_page_bytes, 1),
    )

    worker.register_kv_caches({main_layer: (main_k, main_v), comp_layer: comp_cache})

    assert len(captured) == 1
    canonical = captured[0]
    comp_views = [
        canonical.tensors[ref.tensor_idx].tensor
        for refs in canonical.group_data_refs
        for ref in refs
        if canonical.tensors[ref.tensor_idx].tensor.shape[1] == unpadded_page_bytes
    ]
    assert len(comp_views) == 1, "compressed view must keep the unpadded page width"
    view = comp_views[0]
    assert view.shape == (num_blocks, unpadded_page_bytes)
    assert view.stride(0) == unpadded_page_bytes, "manager-block stride must span every kernel page"
    for block in range(num_blocks):
        expected = comp_raw[block * unpadded_page_bytes : (block + 1) * unpadded_page_bytes]
        assert torch.equal(view[block], expected), f"manager block {block} addresses the wrong bytes"


def test_ascend_connector_worker_adapts_packed_single_tensor_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    layer = "model.layers.0.self_attn.attn_compressed"
    num_blocks, kernel_pages, kernel_page_bytes = 2, 13, 8192
    unpadded_page_bytes = kernel_pages * kernel_page_bytes
    comp_spec = MLAAttentionSpec(
        block_size=1664,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    assert comp_spec.unpadded_page_size_bytes == unpadded_page_bytes
    object.__setattr__(comp_spec, "page_size_padded", 2 * unpadded_page_bytes)

    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=[KVCacheGroup.from_layers({layer: FullAttentionManager.layer_config(comp_spec)})],
        kv_cache_tensors=[],
    )
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    worker.kv_cache_config = kv_cache_config
    worker.vllm_config = object()
    worker.spec = SimpleNamespace(config=SimpleNamespace(worker_kv_bytes_per_block=unpadded_page_bytes))
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append
    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", lambda *args: {})
    monkeypatch.setattr(
        connector_mod.OffloadingConnectorWorker,
        "register_kv_caches",
        lambda *args, **kwargs: pytest.fail("packed attention cache must not delegate to upstream"),
    )

    raw = (torch.arange(num_blocks * unpadded_page_bytes, dtype=torch.int32) % 251).to(torch.int8)
    cache = raw.as_strided((num_blocks * kernel_pages, kernel_page_bytes), (kernel_page_bytes, 1))

    worker.register_kv_caches({layer: cache})

    assert len(captured) == 1
    view = captured[0].tensors[0].tensor
    assert view.shape == (num_blocks, unpadded_page_bytes)
    for block in range(num_blocks):
        expected = raw[block * unpadded_page_bytes : (block + 1) * unpadded_page_bytes]
        assert torch.equal(view[block], expected)


def test_attention_block_view_packed_kernel_pages_match_source_bytes() -> None:
    num_blocks, kernel_pages, kernel_page_bytes = 2, 13, 8192
    unpadded = kernel_pages * kernel_page_bytes
    assert unpadded == 106496
    raw = (torch.arange(num_blocks * unpadded, dtype=torch.int32) % 251).to(torch.int8)
    cache = raw.as_strided((num_blocks * kernel_pages, kernel_page_bytes), (kernel_page_bytes, 1))

    view = _attention_block_view(cache, num_blocks, unpadded)

    assert view.shape == (num_blocks, unpadded)
    assert view.stride() == (unpadded, 1)
    for block in range(num_blocks):
        assert torch.equal(view[block], raw[block * unpadded : (block + 1) * unpadded])


def test_attention_block_view_rejects_gapped_packed_kernel_pages() -> None:
    num_blocks, kernel_pages, kernel_page_bytes, kernel_stride_bytes = 2, 4, 8, 16
    raw = torch.empty(num_blocks * kernel_pages * kernel_stride_bytes, dtype=torch.int8)
    cache = raw.as_strided(
        (num_blocks * kernel_pages, kernel_page_bytes),
        (kernel_stride_bytes, 1),
    )

    with pytest.raises(ValueError, match="packed kernel pages are non-contiguous"):
        _attention_block_view(cache, num_blocks, kernel_pages * kernel_page_bytes)


def test_attention_block_view_padded_nonpacked_tensor_uses_real_stride() -> None:
    num_blocks, page_bytes, padded_stride = 3, 64, 96
    raw = (torch.arange(num_blocks * padded_stride, dtype=torch.int32) % 251).to(torch.int8)
    cache = raw.as_strided((num_blocks, page_bytes), (padded_stride, 1))

    view = _attention_block_view(cache, num_blocks, page_bytes)

    assert view.shape == (num_blocks, page_bytes)
    assert view.stride() == (padded_stride, 1)
    for block in range(num_blocks):
        assert torch.equal(view[block], raw[block * padded_stride : block * padded_stride + page_bytes])


def test_attention_block_view_padded_page_spans_real_stride() -> None:
    num_blocks, unpadded_bytes, padded_page, padded_stride = 3, 64, 88, 96
    raw = torch.empty(num_blocks * padded_stride, dtype=torch.int8)
    cache = raw.as_strided((num_blocks, unpadded_bytes), (padded_stride, 1))

    view = _attention_block_view(cache, num_blocks, unpadded_bytes, page_size_bytes=padded_page)

    assert view.shape == (num_blocks, padded_page)
    assert view.stride() == (padded_stride, 1)
    view = _attention_block_view(cache, num_blocks, unpadded_bytes, page_size_bytes=128)
    assert view.shape == (num_blocks, padded_stride)


def test_attention_block_view_rejects_non_tiling_shape() -> None:
    raw = torch.empty(10 * 8, dtype=torch.int8)
    cache = raw.as_strided((5, 8), (8, 1))

    with pytest.raises(ValueError, match="does not tile manager blocks"):
        _attention_block_view(cache, num_blocks=2, unpadded_page_size_bytes=8 * 5)


def test_attention_block_view_rejects_overlapping_manager_stride() -> None:
    raw = torch.empty(4 * 8, dtype=torch.int8)
    cache = raw.as_strided((4, 8), (8, 1))

    with pytest.raises(ValueError, match="manager blocks overlap"):
        _attention_block_view(cache, num_blocks=2, unpadded_page_size_bytes=24)


def test_attention_block_view_rejects_noncontiguous_payload() -> None:
    raw = torch.empty(4 * 8, dtype=torch.int8)
    cache = raw.as_strided((4, 2, 4), (8, 1, 2))

    with pytest.raises(ValueError, match="block payload is non-contiguous"):
        _attention_block_view(cache, num_blocks=2, unpadded_page_size_bytes=8)


def test_attention_block_view_rejects_storage_out_of_bounds() -> None:
    raw = torch.empty(8 * 8, dtype=torch.int8)
    cache = raw.as_strided((4, 8), (8, 1))
    raw.untyped_storage().resize_(24)

    with pytest.raises(ValueError, match="exceeds its backing storage"):
        _attention_block_view(cache, num_blocks=4, unpadded_page_size_bytes=8)
