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


def test_native_offload_rejects_incomplete_declared_planes():
    from vllm_ascend.attention.kv_cache_interface import KVCacheComponentPlanes

    # A byte total alone cannot certify that each plane has whole block rows.
    planes = KVCacheComponentPlanes((torch.zeros(3, 4, dtype=torch.int8), torch.zeros(5, 4, dtype=torch.int8)))
    with pytest.raises(ValueError, match="whole, dense manager blocks"):
        _canonicalize_split_cache(planes, num_blocks=2, unpadded_page_size_bytes=16)
    with pytest.raises(ValueError, match="full unpadded cache"):
        _canonicalize_split_cache(planes, num_blocks=1, unpadded_page_size_bytes=64)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("heads,layout", [(1, "LBNHC"), (2, "LBNHC"), (2, "LBHNC")])
def test_native_offload_round_trip_bound_planes(monkeypatch, ratio, heads, layout):
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.kv_cache_binding import (
        KVCacheViewMixin,
        bind_ascend_kv_caches,
        bound_component_planes,
    )
    from vllm_ascend.attention.kv_cache_interface import AscendGQASpec
    from vllm_ascend.worker.v2.kv_cache_init import sync_contiguous_plane_copy_views

    class Backend(KVCacheViewMixin):
        @staticmethod
        def get_dense_kv_cache_layout(spec, layout):
            return "planes"

    spec = AscendGQASpec(
        block_size=4, num_kv_heads=heads, head_size=3, dtype=torch.bfloat16, contiguous_cache_components=True
    )
    group = KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec) for name in ("pa", "ordinary")})
    overlay = KVCacheGroup.from_layers({"alias": FullAttentionManager.layer_config(spec)})
    worker = AscendOffloadingConnectorWorker.__new__(AscendOffloadingConnectorWorker)
    # Both layers request planes, but the second shares a slot with another group.
    pitch = spec.page_size_bytes
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=3,
        kv_cache_layout=KVCacheLayout[layout],
        kv_cache_groups=[group, overlay],
        kv_cache_tensors=[
            SimpleNamespace(
                layers=["pa", "ordinary"], offset=0, layer_stride=3 * pitch, block_stride=pitch, host_resident=False
            ),
            SimpleNamespace(
                layers=["alias"], offset=3 * pitch, layer_stride=3 * pitch, block_stride=pitch, host_resident=False
            ),
        ],
        prefix_cacheable_group_ids=(0,),
        hisparse_host_num_blocks=None,
        pool_num_blocks=lambda pool: 3,
    )
    storage = torch.zeros(3 * pitch // 2 + 16, dtype=spec.dtype)
    raw = storage[8:-8]
    if layout == "LBNHC":
        page = raw.view(3 * ratio, 4 // ratio, heads, 6).transpose(1, 2)
    else:
        page = raw.view(3 * ratio, heads, 4 // ratio, 6)
    ordinary = torch.zeros_like(page)
    context = {}
    for name, tensor in (("pa", page), ("ordinary", ordinary)):
        layer = SimpleNamespace(layer_name=name, kv_cache=tensor, get_attn_backend=lambda: Backend)
        layer.bind_kv_cache = lambda views, target=layer: setattr(target, "kv_cache", views)
        context[name] = layer
    worker.vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=context))
    copies: dict[str, tuple[torch.Tensor, ...]] = {}
    bind_ascend_kv_caches(context, worker.kv_cache_config, record_copy_views=copies)
    assert list(copies) == ["pa"]
    key, value = context["pa"].kv_cache
    assert copies["pa"] is context["pa"].kv_cache
    assert bound_component_planes(context["pa"], ordinary, spec) is None  # stale binding
    # Same address and payload size, but padding separates successive blocks.
    padded = page.as_strided(page.shape, (page.stride(0) + 1, *page.stride()[1:]))
    assert bound_component_planes(context["pa"], padded, spec) is None
    runner = SimpleNamespace(
        kv_caches=[page, ordinary],
        kv_caches_by_layer={"pa": page, "ordinary": ordinary},
        model_state=SimpleNamespace(_block_copy_views=copies),
    )
    sync_contiguous_plane_copy_views(runner)
    assert runner.kv_caches[0] is key and runner.kv_caches[1] is value and runner.kv_caches[2] is ordinary
    markers = ((key, 3), (value, 7), (ordinary, 9))
    for tensor, marker in markers:
        tensor[:ratio].fill_(marker)
    for tensor in runner.kv_caches:
        tensor[ratio : 2 * ratio].copy_(tensor[:ratio])
    for tensor, marker in markers:
        assert tensor[: 2 * ratio].eq(marker).all() and tensor[2 * ratio :].eq(0).all()
        tensor[ratio : 2 * ratio].zero_()

    class Pages(dict):
        kernel_block_sizes = (4 // ratio,)
        memory = SimpleNamespace(
            layer_spans={"ordinary": (SimpleNamespace(pool=0),)},
            span_view=lambda span, blocks: ordinary.view(torch.int8).as_strided((blocks, pitch), (pitch, 1)),
        )

    pages = Pages(pa=page, ordinary=ordinary)
    captured: list[CanonicalKVCaches] = []
    worker._init_worker = captured.append

    def mappings(config, cache_config, caches):
        assert caches is pages
        return {}

    monkeypatch.setattr(connector_mod, "derive_canonical_mappings", mappings)
    worker.register_kv_caches(pages)
    assert pages["pa"] is page
    (canonical,) = captured
    assert len(canonical.group_data_refs[0]) == 3
    for ref in canonical.group_data_refs[0]:
        rows = canonical.tensors[ref.tensor_idx].tensor
        host = rows[0, : ref.page_size_bytes].clone()
        rows[1, : ref.page_size_bytes].copy_(host)
    assert storage[:8].eq(0).all() and storage[-8:].eq(0).all()
    for tensor, marker in markers:
        assert tensor[: 2 * ratio].eq(marker).all()
        assert tensor[2 * ratio :].eq(0).all()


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
