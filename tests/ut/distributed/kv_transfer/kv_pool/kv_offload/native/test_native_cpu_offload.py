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
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec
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
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu import NPUOffloadingSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnector,
    AscendOffloadingConnectorWorker,
    _canonicalize_split_cache,
    _coalesce_interleaved_split_cache,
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
    manager = spec.get_manager() if vllm_version_is("0.35.0") else spec.get_manager(None)
    assert isinstance(manager, CPUOffloadingManager)


def test_npu_offloading_spec_loads_through_vllm_factory() -> None:
    spec_cls = OffloadingSpecFactory.get_spec_cls(
        {
            "spec_name": "NPUOffloadingSpec",
            "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
        }
    )

    assert spec_cls is NPUOffloadingSpec


@pytest.mark.skipif(vllm_version_is("0.35.0"), reason="Main validates offloading options before spec construction")
def test_npu_tiering_validates_shared_mmap_option() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import validate_extra_config

    options = {
        "spec_name": "NPUTieringOffloadingSpec",
        "spec_module_path": "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu",
        "pin_shared_mmap": True,
        "secondary_tiers": [],
    }
    validate_extra_config(_make_config(options))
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


def test_ascend_connector_replaces_worker_with_current_vllm_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vllm_config = object()
    kv_cache_config = SimpleNamespace(kv_cache_groups=[])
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
    )

    assert [view.shape for view, _ in views] == [(4, 4), (4, 4)]
    assert [copy_size for _, copy_size in views] == [4, 4]


def test_split_kv_cache_coalesces_interleaved_kernel_blocks() -> None:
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
        (key, value),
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
        "per_slot_padding",
        "gap_between_parts",
        "separate_storages",
        "insufficient_blocks",
        "non_positive_num_blocks",
        "non_contiguous_inner_dims",
        "storage_bounds_exceeded",
    ],
)
def test_coalesce_interleaved_split_cache_rejects_unsafe_layouts(case: str) -> None:
    num_blocks = 2
    kernel_blocks_per_page = 2
    total_kernel_blocks = num_blocks * kernel_blocks_per_page
    part_bytes = 4
    slot_bytes = 2 * part_bytes
    page_bytes = kernel_blocks_per_page * slot_bytes

    raw = torch.empty(num_blocks * page_bytes, dtype=torch.int8)
    key = raw.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), 0)
    value = raw.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), part_bytes)
    part_block_bytes = (part_bytes, part_bytes)

    if case == "per_slot_padding":
        padded_stride = slot_bytes + 4
        padded = torch.empty(total_kernel_blocks * padded_stride, dtype=torch.int8)
        key = padded.as_strided((total_kernel_blocks, 2, 2), (padded_stride, 2, 1), 0)
        value = padded.as_strided((total_kernel_blocks, 2, 2), (padded_stride, 2, 1), part_bytes)
    elif case == "gap_between_parts":
        gapped = torch.empty(num_blocks * page_bytes + 2, dtype=torch.int8)
        key = gapped.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), 0)
        value = gapped.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), part_bytes + 2)
    elif case == "separate_storages":
        other = torch.empty(num_blocks * page_bytes, dtype=torch.int8)
        value = other.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 2, 1), part_bytes)
    elif case == "insufficient_blocks":
        key = raw.as_strided((total_kernel_blocks - 1, 2, 2), (slot_bytes, 2, 1), 0)
        value = raw.as_strided((total_kernel_blocks - 1, 2, 2), (slot_bytes, 2, 1), part_bytes)
    elif case == "non_positive_num_blocks":
        num_blocks = 0
    elif case == "non_contiguous_inner_dims":
        key = raw.as_strided((total_kernel_blocks, 2, 2), (slot_bytes, 1, 2), 0)
    elif case == "storage_bounds_exceeded":
        short = torch.empty(num_blocks * page_bytes - 2, dtype=torch.int8)
        key = short.as_strided((total_kernel_blocks, 2), (slot_bytes, 1), 0)
        value = short.as_strided((total_kernel_blocks, 2), (slot_bytes, 1), part_bytes)

    assert _coalesce_interleaved_split_cache((key, value), part_block_bytes, num_blocks, page_bytes) is None


def test_split_kv_cache_rejects_padded_interleaved_kernel_blocks() -> None:
    num_blocks = 2
    kernel_blocks_per_page = 2
    total_kernel_blocks = num_blocks * kernel_blocks_per_page
    part_bytes = 4
    padded_stride = 2 * part_bytes + 4
    page_bytes = kernel_blocks_per_page * 2 * part_bytes

    raw = torch.empty(total_kernel_blocks * padded_stride, dtype=torch.int8)
    key = raw.as_strided((total_kernel_blocks, 2, 2), (padded_stride, 2, 1), 0)
    value = raw.as_strided((total_kernel_blocks, 2, 2), (padded_stride, 2, 1), part_bytes)

    with pytest.raises(ValueError, match="Cannot coalesce a non-contiguous Ascend KV cache layout"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=num_blocks,
            unpadded_page_size_bytes=page_bytes,
        )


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
    )

    assert len(views) == 1
    assert views[0][0].data_ptr() == full.data_ptr()
    assert views[0][0].shape == (4, 8)
    assert views[0][1] == 8


def test_split_kv_cache_rejects_noncontiguous_block_payload() -> None:
    key = torch.empty((4, 2, 3), dtype=torch.int8).transpose(1, 2)
    value = torch.empty((4, 3, 2), dtype=torch.int8)

    with pytest.raises(ValueError, match="block payload is non-contiguous"):
        _canonicalize_split_cache(
            (key, value),
            num_blocks=4,
            unpadded_page_size_bytes=12,
        )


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
    kv_cache_config = SimpleNamespace(
        num_blocks=4,
        kv_cache_groups=[KVCacheGroup.from_layers({layer_name: FullAttentionManager.layer_config(spec)})],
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
        kv_cache_groups=[KVCacheGroup.from_layers({layer_name: MambaManager.layer_config(spec)})],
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
