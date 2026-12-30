# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU boundary checks using the installed Core and Ascend implementations."""

import math
import mmap
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tests.ut.kvpp_utils import make_layer_cache_configs
from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.binding import resolve_hisparse_specs
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_config, get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import HiSparseHotPageSpec as HiSparseHotSpec
from vllm.v1.kv_cache_interface import HiSparsePageSpec as HiSparseResidentSpec
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention import sfa_hisparse
from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparseImpl,
    AscendHiSparseMetadataBuilder,
    finish_hisparse_kv_update,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts, get_group_layout
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.hisparse import cache_ops as hisparse_ops
from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.backend import AscendHiSparseBackend  # noqa: E402
from vllm_ascend.hisparse.binding import (
    _bind_indexer_views,
    align_hisparse_indexer_specs,
    hisparse_indexer_transfer_views,
)
from vllm_ascend.hisparse.c8 import (
    C8_ROW_BYTES,
    c8_storage_view,
    compact_c8_indices,
    map_c8_physical_indices,
    pack_c8_components,
)
from vllm_ascend.ops.triton import sfa_indexer_store
from vllm_ascend.utils import vllm_version_is


def _fake_platform(**attrs):
    return type("_FakePlatform", (), {name: staticmethod(value) for name, value in attrs.items()})()


@pytest.fixture(params=[False, True], ids=["standalone", "profiled"])
def prepare_workspaces(request):
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from vllm_ascend.hisparse.backend import prepare_hisparse_workspaces

    reset_workspace_manager()
    try:
        if request.param:
            init_workspace_manager(torch.device("cpu"))

        @torch.inference_mode()
        def prepare(runtimes):
            layers = {str(i): NS(hisparse_cache=NS(runtime=runtime)) for i, runtime in enumerate(runtimes)}
            layers.update(ordinary_layer=NS(), unbound_layer=NS(hisparse_cache=None))
            prepare_hisparse_workspaces(layers)

        yield prepare if request.param else None
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize("cache_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_c8_prolog_requires_matching_fp8_weight_scheme(mxfp8, cache_dtype):
    from vllm_ascend.attention.utils import PreprocessType
    from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod

    quant_method = (
        AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
        if mxfp8
        else AscendW8A8DynamicLinearMethod.__new__(AscendW8A8DynamicLinearMethod)
    )
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.use_pcp = True
    impl.c8_cache_dtype = cache_dtype
    impl.fused_qkv_a_proj = NS(quant_method=NS(quant_method=quant_method))
    impl.is_kv_consumer, impl.has_indexer = False, False
    impl.dcp_group = None
    impl.qk_rope_head_dim = 64
    impl.q_a_layernorm = impl.kv_a_layernorm = NS()
    impl.q_proj = NS(_chunk_size=0)
    impl.enable_sparse_sfa_turboquant = False
    expected = PreprocessType.PROLOG_V3 if mxfp8 == (cache_dtype == torch.float8_e4m3fn) else None
    assert impl._fused_preprocess_type() is expected


@pytest.mark.parametrize("hisparse", [False, True], ids=["sfa", "hisparse"])
def test_indexer_backend_choice_survives_model_construction_context(hisparse, monkeypatch):
    from vllm.config import CacheConfig, VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
    from vllm.config.attention import HiSparseConfig
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    from vllm_ascend.attention import indexer as indexer_module
    from vllm_ascend.attention.indexer import (
        AscendHiSparseIndexerMetadataBuilder,
        AscendSFAIndexerBackend,
        AscendSFAIndexerMetadataBuilder,
    )
    from vllm_ascend.ops.mla import IndexerWrapper
    from vllm_ascend.patch.worker import patch_attn_utils  # noqa: F401

    config = VllmConfig(cache_config=CacheConfig(block_size=128))
    config.attention_config.hisparse_config = HiSparseConfig() if hisparse else None
    hf_config = NS(model_type="deepseek_v32", index_topk=2048)
    config.model_config = NS(dtype=torch.bfloat16, hf_config=hf_config, hf_text_config=hf_config)
    monkeypatch.setattr(
        indexer_module,
        "get_ascend_config",
        lambda: NS(is_sparse_li_c4_layer=lambda _: False, is_sparse_li_c8_layer=lambda _: False),
    )
    expected = AscendHiSparseIndexerBackend if hisparse else AscendSFAIndexerBackend
    expected_builder = AscendHiSparseIndexerMetadataBuilder if hisparse else AscendSFAIndexerMetadataBuilder
    prefix = "model.layers.0.self_attn.indexer.k_cache"
    head_dim = 128
    with set_current_vllm_config(config):
        cache = DeepseekV32IndexerCache(head_dim + 4, torch.uint8, prefix, config.cache_config)
        indexer = NS(
            n_head=64,
            head_dim=head_dim,
            topk_tokens=hf_config.index_topk,
            q_lora_rank=1536,
            wq_b=None,
            wk_weights_proj=None,
            k_norm=None,
            softmax_scale=head_dim**-0.5,
            k_cache=cache,
        )
        wrapper = IndexerWrapper(indexer, qk_rope_head_dim=64)
        assert type(wrapper.impl) is expected

    # Worker metadata discovery uses the registered owner after construction.
    owner = get_layers_from_vllm_config(config, AttentionLayerBase, [prefix])[prefix]
    assert owner is wrapper.k_cache
    assert owner.get_attn_backend() is expected
    assert owner.get_attn_backend().get_builder_cls() is expected_builder
    # Another model's configuration must not change this owner's backend.
    other = VllmConfig()
    other.attention_config.hisparse_config = None if hisparse else HiSparseConfig()
    with set_current_vllm_config(other):
        assert owner.get_attn_backend() is expected


def test_failed_unregister_retains_host_owner_for_safe_retry(monkeypatch):
    tensor = torch.empty(64, dtype=torch.uint8)
    events = []

    class Registration:
        def __init__(self, allocation):
            self.tensor = allocation

        def close(self):
            events.append("close")
            if len(events) == 1:
                raise RuntimeError("driver did not retire registration")

    monkeypatch.setattr(host_pool, "MappedHostTensor", Registration)
    backend = AscendHiSparseBackend()
    backend.pin_tensor(tensor)
    registration = tensor._hisparse_registration
    assert registration.tensor is tensor
    with pytest.raises(RuntimeError, match="driver did not retire"):
        backend.unpin_tensor(tensor)
    assert tensor._hisparse_registration is registration
    backend.unpin_tensor(tensor)
    assert not hasattr(tensor, "_hisparse_registration")
    assert events == ["close", "close"]


@pytest.fixture
def shared_offload_sdk(monkeypatch):
    import sys

    from vllm.v1.hisparse import runtime

    configs, messages, allocations, dva_queries = [], [], [], []
    group = NS(rank_in_group=0, world_size=2, barrier=lambda: None, cpu_all_reduce_=lambda tensor: tensor)

    def broadcast(value, src):
        if group.rank_in_group == 0:
            messages.append(value)
            return value
        return messages.pop(0)

    def allocate(shape, **kwargs):
        allocations.append(shape[0])
        owner = torch.empty(shape[0] + 4096, dtype=kwargs["dtype"])
        offset = -owner.data_ptr() % 4096
        return owner[offset : offset + shape[0]]

    def get_dva(ptr):
        dva_queries.append(group.rank_in_group)
        if group.rank_in_group != 0:
            raise RuntimeError("host pointer outside local contribution")
        return ptr

    def initialize(config):
        configs.append(config)
        return 0

    group.broadcast_object = broadcast
    sdk = NS(
        OffloadConfig=NS,
        Scene=NS(SHARED="shared"),
        OFFLOAD_FLAG_HOST_SHM=1,
        initialize=initialize,
        empty=allocate,
        get_dva=get_dva,
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=sdk))
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", lambda size: None)
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: group.rank_in_group), raising=False)
    monkeypatch.setattr(host_pool, "_shared_owners", [])
    return sdk, group, configs, allocations, dva_queries


def test_single_rank_memfabric_offload_uses_shared_scene(shared_offload_sdk):
    _, _, configs, allocations, dva_queries = shared_offload_sdk
    region = host_pool.MemFabricSharedHostRegion([4096])

    assert allocations == [1024**3]
    (config,) = configs
    assert config.scene == "shared"
    assert (config.world_size, config.rank_id) == (1, 0)
    assert config.alloc_size == config.reserve_size == allocations[0]
    assert dva_queries == [0]
    assert region.base_tensor.data_ptr() % 4096 == 0


def test_shared_offload_contributes_once_and_exposes_real_zero_copy_views(shared_offload_sdk):
    sdk, group, configs, allocations, dva_queries = shared_offload_sdk
    leader = host_pool.MemFabricSharedHostRegion([32, 64], group=group)
    group.rank_in_group = 1
    follower = host_pool.MemFabricSharedHostRegion([32, 64], group=group)
    assert allocations == [1024**3]
    assert [config.alloc_size for config in configs] == [1024**3, 0]
    assert all(config.flags == sdk.OFFLOAD_FLAG_HOST_SHM for config in configs)
    assert all(config.scene == "shared" for config in configs)
    assert [config.rank_id for config in configs] == [0, 1]
    assert all(config.world_size == 2 for config in configs)
    assert configs[0].store_url == configs[1].store_url
    assert leader.base_tensor.data_ptr() == follower.base_tensor.data_ptr()
    assert dva_queries == [0]
    first = leader.base_tensor[:32]
    second = leader.base_tensor[32:96]
    second.fill_(19)
    torch.testing.assert_close(follower.base_tensor[32:96], second)
    assert second.data_ptr() == first.data_ptr() + 32
    leader.cleanup()
    leader.cleanup()


def test_shared_offload_resolves_distinct_device_mapping_per_rank(shared_offload_sdk):
    sdk, group, _, allocations, _ = shared_offload_sdk
    sdk.get_dva = lambda ptr: ptr + (group.rank_in_group + 1) * 4096
    leader = host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    follower = host_pool.MemFabricSharedHostRegion([32], group=group)
    assert allocations == [1024**3]
    for region, offset in [(leader, 4096), (follower, 8192)]:
        mapping = region.base_tensor._hisparse_registration
        assert mapping.device_ptr == mapping.host_address + offset
        assert mapping.address_of(region.base_tensor[:32]) == mapping.device_ptr


@pytest.mark.parametrize("raises", [False, True], ids=["nonzero-status", "exception"])
def test_shared_offload_follower_init_failure_stops_all_ranks(shared_offload_sdk, monkeypatch, raises):
    sdk, _, _, _, _ = shared_offload_sdk
    bound = []
    barriers = []
    rank = threading.local()
    sync = threading.Barrier(2)

    class Group:
        world_size = 2
        flags = [0, 0]

        @property
        def rank_in_group(self):
            return rank.value

        def broadcast_object(self, value, src):
            if rank.value == src:
                self.message = value
            sync.wait(timeout=5)
            result = self.message
            sync.wait(timeout=5)
            return result

        def cpu_all_reduce_(self, failure):
            self.flags[rank.value] = failure.item()
            sync.wait(timeout=5)
            failure.fill_(sum(self.flags))
            sync.wait(timeout=5)

        def barrier(self):
            barriers.append(rank.value)

    group = Group()
    monkeypatch.setattr(torch.npu, "current_device", lambda: rank.value)

    def initialize(config):
        if config.rank_id == 1 and raises:
            raise RuntimeError("follower SDK failure")
        return int(config.rank_id == 1)

    sdk.initialize = initialize
    monkeypatch.setattr(host_pool.MemFabricSharedHostRegion, "_bind_host_pool", lambda *args, **kwargs: bound.append(1))

    def initialize_rank(rank_id):
        rank.value = rank_id
        try:
            host_pool.MemFabricSharedHostRegion([32], group=group)
        except RuntimeError as exc:
            return str(exc)
        return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        errors = list(executor.map(initialize_rank, (0, 1)))
    assert all(error and "initialization failed" in error for error in errors)
    assert bound == barriers == []


def test_shared_offload_checks_rounded_capacity_before_initialization(monkeypatch, shared_offload_sdk):
    from vllm.v1.hisparse import runtime

    _, group, configs, allocations, _ = shared_offload_sdk
    checked = []

    def reject(size):
        checked.append(size)
        raise ValueError("insufficient host memory")

    monkeypatch.setattr(runtime, "check_hisparse_host_memory", reject)
    for rank in (0, 1):
        group.rank_in_group = rank
        with pytest.raises(RuntimeError, match="insufficient host memory"):
            host_pool.MemFabricSharedHostRegion([32], group=group)

    assert checked == [1024**3]
    assert configs == allocations == []


def test_shared_offload_allocation_error_reaches_followers(shared_offload_sdk):
    sdk, group, _, _, _ = shared_offload_sdk

    def fail(*args, **kwargs):
        raise RuntimeError("allocation failed")

    sdk.empty = fail
    with pytest.raises(RuntimeError, match="allocation failed"):
        host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="allocation failed"):
        host_pool.MemFabricSharedHostRegion([32], group=group)


def test_shared_offload_mapping_error_reaches_followers(shared_offload_sdk):
    sdk, group, _, _, _ = shared_offload_sdk

    def fail(ptr):
        raise RuntimeError("device mapping unavailable")

    sdk.get_dva = fail
    with pytest.raises(RuntimeError, match="device mapping unavailable"):
        host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="device mapping unavailable"):
        host_pool.MemFabricSharedHostRegion([32], group=group)


def test_private_host_allocator_keeps_other_backends_on_core_path(monkeypatch):
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend.hisparse.host_pool import install

    class OtherBackend(core_backend.HiSparseBackend):
        def pin_tensor(self, tensor):
            tensor._test_registration = self

    backend = OtherBackend()
    monkeypatch.setattr(runtime, "get_hisparse_backend", lambda: backend)
    monkeypatch.setattr(core_backend, "get_hisparse_backend", lambda: backend)
    # Restore the process-wide binding when this test exits.
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    monkeypatch.setattr(runtime, "allocate_hisparse_host_pools", runtime.allocate_hisparse_host_pools)
    install()
    installed = runtime.HiSparseHostPool.allocate
    install()
    assert runtime.HiSparseHostPool.allocate is installed
    pool = runtime.HiSparseHostPool(None, NS(hisparse_shared_host_pool=False))
    payload = pool.allocate(1001)
    registered = pool.registered
    assert registered._test_registration is backend
    assert payload.numel() == 1001 and registered.data_ptr() % 4096 == 0
    payload.fill_(17)
    torch.testing.assert_close(registered[:1001], payload)


@pytest.mark.parametrize(
    "connector, transfer_backend, active_config, nested, expected",
    [
        ("HiSparseConnector", "memfabric", True, False, True),
        ("HiSparseConnector", "memfabric", False, False, True),
        ("HiSparseConnector", "memfabric", False, True, True),
        ("HiSparseConnector", None, False, False, False),
        ("MooncakeConnectorV2", "memfabric", False, True, False),
        ("MooncakeConnectorV2", "memfabric", False, False, False),
    ],
)
def test_private_host_allocator_selects_explicit_memfabric(
    monkeypatch, connector, transfer_backend, active_config, nested, expected
):
    from vllm import config
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend import ascend_config

    transfer = NS(
        kv_connector=connector,
        kv_connector_extra_config={"transfer_backend": transfer_backend},
    )
    if nested:
        transfer = NS(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [vars(transfer)]})
    vllm_config = NS(kv_transfer_config=transfer)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: vllm_config if active_config else None)
    monkeypatch.setattr(ascend_config, "_INIT_VLLM_CONFIG", None if active_config else vllm_config)
    monkeypatch.setattr(core_backend, "get_hisparse_backend", AscendHiSparseBackend)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    allocation = torch.empty(32, dtype=torch.int8)
    registration = NS(tensor=allocation)
    allocation._hisparse_registration = registration

    def allocate_mapped_host(shape, dtype, *, memfabric=False):
        assert (shape, dtype) == ((17,), torch.int8)
        assert memfabric is expected
        return allocation

    monkeypatch.setattr(host_pool, "allocate_mapped_host", allocate_mapped_host)
    host_pool.install()
    payload, registered = runtime.allocate_pinned_host_pool(17)
    payload.fill_(7)
    assert registered.numel() == 32
    assert registered._hisparse_registration is registration
    torch.testing.assert_close(registered[:17], torch.full((17,), 7, dtype=torch.int8))


@pytest.mark.parametrize("direct", [True, False])
def test_direct_store_registration_detection(direct):
    store = NS(
        kv_connector="AscendStoreConnector",
        kv_connector_extra_config={"backend": "mooncake_memfabric" if direct else "memcache"},
    )
    transfer = NS(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": {"host_pool_gib": 1}},
                vars(store),
            ]
        },
    )
    assert host_pool.uses_direct_store_registration(transfer) is direct


def test_private_host_allocator_passes_direct_registration_alignment(monkeypatch):
    from vllm import config
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend import ascend_config

    transfer = NS(
        kv_connector="MultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": {"host_pool_gib": 1}},
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_connector_extra_config": {"backend": "mooncake_memfabric"},
                },
            ]
        },
    )
    vllm_config = NS(kv_transfer_config=transfer)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: vllm_config)
    monkeypatch.setattr(ascend_config, "_INIT_VLLM_CONFIG", vllm_config)
    monkeypatch.setattr(core_backend, "get_hisparse_backend", AscendHiSparseBackend)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    alignment = 2 * 1024 * 1024
    calls = []
    allocation = torch.empty(32, dtype=torch.int8)
    registration = NS(tensor=allocation)
    allocation._hisparse_registration = registration

    def allocate_mapped_host(shape, dtype, *, memfabric=False, registration_alignment=1):
        calls.append((shape, dtype, memfabric, registration_alignment))
        return allocation

    monkeypatch.setattr(host_pool, "allocate_mapped_host", allocate_mapped_host)
    host_pool.install()
    payload, registered = runtime.allocate_pinned_host_pool(17)
    assert calls == [((17,), torch.int8, False, alignment)]
    assert payload.numel() == 17
    assert registered._hisparse_registration is registration


def test_private_host_allocation_reserves_direct_registration_envelope(monkeypatch):
    alignment = 2 * 1024 * 1024
    size = 5 * 32768
    real_empty = torch.empty

    class Mapping:
        def __init__(self, tensor, memfabric_device_ptr=None):
            self.tensor = tensor
            self.host_address = tensor.data_ptr()
            self.nbytes = tensor.numel()
            self.device_ptr = memfabric_device_ptr

    def fake_empty(shape, *args, **kwargs):
        if shape == ():
            return real_empty((), dtype=kwargs.get("dtype"))
        assert isinstance(shape, int)
        owner = real_empty(shape + 4096, dtype=kwargs.get("dtype"))
        return owner[123 : 123 + shape]

    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(host_pool, "MappedHostTensor", Mapping)

    host = host_pool.allocate_mapped_host((size,), torch.int8, registration_alignment=alignment)
    assert host.numel() == size
    assert host.data_ptr() % alignment == 0
    owner = host.untyped_storage()
    envelope_end = (host.data_ptr() + host.numel() + alignment - 1) // alignment * alignment
    assert envelope_end <= owner.data_ptr() + owner.nbytes()
    assert host._hisparse_registration.tensor.numel() % alignment == 0


def test_memfabric_host_allocation_reserves_direct_registration_envelope(monkeypatch):
    from vllm.utils import network_utils

    alignment = 2 * 1024 * 1024
    size = 5 * 32768
    device_address = 4096
    raws = []
    backing = torch.empty(size + 5 * alignment, dtype=torch.uint8)
    page_offset = -backing.data_ptr() % mmap.PAGESIZE
    base = backing[page_offset:]
    if base.data_ptr() % alignment == 0:
        base = base[mmap.PAGESIZE :]

    def empty(size_arg, **kwargs):
        raw = base[: size_arg[0]]
        raws.append(raw)
        return raw

    arena = NS(
        initialize=lambda config: 0,
        empty=empty,
        get_dva=lambda addr: device_address,
        uninitialize=lambda: None,
    )
    offload = NS(OffloadConfig=NS, Scene=NS(LOCAL=0, SHARED=1), Offload=lambda: arena, OFFLOAD_FLAG_HOST_SHM=1)
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=offload))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(network_utils, "get_open_port", lambda: 12345)

    host = host_pool.allocate_mapped_host((size,), torch.int8, memfabric=True, registration_alignment=alignment)
    (raw,) = raws
    offset = -raw.data_ptr() % alignment
    mapping = host._hisparse_registration
    assert host.data_ptr() % alignment == 0
    assert mapping.host_address == raw.data_ptr() + offset
    assert mapping.device_ptr == device_address + offset
    assert mapping.address_of(host[16:]) == device_address + offset + 16
    assert mapping.tensor.numel() % alignment == 0
    mapping.close()


@pytest.mark.parametrize("device_address", [0, 4096])
@pytest.mark.parametrize("legacy", [False, True])
def test_memfabric_host_pool_releases_arena(monkeypatch, device_address, legacy):
    from vllm.utils import network_utils

    initialized = []
    released = []
    backing = torch.empty(2 * mmap.PAGESIZE, dtype=torch.uint8)
    offset = -backing.data_ptr() % mmap.PAGESIZE

    def initialize(config):
        initialized.append(config)
        return 0

    arena = NS(
        initialize=initialize,
        empty=lambda size, **kwargs: backing[offset : offset + size[0]],
        get_dva=lambda addr: device_address,
        uninitialize=lambda: released.append(True),
    )
    offload = NS(OffloadConfig=NS, Scene=NS(LOCAL=0, SHARED=1), OFFLOAD_FLAG_HOST_SHM=1)
    if legacy:
        vars(offload).update(vars(arena))
    else:
        offload.Offload = lambda: arena
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=offload))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(network_utils, "get_open_port", lambda: 12345)

    if not device_address:
        with pytest.raises(RuntimeError, match="device address"):
            host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
    else:
        tensor = host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
        mapping = tensor._hisparse_registration
        assert mapping.address_of(tensor[16:]) == device_address + 16
        if legacy:
            with pytest.raises(RuntimeError, match="one HiSparse Host pool"):
                host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
        mapping.close()
        mapping.close()
        assert mapping.closed

    (config,) = initialized
    assert config.scene == offload.Scene.SHARED
    assert config.flags == offload.OFFLOAD_FLAG_HOST_SHM
    assert config.world_size == 1 and config.rank_id == 0
    assert config.store_url == "tcp://127.0.0.1:12345"
    assert released == [True]
    assert not host_pool._LEGACY_MEMFABRIC_POOL.locked()


def test_mapped_addresses_retain_offsets_and_reject_expired_or_external_views():
    backing = torch.arange(128, dtype=torch.uint8)
    mapping = host_pool.MappedHostTensor.__new__(host_pool.MappedHostTensor)
    mapping.tensor = backing
    mapping.host_address = backing.data_ptr()
    mapping.nbytes = backing.numel()
    mapping.device_ptr = 4096
    mapping.closed = False
    assert mapping.address_of(backing[17:43]) == 4113
    with pytest.raises(ValueError, match="outside"):
        mapping.address_of(torch.empty(256, dtype=torch.uint8))
    with pytest.raises(ValueError, match="contiguous"):
        mapping.address_of(backing[::2])
    mapping.closed = True
    with pytest.raises(ValueError, match="live mapped"):
        mapping.address_of(backing)


def test_mapped_host_tensor_reuses_pinned_uva_view(monkeypatch):
    backing = torch.arange(128, dtype=torch.uint8)
    mapped = NS(data_ptr=lambda: 8192)
    seen = []

    def accelerator_view(tensor):
        seen.append(tensor)
        return mapped

    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(
        host_pool,
        "current_platform",
        _fake_platform(is_uva_available=lambda: True, get_accelerator_view_from_cpu_tensor=accelerator_view),
    )
    monkeypatch.setattr(
        host_pool.ctypes,
        "CDLL",
        lambda name: pytest.fail("UVA mapping must not register the pinned range again"),
    )

    mapping = host_pool.MappedHostTensor(backing)
    assert seen == [backing]
    assert mapping.device_ptr == 8192
    assert mapping.address_of(backing[17:43]) == 8209
    mapping.close()
    assert mapping.closed
    assert mapping._device_view is None


def test_mapped_host_tensor_uses_worker_uva_helper_when_platform_moves_it(monkeypatch):
    backing = torch.arange(128, dtype=torch.uint8)
    mapped = NS(data_ptr=lambda: 8192)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(
        host_pool,
        "current_platform",
        _fake_platform(get_accelerator_view_from_cpu_tensor=lambda tensor: mapped),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.patch.worker.patch_uva",
        NS(is_uva_available=lambda: True),
    )
    monkeypatch.setattr(
        host_pool.ctypes,
        "CDLL",
        lambda name: pytest.fail("UVA mapping must not register the pinned range again"),
    )

    mapping = host_pool.MappedHostTensor(backing)
    assert mapping.device_ptr == 8192
    mapping.close()


def test_mapped_host_tensor_keeps_acl_registration_without_uva(monkeypatch):
    backing = torch.arange(128, dtype=torch.uint8)
    registered, unregistered = [], []

    def capabilities(device, flag, capacity):
        capacity._obj.value = 1
        return 0

    def register(address, size, flags, mapped):
        registered.append((address, size, flags))
        mapped._obj.value = 1 << 20
        return 0

    def unregister(address):
        unregistered.append(address)
        return 0

    lib = NS(
        aclrtHostMemMapCapabilities=capabilities,
        aclrtHostRegister=register,
        aclrtHostUnregister=unregister,
    )
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(host_pool, "current_platform", _fake_platform(is_uva_available=lambda: False))
    monkeypatch.setattr(host_pool.ctypes, "CDLL", lambda name: lib)

    mapping = host_pool.MappedHostTensor(backing)
    assert registered == [(backing.data_ptr(), 128, host_pool._ACL_HOST_REGISTER_MAPPED)]
    assert mapping.device_ptr == 1 << 20
    mapping.close()
    assert unregistered == [backing.data_ptr()]
    assert mapping.closed


def test_mapped_host_tensor_rejects_missing_uva_view(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(
        host_pool,
        "current_platform",
        _fake_platform(is_uva_available=lambda: True, get_accelerator_view_from_cpu_tensor=lambda tensor: None),
    )
    with pytest.raises(RuntimeError, match="null device view"):
        host_pool.MappedHostTensor(torch.arange(128, dtype=torch.uint8))


def test_mapped_host_tensor_rejects_null_uva_pointer(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(
        host_pool,
        "current_platform",
        _fake_platform(
            is_uva_available=lambda: True,
            get_accelerator_view_from_cpu_tensor=lambda tensor: NS(data_ptr=lambda: 0),
        ),
    )
    with pytest.raises(RuntimeError, match="null device pointer"):
        host_pool.MappedHostTensor(torch.arange(128, dtype=torch.uint8))


@pytest.mark.parametrize("max_rows,hot_rows,union_rows", [(1, 16, 8), (9, 48, 24), (37, 128, 72)])
def test_resolver_scratch_follows_group_geometry_and_is_not_shared_across_groups(
    monkeypatch, max_rows, hot_rows, union_rows, prepare_workspaces
):
    # Loading a device extension is the only mocked boundary; the group-owned
    # tensors below are real CPU storage, not a replacement resolver algorithm.
    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    monkeypatch.setattr("vllm_ascend.hisparse.backend.get_aux_stream", Mock())
    backend = AscendHiSparseBackend()

    def group(*, overlap=False):
        owner = NS(
            copy_stream=NS(device=torch.device("cpu")),
            followers=[],
            shared_topk=NS(device_topk_rows=torch.empty((max_rows, union_rows), dtype=torch.int32)),
        )
        leader = NS(
            index_group=owner,
            max_swap_rows=max_rows,
            hot_buffer_stride=hot_rows,
            max_union_rows=union_rows,
            device=torch.device("cpu"),
            kv_dtype=torch.bfloat16,
            registered_host_pool=NS(_hisparse_registration=object()),
        )
        owner.leader = leader
        if overlap:
            leader.is_group_leader = True
            sfa_hisparse.AscendHiSparseCacheHandle(hisparse_runtime.HiSparseCacheHandle(leader))
        if prepare_workspaces is not None:
            prepare_workspaces([leader, leader])
            pending = leader._ascend_profiled_cache_ops
            prepare_workspaces([leader])
            assert leader._ascend_profiled_cache_ops is pending
        leader.cache_ops = backend.create_cache_ops(leader)
        if prepare_workspaces is not None:
            assert leader.cache_ops.workspace is pending[0]
        assert not hasattr(leader, "_ascend_profiled_cache_ops")
        follower = NS(**vars(leader))
        return leader, backend.create_cache_ops(follower)

    first, follower = group()
    second, _ = group(overlap=True)
    assert follower.workspace is first.cache_ops.workspace
    assert follower.host_mapping is first.registered_host_pool._hisparse_registration
    assert second.cache_ops.workspace is not first.cache_ops.workspace
    first_workspace, second_workspace = first.cache_ops.workspace, second.cache_ops.workspace
    assert first_workspace.first_refs.shape == (max_rows * union_rows,)
    assert second_workspace.first_refs.shape == (max_rows * (union_rows + hisparse_ops.HOST_PLAN_BITMAP_WORDS),)
    assert first_workspace.errors.shape == (max_rows, 8)
    assert first_workspace.max_union_rows == union_rows
    assert not torch.is_inference(first_workspace.first_refs)
    assert not torch.is_inference(first_workspace.errors)
    first_workspace.errors.fill_(17)
    first_workspace.first_refs.fill_(13)
    second_workspace.first_refs.zero_()
    assert torch.all(follower.workspace.first_refs == 13)
    assert torch.count_nonzero(second_workspace.first_refs) == 0


@pytest.mark.parametrize("topk", [0, 17])
def test_resolver_scratch_rejects_topk_outside_hot_capacity(topk):
    with pytest.raises(ValueError, match="TopK capacity"):
        hisparse_ops.ResolverWorkspace(4, 16, 8, torch.device("cpu"), max_topk=topk)


def test_missing_native_resolver_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(hisparse_ops.torch.ops, "_C_ascend", NS())
    with pytest.raises(RuntimeError, match="requires its compiled AscendC resolver"):
        hisparse_ops._load_resolver()


@pytest.fixture
def indexer_spec():
    return AscendSFAIndexerCacheSpec(
        block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float32, block_stride_alignment=3
    )


@pytest.mark.parametrize("role", [SparseCacheRole.SPARSE, SparseCacheRole.INDEXER])
def test_indexer_spec_merge_retains_core_cache_role(indexer_spec, role):
    spec = replace(indexer_spec, cache_role=role)
    merged = AscendSFAIndexerCacheSpec.merge([spec, spec])
    assert merged.cache_role is role
    assert merged.block_stride_alignment == spec.block_stride_alignment


@pytest.mark.parametrize("blocks,stride", [(1, 1), (3, 2), (5, 3)])
def test_expanded_indexer_alias_preserves_shared_slab_offsets(indexer_spec, blocks, stride):
    spec = indexer_spec
    page = 16
    backing = torch.arange(blocks * stride * page + page, dtype=torch.float32)
    original = backing.as_strided((blocks, 1, 4, 4), (stride * page, page, 4, 1), storage_offset=page)
    layer = NS()
    caches = {"indexer": original}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    view = caches["indexer"][0]
    assert view.data_ptr() == original.data_ptr()
    assert view.storage_offset() == original.storage_offset()
    assert view.untyped_storage().data_ptr() == backing.data_ptr()
    assert layer.hisparse_block_stride == stride
    # Transfers must skip the gaps between logical blocks without copying the storage.
    (transfer,) = hisparse_indexer_transfer_views(caches["indexer"], layer)
    assert transfer.data_ptr() == original.data_ptr()
    torch.testing.assert_close(transfer, original.transpose(1, 2))
    for block in range(blocks):
        torch.testing.assert_close(view[block * stride, :, 0], original[block, 0])
    view[(blocks - 1) * stride, 1, 0, 2] = -73
    assert original[-1, 0, 1, 2] == -73


@pytest.mark.parametrize("c8", [False, True])
def test_indexer_page_alignment_preserves_input_specs(indexer_spec, c8):
    source = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float32)
    specs = {"source": source, "indexer": indexer_spec}
    packed_row_bytes = None
    if c8:
        indexer_spec = replace(
            indexer_spec,
            block_size=128,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
        )
        packed_row_bytes = 656
        specs.update(
            indexer=indexer_spec,
            resident=HiSparseResidentSpec(block_size=128, page_size=128 * 656, block_stride_alignment=128),
            hot=HiSparseHotSpec(
                block_size=128,
                page_size=128 * 656,
                block_stride_alignment=128,
            ),
        )
    result = align_hisparse_indexer_specs(specs, packed_row_bytes=packed_row_bytes)
    assert result["source"] is source
    assert specs["indexer"] is indexer_spec and indexer_spec.block_stride_alignment == 3
    if c8:
        alignment = math.lcm(*(spec.get_block_stride_alignment() for name, spec in result.items() if name != "source"))
        assert alignment % 656 == 0 and alignment % 128 == 0
        assert result["indexer"].page_size_padded == 128 * (128 + 4)
        assert indexer_spec.page_size_padded is None
        for name in ("resident", "hot"):
            assert specs[name].block_stride_alignment == 128
            assert packed_row_bytes is not None
            # Core #64562 includes whole-page Hot alignment in the accessor.
            assert result[name].get_block_stride_alignment() == math.lcm(
                specs[name].get_block_stride_alignment(), packed_row_bytes
            )
    else:
        assert result["indexer"].get_block_stride_alignment() == math.lcm(3, indexer_spec.page_size_bytes)


def test_c8_subpage_alignment_rules(indexer_spec):
    c8_indexer = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
        block_stride_alignment=None,
    )
    base_mla = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
    )
    specs: dict[str, KVCacheSpec] = {
        "c8_indexer": c8_indexer,
        "non_sparse": replace(base_mla, cache_role=SparseCacheRole.INDEXER),
        "sparse_none": base_mla,
        "sparse_one": replace(base_mla, block_stride_alignment=1),
        "sparse_mul8": replace(base_mla, block_stride_alignment=MultipleOf(8)),
        "sparse_mul32": replace(base_mla, block_stride_alignment=MultipleOf(32)),
        "sparse_int": replace(base_mla, block_stride_alignment=256),
        "sparse_8": replace(base_mla, block_size=8),
        "sparse_24": replace(base_mla, block_size=24),
        "resident_128": HiSparseResidentSpec(block_size=128, page_size=128 * C8_ROW_BYTES),
        "resident_24": HiSparseResidentSpec(block_size=24, page_size=24 * C8_ROW_BYTES),
        "resident_8": HiSparseResidentSpec(block_size=8, page_size=8 * C8_ROW_BYTES),
        "hot_64": HiSparseHotSpec(block_size=64, page_size=64 * C8_ROW_BYTES),
        "hot_8": HiSparseHotSpec(block_size=8, page_size=8 * C8_ROW_BYTES),
    }
    result = align_hisparse_indexer_specs(specs, packed_row_bytes=C8_ROW_BYTES)
    assert result["c8_indexer"].get_block_stride_alignment() == 128
    assert result["c8_indexer"].page_size_padded == 128 * (128 + 4)
    assert result["non_sparse"] is specs["non_sparse"]
    assert base_mla.block_stride_alignment is None
    assert result["sparse_none"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_one"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_mul8"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_mul32"] is specs["sparse_mul32"]
    assert result["sparse_int"].get_block_stride_alignment() == math.lcm(256, 16 * C8_ROW_BYTES)
    assert result["sparse_8"] is specs["sparse_8"]
    assert result["sparse_24"] is specs["sparse_24"]
    for name in ("resident_128", "resident_24", "resident_8", "hot_64", "hot_8"):
        spec = specs[name]
        assert result[name].get_block_stride_alignment() == math.lcm(spec.get_block_stride_alignment(), C8_ROW_BYTES)
    assert align_hisparse_indexer_specs({"sparse": base_mla}, packed_row_bytes=None)["sparse"] is base_mla


def test_hybrid_sfa_layout_requires_all_three_cache_roles(indexer_spec):
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_ascend.hisparse.layout import HiSparseLayout, HybridSFAHiSparseLayout, get_hisparse_layout

    indexer = replace(indexer_spec, cache_role=SparseCacheRole.INDEXER)
    sparse = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=64, dtype=torch.bfloat16, cache_role=SparseCacheRole.SPARSE
    )
    state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    assert isinstance(get_hisparse_layout((sparse, state, indexer)), HybridSFAHiSparseLayout)

    for specs in (
        (sparse, indexer),
        (sparse, state),
        (indexer, state),
        (replace(sparse, cache_role=SparseCacheRole.INDEXER), state, indexer),
        (sparse, state, replace(indexer, cache_role=SparseCacheRole.SPARSE)),
    ):
        assert type(get_hisparse_layout(specs)) is HiSparseLayout


def test_resolve_ascend_hisparse_specs_syncs_aligned_layer_configs(monkeypatch, indexer_spec):
    from dataclasses import dataclass

    import vllm.v1.hisparse.binding as core_hisparse_binding

    import vllm_ascend.hisparse.binding as ascend_binding

    @dataclass(frozen=True)
    class _LayerCfg:
        spec: KVCacheSpec
        tag: str

    c8_source = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.int8,
        cache_role=SparseCacheRole.SPARSE,
    )
    c8_indexer = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
        page_size_padded=None,
    )
    resident = HiSparseResidentSpec(block_size=128, page_size=128 * C8_ROW_BYTES)
    initial_configs = {
        "src": _LayerCfg(spec=c8_source, tag="src"),
        "idx": _LayerCfg(spec=c8_indexer, tag="idx"),
    }
    monkeypatch.setattr(
        core_hisparse_binding,
        "resolve_hisparse_specs",
        lambda _cfg, layer_cfgs, _layers: {**layer_cfgs, "res": _LayerCfg(spec=resident, tag="res")},
    )

    aligned_specs, aligned_configs = ascend_binding.resolve_ascend_hisparse_specs(
        NS(),
        {"src": c8_source, "idx": c8_indexer},
        {},
        configs=initial_configs,
    )
    assert {name: cfg.spec for name, cfg in aligned_configs.items()} == aligned_specs
    assert aligned_configs["idx"].spec.page_size_padded == 128 * (128 + 4)
    assert aligned_configs["res"].spec.get_block_stride_alignment() % C8_ROW_BYTES == 0


@pytest.fixture
def registered_kv_cache_specs():
    """Register Core and Ascend KVCacheSpecs and restore global registries on exit."""
    # The main planner uses the manager in each layer config.
    yield
    return


def _plan_hisparse_c8_allocation(monkeypatch, *, block_size: int, num_layers: int, use_c8_indexer: bool):
    vllm_config = NS(
        attention_config=NS(
            hisparse_config=NS(device_buffer_size=None, eager_host_mirror=True, auto_total_host_mem_gib=None)
        ),
        cache_config=NS(
            kv_cache_layout=KVCacheLayout.BLHNC,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
        ),
        model_config=NS(
            max_model_len=block_size * 4,
            hf_config=NS(index_topk=2048),
            hf_text_config=NS(index_topk=2048),
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=1,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
        ),
        speculative_config=None,
    )
    monkeypatch.setattr(hisparse_runtime, "get_hisparse_backend", AscendHiSparseBackend)

    source_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    if use_c8_indexer:
        indexer_spec: MLAAttentionSpec = AscendSFAIndexerCacheSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
            cache_role=SparseCacheRole.INDEXER,
        )
    else:
        indexer_spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            cache_role=SparseCacheRole.INDEXER,
        )
    raw_specs: dict[str, KVCacheSpec] = {}
    for idx in range(num_layers):
        raw_specs[f"layer_{idx}.attn"] = source_spec
        raw_specs[f"layer_{idx}.indexer"] = indexer_spec
    backend = NS(get_supported_kernel_block_sizes=lambda _spec=None: [block_size])
    attn_layers = {name: NS(get_attn_backend=lambda: backend) for name in raw_specs}

    available_memory = 64 * 1024 * 1024
    host_budget = 64 * num_layers * block_size * C8_ROW_BYTES
    layer_configs = resolve_hisparse_specs(vllm_config, make_layer_cache_configs(raw_specs), attn_layers)
    aligned = align_hisparse_indexer_specs(
        {name: config.spec for name, config in layer_configs.items()}, packed_row_bytes=C8_ROW_BYTES
    )
    groups = get_hisparse_kv_cache_groups(
        vllm_config, {name: replace(config, spec=aligned[name]) for name, config in layer_configs.items()}
    )
    assert groups is not None
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    bytes_per_block = _get_kv_cache_bytes_per_block([group for group in groups if not group.host_resident], layout)
    kv_cache_config = get_hisparse_kv_cache_config(
        vllm_config, groups, num_blocks=available_memory // bytes_per_block, host_budget=host_budget
    )
    return aligned, groups, kv_cache_config


@pytest.mark.usefixtures("registered_kv_cache_specs")
def test_c8_subpage_alignment_planner_allocation_chain(monkeypatch):
    for num_layers, expected_rows, expected_gcd in ((22, 576, 64), (21, 544, 32)):
        aligned, groups, kv_cache_config = _plan_hisparse_c8_allocation(
            monkeypatch, block_size=128, num_layers=num_layers, use_c8_indexer=True
        )
        assert aligned["layer_0.attn"].block_stride_alignment == MultipleOf(16)
        (source_group,) = [g for g in groups if g.host_resident]
        hot_specs = [spec for g in groups if isinstance(spec := get_group_layout(g), HiSparseHotSpec)]
        resident_specs = [
            spec
            for g in groups
            if isinstance(spec := get_group_layout(g), HiSparseResidentSpec | HiSparseHotSpec)
            and not isinstance(spec, HiSparseHotSpec)
        ]
        assert resident_specs and all(spec.block_stride_alignment is None for spec in resident_specs)
        assert hot_specs

        source_specs = get_group_layer_layouts(source_group).values()
        assert sum(spec.page_size_bytes for spec in source_specs) == num_layers * 128 * C8_ROW_BYTES
        assert all(spec.page_size_bytes == 128 * C8_ROW_BYTES for spec in source_specs)
        (host_tensor,) = [t for t in kv_cache_config.kv_cache_tensors if t.host_resident]
        assert host_tensor.block_stride == 128 * C8_ROW_BYTES

        device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
        assert len(device_tensors) == 1 + len(resident_specs) + len(hot_specs)
        device_strides = {t.block_stride for t in device_tensors}
        assert len(device_strides) == 1
        stride_bytes = device_strides.pop()
        assert stride_bytes % C8_ROW_BYTES == 0
        stride_rows = stride_bytes // C8_ROW_BYTES

        hot_spec = hot_specs[0]
        if hot_spec.block_stride_alignment == MultipleOf(16):
            assert hot_spec.get_block_stride_alignment() == 16 * C8_ROW_BYTES
            assert stride_rows == expected_rows
            assert math.gcd(stride_rows, 128) == expected_gcd
        else:
            assert hot_spec.block_stride_alignment is None
            assert hot_spec.get_block_stride_alignment() == 128 * C8_ROW_BYTES
            assert stride_rows == 640
            assert stride_rows % 128 == 0
            assert math.gcd(stride_rows, 128) == 128

    aligned, groups, kv_cache_config = _plan_hisparse_c8_allocation(
        monkeypatch, block_size=24, num_layers=22, use_c8_indexer=False
    )
    assert aligned["layer_0.attn"].block_stride_alignment is None
    hot_specs = [spec for g in groups if isinstance(spec := get_group_layout(g), HiSparseHotSpec)]
    resident_specs = [
        spec
        for g in groups
        if isinstance(spec := get_group_layout(g), HiSparseResidentSpec | HiSparseHotSpec)
        and not isinstance(spec, HiSparseHotSpec)
    ]
    assert resident_specs and all(spec.block_stride_alignment is None for spec in resident_specs)
    hot_spec = hot_specs[0]
    assert hot_spec.block_stride_alignment is None

    device_strides = {t.block_stride for t in kv_cache_config.kv_cache_tensors if not t.host_resident}
    assert len(device_strides) == 1
    stride_bytes = device_strides.pop()
    assert stride_bytes % C8_ROW_BYTES == 0
    stride_rows = stride_bytes // C8_ROW_BYTES
    if hot_spec.get_block_stride_alignment() == C8_ROW_BYTES:
        assert stride_rows == 104
        assert stride_rows % 16 != 0
    else:
        assert hot_spec.get_block_stride_alignment() == 24 * C8_ROW_BYTES
        assert stride_rows == 120
        assert stride_rows % 24 == 0


@pytest.mark.parametrize("field", ["scale_dim", "cache_sparse_li_c8", "cache_sparse_li_c4"])
def test_unsupported_indexer_formats_are_rejected_before_pool_binding(indexer_spec, field):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    spec = replace(indexer_spec, **{field: 1})
    config = NS(kv_cache_groups=[KVCacheGroup.from_layers({"indexer": FullAttentionManager.layer_config(spec)})])
    with pytest.raises(ValueError, match="C4|C8|scales"):
        AscendHiSparseBackend().validate_kv_cache_config(config)


def test_capture_metadata_prevents_warmup_host_mirrors(monkeypatch):
    capture_metadata = NS(hisparse_for_capture=False, num_prefills=1, c8_overlap=True)
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "build_for_cudagraph_capture", lambda *args, **kwargs: capture_metadata
    )
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.build_for_cudagraph_capture(NS())
    assert not capture_metadata.c8_overlap
    real_metadata = NS(hisparse_for_capture=False)
    submitted = []
    cache = NS(finish_kv_update=lambda: submitted.append(True))
    finish_hisparse_kv_update(cache, capture_metadata)
    assert submitted == []
    finish_hisparse_kv_update(cache, real_metadata)
    assert submitted == [True]


def test_metadata_builder_registers_representative_warmup(monkeypatch):
    config = make_mock_vllm_config()
    config.compilation_config.max_cudagraph_capture_size = 0
    registry = make_registry(config)
    # Isolate parent setup while exercising HiSparse's real constructor and registration.
    config.parallel_config.prefill_context_parallel_size = 1
    monkeypatch.setattr(AscendSFAMetadataBuilder, "__init__", lambda self, *args, **kwargs: None)
    with registry.activate():
        AscendHiSparseMetadataBuilder(NS(block_size=128), ["layer"], config, torch.device("cpu"))
    launcher = sfa_hisparse._TRITON_SCATTER_MIN_REPRESENTATIVES
    assert registry._registrations[launcher] == [((config,), {})]


@pytest.fixture
def prefill_mask_builder(monkeypatch):
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.device = torch.device("cpu")
    builder._row_capacity = 16
    builder._request_row_buffers = {}
    monkeypatch.setattr(AscendSFAMetadataBuilder, "_build", lambda self, common, *args: common.metadata)
    monkeypatch.setattr(sfa_hisparse, "compute_token_to_req_indices", lambda query, buffer, actual, rows: buffer[:rows])
    monkeypatch.setattr(sfa_hisparse, "build_hisparse_prefill_staging_plan", lambda *args: NS())

    def build(boundaries, rows, num_decodes=0, draft_index=None):
        query = torch.tensor(boundaries, dtype=torch.int32)
        num_reqs = len(boundaries) - 1
        metadata = NS(
            num_input_tokens=rows,
            num_actual_tokens=boundaries[-1],
            pcp_partitioned=False,
            query_start_loc=query,
            num_decodes=num_decodes,
            num_decode_tokens=boundaries[num_decodes],
            num_prefills=num_reqs - num_decodes,
            seq_lens_cpu=torch.diff(query),
            seq_lens=torch.diff(query),
            block_table=torch.ones((num_reqs, 1), dtype=torch.int32),
            block_size=128,
            prefill_valid_token_mask=None,
        )
        common = NS(num_reqs=num_reqs, query_start_loc_cpu=query, metadata=metadata)
        return builder._build(common, draft_index=draft_index)

    return build


@pytest.mark.parametrize("boundaries,rows,num_decodes", [([0, 4], 4, 0), ([0, 1, 5], 8, 1)])
def test_prefill_mask_is_reused_without_mutating_layer_topk(
    prefill_mask_builder, monkeypatch, boundaries, rows, num_decodes
):
    metadata = prefill_mask_builder(boundaries, rows, num_decodes)
    mask = metadata.prefill_valid_token_mask
    expected_mask = (torch.arange(rows) < boundaries[-1])[:, None]
    torch.testing.assert_close(mask, expected_mask)
    assert mask.dtype == torch.bool

    observed = []
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.ascend_hisparse_cache_handle = None
    impl.index_group_index = 0
    impl.index_group = NS(set_logical_topk_ready=lambda index: None, physical_kv_cache=lambda index: None)
    impl.enable_sparse_sfa_c8 = False
    impl.hisparse_cache = NS(runtime=NS(cache_ops=NS(attention_capacity=0)))
    impl.hisparse_cache.host_block_table = metadata.block_table
    impl.hisparse_cache.resolve_residency = Mock(return_value=None)

    def resident_prefill(query, query_rope, logical, *args):
        observed.append(logical.clone())
        return query

    impl._try_c8_resident_prefill = resident_prefill  # type: ignore[method-assign]
    impl._attention_physical = lambda query, *args, **kwargs: query  # type: ignore[method-assign]
    query = torch.zeros((rows, 1, 4))
    logical = torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 4)
    logical[0, 0] = -1
    original = logical.clone()

    def unexpected_arange(*args, **kwargs):
        pytest.fail("Per-layer forward must reuse the metadata mask")

    monkeypatch.setattr(torch, "arange", unexpected_arange)
    for layer_topk in (logical, logical + 100):
        result = impl._execute_sparse_flash_attention_process(query, None, None, layer_topk, metadata, None, None)
        torch.testing.assert_close(result, query)
        expected = torch.where(expected_mask, layer_topk, -1)[num_decodes:]
        torch.testing.assert_close(observed[-1], expected)
        assert metadata.prefill_valid_token_mask is mask
    torch.testing.assert_close(logical, original)
    torch.testing.assert_close(mask, expected_mask)


@pytest.mark.parametrize("prepare_workspaces", [True], indirect=True)
def test_resolver_groups_share_copy_stream_per_device(monkeypatch, prepare_workspaces):
    from vllm_ascend.hisparse import backend

    monkeypatch.setattr(backend, "_allocate_resolver_workspace", lambda runtime: object())
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    streams: dict[tuple[torch.device, bool], object] = {}

    def select(device, name, *, avoid_current=False):
        return streams.setdefault((device, avoid_current), object())

    monkeypatch.setattr(backend, "get_aux_stream", select)
    leaders = []
    for dev in (torch.device("cpu:0"), torch.device("cpu:0"), torch.device("cpu:1")):
        group = NS(copy_stream=object(), followers=[])
        group.leader = NS(index_group=group, device=dev, kv_dtype=torch.bfloat16)
        leaders.append(group.leader)

    prepare_workspaces(leaders)
    first, second, other = (leader.index_group for leader in leaders)
    assert first.copy_stream is second.copy_stream
    assert first.copy_stream is not other.copy_stream
    assert first._ascend_profiled_resolver is not second._ascend_profiled_resolver

    before = first.copy_stream
    backend.ensure_hisparse_prefetch_streams({str(i): NS(hisparse_cache=NS(runtime=r)) for i, r in enumerate(leaders)})
    assert first.copy_stream is second.copy_stream
    assert first.copy_stream is not before
    assert first.copy_stream is not other.copy_stream


@pytest.mark.parametrize("prepare_workspaces", [True], indirect=True)
def test_c8_prefetch_shares_aux_stream_and_avoids_capture_alias(monkeypatch, prepare_workspaces):
    from vllm.utils import torch_utils

    from vllm_ascend.hisparse import backend

    device = torch.device("cpu")

    def stream(idx):
        return NS(device=device, stream_id=idx, wait_stream=Mock())

    def leader(idx, followers):
        group = NS(copy_stream=stream(idx), followers=followers)
        group.leader = NS(index_group=group, device=device, kv_dtype=torch.int8, max_swap_rows=1, _ascend_c8_cache=NS())
        return group.leader

    monkeypatch.setattr(backend, "_allocate_resolver_workspace", lambda runtime: object())
    monkeypatch.setattr(torch.npu, "default_stream", lambda device: stream(0), raising=False)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    current = stream(7)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda index: current)
    monkeypatch.setattr(torch_utils, "current_stream", lambda: stream(8))
    allocate = Mock(side_effect=[stream(0), stream(7), stream(8), stream(10), stream(10), stream(12)])
    monkeypatch.setattr(torch, "Stream", allocate)
    first, second, single = leader(7, [NS()]), leader(9, [NS()]), leader(11, [])
    prepare_workspaces([first, second, single])
    selected = first.index_group.copy_stream
    assert selected.stream_id == 10
    assert second.index_group.copy_stream is selected
    assert single.index_group.copy_stream is selected

    forward_context = {
        f"layer_{i}": NS(hisparse_cache=NS(runtime=runtime)) for i, runtime in enumerate([first, second, single])
    }
    # No collision during warmup leaves the shared prefetch stream unchanged.
    backend.ensure_hisparse_prefetch_streams(forward_context)
    assert first.index_group.copy_stream is selected and second.index_group.copy_stream is selected

    # Capture warmup colliding with the shared prefetch stream switches all groups together.
    current = stream(10)
    backend.ensure_hisparse_prefetch_streams(forward_context)
    switched = first.index_group.copy_stream
    assert switched.stream_id == 12
    assert second.index_group.copy_stream is switched
    assert single.index_group.copy_stream is switched
    switched.wait_stream.assert_called_once_with(selected)

    # Active capture must never mutate the shared copy stream.
    current = stream(12)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True, raising=False)
    backend.ensure_hisparse_prefetch_streams(forward_context)
    assert first.index_group.copy_stream is switched


@pytest.mark.parametrize("gather,k,topk", [(False, 128, 128), (False, 2048, 1024), (True, 2048, 2048)])
def test_c8_overlap_waits_for_each_follower_on_consecutive_steps(monkeypatch, gather, k, topk):
    """Exercise Core's swap and wait logic with synchronous CPU copies."""
    stream = MagicMock()
    compute = Mock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute)
    monkeypatch.setattr(torch, "Event", Mock)
    resolver = Mock()
    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None, hisparse_resolve_residency=resolver)
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    monkeypatch.setattr(hisparse_ops, "_check_packed_cache", lambda cache: None)
    monkeypatch.setattr(hisparse_ops.triton, "cdiv", lambda a, b: (a + b - 1) // b, raising=False)
    row = torch.zeros((1, topk), dtype=torch.int32)
    page = torch.zeros((1, 1), dtype=torch.int32)
    shared = NS(
        physical_topk_indices=row.clone(),
        device_topk_rows=row.clone(),
        swap_host_physical_rows=row.clone(),
        swap_device_physical_rows=row.clone(),
        swap_counts=torch.zeros(1, dtype=torch.int32),
    )
    group = NS(
        shared_topk=shared,
        stats_row_bytes=0,
        followers=[],
        copy_stream=stream,
        logical_topk_ready=None,
        device_global_indices=torch.zeros((1, k), dtype=torch.int32),
        lru_slots=torch.zeros((1, k), dtype=torch.int16),
        swap_stats=None,
    )
    workspace = hisparse_ops.ResolverWorkspace(1, k, k, torch.device("cpu"), overlap=True, gather=gather)

    monkeypatch.setattr(hisparse_runtime, "get_hisparse_backend", Mock())
    monkeypatch.setattr(hisparse_runtime, "HiSparseIndexGroup", lambda *args: group)
    config = NS(
        device_buffer_size=k,
        max_union_rows=k,
        top_k=topk,
        eager_host_mirror=False,
    )
    config.in_units = lambda unit: config

    def layer(index):
        runtime = hisparse_runtime.HiSparseRuntime(
            config, 1, C8_ROW_BYTES, torch.int8, "cpu", index_group=group if index else None
        )
        runtime.hot = NS(
            cache=torch.zeros(1, k, C8_ROW_BYTES, dtype=torch.int8), block_size=k, attention_block_stride=k
        )
        runtime._host_cache = torch.full((k, C8_ROW_BYTES), index * 10, dtype=torch.int8)
        runtime._host_cache[1] += 1
        if not vllm_version_is("0.36.0"):
            runtime.residency_hot = runtime.hot
            runtime.residency_host_cache = runtime.host_cache
        runtime.hot_block_table = page
        runtime.cache_ops = hisparse_ops.HiSparseNPUOps(cast(Any, NS()), workspace, attention_capacity=k)
        runtime.cache_ops.overlap_host_cache = runtime.host_cache.unsqueeze(1)
        runtime.cache_ops.hisparse_gather_compact = copy_miss  # type: ignore[method-assign]
        return runtime

    def copy_miss(host, hot, src, dst, counts):
        assert counts.item() == 1
        hot[0, dst[0, 0]] = host[src[0, 0]]

    def resolve(*args):
        # A single miss per step. The resolver publishes both outputs in one call.
        logical, plan = args[0], args[10]
        src, dst, counts = args[14:17]
        plan[0, 0] = src[0, 0] = logical[0, 0]
        dst[0, 0] = 0
        counts.fill_(1)

    resolver.c8.side_effect = resolve
    for index in range(3):
        layer(index)
    cache = hisparse_runtime.HiSparseCacheHandle(group.leader)
    cache.view, cache.block_table = group.leader.hot, page
    handle = sfa_hisparse.AscendHiSparseCacheHandle(cache)
    for step in range(2):
        table = torch.tensor([[step]], dtype=torch.int32)
        cache.host_block_table = table
        group.leader.begin_forward()
        _, plan, _ = handle.resolve_residency(page[0], row.fill_(step), k, page[0] + 1, prefetch_followers=True)
        assert resolver.c8.call_args.args[4] is table
        assert plan.shape == (1, 3 * topk + 9 if gather else topk + 8) and plan[0, 0] == step
        assert stream.wait_stream.call_count == step + 1
        events = [
            follower._layer_ready_event if vllm_version_is("0.36.0") else follower._layer_ready_events[None]
            for follower in group.followers
        ]
        assert len(events) == 2 and events[0] is not events[1]
        for index, (follower, event) in enumerate(zip(group.followers, events, strict=True), 1):
            follower.wait_for_staged_swap()
            assert event.record.call_count == step + 1
            compute.wait_event.assert_called_with(event)
            assert follower.hot.cache[0, 0, 0] == index * 10 + step
            with pytest.raises(RuntimeError, match="not prefetched"):
                follower.wait_for_staged_swap()


class NPUTensor(torch.Tensor):
    """CPU storage with the device tag expected by the NPU wrappers."""

    device = NS(type="npu")


@pytest.mark.parametrize(
    ("is_950", "writes", "expected"),
    [
        (False, 64, "batched"),
        (False, 65, "batched"),
        (False, 4096, "batched"),
        (True, 65, "direct"),
        (True, 4096, "sorted"),
    ],
)
def test_written_slot_invalidation_dispatch(monkeypatch, is_950, writes, expected):
    """Pin kernel selection even when all three kernels produce identical tags."""
    monkeypatch.setattr(hisparse_ops, "is_950", lambda: is_950)
    monkeypatch.setattr(hisparse_ops.triton, "cdiv", lambda a, b: (a + b - 1) // b, raising=False)
    kernels = {
        "batched": "invalidate_written_slots_batched",
        "direct": "invalidate_kernel",
        "sorted": "invalidate_written_slots_sorted",
    }
    launches = {route: MagicMock() for route in kernels}
    for route, name in kernels.items():
        monkeypatch.setattr(hisparse_ops, name, launches[route])
    monkeypatch.setattr(hisparse_ops, "pack_written_slot_keys", MagicMock())
    monkeypatch.setattr(torch, "empty", lambda size, *, dtype, device: torch.zeros(size, dtype=dtype))
    hisparse_ops.HiSparseNPUOps.hisparse_invalidate_written_slots(
        torch.zeros(3, dtype=torch.int64).as_subclass(NPUTensor),
        torch.arange(5, dtype=torch.int32).as_subclass(NPUTensor),
        torch.zeros(writes, dtype=torch.int32).as_subclass(NPUTensor),
        torch.arange(writes, dtype=torch.int64).as_subclass(NPUTensor),
        5,
        10240,
    )
    assert {route: op.__getitem__.return_value.call_count for route, op in launches.items()} == {
        route: int(route == expected) for route in kernels
    }


def test_c8_overlap_does_not_retry_after_dispatch(monkeypatch):
    query = torch.zeros(1, 8, 512, dtype=torch.bfloat16).as_subclass(NPUTensor)
    rope = query[:, :, :64]
    cache = torch.empty(1, 128, C8_ROW_BYTES, dtype=torch.int8).as_subclass(NPUTensor)
    mapped = torch.zeros(1, 128, dtype=torch.int32).as_subclass(NPUTensor)
    plan = mapped.new_full((1, 136), -1)
    lengths = (mapped.new_tensor([1]), mapped.new_tensor([128]))
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.kv_lora_rank, impl.qk_rope_head_dim, impl.sfa_qsfa_packed_kv_head_dim, impl.scale = 512, 64, C8_ROW_BYTES, 0.5
    fused = Mock(side_effect=RuntimeError("C8 execution failed"))
    native = NS(npu_fused_sparse_attention_overlap=NS(c8=fused), npu_kv_quant_sparse_flash_attention_vllm=Mock())
    monkeypatch.setattr(torch.ops, "_C_ascend", native)
    with pytest.raises(RuntimeError, match="C8 execution failed"):
        impl._c8_physical_attention(
            query, rope, cache, mapped, indices_are_mapped=True, lengths=lengths, overlap_inputs=(plan, cache)
        )
    fused.assert_called_once()
    native.npu_kv_quant_sparse_flash_attention_vllm.assert_not_called()


def test_c8_overlap_refreshes_shared_route_on_every_leader_forward(prefill_mask_builder, monkeypatch):
    from vllm_ascend.hisparse import ascend_hisparse_cache_handle as handle_mod

    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.use_pcp = False
    impl._c8_length_workspace = lambda: None  # type: ignore[method-assign]
    impl.qk_rope_head_dim = impl.index_group_index = 0
    group = NS(followers=[NS()])
    leader = NS(is_group_leader=True, index_group=group, cache_ops=NS(overlap_host_cache=object()))
    group.leader = leader
    cache = hisparse_runtime.HiSparseCacheHandle(leader)
    if vllm_version_is("0.36.0"):
        cache.prefetch_decode_group = True
    else:
        cache._forwards[None] = replace(cache.forward, prefetch_decode_group=True)
    handle = sfa_hisparse.AscendHiSparseCacheHandle(cache)
    impl.ascend_hisparse_cache_handle = handle
    impl.hisparse_cache = cache
    impl.index_group = NS(prepare_for_batch=lambda *args: None)
    monkeypatch.setattr(sfa_hisparse, "prepare_pcp_query_states", lambda *args: None)
    monkeypatch.setattr(sfa_hisparse.AscendSFAImpl, "forward", lambda self, *args: handle.is_active)
    pure = prefill_mask_builder([0, 4], 4, num_decodes=1)
    mixed = prefill_mask_builder([0, 1, 5], 8, num_decodes=1)
    verify_prefix = prefill_mask_builder([0, 1, 5, 12], 16, num_decodes=2)
    assert impl.forward("leader", None, None, pure)
    assert not impl.forward("leader", None, None, mixed)
    assert not impl.forward("leader", None, None, verify_prefix)
    leader.cache_ops.overlap_host_cache = None
    assert not impl.forward("leader", None, None, pure)
    leader.cache_ops.overlap_host_cache = object()

    group.followers = []
    context = NS(cudagraph_runtime_mode=sfa_hisparse.CUDAGraphMode.PIECEWISE)
    monkeypatch.setattr(handle_mod, "get_forward_context", lambda: context)
    assert not impl.forward("leader", None, None, mixed)
    context.cudagraph_runtime_mode = sfa_hisparse.CUDAGraphMode.NONE
    assert impl.forward("leader", None, None, mixed)
    assert impl.forward("leader", None, None, verify_prefix)
    assert not impl.forward("leader", None, None, prefill_mask_builder([0, 7], 8))
    cache.draft_layer = True
    assert not impl.forward("leader", None, None, mixed)
    cache.draft_layer = False
    sfa_hisparse.AscendHiSparseCacheHandle.disable_group(cache)
    assert leader._ascend_c8_cache is None
    assert not impl.forward("leader", None, None, pure)


def test_prefill_mask_refreshes_for_new_batches_and_draft_owners(prefill_mask_builder):
    first = prefill_mask_builder([0, 7], 8)
    second = prefill_mask_builder([0, 2], 8)
    draft = prefill_mask_builder([0, 1, 4], 8, num_decodes=1, draft_index=0)
    assert first.prefill_valid_token_mask.sum() == 7
    assert second.prefill_valid_token_mask.sum() == 2
    assert draft.prefill_valid_token_mask.sum() == 4
    assert first.prefill_valid_token_mask.data_ptr() != second.prefill_valid_token_mask.data_ptr()
    assert second.prefill_valid_token_mask.data_ptr() != draft.prefill_valid_token_mask.data_ptr()


def test_decode_metadata_does_not_allocate_prefill_mask(prefill_mask_builder):
    metadata = prefill_mask_builder([0, 1, 2], 8, num_decodes=2)
    assert metadata.prefill_valid_token_mask is None


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("rope_dim", [0, 64])
def test_c8_packing_preserves_opaque_rope_scale_and_nan_payloads(dtype, rope_dim):
    rows = 3
    raw = [torch.arange(rows * width).to(torch.uint8).reshape(rows, width) for width in (512, 2 * rope_dim, 16)]
    components = [values.view(dtype) for values in raw]
    packed = pack_c8_components(*components, rope_head_dim=rope_dim)
    assert packed.dtype == torch.uint8 and packed.shape == (rows, 528 + 2 * rope_dim)
    torch.testing.assert_close(packed, torch.cat(raw, dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("stride_rows", [128, 136])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_storage_mapping_preserves_shared_slab_offsets(stride_rows, dtype):
    pages, block, width, offset = 3, 128, 656, 1312
    backing = torch.full((offset + pages * stride_rows * width,), 17, dtype=torch.uint8)
    cache = backing.view(dtype).as_strided(
        (pages, block, width), (stride_rows * width, width, 1), storage_offset=offset
    )
    view, actual_block, actual_stride, capacity = c8_storage_view(cache)
    assert (actual_block, actual_stride, capacity) == (block, stride_rows, pages * block)
    assert view.data_ptr() == cache.data_ptr()
    assert view.untyped_storage().data_ptr() == backing.data_ptr()
    indices = torch.tensor([[0, 127, 128, 255, 256, 383, -1, 384]], dtype=torch.int32)
    mapped = map_c8_physical_indices(indices, actual_block, actual_stride, capacity)
    expected = torch.tensor(
        [[0, 127, stride_rows, stride_rows + 127, 2 * stride_rows, 2 * stride_rows + 127, -1, -1]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
    view[2 * stride_rows, 0, 1:2].view(torch.uint8).fill_(123)
    assert backing[offset + 2 * stride_rows * width + 1] == 123


@pytest.mark.parametrize("pages,stride_rows,max_rows,width", [(2, 128, 9, 656), (3, 136, 37, 656), (2, 384, 9, 528)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_decode_lengths_follow_binding_geometry_and_survive_rebind(
    monkeypatch, pages, stride_rows, max_rows, width, prepare_workspaces, dtype
):
    monkeypatch.setattr(
        hisparse_ops, "_load_resolver", lambda: NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    )
    monkeypatch.setattr("vllm_ascend.hisparse.backend.get_aux_stream", Mock())
    backend = AscendHiSparseBackend()
    group = NS(copy_stream=NS(device=torch.device("cpu")))
    runtime = NS(
        index_group=group,
        max_swap_rows=max_rows,
        hot_buffer_stride=128,
        max_union_rows=64,
        device=torch.device("cpu"),
        kv_dtype=dtype,
        registered_host_pool=NS(_hisparse_registration=object()),
    )
    group.shared_topk = NS(device_topk_rows=torch.empty((max_rows, runtime.max_union_rows), dtype=torch.int32))
    group.leader = runtime

    def bind(num_pages):
        backing = torch.empty(num_pages * stride_rows * width, dtype=dtype)
        cache = backing.as_strided((num_pages, 128, width), (stride_rows * width, width, 1))
        # Core's dense alias includes the other layers after the final NoPE page.
        dense = backing.view(-1, 128, width) if stride_rows % 128 == 0 else cache
        runtime.hot = NS(cache=cache, attention_cache=dense, block_size=128)
        if prepare_workspaces is not None:
            prepare_workspaces([runtime])
            pending = runtime._ascend_profiled_cache_ops
            prepare_workspaces([runtime])
            assert runtime._ascend_profiled_cache_ops is pending
        ops = backend.create_cache_ops(runtime)
        if prepare_workspaces is not None:
            assert ops.workspace is pending[0]
        assert not hasattr(runtime, "_ascend_profiled_cache_ops")
        return ops

    first = bind(pages)
    query, key = first.attention_lengths
    for tensor in (first.workspace.first_refs, first.workspace.errors, query, key):
        assert not torch.is_inference(tensor)
    first.workspace.errors.fill_(17)
    for rows in (1, max_rows, 3, 1):
        torch.testing.assert_close(query[rows : rows + 1], torch.tensor([rows], dtype=torch.int32))
    expected = pages * stride_rows if stride_rows % 128 == 0 else (pages - 1) * stride_rows + 128
    torch.testing.assert_close(key, torch.tensor([expected], dtype=torch.int32))
    second = bind(pages + 1)
    if prepare_workspaces is not None:
        assert second.workspace is first.workspace
    torch.testing.assert_close(second.attention_lengths[1], torch.tensor([expected + stride_rows], dtype=torch.int32))
    torch.testing.assert_close(key, torch.tensor([expected], dtype=torch.int32))
    assert key.data_ptr() != second.attention_lengths[1].data_ptr()


def test_c8_compaction_preserves_duplicate_order_and_empty_rows():
    indices = torch.tensor([[7, -1, 2, 7, -1, 0], [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    expected = torch.tensor([[7, 2, 7, 0, -1, -1], [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    torch.testing.assert_close(compact_c8_indices(indices), expected, rtol=0, atol=0)


def test_bf16_hisparse_indexer_passes_through_page_scatter_indices(monkeypatch):
    cache = torch.empty((2, 4, 128), dtype=torch.bfloat16)
    keys = torch.zeros((2, 128), dtype=torch.bfloat16)
    slots = torch.tensor([2, 4], dtype=torch.int32)
    scatter_indices = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    writer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    torch.nn.Module.__init__(writer)
    writer.k_cache = NS(kv_cache=(cache,))
    writer.enable_sparse_li_c8 = False
    writer.enable_sparse_li_c4 = False
    calls = []

    def write_cache_tensor(cache_arg, updates, slots_arg, indices_arg):
        calls.append(indices_arg)
        assert cache_arg is cache
        assert slots_arg is slots
        torch.testing.assert_close(updates, keys)

    monkeypatch.setattr(writer, "_write_cache_tensor", write_cache_tensor)
    writer.write_cache(keys, None, slots, scatter_indices)
    assert len(calls) == 1 and calls[0] is scatter_indices


@pytest.mark.parametrize("padding", [0, 256])
@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)])
def test_c8_indexer_views_and_writes_preserve_neighboring_slab_bytes(
    monkeypatch, indexer_spec, padding, dtype, scale_dtype
):
    scale_size = scale_dtype.itemsize
    scale_bits = torch.int16 if scale_size == 2 else torch.int32
    spec = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=dtype,
        scale_dim=1,
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=True,
    )
    pages, offset = 3, 256
    key_bytes = 128 * 128
    stride = spec.page_size_bytes + padding
    raw = torch.full((offset + pages * stride + 256,), 165, dtype=torch.uint8)
    tensor_config = KVCacheTensor(
        size=raw.numel(), layers=["indexer"], layer_stride=spec.page_size_bytes, block_stride=stride, offset=offset
    )
    (cache,) = create_kv_cache_views(raw.view(torch.int8), spec, pages, KVCacheLayout.BLHNC, tensor_config)
    assert cache.shape == (pages, 1, 128, 128 + scale_size)
    layer = NS()
    caches = {"indexer": cache}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    key, scale = caches["indexer"]
    assert key.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr() == raw.data_ptr()
    assert layer.hisparse_block_stride == 1
    slots = torch.tensor([127, 0, 128, 383, -1, 256], dtype=torch.int32)
    values_raw = torch.arange(6 * 128).to(torch.uint8).reshape(6, 128)
    values = values_raw.view(dtype)
    scales = torch.arange(6, dtype=torch.float32).reshape(6, 1) + 0.5

    def store(quant, scales, slots, cache, scale_cache, *, block_size, key_block_stride, scale_block_stride):
        # Emulate only the device-store boundary; production views and addresses
        # are checked against the independent byte oracle below.
        assert block_size == 128 and key_block_stride == stride and scale_block_stride == stride // scale_size
        assert cache.dtype == torch.int8 and scale_cache.dtype == scale_bits
        for i, slot in enumerate(slots.tolist()):
            if 0 <= slot < pages * block_size:
                page, row = divmod(slot, block_size)
                cache[page, row, 0].copy_(quant[i])
                scale_cache[page, row, 0, 0] = scales[i]

    monkeypatch.setattr(sfa_indexer_store, "store_indexer_key_scale", store)
    writer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    torch.nn.Module.__init__(writer)
    writer.k_cache = NS(kv_cache=caches["indexer"])
    writer.enable_sparse_li_c8 = True
    writer.enable_sparse_li_c4 = False
    expected = raw.clone()
    scale_bytes = scales.to(scale_dtype).view(torch.uint8).reshape(6, scale_size)
    for i, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        page, row = divmod(slot, 128)
        start = offset + page * stride + row * 128
        expected[start : start + 128] = values_raw[i]
        start = offset + page * stride + key_bytes + row * scale_size
        expected[start : start + scale_size] = scale_bytes[i]
    scatter_indices = torch.stack((slots // spec.block_size, slots % spec.block_size), dim=-1)
    writer.write_cache(values, scales, slots, scatter_indices)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "profile_order", [None, "owner-first", "reader-first"], ids=["unprofiled", "owner-first", "reader-first"]
)
@pytest.mark.parametrize("gather_owner", [False, True], ids=["fast", "gather"])
def test_fast_residency_kv_sharing_follows_owner(monkeypatch, profile_order, gather_owner):
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from vllm_ascend.hisparse.backend import prepare_hisparse_workspaces

    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    monkeypatch.setattr("vllm_ascend.hisparse.backend.get_aux_stream", Mock())
    device = torch.device("cpu")
    max_num_reqs, max_rows, hot_size, union_rows = 4, 8, 64, 32
    shared_dgi = torch.full((max_num_reqs, hot_size), -1, dtype=torch.int32, device=device)

    def _make_runtime(dgi):
        group = NS(
            copy_stream=NS(device=device),
            followers=[],
            shared_topk=NS(device_topk_rows=torch.empty((max_rows, union_rows), dtype=torch.int32, device=device)),
            _ascend_fast_residency=True,
            device_global_indices=dgi,
        )
        runtime = NS(
            index_group=group,
            max_num_reqs=max_num_reqs,
            max_swap_rows=max_rows,
            hot_buffer_stride=hot_size,
            max_union_rows=union_rows,
            device=device,
            kv_dtype=torch.bfloat16,
            registered_host_pool=NS(_hisparse_registration=object()),
        )
        group.leader = runtime
        return runtime

    owner = _make_runtime(shared_dgi)
    owner.index_group._ascend_gather_plan = gather_owner
    reader = _make_runtime(torch.empty_like(shared_dgi))
    layers = {
        "layer.0": NS(hisparse_cache=NS(runtime=owner)),
        "layer.32": NS(hisparse_cache=NS(runtime=reader), kv_sharing_target_layer_name="layer.0"),
    }
    if profile_order == "reader-first":
        layers = dict(reversed(layers.items()))

    backend = AscendHiSparseBackend()
    config = NS(kv_cache_tensors=[], kv_cache_groups=[])

    def bind(dgi):
        backend.prepare_kv_cache_views(config, {}, layers)
        # Core aliases the hot slot map before binding host caches, owner first.
        owner.index_group.device_global_indices = reader.index_group.device_global_indices = dgi
        owner.cache_ops = backend.create_cache_ops(owner)
        reader.cache_ops = backend.create_cache_ops(reader)
        owner_ws = owner.cache_ops.workspace
        reader_ws = reader.cache_ops.workspace
        assert owner_ws is not reader_ws
        assert not hasattr(dgi, "_ascend_cached_tokens")
        if gather_owner:
            assert owner_ws.fast_residency_resolver is None
            assert reader_ws.fast_residency_resolver is None
            return None
        shared = owner_ws.fast_residency_resolver.cached_tokens
        assert reader_ws.fast_residency_resolver.cached_tokens is shared
        return shared

    reset_workspace_manager()
    try:
        if profile_order is not None:
            init_workspace_manager(device)
            prepare_hisparse_workspaces(layers)
            if not gather_owner:
                profiled = owner.index_group._ascend_profiled_resolver.fast_residency_resolver.cached_tokens
                assert reader.index_group._ascend_profiled_resolver.fast_residency_resolver.cached_tokens is profiled

        shared = bind(shared_dgi)
        if not gather_owner:
            if profile_order is not None:
                assert shared is profiled
            # A new binding without another profile must use the current owner's table.
            assert bind(torch.full_like(shared_dgi, -1)) is not shared
    finally:
        reset_workspace_manager()


def test_fast_residency_try_resolve_and_supports_guards(monkeypatch):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.hisparse.fast_residency import (
        HOST_PLAN_BITMAP_WORDS,
        FastResidencyResolver,
        build_fast_residency_inputs,
        supports_fast_residency,
    )

    # supports_fast_residency checks hardware capability and kernel hard limits without redundant block_size checks.
    monkeypatch.setattr(
        "vllm_ascend.hisparse.fast_residency.get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )
    rt = NS(hot_buffer_stride=4096, max_union_rows=4096)
    cfg = NS(model_config=NS(max_model_len=1 << 20), speculative_config=None)
    assert supports_fast_residency(rt, cfg, 2048) is False
    monkeypatch.setattr(
        "vllm_ascend.hisparse.fast_residency.get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A5),
    )
    assert supports_fast_residency(rt, cfg, 2048) is True
    assert supports_fast_residency(rt, cfg, 2049) is False
    over_len_cfg = NS(model_config=NS(max_model_len=(1 << 20) + 1), speculative_config=None)
    assert supports_fast_residency(rt, over_len_cfg, 2048) is False
    for num_spec, extra_slots, expected in ((7, 0, True), (8, 0, False), (7, 1, False)):
        spec_cfg = NS(
            model_config=NS(max_model_len=131072),
            speculative_config=NS(num_speculative_tokens=num_spec, max_num_new_slots_for_drafting=extra_slots),
        )
        assert supports_fast_residency(rt, spec_cfg, 2048) is expected

    dev = torch.device("cpu")
    # build_fast_residency_inputs disables write slots under PCP or non-zero microbatch offsets.
    s_in = torch.tensor([0, 2, 4], dtype=torch.int32, device=dev)
    sl_in = torch.tensor([256, 256], dtype=torch.int32, device=dev)
    sm_in = torch.arange(4, dtype=torch.int32, device=dev)
    meta_pcp = NS(
        num_prefills=0, num_decodes=2, num_decode_tokens=4, query_start_loc=s_in, seq_lens=sl_in, pcp_partitioned=True
    )
    assert build_fast_residency_inputs(NS(slot_mapping=sm_in), meta_pcp) == (s_in, None, None)
    meta_pure = NS(num_prefills=0, num_decodes=2, num_decode_tokens=4, query_start_loc=s_in, seq_lens=sl_in)
    ubatch_cache = NS(slot_mapping=sm_in, forward=NS(request_offset=1, token_offset=2))
    assert build_fast_residency_inputs(ubatch_cache, meta_pure) == (s_in, None, None)
    states, cap, rows, topk, block = 2, 16, 4, 8, 4
    resolver = FastResidencyResolver(states, cap, dev)
    base_args = {
        "global_indices": torch.zeros((rows, topk), dtype=torch.int32, device=dev),
        "device_global_indices": torch.full((states, cap), -1, dtype=torch.int32, device=dev),
        "lru_slots": torch.arange(cap, dtype=torch.int16, device=dev).expand(states, cap).contiguous(),
        "hot_cache": torch.empty((16, block, 8), dtype=torch.uint8, device=dev),
        "host_cache": torch.empty((64, 8), dtype=torch.uint8),
        "hot_block_table": torch.zeros((states, cap // block), dtype=torch.int32, device=dev),
        "source_block_table": torch.ones((states, 8), dtype=torch.int32, device=dev),
        "source_block_size": block,
        "resident_block_table": torch.zeros((states, 8), dtype=torch.int32, device=dev),
        "resident_block_size": block,
        "resident_null_block": 0,
        "request_ids": torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev),
        "request_state_indices": torch.arange(states, dtype=torch.int32, device=dev),
        "num_valid_rows": None,
        "hot_indices": torch.empty((rows, topk), dtype=torch.int32, device=dev),
        "attention_indices": torch.empty((rows, topk), dtype=torch.int32, device=dev),
        "attention_block_stride": block,
        "valid_counts": torch.empty((rows,), dtype=torch.int32, device=dev),
        "swap_host_physical_rows": None,
        "swap_device_physical_rows": None,
        "swap_counts": None,
        "miss_mask": None,
        "stats": None,
        "max_union_rows": cap,
        "overlap_plan": None,
    }
    starts = torch.tensor([0, 2, 4], dtype=torch.int32, device=dev)
    seq_lens = torch.tensor([16, 16], dtype=torch.int32, device=dev)
    slots = torch.arange(rows, dtype=torch.int64, device=dev)
    resolved = torch.empty((rows, topk), dtype=torch.int32, device=dev)
    errors = torch.zeros((rows, 8), dtype=torch.int32, device=dev)

    def _try(args, s, sl, sm, *, attn_cap: int = 0):
        captured = []
        ok = resolver.try_resolve(lambda *a: captured.append(a), args, resolved, None, attn_cap, errors, s, sl, sm)
        assert len(captured) == int(ok)
        return ok, captured

    ok, captured = _try(base_args, starts, seq_lens, slots)
    assert ok is True
    tail = captured[0][-6:]
    assert tail[0] is resolver.cached_tokens and tail[1] is starts
    assert tail[2] is seq_lens and tail[3] is slots
    assert tail[4] == states and tail[5] == 16 * block
    assert not hasattr(base_args["device_global_indices"], "_ascend_cached_tokens")
    # Leading/middle empty requests with num_requests > rows must fall back instead of truncating.
    one_row_args = {
        **base_args,
        "global_indices": base_args["global_indices"][:1],
        "hot_indices": base_args["hot_indices"][:1],
        "attention_indices": base_args["attention_indices"][:1],
        "valid_counts": base_args["valid_counts"][:1],
        "request_ids": torch.tensor([1], dtype=torch.int32, device=dev),
    }
    leading_empty_starts = torch.tensor([0, 0, 1], dtype=torch.int32, device=dev)
    assert _try(one_row_args, leading_empty_starts, None, None)[0] is False
    # resident_table=None ignores resident_block_size.
    no_res = {**base_args, "resident_block_table": None, "resident_block_size": 999}
    assert _try(no_res, starts, None, None)[0] is True
    # Overlap bitmap plan accepted; gather-plan width rejected cleanly.
    bm_plan = {**base_args, "overlap_plan": torch.empty((rows, topk + HOST_PLAN_BITMAP_WORDS), dtype=torch.int32)}
    assert _try(bm_plan, starts, None, None, attn_cap=16 * block)[0] is True
    gather_width = topk + HOST_PLAN_BITMAP_WORDS + 2 * topk + 1
    gather_plan = {**base_args, "overlap_plan": torch.empty((rows, gather_width), dtype=torch.int32)}
    assert _try(gather_plan, starts, None, None, attn_cap=16 * block)[0] is False
    # Fast-path-specific rejections must skip native dispatch.
    miss_args = {**base_args, "miss_mask": torch.zeros((rows, topk), dtype=torch.uint8)}
    assert _try(miss_args, starts, None, None)[0] is False
    assert _try({**base_args, "source_block_size": block * 2}, starts, None, None)[0] is False
    assert _try({**base_args, "resident_block_size": block * 2}, starts, None, None)[0] is False
    assert _try({**base_args, "max_union_rows": topk - 1}, starts, None, None)[0] is False
    assert _try({**base_args, "source_block_table": None}, starts, None, None)[0] is False
    assert _try(base_args, starts, seq_lens, None)[0] is False
    assert _try(base_args, starts[::2], None, None)[0] is False
    assert _try(base_args, starts, None, None, attn_cap=16 * block - 1)[0] is False
    # sync_after_fallback invalidates cached_tokens when legacy callers omit states or source.
    resolver.cached_tokens.fill_(7)
    resolver.sync_after_fallback({**base_args, "request_state_indices": None})
    assert torch.all(resolver.cached_tokens == -1)
    resolver.cached_tokens.fill_(9)
    resolver.sync_after_fallback({**base_args, "source_block_table": None})
    assert torch.all(resolver.cached_tokens == -1)


@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)])
def test_c8_expanded_indexer_subpages_share_the_correct_k_and_scale(monkeypatch, indexer_spec, dtype, scale_dtype):
    from vllm_ascend.attention.indexer import AscendHiSparseIndexerMetadataBuilder, AscendSFAIndexerMetadataBuilder

    manager_size = 256
    width, kernel_size = 128, 128
    spec = replace(
        indexer_spec,
        block_size=manager_size,
        head_size=width,
        dtype=dtype,
        scale_dim=1,
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=True,
    )
    row_bytes = width + scale_dtype.itemsize
    page_bytes = kernel_size * row_bytes
    stride = 5 * page_bytes
    raw = torch.full((stride + 3 * page_bytes,), 165, dtype=torch.uint8)
    cache = raw.view(dtype).as_strided(
        (2, 1, manager_size, row_bytes), (stride, manager_size * row_bytes, row_bytes, 1)
    )
    layer = NS()
    caches = {"indexer": cache}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    key, scale = caches["indexer"]
    assert (layer.hisparse_manager_block_size, layer.hisparse_block_stride) == (256, 5)
    (transfer,) = hisparse_indexer_transfer_views(caches["indexer"], layer)
    assert transfer.shape == (2, 2 * page_bytes)
    assert transfer.stride() == (stride, 1)
    assert transfer.data_ptr() == raw.data_ptr()
    assert key.shape == (7, 128, 1, 128)
    assert scale.shape == (7, 128, 1, 1)
    metadata = NS(block_table=torch.tensor([[0, 1, 2, 3]]), slot_mapping=torch.tensor([127, 128, 383, 384, -1]))
    monkeypatch.setattr(AscendSFAIndexerMetadataBuilder, "_build", lambda *args, **kwargs: metadata)
    builder = AscendHiSparseIndexerMetadataBuilder.__new__(AscendHiSparseIndexerMetadataBuilder)
    builder._cache_layers = [layer]
    builder.kernel_block_size = kernel_size
    builder._physical_metadata_buffers = {}
    builder._table_capacity = (1, 4)
    builder._slot_capacity = 5
    builder.device = torch.device("cpu")
    mapped = builder._build(None, 0, False, False)
    assert mapped.block_table.tolist() == [[0, 1, 5, 6]]
    assert mapped.slot_mapping.tolist() == [127, 128, 767, 768, -1]

    expected = raw.clone()
    for slot, value in zip(mapped.slot_mapping.tolist()[:-1], range(7, 11), strict=True):
        page, row = divmod(slot, kernel_size)
        key.view(torch.uint8)[page, row, 0].fill_(value)
        scale[page, row, 0].fill_(value)
        start = page * page_bytes
        expected[start + row * width : start + (row + 1) * width] = value
        scale_start = start + kernel_size * width + row * scale_dtype.itemsize
        expected[scale_start : scale_start + scale_dtype.itemsize] = torch.tensor([value], dtype=scale_dtype).view(
            torch.uint8
        )
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
