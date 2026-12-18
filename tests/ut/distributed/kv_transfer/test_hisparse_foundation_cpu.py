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
from unittest.mock import Mock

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

    method = AscendW8A8MXFP8DynamicLinearMethod if mxfp8 else AscendW8A8DynamicLinearMethod
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.use_pcp = True
    impl.c8_cache_dtype = cache_dtype
    impl.fused_qkv_a_proj = NS(quant_method=NS(quant_method=method.__new__(method)))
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


@pytest.mark.parametrize("max_rows,hot_rows,union_rows", [(1, 16, 8), (9, 48, 24), (37, 128, 72)])
def test_resolver_scratch_follows_group_geometry_and_is_not_shared_across_groups(
    monkeypatch, max_rows, hot_rows, union_rows, prepare_workspaces
):
    # Loading a device extension is the only mocked boundary; the group-owned
    # tensors below are real CPU storage, not a replacement resolver algorithm.
    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    backend = AscendHiSparseBackend()

    def group(*, overlap=False):
        owner = NS(
            copy_stream=NS(device=torch.device("cpu")),
            shared_topk=NS(device_topk_rows=torch.empty((max_rows, union_rows), dtype=torch.int32)),
        )
        leader = NS(
            index_group=owner,
            max_swap_rows=max_rows,
            **({"region_stride": hot_rows} if vllm_version_is("0.35.0") else {"hot_buffer_stride": hot_rows}),
            max_union_rows=union_rows,
            device=torch.device("cpu"),
            kv_dtype=torch.bfloat16,
            registered_host_pool=NS(_hisparse_registration=object()),
        )
        owner.leader = leader
        if overlap:
            leader.is_group_leader = True
            sfa_hisparse.AscendHiSparseCacheHandle(NS(runtime=leader))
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


def test_resolver_reuses_workspace_across_ordinary_and_fused_calls(monkeypatch):
    # The ordinary Core path retains its zero sentinel. Only C8 can override it.
    calls: list[tuple[str, int, torch.Size]] = []

    class Resolver:
        def __call__(self, *args):
            assert len(args) == 27
            assert args[10].data_ptr() == workspace.first_refs.data_ptr()
            args[10].fill_(5)
            calls.append(("ordinary", args[23], args[10].shape))

        def c8(self, *args):
            assert len(args) == 27
            assert args[10] is plan
            args[10].fill_(9)
            calls.append(("plan", args[23], args[10].shape))

    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None, hisparse_resolve_residency=Resolver())
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    monkeypatch.setattr(hisparse_ops, "_check_packed_cache", lambda cache: None)
    monkeypatch.setattr(hisparse_ops.triton, "cdiv", lambda a, b: (a + b - 1) // b, raising=False)
    workspace = hisparse_ops.ResolverWorkspace(1, 8, 8, torch.device("cpu"), overlap=True)
    plan = workspace.first_refs.view(1, 16)
    ops = hisparse_ops.HiSparseNPUOps(NS(), workspace, attention_capacity=16)
    row = torch.zeros((1, 8), dtype=torch.int32)
    page = torch.zeros((1, 1), dtype=torch.int32)
    for kwargs in ({}, {"overlap_plan": plan}, {}):
        ops.hisparse_resolve_residency(
            host_cache=torch.empty(8, 656),
            hot_cache=torch.empty(2, 8, 656),
            hot_block_table=page,
            global_indices=row,
            hot_indices=row.clone(),
            device_global_indices=row.clone(),
            lru_slots=row.short(),
            request_state_indices=None,
            region_stride=8,
            max_union_rows=8,
            stats=None,
            attention_indices=row.clone(),
            attention_block_stride=8,
            request_ids=None,
            source_block_table=page,
            source_block_size=8,
            valid_counts=None,
            swap_host_physical_rows=None,
            swap_device_physical_rows=None,
            swap_counts=None,
            resident_block_table=page,
            resident_block_size=8,
            resident_null_block=-1,
            **kwargs,
        )
    assert calls == [("ordinary", 0, (1, 8)), ("plan", -1, (1, 16)), ("ordinary", 0, (1, 8))]
    assert plan.tolist() == [[5] * 8 + [9] * 8]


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
    spec = replace(indexer_spec, **{field: 1})
    config = NS(kv_cache_groups=[NS(layer_names=["indexer"], kv_cache_spec=spec)])
    with pytest.raises(ValueError, match="C4|C8|scales"):
        AscendHiSparseBackend().validate_kv_cache_config(config)


def test_capture_metadata_prevents_warmup_host_mirrors(monkeypatch):
    capture_metadata = NS(hisparse_for_capture=False)
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "build_for_cudagraph_capture", lambda *args, **kwargs: capture_metadata
    )
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.build_for_cudagraph_capture(NS())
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
            num_decode_tokens=num_decodes,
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
    if vllm_version_is("0.35.0"):
        impl.hisparse_cache.source_block_table = metadata.block_table
        impl.hisparse_cache.swap_in = Mock(return_value=None)
    else:
        impl.hisparse_cache.host_block_table = metadata.block_table
        impl.hisparse_cache.resolve_residency = Mock(return_value=None)

    def resident_prefill(query, query_rope, logical, *args):
        observed.append(logical.clone())
        return query

    impl._try_c8_resident_prefill = resident_prefill
    impl._attention_physical = lambda query, *args, **kwargs: query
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


@pytest.fixture
def c8_workspace():
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    reset_workspace_manager()
    try:
        init_workspace_manager(torch.device("cpu"))
        yield
    finally:
        reset_workspace_manager()


def test_c8_overlap_checks_native_support_before_resolving(monkeypatch):
    available = sfa_hisparse.AscendHiSparseCacheHandle.available
    native = NS()
    monkeypatch.setattr(torch.ops, "_C_ascend", native)
    assert not available()
    device_op = NS(has_kernel_for_dispatch_key=lambda key: key == "PrivateUse1")
    native.npu_fused_sparse_attention_overlap = NS(c8=device_op)
    native.hisparse_mapped_host_view = NS(default=NS(has_kernel_for_dispatch_key=lambda key: key == "CPU"))
    native.hisparse_resolve_residency = NS(default=device_op)
    native.hisparse_c8_ops_available = lambda: True
    assert not available()
    native.hisparse_resolve_residency.c8 = device_op
    assert available()
    native.hisparse_c8_ops_available = lambda: False
    assert not available()
    del native.hisparse_c8_ops_available
    assert not available()
    native.hisparse_c8_ops_available = lambda: True
    native.npu_fused_sparse_attention_overlap.c8 = NS(has_kernel_for_dispatch_key=lambda key: False)
    assert not available()


def test_c8_overlap_prepares_whole_group_before_resolving(monkeypatch):
    def layer(address):
        ops = NS(overlap_host_cache=None, host_mapping=NS(address_of=lambda host: address))
        return NS(
            runtime=NS(cache_ops=ops, is_group_leader=address == 1, host_cache=torch.ones(1, 2), index_group=NS())
        )

    def alias(host, address):
        if address == 2:
            raise RuntimeError("HiSparse requires a registered contiguous host cache and its mapped device address")
        return host

    monkeypatch.setattr(torch.ops, "_C_ascend", NS(hisparse_mapped_host_view=alias))
    leader = layer(1)
    leader.index_group_caches = [leader, layer(2)]
    handle = sfa_hisparse.AscendHiSparseCacheHandle(leader)
    assert not handle.prepare_group()
    assert leader.runtime.cache_ops.overlap_host_cache is None
    leader.index_group_caches[1] = layer(3)
    assert handle.prepare_group()
    assert all(member.runtime.cache_ops.overlap_host_cache is not None for member in leader.index_group_caches)


@pytest.mark.parametrize("leader", [False, True])
def test_c8_overlap_reuses_resolved_plan_on_dispatch_rejection(monkeypatch, leader):
    host = torch.arange(6).view(-1, 1)
    view = torch.full((8, 1, 1), -1)
    physical = torch.tensor([[0, 5, 5, 3], [2, 6, 6, 4]], dtype=torch.int32)
    plan = torch.full((2, 12), -1, dtype=torch.int32)
    if leader:
        # Physical row zero, a writer and duplicate reader, then a Hot hit.
        plan[:, :4] = torch.tensor([[0, 2, -4, -1], [1, 3, -5, -1]])
    plan[:, 4:] = 42

    def gather(source, target, rows, destinations, mask):
        assert leader and source is host and target is view and destinations is physical
        assert rows.is_contiguous() and rows.shape == physical.shape
        assert mask.tolist() == [[True, True, False, False]] * 2
        target[destinations[mask], 0] = source[rows[mask]]

    def reject(*args):
        raise RuntimeError("HiSparse fused C8 requires at least topk physical cache rows.")

    op = NS(c8=reject)
    monkeypatch.setattr(torch.ops, "_C_ascend", NS(npu_fused_sparse_attention_overlap=op))
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: False), raising=False)
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group = NS(_ascend_c8_enabled=True, _ascend_c8_decode=True)
    ops = NS(hisparse_gather_plan=gather)
    impl.hisparse_cache = NS(runtime=NS(is_group_leader=leader, cache_ops=ops, host_cache=host))
    args = (None, view, physical, host, plan, None, None, 0.5)
    assert impl._try_c8_overlap_attention(*args) is None
    assert impl.index_group._ascend_c8_decode and not impl.index_group._ascend_c8_enabled
    assert view.flatten().tolist() == ([0, -1, 1, -1, -1, 2, 3, -1] if leader else [-1] * 8)
    impl.index_group._ascend_c8_enabled = True
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="physical cache rows"):
        impl._try_c8_overlap_attention(*args)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    for error in (RuntimeError("NPU execution failed"), AttributeError("wrapper"), NotImplementedError("wrapper")):
        op.c8 = Mock(side_effect=error)
        with pytest.raises(type(error), match=str(error)):
            impl._try_c8_overlap_attention(*args)
        assert impl.index_group._ascend_c8_enabled

    op.c8 = Mock(
        side_effect=NotImplementedError(
            "Could not run '_C_ascend::npu_fused_sparse_attention_overlap.c8' "
            "with arguments from the 'PrivateUse1' backend."
        )
    )
    assert impl._try_c8_overlap_attention(*args) is None
    assert not impl.index_group._ascend_c8_enabled
    impl.index_group._ascend_c8_enabled = True
    del op.c8
    assert impl._try_c8_overlap_attention(*args) is None
    assert not impl.index_group._ascend_c8_enabled


def test_c8_overlap_shares_only_immutable_follower_plan(c8_workspace):
    from vllm.v1.worker.workspace import lock_workspace

    def follower(rows=4, topk=128):
        group = NS(shared_topk=NS(physical_topk_indices=torch.empty((rows, topk), dtype=torch.int32)))
        runtime = NS(
            index_group=group,
            is_group_leader=False,
            device=torch.device("cpu"),
            cache_ops=NS(overlap_host_cache=object()),
        )
        return sfa_hisparse.AscendHiSparseCacheHandle(NS(runtime=runtime))

    first, other_rows, other_topk = follower(), follower(5), follower(topk=256)
    lock_workspace()
    second = follower()
    plan, host = first.all_hit_inputs(4)
    again, other_host = second.all_hit_inputs(2)
    assert host is not other_host
    assert plan.data_ptr() == again.data_ptr()
    assert plan.data_ptr() not in (
        other_rows.all_hit_inputs(4)[0].data_ptr(),
        other_topk.all_hit_inputs(4)[0].data_ptr(),
    )
    assert plan.dtype == torch.int32 and plan.shape == (4, 136)
    assert (plan[:, :128] == -1).all() and (plan[:, 128:] == 0).all()
    with pytest.raises(ValueError):
        first.all_hit_inputs(5)


def test_c8_overlap_prefetch_stream(monkeypatch):
    warmup = capture = 7
    waits = []

    def stream(index, device=0):
        return NS(device_index=device, stream_id=index, wait_stream=lambda other: waits.append(other.stream_id))

    # Different Python wrappers may represent the same accelerator stream.
    original = stream(7)
    group = NS(copy_stream=original)
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group = NS(side_stream=original, prefill_stream=stream(9))
    impl.hisparse_cache = NS(runtime=NS(index_group=group))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream(warmup))
    monkeypatch.setattr(sfa_hisparse, "current_stream", lambda: stream(capture))
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    impl._prepare_prefetch_stream()
    assert group.copy_stream is original
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    impl._prepare_prefetch_stream()
    impl._prepare_prefetch_stream()
    assert group.copy_stream.stream_id == 9
    assert waits == [7]

    warmup = capture = 9
    impl._prepare_prefetch_stream()
    assert group.copy_stream is original
    assert waits == [7, 9]
    warmup, capture = 7, 9
    impl._prepare_prefetch_stream()
    assert group.copy_stream is original
    capture = 7
    for spare in (stream(9, 1), None):
        impl.index_group.prefill_stream = spare
        impl._prepare_prefetch_stream()
        assert group.copy_stream is original
        assert waits == [7, 9]


@pytest.mark.parametrize("reject", [False, True], ids=["fused", "leader-dispatch-rejected"])
def test_c8_overlap_waits_for_each_follower_on_consecutive_steps(monkeypatch, c8_workspace, reject):
    # Exercise Core residency resolution and wait_for_staged_swap. Only the device queues,
    # resolver and payload transfer are replaced by synchronous CPU operations.
    from contextlib import nullcontext

    waits: list[object] = []
    copies: list[int] = []
    dependencies: list[int] = []
    stream = nullcontext()
    monkeypatch.setattr(stream, "wait_stream", lambda source: dependencies.append(len(copies)), raising=False)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: NS(wait_event=waits.append))
    monkeypatch.setattr(torch, "Event", lambda: NS(record=lambda stream: None))
    rows, k = 16, 128
    shared = NS(
        **{
            name: torch.empty((rows, k), dtype=torch.int32)
            for name in (
                "physical_topk_indices",
                "device_topk_rows",
                "swap_host_physical_rows",
                "swap_device_physical_rows",
            )
        }
    )
    shared.swap_counts = torch.zeros(rows, dtype=torch.int32)
    group = NS(
        shared_topk=shared,
        followers=[],
        copy_stream=stream,
        device_global_indices=None,
        lru_slots=None,
        swap_stats=None,
        logical_topk_ready=None,
    )
    block_table = torch.zeros(1, dtype=torch.int32)
    request_ids = torch.arange(rows, dtype=torch.int32)
    valid = torch.tensor([rows], dtype=torch.int32)

    resolutions: list[bool] = []
    repairs: list[int] = []
    launches: list[int] = []
    ready: list[int] = []

    def resolve(*args, overlap_plan=None):
        resolutions.append(overlap_plan is not None)
        assert args[8] == k and args[14] is block_table
        shared.swap_host_physical_rows[:, 0] = args[3][:, 0]
        shared.swap_device_physical_rows[:, 0] = 0
        shared.swap_counts.fill_(1)
        shared.physical_topk_indices.fill_(0)
        if overlap_plan is not None:
            overlap_plan[:, :k].fill_(-1)
            overlap_plan[:, k:].zero_()
            overlap_plan[0, 0] = args[3][0, 0]

    def repair(host, hot, src, dst, mask):
        assert mask.sum() == 1 and mask[0, 0]
        hot[dst[mask]] = host[src[mask]]
        repairs.append(int(hot[0]))

    def gather(host, hot, src, dst, counts):
        assert counts[0] == 1
        hot[dst[0, 0]] = host[src[0, 0]]
        copies.append(int(hot[0]))

    def layer(index):
        runtime = hisparse_runtime.HiSparseRuntime.__new__(hisparse_runtime.HiSparseRuntime)
        runtime._reset_binding_state()
        runtime.device = torch.device("cpu")
        runtime.is_group_leader = index == 0
        runtime.index_group = group
        runtime.hot = NS(cache=torch.zeros(1, dtype=torch.int32), block_size=128, attention_block_stride=128)
        runtime._host_cache = torch.tensor([index * 10 + 1, index * 10 + 2], dtype=torch.int32)
        runtime.hot_block_table = runtime.request_state_indices = block_table
        runtime.max_union_rows = k
        runtime.cache_ops = NS(
            workspace=NS(first_refs=torch.empty(rows * (k + 8), dtype=torch.int32)),
            overlap_host_cache=runtime._host_cache,
            hisparse_resolve_residency=resolve,
            hisparse_gather_compact=gather,
            hisparse_gather_plan=repair,
            attention_capacity=k,
            attention_lengths=(torch.arange(rows + 1), valid),
        )
        if index:
            group.followers.append(runtime)
        else:
            group.leader = runtime
        cache = hisparse_runtime.HiSparseCacheHandle(runtime)
        cache.view, cache.block_table = runtime.hot, block_table
        cache.prefetch_decode_group = True
        if hasattr(cache, "resolve_residency"):
            runtime.hot_buffer_stride = k
        else:
            runtime.region_stride = k
        return sfa_hisparse.AscendHiSparseCacheHandle(cache)

    handles = [layer(i) for i in range(4)]
    handles[0].cache.index_group_caches = [handle.cache for handle in handles]
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.use_pcp = False
    impl.qk_rope_head_dim, impl.num_heads = 64, 8
    impl._c8_overlap_logged = False
    impl.index_group = NS(
        prepare_for_batch=lambda *args: None,
        physical_kv_cache=lambda i: handles[i].cache.runtime.hot.cache,
        set_logical_topk_ready=ready.append,
        _ascend_c8_enabled=True,
    )
    meta = NS(
        hisparse_for_capture=False,
        req_id_per_token=request_ids,
        num_decode_tokens=rows,
        num_decodes=rows,
        num_prefills=0,
        block_size=128,
        query_start_loc=torch.arange(rows + 1, dtype=torch.int32),
    )
    q = torch.zeros(rows, 8, 2)
    rope = torch.ones(rows, 8, 1)

    def fused(*args):
        launches.append(impl.index_group_index)
        if reject:
            raise RuntimeError("HiSparse fused C8 requires at least topk physical cache rows.")
        return (q,)

    def attention(query, query_rope, physical_cache, physical, *, packed_query, overlap_inputs, **kwargs):
        if overlap_inputs is None:
            assert reject and step == 1
            return query
        plan, host = overlap_inputs
        assert host is impl.hisparse_cache.runtime.host_cache
        if impl.index_group_index:
            assert packed_query is None
            assert (plan[:, :k] == -1).all() and (plan[:, k:] == 0).all()
        else:
            assert copies == [11 + step]  # F1 only until its own forward releases F2/F3.
        out = impl._try_c8_overlap_attention(packed_query, physical_cache, physical, host, plan, None, None, 0.5)
        assert (out is None) == reject
        return query

    def forward(self, *args):
        if self.index_group_index:
            assert copies == expected_copies
        return self._execute_sparse_flash_attention_process(q, rope, None, logical, meta, None, None)

    monkeypatch.setattr(sfa_hisparse, "prepare_pcp_query_states", lambda *args: None)
    monkeypatch.setattr(sfa_hisparse.AscendSFAImpl, "forward", forward)
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setattr(torch.ops, "_C_ascend", NS(npu_fused_sparse_attention_overlap=NS(c8=fused)))
    impl._c8_physical_attention = attention
    for step in range(2):
        waits.clear()
        copies.clear()
        dependencies.clear()
        launches.clear()
        standard = reject and step == 1
        expected_copies = ([2] if standard else []) + [11 + step, 21 + step, 31 + step]
        # Replacing each binding must also replace the table seen by the resolver.
        block_table = torch.tensor([[step]], dtype=torch.int32)
        for handle in handles:
            cache = handle.cache
            if hasattr(cache, "resolve_residency"):
                cache.host_block_table = block_table
            else:
                cache.source_block_table = block_table
            cache.runtime.begin_forward()
        logical = torch.full((rows, k), step, dtype=torch.int32)
        impl.index_group.logical_topk_indices = logical
        for index, handle in enumerate(handles):
            impl.index_group_index = index
            impl.hisparse_cache = handle.cache
            impl.ascend_hisparse_cache_handle = handle
            impl.forward(str(index), q, None, meta)
            runtime = handle.cache.runtime
            if index or standard:
                assert waits[-1] is runtime._layer_ready_event
            if index or reject:
                assert runtime.hot.cache[0] == 10 * index + step + 1
            assert not runtime._swap_staged
        assert resolutions == ([True, False] if standard else [True] * (step + 1))
        assert repairs == ([1] if reject else [])
        assert launches == ([] if standard else [0] if reject else [0, 1, 2, 3])
        assert ready == ([0, 1, 2, 3] if standard else [])
        assert dependencies == ([0] if standard else [0, 1])
        assert len(waits) == len({id(event) for event in waits}) == (4 if standard else 3)
        assert copies == expected_copies
        assert group._ascend_pending_follower_rows is None


def test_c8_overlap_routes_mixed_decode_prefix_then_pure_decode(prefill_mask_builder, monkeypatch):
    metadata = prefill_mask_builder([0, 1, 5], 8, num_decodes=1)
    metadata.hisparse_for_capture = False
    metadata.req_id_per_token[:] = torch.tensor([0, 1, 1, 1, 1, 1, 1, 1])
    monkeypatch.setattr(
        sfa_hisparse, "get_forward_context", lambda: NS(cudagraph_runtime_mode=sfa_hisparse.CUDAGraphMode.NONE)
    )
    physical = torch.tensor([[11]], dtype=torch.int32)
    plan, host = object(), object()
    key_length = torch.tensor([2048], dtype=torch.int32)
    readiness_records: list[int] = []
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group_index = 0
    impl.index_group = NS(set_logical_topk_ready=readiness_records.append, physical_kv_cache=lambda index: None)
    impl.enable_sparse_sfa_c8 = True
    impl.hisparse_cache = NS(
        runtime=NS(
            is_group_leader=True,
            index_group=NS(followers=[]),
            cache_ops=NS(attention_lengths=(torch.arange(9, dtype=torch.int32), key_length)),
        ),
        dummy_batch=False,
        draft_layer=False,
    )

    def swap_in(request_ids, selected_topk, block_size, valid_rows, *, prefetch_followers):
        assert not prefetch_followers
        assert request_ids.tolist() == [0]
        assert selected_topk.tolist() == [[0]]
        assert block_size == 128
        assert valid_rows.tolist() == [1]
        return physical, plan, host

    def decode(query, rope, cache, indices, *, indices_are_mapped, lengths, overlap_inputs, packed_query):
        assert packed_query is None
        assert indices is physical
        assert indices_are_mapped
        assert lengths[0].tolist() == [1] and lengths[1] is key_length
        assert overlap_inputs == (plan, host)
        return query + 100

    def prefill(query, rope, selected_topk, *args):
        assert selected_topk.flatten().tolist() == [1, 2, 3, 4, -1, -1, -1]
        return query + 200

    impl.index_group._ascend_c8_enabled = True
    impl.ascend_hisparse_cache_handle = NS(swap_in=swap_in, prepare_group=lambda: True)
    impl._c8_length_workspace = lambda: None
    impl.use_pcp = False
    impl.qk_rope_head_dim = 64
    impl.index_group.prepare_for_batch = lambda *args: None
    monkeypatch.setattr(sfa_hisparse, "prepare_pcp_query_states", lambda *args: None)

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output):
        return self._execute_sparse_flash_attention_process(
            hidden_states, None, None, topk[: hidden_states.shape[0]], attn_metadata, None, None
        )

    monkeypatch.setattr(sfa_hisparse.AscendSFAImpl, "forward", forward)
    impl._c8_physical_attention = decode
    impl._try_c8_resident_prefill = prefill
    query = torch.arange(8).view(8, 1, 1)
    topk = torch.arange(8, dtype=torch.int32).view(8, 1)
    result = impl.forward("leader", query, None, metadata)
    assert result.flatten().tolist() == [100, 201, 202, 203, 204, 205, 206, 207]
    assert readiness_records == [0]

    pure = prefill_mask_builder([0, 1], 1, num_decodes=1)
    pure.hisparse_for_capture = True
    pure.req_id_per_token.zero_()
    result = impl.forward("leader", query[:1], None, pure)
    assert result.flatten().tolist() == [100]
    assert readiness_records == [0]


def test_c8_overlap_refreshes_shared_route_on_every_leader_forward(monkeypatch):
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.use_pcp = False
    impl._c8_length_workspace = lambda: None
    impl.qk_rope_head_dim = impl.index_group_index = 0
    impl.ascend_hisparse_cache_handle = NS(prepare_group=lambda: True)
    follower = NS(draft_layer=False)
    cache = NS(runtime=NS(index_group=NS(followers=[object()])), draft_layer=False)
    cache.index_group_caches = [cache, follower]
    impl.hisparse_cache = cache
    impl.index_group = NS(
        _ascend_c8_enabled=True,
        prepare_for_batch=lambda index, meta: setattr(cache, "prefetch_decode_group", meta.prefetch),
    )
    monkeypatch.setattr(sfa_hisparse, "prepare_pcp_query_states", lambda *args: None)
    monkeypatch.setattr(sfa_hisparse.AscendSFAImpl, "forward", lambda self, *args: self.index_group._ascend_c8_decode)
    meta = NS(num_decode_tokens=4, num_decodes=1, num_prefills=0, prefetch=True)
    assert impl.forward("leader", None, None, meta)
    meta.num_prefills = 1
    for rows in (1, 2):
        meta.num_decode_tokens = rows
        assert not impl.forward("leader", None, None, meta)
    meta.num_prefills = 0
    meta.prefetch = False
    assert not impl.forward("leader", None, None, meta)
    meta.prefetch = True
    follower.draft_layer = True
    assert not impl.forward("leader", None, None, meta)
    follower.draft_layer = False
    assert impl.forward("leader", None, None, meta)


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
def test_c8_packing_preserves_opaque_rope_scale_and_nan_payloads(dtype):
    rows = 3
    raw = [torch.arange(rows * width).to(torch.uint8).reshape(rows, width) for width in (512, 128, 16)]
    components = [values.view(dtype) for values in raw]
    packed = pack_c8_components(*components)
    assert packed.dtype == torch.uint8 and packed.shape == (rows, 656)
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


@pytest.mark.parametrize("pages,stride_rows,max_rows", [(2, 128, 9), (3, 136, 37)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_decode_lengths_follow_binding_geometry_and_survive_rebind(
    monkeypatch, pages, stride_rows, max_rows, prepare_workspaces, dtype
):
    monkeypatch.setattr(
        hisparse_ops, "_load_resolver", lambda: NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    )
    backend = AscendHiSparseBackend()
    group = NS(copy_stream=NS(device=torch.device("cpu")))
    runtime = NS(
        index_group=group,
        max_swap_rows=max_rows,
        **({"region_stride": 128} if vllm_version_is("0.35.0") else {"hot_buffer_stride": 128}),
        max_union_rows=64,
        device=torch.device("cpu"),
        kv_dtype=dtype,
        registered_host_pool=NS(_hisparse_registration=object()),
    )
    group.shared_topk = NS(device_topk_rows=torch.empty((max_rows, runtime.max_union_rows), dtype=torch.int32))
    group.leader = runtime

    def bind(num_pages):
        backing = torch.empty(num_pages * stride_rows * 656, dtype=dtype)
        cache = backing.as_strided((num_pages, 128, 656), (stride_rows * 656, 656, 1))
        runtime.hot = NS(cache=cache, attention_cache=cache, block_size=128)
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
    expected = (pages - 1) * stride_rows + 128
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
