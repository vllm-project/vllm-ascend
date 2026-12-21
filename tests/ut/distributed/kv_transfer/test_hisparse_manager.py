# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Own the shared Host lifetime without replacing Core worker methods."""

import ctypes
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.hisparse import host_pool


@pytest.fixture
def core_hisparse_backend():
    return pytest.importorskip("vllm.v1.hisparse.backend")


@pytest.fixture
def config():
    from vllm.config import KVTransferConfig

    return NS(
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "HiSparseConnector"},
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                    },
                ]
            },
        ),
        parallel_config=NS(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=2,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
        ),
    )


@pytest.mark.usefixtures("core_hisparse_backend")
def test_registered_connector_factory_does_not_replace_core_methods(monkeypatch):
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker
    from vllm.v1.kv_offload.factory import OffloadingSpecFactory

    from vllm_ascend.distributed.kv_transfer import register_connector

    before = (
        worker._create_hisparse_host_events,
        worker.HiSparseConnectorWorker.start_step,
        worker.HiSparseConnectorWorker.finish_forward,
    )
    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    KVConnectorFactory.register_connector(
        "HiSparseConnector", "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector", "HiSparseConnector"
    )
    monkeypatch.setattr(OffloadingSpecFactory, "_registry", {})
    register_connector()
    cls = KVConnectorFactory.get_connector_class(
        KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"host_pool_gib": 1},
        )
    )
    assert cls.__module__ == "vllm_ascend.hisparse.connector"
    assert (
        worker._create_hisparse_host_events,
        worker.HiSparseConnectorWorker.start_step,
        worker.HiSparseConnectorWorker.finish_forward,
    ) == before


@pytest.mark.parametrize("tp_size,rank", [(1, 0), (2, 0), (2, 1)])
def test_manager_shared_source_retains_one_backing(monkeypatch, tp_size, rank):
    import vllm.distributed as distributed

    from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager

    backing = torch.full((256,), -1, dtype=torch.int8)
    registration = NS(tensor=backing, nbytes=256)
    backing._hisparse_registration = registration
    region = NS(base_tensor=backing)
    tp_group = NS(rank_in_group=rank, world_size=tp_size)
    expected_group = tp_group if tp_size > 1 else None

    def allocate(sizes, *, group):
        assert sizes == [64] and group is expected_group
        return region

    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", allocate)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: tp_group)
    manager = AscendHiSparseOffloadManager(64, shared=tp_size > 1)
    assert manager.shared_region is (region if tp_size > 1 else None)
    assert manager.is_host_writer is (rank == 0)
    assert manager.source.data_ptr() == backing.data_ptr() and manager.source.numel() == 64
    assert manager.source._hisparse_registration is registration
    assert registration.offload_manager is manager


@pytest.mark.usefixtures("core_hisparse_backend")
def test_existing_private_allocator_does_not_replace_core_shared_allocator(monkeypatch):
    from vllm.v1.hisparse import runtime

    shared = runtime.allocate_hisparse_host_pools
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    host_pool.install()
    assert runtime.allocate_hisparse_host_pools is shared


@pytest.mark.parametrize(
    "connector, tp_size, shared",
    [
        ("standalone", 2, False),
        ("pd_default", 2, False),
        ("pd_memfabric", 2, True),
        ("pd_memfabric", 1, False),
        ("ascendstore", 2, False),
        ("ascendstore_memfabric", 2, False),
    ],
)
def test_core_pool_plan_selects_memfabric_allocator(
    monkeypatch, config, core_hisparse_backend, connector, tp_size, shared
):
    import vllm.config as core_config
    import vllm.distributed as distributed
    from vllm.v1.hisparse import layout, runtime
    from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec

    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
    from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager
    from vllm_ascend.platform import NPUPlatform

    use_private_memfabric = connector == "ascendstore_memfabric"
    if connector == "standalone":
        config.kv_transfer_config.kv_connector = "HiSparseConnector"
    elif connector == "pd_default":
        config.kv_transfer_config.kv_connector_extra_config["connectors"][1].pop("kv_connector_extra_config")
    elif connector in ("ascendstore", "ascendstore_memfabric"):
        children = config.kv_transfer_config.kv_connector_extra_config["connectors"]
        children[0]["kv_role"] = "kv_both"
        if use_private_memfabric:
            children[0]["kv_connector_extra_config"] = {"transfer_backend": "memfabric"}
        children[1] = {
            "kv_connector": "AscendStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"backend": "memcache", "load_async": True},
        }
    config.parallel_config.tensor_parallel_size = config.parallel_config.world_size = tp_size
    config.attention_config = NS(hisparse_config=NS(auto_total_host_mem_gib=None))
    config.model_config = NS(max_model_len=128)
    monkeypatch.setattr(core_config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(core_hisparse_backend, "current_platform", NPUPlatform)
    private_backend = core_hisparse_backend.get_hisparse_backend()
    assert not private_backend.supports_shared_host_pool
    alignment = runtime.SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    page_bytes = alignment + alignment // 2
    source_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=1, dtype=torch.int8, page_size_padded=page_bytes
    )
    source_group = KVCacheGroupSpec(["source"], source_spec, host_resident=True)
    with host_pool.plan_shared_host_pool(config.kv_transfer_config):
        plan = layout.create_hisparse_layout(config, [source_group], host_budget=7 * alignment)
    assert core_hisparse_backend.get_hisparse_backend() is private_backend
    assert plan.shared_host_pool is shared
    assert plan.host_block_stride == (2 * alignment if shared else page_bytes)
    assert plan.host_num_blocks == (3 if shared else 4)

    backing = torch.full((256,), -1, dtype=torch.int8)
    backing._hisparse_registration = NS(tensor=backing, nbytes=256)
    region = NS(base_tensor=backing)
    tp_group = NS(rank_in_group=0)

    def allocate_shared(sizes, *, group):
        assert shared or connector == "pd_memfabric"
        assert sizes == [64]
        assert group is (tp_group if shared else None)
        return region

    def allocate_private(shape, dtype, *, memfabric):
        assert not shared and connector != "pd_memfabric"
        assert shape == (64,) and dtype == torch.int8
        assert memfabric is use_private_memfabric
        return backing

    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", allocate_shared)
    monkeypatch.setattr(host_pool, "allocate_mapped_host", allocate_private)
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", lambda size: None)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: tp_group)
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    host_pool.install()
    cache_config = KVCacheConfig(
        num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[], hisparse_shared_host_pool=plan.shared_host_pool
    )
    pool = runtime.HiSparseHostPool(config, cache_config)
    source = pool.allocate(64)
    if shared or connector == "pd_memfabric":
        manager = AscendHiSparseOffloadManager.from_host_pool(pool)
        assert manager.shared_region is pool.shared_region is (region if shared else None)
    else:
        assert pool.shared_region is None
        assert not hasattr(pool.registered._hisparse_registration, "offload_manager")
    assert cache_config.hisparse_shared_host_pool is shared
    assert pool.allocate(64) is source
    assert pool.registered.data_ptr() == backing.data_ptr()
    assert pool.registered.numel() == 256 and source.numel() == 64
    source.fill_(7)
    assert backing[:64].eq(7).all() and backing[64:].eq(-1).all()


def test_manager_rejects_foreign_host_pool():
    from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager

    with pytest.raises(RuntimeError, match="manager-owned"):
        AscendHiSparseOffloadManager.from_host_pool(NS(registered=torch.empty(1)))


@pytest.mark.parametrize(("aiv_supported", "query_status"), [(False, 0), (True, 0), (True, 17)])
def test_rank_local_urma_registers_exact_storage(monkeypatch, core_hisparse_backend, aiv_supported, query_status):
    from vllm.v1.hisparse import runtime

    acl = Mock()
    device_address = 0x12340000

    def capabilities(device, access, result):
        assert (device, access) == (2, host_pool._ACL_HAC_AIV)
        ctypes.cast(result, ctypes.POINTER(ctypes.c_int))[0] = int(aiv_supported)
        return 0

    def get_pointer(address, result, flags):
        assert address == acl.aclrtHostRegisterV2.call_args.args[0] and flags == 0
        ctypes.cast(result, ctypes.POINTER(ctypes.c_void_p))[0] = device_address
        return query_status

    acl.aclrtHostMemMapCapabilities.side_effect = capabilities
    acl.aclrtHostRegisterV2.return_value = 0
    acl.aclrtHostGetDevicePointer.side_effect = get_pointer
    acl.aclrtHostUnregister.return_value = 0
    monkeypatch.setattr(host_pool.ctypes, "CDLL", lambda name: acl)
    monkeypatch.setattr(host_pool.platform, "release", lambda: "6.6.0")
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 2), raising=False)

    def mapped(tensor, *, memfabric_device_ptr):
        return NS(tensor=tensor, device_ptr=memfabric_device_ptr)

    monkeypatch.setattr(host_pool, "MappedHostTensor", mapped)
    owners = []
    monkeypatch.setattr(host_pool, "_shared_owners", owners)
    check = Mock()
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", check)

    alignment = 2 * 1024**2
    if not aiv_supported:
        assert host_pool._allocate_rank_local_urma_host(alignment + 1) is None
        acl.aclrtHostRegisterV2.assert_not_called()
        assert not owners
        return
    if query_status:
        with pytest.raises(RuntimeError, match="aclrtHostGetDevicePointer.*17"):
            host_pool._allocate_rank_local_urma_host(alignment + 1)
        acl.aclrtHostUnregister.assert_called_once_with(acl.aclrtHostRegisterV2.call_args.args[0])
        assert not owners
        return
    manager = host_pool.AscendHiSparseOffloadManager(alignment + 1, shared=False, native_urma=True)
    tensor = manager.source._hisparse_registration.tensor
    storage = tensor.untyped_storage()
    assert manager.source.data_ptr() == storage.data_ptr() and manager.source.numel() == alignment + 1
    assert tensor.data_ptr() == storage.data_ptr() and storage.data_ptr() % alignment == 0
    assert tensor.nbytes == storage.nbytes() == 2 * alignment
    assert tensor._hisparse_registration.device_ptr == device_address
    assert owners[0] is tensor
    check.assert_called_once_with(2 * alignment)
    acl.aclrtHostRegisterV2.assert_called_once_with(storage.data_ptr(), storage.nbytes(), 0x10000002)
    acl.aclrtHostUnregister.assert_not_called()


@pytest.mark.parametrize(
    ("fmt", "protocol", "supports_mxfp8", "expected"),
    [
        ("mxfp8_c8", None, True, True),
        ("mxfp8_c8", "device_urma", True, True),
        ("mxfp8_c8", "device_urma", False, False),
        ("bf16", "device_urma", True, False),
        ("mxfp8_c8", "sdma", True, False),
    ],
)
def test_rank_local_urma_selects_host_source(config, monkeypatch, fmt, protocol, supports_mxfp8, expected):
    from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat

    name = "model.layers.0.self_attn.attn"
    group = NS(host_resident=True, layer_names=[name])
    config.compilation_config = NS(static_forward_context={name: NS(qsa_kv_format=QSAKVCacheFormat(fmt))})
    extra = config.kv_transfer_config.kv_connector_extra_config["connectors"][1]["kv_connector_extra_config"]
    if protocol is not None:
        extra["memfabric_transfer_protocol"] = protocol
    pool = NS(vllm_config=config, kv_cache_config=NS(kv_cache_groups=[group]))
    profile = NS(supports_weight_format=lambda fmt: supports_mxfp8 and fmt is host_pool.WeightFormat.MXFP8)
    monkeypatch.setattr(host_pool, "get_current_hardware_profile", lambda: profile)
    assert host_pool._uses_qsa_mxfp8_urma(pool) is expected


@pytest.mark.usefixtures("core_hisparse_backend")
def test_memfabric_requires_hisparse_connector(monkeypatch, config):
    import vllm.config as core_config

    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    config.kv_transfer_config.kv_connector_extra_config["connectors"].pop(0)
    monkeypatch.setattr(core_config, "get_current_vllm_config_or_none", lambda: config)
    with pytest.raises(ValueError, match="requires Ascend's HiSparseConnector"):
        AscendHiSparseBackend().check_available()


@pytest.mark.usefixtures("core_hisparse_backend")
def test_external_connector_constructs_own_worker(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as core_worker

    from vllm_ascend.hisparse.connector import HiSparseConnector
    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker

    monkeypatch.setattr(KVConnectorBase_V1, "__init__", lambda *args: None)
    monkeypatch.setattr(core_worker, "get_hisparse_backend", lambda: object())
    cache_config = NS(hisparse_host_num_blocks=64)
    connector = HiSparseConnector(NS(), KVConnectorRole.WORKER, cache_config)
    assert type(connector.connector_worker) is AscendHiSparseConnectorWorker
    assert connector.connector_worker.kv_cache_config is cache_config
    assert connector.connector_scheduler is None


@pytest.mark.usefixtures("core_hisparse_backend")
def test_manager_backend_check_preserves_all_core_worker_entries(monkeypatch, config):
    import vllm.config as core_config
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker
    from vllm.v1.hisparse import runtime

    from vllm_ascend.hisparse import cache_ops
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    names = ("start_step", "finish_forward", "_submit_dma_descriptors", "_init_dma", "invalidate_blocks")
    before = [getattr(worker.HiSparseConnectorWorker, name) for name in names]
    events, shared_allocator = worker._create_hisparse_host_events, runtime.allocate_hisparse_host_pools
    monkeypatch.setattr(core_config, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(cache_ops, "_load_resolver", lambda: None)
    monkeypatch.setattr(torch.ops._C_ascend, "swap_blocks_batch", lambda *args: None, raising=False)
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    AscendHiSparseBackend().check_available()
    assert [getattr(worker.HiSparseConnectorWorker, name) for name in names] == before
    assert worker._create_hisparse_host_events is events
    assert runtime.allocate_hisparse_host_pools is shared_allocator


def test_hisparse_pd_requires_hisparse_before_mooncake(config):
    config.kv_transfer_config.kv_connector_extra_config["connectors"].reverse()
    with pytest.raises(ValueError, match="must precede MooncakeConnectorV2"):
        host_pool.validate_hisparse_pd_order(config)
