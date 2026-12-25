# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Own the shared Host lifetime without replacing Core worker methods."""

import ctypes
from inspect import unwrap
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
        ("pd_memfabric", 8, True),
        ("pd_memfabric", 1, False),
        ("pd_memfabric_false", 1, False),
        ("pd_auto_urma", 1, False),
        ("pd_auto_zero_groups", 1, False),
        ("pd_auto_fallback", 1, False),
        ("pd_shared_urma", 1, False),
        ("pd_shared_urma", 2, True),
        ("pd_shared_fallback", 1, False),
        ("ascendstore", 2, False),
        ("ascendstore_memfabric", 2, False),
    ],
)
def test_core_pool_plan_selects_memfabric_allocator(
    monkeypatch, config, core_hisparse_backend, connector, tp_size, shared
):
    import vllm.config as core_config
    import vllm.distributed as distributed
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.hisparse import layout, runtime
    from vllm.v1.kv_cache_interface import KVCacheConfig, MLAAttentionSpec

    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
    from vllm_ascend.hisparse import urma_group
    from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager
    from vllm_ascend.platform import NPUPlatform

    use_private_memfabric = connector == "ascendstore_memfabric"
    if connector in ("pd_shared_urma", "pd_shared_fallback"):
        child = config.kv_transfer_config.kv_connector_extra_config["connectors"][1]
        child["kv_connector_extra_config"]["hisparse_shared_urma"] = True
    elif connector == "pd_memfabric_false":
        child = config.kv_transfer_config.kv_connector_extra_config["connectors"][1]
        child["kv_connector_extra_config"]["hisparse_shared_urma"] = False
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
    config.model_config = NS(max_model_len=128, enforce_eager=False)
    config.attention_config = NS(hisparse_config=NS(auto_total_host_mem_gib=None))
    if connector in ("pd_auto_urma", "pd_auto_zero_groups", "pd_auto_fallback"):
        rt = NS()
        bank = None if connector == "pd_auto_zero_groups" else object()
        rt.index_group = NS(leader=rt, _ascend_urma_profiled=True, _ascend_urma_bank=bank)
        static_ctx = {"0": NS(hisparse_cache=NS(runtime=rt))}
    else:
        static_ctx = {}
    config.compilation_config = NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, static_forward_context=static_ctx)
    # Keep private allocator cases independent of the host's optional URMA SDK.
    monkeypatch.setattr(urma_group, "_select_urma_mode", unwrap(urma_group._select_urma_mode))
    monkeypatch.setattr(urma_group, "_urma_runtime_error", lambda: "no SDK")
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
        assert shared or connector in ("pd_memfabric", "pd_memfabric_false", "pd_auto_zero_groups", "pd_auto_fallback")
        assert sizes == [64]
        assert group is (tp_group if shared else None)
        return region

    def allocate_private(shape, dtype, *, memfabric):
        assert not shared and connector not in (
            "pd_memfabric",
            "pd_memfabric_false",
            "pd_auto_urma",
            "pd_auto_zero_groups",
            "pd_auto_fallback",
        )
        assert shape == (64,) and dtype == torch.int8
        assert memfabric is use_private_memfabric
        return backing

    owners: list[object] = []
    if connector in ("pd_shared_urma", "pd_shared_fallback", "pd_auto_urma", "pd_auto_zero_groups", "pd_auto_fallback"):
        monkeypatch.setattr(host_pool, "_pd_urma_owners", owners)
        monkeypatch.setattr(urma_group, "_urma_runtime_error", lambda: None)

        def allocate_singleton(size):
            assert tp_size == 1 and size == 64
            if connector in ("pd_shared_fallback", "pd_auto_fallback"):
                raise RuntimeError("missing SHARED DVA")
            return NS(tensor=backing[:size], _memfabric_cleanup=object(), _urma_pool=object())

        alloc_mock = Mock(side_effect=allocate_singleton)
        monkeypatch.setattr(host_pool, "allocate_urma_host", alloc_mock)
    else:
        alloc_mock = None
    mte = Mock(side_effect=allocate_shared)
    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", mte)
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
    if connector == "pd_shared_fallback" or (shared and connector == "pd_shared_urma"):
        error = ValueError if shared else RuntimeError
        with pytest.raises(error, match="TP=PP=PCP=DCP=1" if shared else "missing SHARED DVA"):
            pool.allocate(64)
        mte.assert_not_called()
        assert not owners and pool.backing is None and pool.registered is None
        return
    source = pool.allocate(64)
    if connector == "pd_auto_zero_groups":
        assert alloc_mock is not None
        alloc_mock.assert_not_called()
        mte.assert_called_once()
        assert not owners
    elif connector == "pd_auto_fallback":
        assert alloc_mock is not None
        alloc_mock.assert_called_once_with(64)
        mte.assert_called_once()
        assert not owners
    if shared or connector in (
        "pd_memfabric",
        "pd_memfabric_false",
        "pd_shared_urma",
        "pd_auto_urma",
        "pd_auto_zero_groups",
        "pd_auto_fallback",
    ):
        manager = AscendHiSparseOffloadManager.from_host_pool(pool)
        assert manager.shared_region is pool.shared_region is (region if shared else None)
        if connector in ("pd_shared_urma", "pd_auto_urma"):
            assert owners and manager.is_host_writer
            assert pool.registered._hisparse_registration._memfabric_cleanup is None
            mte.assert_not_called()
    else:
        assert pool.shared_region is None
        assert not hasattr(pool.registered._hisparse_registration, "offload_manager")
    assert cache_config.hisparse_shared_host_pool is shared
    assert pool.allocate(64) is source
    assert pool.registered.data_ptr() == backing.data_ptr()
    expected_bytes = 64 if connector in ("pd_shared_urma", "pd_auto_urma") and not shared else 256
    assert pool.registered.numel() == expected_bytes and source.numel() == 64
    source.fill_(7)
    assert backing[:64].eq(7).all() and backing[64:].eq(-1).all()


def test_manager_rejects_foreign_host_pool():
    from vllm_ascend.hisparse.host_pool import AscendHiSparseOffloadManager

    with pytest.raises(RuntimeError, match="manager-owned"):
        AscendHiSparseOffloadManager.from_host_pool(NS(registered=torch.empty(1)))


def test_urma_mapping_failure_unpins_the_registered_range(monkeypatch):
    from vllm_ascend.models.qwen4_exp import hisparse_host

    acl = Mock()
    acl.aclrtHostRegisterV2.return_value = acl.aclrtHostUnregister.return_value = 0
    acl.aclrtHostGetDevicePointer.return_value = 17
    monkeypatch.setattr(ctypes, "CDLL", lambda name: acl)
    monkeypatch.setattr(hisparse_host.platform, "release", lambda: "6.6.0")
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(host_pool, "aiv_mapping_capability", lambda lib, device: (0, True))
    monkeypatch.setattr(hisparse_host, "check_hisparse_host_memory", lambda size: None)
    alignment = 2 * 1024**2
    with pytest.raises(RuntimeError, match="aclrtHostGetDevicePointer"):
        hisparse_host._allocate_rank_local_urma_host(alignment + 1)
    address, size, _ = acl.aclrtHostRegisterV2.call_args.args
    assert address % alignment == 0 and size == 2 * alignment
    acl.aclrtHostUnregister.assert_called_once_with(address)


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
