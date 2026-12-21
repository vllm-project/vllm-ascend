# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Own the shared Host lifetime without replacing Core worker methods."""

import mmap
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, sentinel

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


@pytest.fixture
def dp_transfer(monkeypatch, core_hisparse_backend):
    import vllm.triton_utils as triton_utils
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    from vllm_ascend.device import hardware_profile

    monkeypatch.setattr(KVConnectorFactory, "_registry", {})
    KVConnectorFactory.register_connector("HiSparseConnector", "vllm_ascend.hisparse.connector", "HiSparseConnector")
    monkeypatch.setattr(triton_utils, "HAS_TRITON", True)
    monkeypatch.setattr(hardware_profile, "get_current_hardware_profile", lambda: NS(supports=lambda cap: True))
    return KVTransferConfig(
        kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_extra_config={"host_pool_gib": 1}
    )


@pytest.mark.parametrize("case", ["missing", "multi", "memfabric", "core_override", "unsupported"])
def test_dp_mapping_rejects_unsupported_worker_before_allocation(monkeypatch, dp_transfer, config, case):
    from vllm_ascend.device import hardware_profile
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    if case == "missing":
        dp_transfer = None
    elif case == "multi":
        dp_transfer = config.kv_transfer_config
    elif case == "memfabric":
        dp_transfer.kv_connector_extra_config["transfer_backend"] = "memfabric"
    elif case == "core_override":
        dp_transfer.kv_connector_module_path = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector"
    else:
        monkeypatch.setattr(hardware_profile, "get_current_hardware_profile", lambda: NS(supports=lambda cap: False))
    with pytest.raises(NotImplementedError, match="Triton" if case == "unsupported" else "standalone"):
        AscendHiSparseBackend().open_dp_host_pool(
            session=sentinel.session, layout=sentinel.layout, kv_transfer_config=dp_transfer
        )


@pytest.mark.parametrize("failure", [None, "registration", "notification", "rollback"])
def test_dp_mapping_registers_one_acl_range(monkeypatch, dp_transfer, tmp_path, failure):
    core = pytest.importorskip("vllm.v1.hisparse.host_mapping")
    from vllm.v1.kv_cache_interface import KVCacheBlockSpan

    from vllm_ascend import cpu_binding
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    calls: list[str | tuple[str, int]] = []

    def release():
        if failure == "rollback" and calls[-1] == "pinned":
            calls.append("retry")
            raise RuntimeError("unregister failed")
        calls.append("release")

    def register(tensor):
        if failure == "registration":
            raise RuntimeError("ACL registration failed")
        calls.append(("register", tensor.nbytes))
        return NS(tensor=tensor, close=release)

    def notify():
        calls.append("pinned")
        if failure:
            raise RuntimeError("notification failed")

    monkeypatch.setattr(host_pool, "MappedHostTensor", register)
    monkeypatch.setattr(cpu_binding, "register_pinned_host_memory", notify)
    session = core.HiSparseHostPoolSession(str(tmp_path), 0, 2)
    page = mmap.PAGESIZE
    segments = tuple(KVCacheBlockSpan(1, i * 2 * page, page, page) for i in range(2))
    layout = core.HiSparseHostLayout(2, 4 * page, 4 * page, segments, b"test")

    def open_pool():
        return AscendHiSparseBackend().open_dp_host_pool(session=session, layout=layout, kv_transfer_config=dp_transfer)

    if failure == "rollback":
        with pytest.raises(core.HostMappingCleanupError, match="unregister failed") as error:
            open_pool()
        error.value.mapping.close()
        assert calls == [("register", 4 * page), "pinned", "retry", "release"]
        return
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            open_pool()
    else:
        mapping = open_pool()
        try:
            assert len(mapping.registration_tensors) == 1 and mapping.registration_tensors[0] is mapping.registered
            registration = getattr(mapping.registered, "_hisparse_registration", None)
            assert registration is not None and registration.tensor is mapping.registered
            del registration
        finally:
            mapping.close()
    assert calls == ([] if failure == "registration" else [("register", 4 * page), "pinned", "release"])


@pytest.mark.parametrize("mode", ["sync", "async", "fail"])
def test_dp_mapping_uses_worker_local_aiv_addresses(monkeypatch, dp_transfer, config, mode):
    """Use real Core descriptors and completion queues even on versions without the mmap API."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as core_worker
    from vllm.v1.hisparse.types import HiSparsePageTransfer

    from vllm_ascend.hisparse import backend
    from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
    from vllm_ascend.ops.triton import batch_memcpy

    recorded: list[object] = []
    completed = False
    empty = torch.empty
    pinned: list[torch.Size] = []

    def cpu_empty(*args, pin_memory=False, **kw):
        result = empty(*args, **kw)
        if pin_memory and result.ndim == 2:
            pinned.append(result.shape)
        return result

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch, "npu", MagicMock(), raising=False)
    monkeypatch.setattr(torch, "Stream", MagicMock)
    monkeypatch.setattr(torch, "Event", lambda: NS(record=recorded.append, query=lambda: completed))
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: sentinel.compute)
    config.kv_transfer_config = dp_transfer
    config.scheduler_config = NS(max_num_batched_tokens=8)
    config.kernel_config = NS(enable_jit_warmup=False)
    config.num_lookahead_tokens = 0
    page = 32
    mapped_base = 1 << 40
    host = torch.empty(4 * page, dtype=torch.int8)
    registration = NS(device="cpu", address_of=lambda view: mapped_base)
    monkeypatch.setattr(host, "_hisparse_registration", registration, raising=False)
    device = torch.empty((4, 2, page // 2), dtype=torch.int8)
    pool = NS(vllm_config=config)
    runtime = NS(
        host_pool=pool,
        host_cache=host.view(8, -1),
        device_group_index=0,
        request_state_indices=torch.zeros(1, dtype=torch.int32),
        is_group_leader=False,
    )
    handle = NS(
        runtime=runtime,
        slot_mapping=torch.empty(1),
        view=NS(cache=device, block_size=2),
        draft_layer=False,
        residency=None,
    )
    shared = backend.AscendHiSparseBackend()
    monkeypatch.setattr(backend, "get_hisparse_backend", lambda: shared)
    monkeypatch.setattr(core_worker, "get_hisparse_backend", lambda: shared)
    worker = AscendHiSparseConnectorWorker(config, sentinel.cache)
    worker.initialize([handle], ["source"], 1, 4, device.device, [])
    assert worker.backend is shared
    pool.dp_mapping = NS(registered=host)
    worker._init_dma()
    local = worker.backend
    assert local is not shared
    local._D2H_BATCH_LIMIT = 2

    calls: list[tuple[list[int], list[int], list[int]]] = []
    restoring, resume = Event(), Event()

    def submit(src, dst, sizes, **kwargs):
        if mode == "async" and src[0] == mapped_base + page:
            restoring.set()
            assert resume.wait(10)
        if mode == "fail" and calls:
            raise RuntimeError("submit failed")
        calls.append((src.tolist(), dst.tolist(), sizes.tolist()))

    kernel = MagicMock()
    kernel.__getitem__.return_value.side_effect = submit
    monkeypatch.setattr(batch_memcpy, "batch_memcpy_kernel", kernel)
    transfers = [HiSparsePageTransfer(i, i, (i,)) for i in (1, 2, 3)]
    offsets = torch.arange(1, 4) * page
    sizes = torch.full_like(offsets, page)
    device_ptrs = device.data_ptr() + offsets
    host_ptrs = host.data_ptr() + offsets
    with pytest.raises(ValueError, match="outside"):
        local.swap_blocks_batch(device_ptrs, host_ptrs + 1, sizes)
    assert not calls
    if mode == "fail":
        with pytest.raises(RuntimeError, match="submit failed"):
            worker._enqueue_transfers(transfers)
        assert worker.take_transfer_updates() == ([], [])
        worker._init_dma()
        with pytest.raises(RuntimeError, match="previously failed"):
            worker._enqueue_transfers(transfers)
        pool.dp_mapping = NS(registered=host)
        with pytest.raises(RuntimeError, match="previously failed"):
            worker._init_dma()
        assert worker.backend is local and len(calls) == 1
        assert local.has_failed_dma and not shared.has_failed_dma
        return

    restores = [HiSparsePageTransfer(i + 3, i, (i,), True) for i in (1, 2, 3)]
    with pytest.raises(ValueError, match="outside"), local.host_to_device_dma():
        local.swap_blocks_batch(device_ptrs, host_ptrs, sizes)
    pinned.clear()
    if mode == "async":
        worker.async_restore = True
        worker._restore_pages(restores)
        try:
            assert restoring.wait(10)
            worker._enqueue_transfers(transfers)
        finally:
            resume.set()
            worker._restore_executor.shutdown()
        worker._restore_futures[0].result()
    else:
        worker._enqueue_transfers(transfers)
        worker._restore_pages(restores)
    assert pinned == [(3, 3), (3, 3)]
    translated = mapped_base + offsets
    assert calls == [
        (a.tolist(), b.tolist(), n.tolist())
        for src, dst in ((device_ptrs, translated), (translated, device_ptrs))
        for a, b, n in zip(src.split(2), dst.split(2), sizes.split(2), strict=True)
    ]
    spill = worker._pending_dma_descriptors[0]
    restore = (worker._restore_worker if mode == "async" else worker)._pending_dma_descriptors[-1]
    assert torch.equal(spill[1].dst, host_ptrs) and torch.equal(restore[1].src, host_ptrs)
    assert recorded == [worker.dma_stream, worker.dma_stream, sentinel.compute, sentinel.compute]
    ids = list(range(1, 7))
    assert worker.take_transfer_updates() == (ids[3:] + ids[:3] if mode == "async" else ids, [])
    completed = True
    assert worker.take_transfer_updates() == ([], ids)
    pool.dp_mapping = None
    worker._init_dma()
    assert worker.backend is shared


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
