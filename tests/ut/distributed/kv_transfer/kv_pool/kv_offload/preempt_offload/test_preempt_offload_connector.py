# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    KVCacheStage,
    MambaSpec,
    ManagerConfig,
)
from vllm.v1.outputs import KVConnectorOutput

from tests.ut.core.test_dyntra_lb_scheduler import make_dyntra_test_config
from vllm_ascend.core.single_type_kv_cache_manager import AscendCircularBufferManager

# Clean up stale mock modules installed by other kv offload tests that replace
# real kv_transfer packages with fake modules, breaking imports of this package.
_kv_xfer = "vllm_ascend.distributed.kv_transfer"
_vllm_kv_xfer = "vllm.distributed.kv_transfer"
_saved_modules: dict[str, types.ModuleType] = {}
_to_remove = []
for _module_name in list(sys.modules):
    if _module_name.startswith(_kv_xfer) or _module_name.startswith(_vllm_kv_xfer):
        _to_remove.append(_module_name)
for _module_name in _to_remove:
    _saved_modules[_module_name] = sys.modules.pop(_module_name)

from vllm_ascend.core.recompute_scheduler import RecomputeScheduler  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload import (  # noqa: E402
    manager as preempt_manager,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager import (  # noqa: E402
    PreemptedRequestState,
    PreemptOffloadScheduler,
    TransferMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import (  # noqa: E402
    INVALID_JOB_ID,
    MambaConvLoadMeta,
    PreemptOffloadMetadata,
    PreemptOffloadWorkerMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.preempt_offload_connector import (  # noqa: E402
    PreemptOffloadConnectorV1,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker import (  # noqa: E402
    MambaConvCacheBinding,
    PreemptOffloadWorker,
)

for _module_name, _module in _saved_modules.items():
    sys.modules[_module_name] = _module


def _make_group(
    spec: KVCacheSpec | None = None,
    *,
    manager_config: ManagerConfig | None = None,
    layer_names: list[str] | tuple[str, ...] = ("layer.0",),
    block_size: int = 16,
    dcp_sharded: bool = False,
) -> KVCacheGroup:
    if spec is None:
        spec = AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.float16,
            dcp_sharded=dcp_sharded,
        )
    return KVCacheGroup(
        kv_cache_specs=dict.fromkeys(layer_names, spec),
        manager_config=manager_config or FullAttentionManager.config(),
        block_size=spec.block_size,
        dcp_sharded=spec.dcp_sharded,
    )


def _make_kv_cache_manager():
    return MagicMock(spec_set=["get_block_hash_info", "touch_block_ids", "free_block_ids"])


def test_preempt_offload_connector_worker_metadata_aggregate():
    metadata = PreemptOffloadWorkerMetadata(completed_store_events={1: 1, 2: 2})
    other = PreemptOffloadWorkerMetadata(completed_store_events={2: 3, 4: 1})

    merged = metadata.aggregate(other)

    assert isinstance(merged, PreemptOffloadWorkerMetadata)
    assert merged.completed_store_events == {1: 1, 2: 5, 4: 1}


def test_preempt_offload_connector_metadata_defaults_are_empty():
    metadata = PreemptOffloadMetadata()

    assert metadata.need_flush is False
    assert metadata.preempt_store_event == INVALID_JOB_ID
    assert metadata.preempt_store_gpu_blocks == []
    assert metadata.preempt_store_cpu_blocks == []
    assert metadata.preempt_load_event == INVALID_JOB_ID
    assert metadata.preempt_load_gpu_blocks == []
    assert metadata.preempt_load_cpu_blocks == []
    assert metadata.preempt_load_mamba_conv == []
    assert metadata.preempt_load_event_to_reqs == {}


def test_preempt_offload_connector_scheduler_methods_forward():
    connector = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    scheduler_manager = MagicMock()
    scheduler_manager.get_num_new_matched_tokens.return_value = (8, True)
    scheduler_manager.update_state_before_preempt.return_value = True
    scheduler_manager.has_pending_transfers.return_value = True
    scheduler_manager.has_preempted_request.return_value = True
    connector.scheduler_manager = scheduler_manager

    request = SimpleNamespace(request_id="req-1")
    blocks = MagicMock()
    block_ids = ([1, 2],)

    manager = _make_kv_cache_manager()
    connector.bind_kv_cache_manager(manager)
    assert connector._kv_cache_manager is manager
    scheduler_manager.bind_kv_cache_manager.assert_called_once_with(manager)
    assert connector.supports_divergent_local_hybrid_hits is True
    assert connector.get_num_new_matched_tokens(request, 4) == (8, True)
    connector.update_state_after_alloc(request, blocks, 8)
    assert connector.update_state_before_preempt(request, block_ids, 16) is True
    assert connector.has_pending_transfers() is True
    assert connector.has_preempted_request("req-1") is True

    scheduler_manager.get_num_new_matched_tokens.assert_called_once_with(request, 4)
    scheduler_manager.update_state_after_alloc.assert_called_once_with(request, blocks, 8)
    scheduler_manager.update_state_before_preempt.assert_called_once_with(request, block_ids, 16)


def test_preempt_offload_connector_worker_methods_forward():
    connector = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    worker_handler = MagicMock()
    worker_handler.get_finished.return_value = (None, {"req-1"})
    worker_handler.build_connector_worker_meta.return_value = PreemptOffloadWorkerMetadata(
        completed_store_events={3: 1}
    )
    connector.worker_handler = worker_handler

    metadata = PreemptOffloadMetadata(preempt_load_event=3)
    connector.bind_connector_metadata(metadata)
    connector.handle_preemptions(metadata)
    connector.start_load_kv(MagicMock())
    connector.wait_for_layer_load("layer.0")

    assert connector.get_finished(set()) == (None, {"req-1"})
    assert connector.build_connector_worker_meta().completed_store_events == {3: 1}

    worker_handler.bind_connector_metadata.assert_called_once_with(metadata)
    worker_handler.handle_preemptions.assert_called_once_with(metadata)
    worker_handler.start_load_kv.assert_called_once_with()
    worker_handler.wait_for_layer_load.assert_called_once_with()


def test_preempt_offload_connector_defaults_without_scheduler_manager():
    connector = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    connector.scheduler_manager = None

    assert connector.get_num_new_matched_tokens(MagicMock(), 0) == (0, False)
    assert connector.update_state_before_preempt(MagicMock(), ([],), 1) is False
    assert isinstance(
        connector.build_connector_meta(MagicMock()),
        PreemptOffloadMetadata,
    )
    assert connector.request_finished(MagicMock(), []) == (False, None)
    assert connector.request_finished_all_groups(MagicMock(), ([],)) == (
        False,
        None,
    )
    assert connector.has_pending_transfers() is False
    assert connector.has_preempted_request("req-1") is False
    assert connector.take_events() == []
    assert connector.reset_cache() is None


def test_preempt_offload_connector_capacity_priority():
    resolve = PreemptOffloadConnectorV1._resolve_offload_capacity

    assert resolve({}, 8) == (None, 1.0)
    assert resolve({"offload_host_memory_ratio": 1.5}, 8) == (None, 1.5)
    assert resolve({"cpu_bytes_to_use": 800, "offload_host_memory_ratio": 2}, 8) == (100, 2.0)
    assert resolve(
        {
            "cpu_bytes_to_use_per_rank": 200,
            "cpu_bytes_to_use": 800,
            "offload_host_memory_ratio": 2,
        },
        8,
    ) == (200, 2.0)


def test_preempt_offload_connector_scheduler_get_num_new_matched_tokens_states():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._preempted_req_states = {}
    scheduler._cleanup_preempt_cache_request = MagicMock()
    request = SimpleNamespace(request_id="req-1", num_tokens=10)

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)

    scheduler._preempted_req_states["req-1"] = PreemptedRequestState(
        req_id="req-1",
        cpu_block_ids=([1],),
        num_computed_tokens=8,
        store_transfer_meta=TransferMeta([11], [1]),
        ready=False,
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)

    scheduler._preempted_req_states["req-1"].ready = True
    assert scheduler.get_num_new_matched_tokens(request, 3) == (5, True)
    assert scheduler._preempted_req_states["req-1"].load_start_tokens == 3

    assert scheduler.get_num_new_matched_tokens(request, 8) == (0, False)
    scheduler._cleanup_preempt_cache_request.assert_called_once_with("req-1")


def test_preempt_offload_connector_scheduler_update_state_after_alloc_errors():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._prepare_preempt_load_after_alloc = MagicMock(return_value=False)
    request = SimpleNamespace(request_id="req-1")
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2],)

    scheduler.update_state_after_alloc(request, blocks, 0)
    scheduler._prepare_preempt_load_after_alloc.assert_not_called()

    try:
        scheduler.update_state_after_alloc(request, blocks, 2)
    except RuntimeError as exc:
        assert "Failed to prepare recompute H2D load" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when load mapping fails")

    scheduler._prepare_preempt_load_after_alloc.assert_called_once_with(request, ([1, 2],), 2)


def test_preempt_offload_connector_scheduler_aligns_sliding_window_blocks():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._group_is_sliding_window = [True, False]

    assert scheduler._align_group_block_ids(0, [7, 8], 4) == [0, 0, 7, 8]
    assert scheduler._align_group_block_ids(0, [5, 6, 7, 8, 9], 4) == [
        5,
        6,
        7,
        8,
    ]
    assert scheduler._align_group_block_ids(1, [7, 8], 4) == [7, 8]
    assert scheduler._align_group_block_ids(0, [7, 8], 0) == []


@pytest.mark.parametrize(("capacity", "blocks"), [(512, 4), (None, 12)])
def test_preempt_offload_scheduler_sizes_tensor_free_pipeline_plan(capacity, blocks):
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheStage

    plan = KVCacheConfig(
        num_blocks=8,
        kv_cache_groups=[],
        kv_cache_tensors=[],
        pipeline_stages=(
            KVCacheStage(bytes_per_block=64, layers=frozenset({"first"})),
            KVCacheStage(bytes_per_block=128, layers=frozenset({"last"})),
        ),
    )
    cpu = PreemptOffloadScheduler._derive_cpu_config(plan, capacity, offload_host_memory_ratio=1.5)
    assert cpu.num_blocks == blocks
    assert cpu.kv_cache_tensors == []
    assert plan.num_blocks == 8


def test_preempt_offload_connector_cpu_config_uses_single_layer_tensor_layout():
    gpu_tensor = SimpleNamespace(
        size=1024,
        layers=["layer.0"],
        layer_stride=0,
        offset=32,
        block_stride=64,
    )
    gpu_config = SimpleNamespace(
        num_blocks=8,
        kv_cache_tensors=[gpu_tensor],
        max_stage_bytes_per_block=128,
        kv_cache_groups=["group"],
    )

    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager.get_kv_cache_tensor_layers",
            return_value=["layer.0"],
        ),
        patch(
            "vllm.v1.kv_cache_interface.KVCacheTensor",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
        patch(
            "vllm.v1.kv_cache_interface.KVCacheConfig",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
    ):
        cpu_config = PreemptOffloadScheduler._derive_cpu_config(
            gpu_config,
            cpu_capacity_bytes=512,
        )

    assert cpu_config.num_blocks == 4
    assert cpu_config.kv_cache_groups == ["group"]
    assert vars(cpu_config.kv_cache_tensors[0]) == {
        "size": 512,
        "layers": ["layer.0"],
        "layer_stride": 0,
        "offset": 32,
        "block_stride": 64,
    }


def test_preempt_offload_connector_cpu_config_preserves_layer_stride():
    gpu_tensor = SimpleNamespace(
        size=1024,
        layers=["layer.0"],
        layer_stride=512,
        block_stride=64,
        offset=32,
    )
    gpu_config = SimpleNamespace(
        num_blocks=8,
        kv_cache_tensors=[gpu_tensor],
        max_stage_bytes_per_block=128,
        kv_cache_groups=["group"],
    )

    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager.get_kv_cache_tensor_layers",
            return_value=["layer.0"],
        ),
        patch(
            "vllm.v1.kv_cache_interface.KVCacheTensor",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
        patch(
            "vllm.v1.kv_cache_interface.KVCacheConfig",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
    ):
        cpu_config = PreemptOffloadScheduler._derive_cpu_config(
            gpu_config,
            cpu_capacity_bytes=512,
        )

    assert cpu_config.num_blocks == 4
    assert vars(cpu_config.kv_cache_tensors[0]) == {
        "size": 512,
        "layers": ["layer.0"],
        "layer_stride": 512,
        "block_stride": 64,
        "offset": 32,
    }


def test_preempt_offload_connector_cpu_config_uses_host_memory_ratio():
    gpu_tensor = SimpleNamespace(
        size=1024,
        layers=["layer.0"],
        layer_stride=512,
        block_stride=64,
        offset=0,
    )
    gpu_config = SimpleNamespace(
        num_blocks=8,
        kv_cache_tensors=[gpu_tensor],
        max_stage_bytes_per_block=128,
        kv_cache_groups=["group"],
    )

    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.manager.get_kv_cache_tensor_layers",
            return_value=["layer.0"],
        ),
        patch(
            "vllm.v1.kv_cache_interface.KVCacheTensor",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
        patch(
            "vllm.v1.kv_cache_interface.KVCacheConfig",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
        ),
    ):
        cpu_config = PreemptOffloadScheduler._derive_cpu_config(
            gpu_config,
            cpu_capacity_bytes=None,
            offload_host_memory_ratio=1.5,
        )

    assert cpu_config.num_blocks == 12
    assert cpu_config.kv_cache_tensors[0].size == 1536


def test_preempt_offload_shares_only_full_hashed_blocks():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._group_is_sliding_window = [False]
    scheduler._group_is_mamba = [False]
    scheduler.cpu_kv_cache_config = SimpleNamespace(kv_cache_groups=[_make_group()])
    scheduler.enable_offload_prefix_caching = True
    scheduler._pending_hash_blocks = {}
    scheduler._preempted_req_states = {}
    manager = _make_kv_cache_manager()
    manager.get_block_hash_info.side_effect = {
        20: SimpleNamespace(block_hash=b"shared", num_tokens=32),
        21: SimpleNamespace(block_hash=None, num_tokens=None),
        23: SimpleNamespace(block_hash=b"shared", num_tokens=32),
    }.__getitem__
    scheduler.bind_kv_cache_manager(manager)
    scheduler.cpu_block_pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    scheduler._store_event_counter = 0
    scheduler._preempt_store_event_to_blocks = {}
    scheduler._preempt_store_event_to_reqs = {}
    scheduler._preempt_load_event_to_reqs = {}

    # Skip the null slot and keep both the unhashed block and partial tail private.
    assert scheduler._create_preempt_state("first", ([0, 20, 21, 22],), 49)
    first = scheduler._preempted_req_states["first"]
    assert first.cpu_block_ids == ([0, 1, 2, 3],)
    assert first.store_transfer_meta == TransferMeta([20, 21, 22], [1, 2, 3])
    blocks = scheduler.cpu_block_pool.blocks
    assert blocks[1].block_hash == b"shared"
    assert blocks[1].block_hash_num_tokens == 32
    assert blocks[2].block_hash is None and blocks[3].block_hash is None

    # The pool is full. A second request can still wait for the pending write.
    assert scheduler._create_preempt_state("second", ([0, 23],), 32)
    second = scheduler._preempted_req_states["second"]
    assert second.cpu_block_ids == ([0, 1],)
    assert second.store_transfer_meta == TransferMeta([], [])
    assert not second.ready
    assert blocks[1].ref_cnt == 2
    assert manager.get_block_hash_info.call_args_list == [call(20), call(21), call(23)]

    meta = scheduler.build_connector_meta(SimpleNamespace(preempted_req_ids={"first", "second"}))
    assert meta.preempt_store_gpu_blocks == [20, 21, 22]
    scheduler._process_preempt_store_event(meta.preempt_store_event)
    assert first.ready and second.ready
    assert scheduler._create_preempt_state("cached", ([0, 23],), 32)
    cached = scheduler._preempted_req_states["cached"]
    assert cached.ready and cached.cpu_block_ids == ([0, 1],)
    assert cached.store_transfer_meta == TransferMeta([], [])


def test_preempt_offload_mamba_keeps_only_private_tail_blocks():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.num_spec_tokens = 2
    scheduler._group_is_mamba = [True]
    scheduler.cpu_kv_cache_config = SimpleNamespace(kv_cache_groups=[_make_group(manager_config=MambaManager.config())])
    scheduler.enable_offload_prefix_caching = True
    scheduler._preempted_req_states = {}
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler.cpu_block_pool = MagicMock()
    scheduler.cpu_block_pool.get_num_free_blocks.return_value = 2
    scheduler.cpu_block_pool.get_new_blocks.return_value = [KVCacheBlock(block_id=i) for i in (101, 102)]

    assert scheduler._create_preempt_state("mamba", ([19, 20, 0, 22],), 64)
    state = scheduler._preempted_req_states["mamba"]
    assert state.cpu_block_ids == ([101, 0, 102],)
    assert state.store_transfer_meta == TransferMeta([20, 22], [101, 102])
    scheduler.cpu_block_pool.get_new_blocks.assert_called_once_with(2)
    scheduler._kv_cache_manager.get_block_hash_info.assert_not_called()


@pytest.mark.parametrize("missing_api", [None, "get_block_hash_info", "touch_block_ids", "free_block_ids"])
def test_preempt_offload_bound_manager_preserves_hash_and_refcount(monkeypatch, missing_api):
    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=16)
    block = pool.get_new_blocks(1)[0]
    block.set_block_hash(BlockHashWithGroupId(b"shared"), 32)
    manager = KVCacheManager.__new__(KVCacheManager)
    manager.block_pool = pool
    if missing_api is not None:
        monkeypatch.setattr(manager, missing_api, None, raising=False)
    connector = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    connector.scheduler_manager = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    connector.bind_kv_cache_manager(manager)

    bound = connector.scheduler_manager._kv_cache_manager
    has_public_api = all(
        callable(getattr(KVCacheManager, name, None))
        for name in ("get_block_hash_info", "touch_block_ids", "free_block_ids")
    )
    if missing_api is None and has_public_api:
        assert bound is manager
    else:
        assert isinstance(bound, preempt_manager._LegacyBlockAccess)

    info = bound.get_block_hash_info(block.block_id)
    assert info.block_hash == block.block_hash
    assert info.num_tokens == 32
    bound.touch_block_ids([block.block_id])
    assert block.ref_cnt == 2
    bound.free_block_ids([block.block_id])
    assert block.ref_cnt == 1


def test_preempt_offload_connector_scheduler_d2h_keeps_sliding_window_offsets():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._group_is_sliding_window = [True]
    scheduler._group_is_mamba = [False]
    scheduler.cpu_kv_cache_config = SimpleNamespace(
        kv_cache_groups=[_make_group(manager_config=SlidingWindowManager.config(sliding_window=32))]
    )
    scheduler.enable_offload_prefix_caching = False
    scheduler._pending_hash_blocks = {}
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    cpu_blocks = [
        SimpleNamespace(block_id=101, _block_hash=None),
        SimpleNamespace(block_id=102, _block_hash=None),
    ]
    scheduler.cpu_block_pool = SimpleNamespace(
        get_num_free_blocks=MagicMock(return_value=8),
        get_new_blocks=MagicMock(return_value=cpu_blocks),
        cached_block_hash_to_block=SimpleNamespace(get_one_block=MagicMock(return_value=None)),
    )
    scheduler._preempted_req_states = {}

    assert scheduler._create_preempt_state("req-1", ([20, 21],), 64) is True

    state = scheduler._preempted_req_states["req-1"]
    scheduler._kv_cache_manager.get_block_hash_info.assert_not_called()
    assert state.cpu_block_ids == ([0, 0, 101, 102],)
    assert state.store_transfer_meta == TransferMeta([20, 21], [101, 102])
    assert state.ready is False


def test_preempt_offload_connector_scheduler_h2d_skips_sliding_window_null_blocks():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._group_is_sliding_window = [True]
    scheduler._group_is_mamba = [False]
    scheduler.cpu_kv_cache_config = SimpleNamespace(
        kv_cache_groups=[_make_group(manager_config=SlidingWindowManager.config(sliding_window=32))]
    )
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler._preempted_req_states = {
        "req-1": PreemptedRequestState(
            req_id="req-1",
            cpu_block_ids=([0, 0, 4, 5],),
            num_computed_tokens=64,
            store_transfer_meta=TransferMeta([20, 21], [4, 5]),
            load_start_tokens=0,
            ready=True,
        )
    }

    prepared = scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1"),
        ([30, 31],),
        num_external_tokens=64,
    )

    assert prepared is True
    state = scheduler._preempted_req_states["req-1"]
    assert state.load_transfer_meta == TransferMeta([30, 31], [4, 5])
    scheduler._kv_cache_manager.touch_block_ids.assert_called_once_with([30, 31])


def test_preempt_offload_connector_scheduler_h2d_clips_mtp_tail_blocks():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._group_is_sliding_window = [False]
    scheduler._group_is_mamba = [False]
    scheduler.cpu_kv_cache_config = SimpleNamespace(kv_cache_groups=[_make_group()])
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler._preempted_req_states = {
        "req-1": PreemptedRequestState(
            req_id="req-1",
            cpu_block_ids=([1, 2, 3, 4],),
            num_computed_tokens=64,
            store_transfer_meta=TransferMeta([20, 21, 22, 23], [1, 2, 3, 4]),
            load_start_tokens=0,
            ready=True,
        )
    }

    prepared = scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1"),
        ([10, 11, 12],),
        num_external_tokens=64,
    )

    assert prepared is True
    state = scheduler._preempted_req_states["req-1"]
    assert state.load_transfer_meta == TransferMeta([10, 11, 12], [1, 2, 3])


def _make_ready_mamba_scheduler() -> PreemptOffloadScheduler:
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler.num_spec_tokens = 3
    scheduler._group_is_mamba = [True]
    scheduler._group_has_mamba_conv = [True]
    scheduler._preempted_req_states = {
        "req-1": PreemptedRequestState(
            req_id="req-1",
            cpu_block_ids=([101, 102, 103, 104],),
            num_computed_tokens=20,
            store_transfer_meta=TransferMeta(
                [201, 202, 203, 204],
                [101, 102, 103, 104],
            ),
            load_start_tokens=0,
            ready=True,
        )
    }
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler.cpu_kv_cache_config = SimpleNamespace(kv_cache_groups=[_make_group(manager_config=MambaManager.config())])
    return scheduler


def test_preempt_offload_connector_scheduler_classifies_mamba_conv_groups():
    linear_spec = MambaSpec(
        block_size=16,
        shapes=((8, 128, 128),),
        dtypes=(torch.float32,),
        mamba_type=MambaAttentionBackendEnum.LINEAR,
    )
    gdn_spec = MambaSpec(
        block_size=16,
        shapes=((6, 128), (8, 128, 128)),
        dtypes=(torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            _make_group(),
            _make_group(manager_config=SlidingWindowManager.config(sliding_window=64)),
            _make_group(manager_config=CircularBufferManager.config()),
            _make_group(linear_spec, manager_config=MambaManager.config()),
            _make_group(gdn_spec, manager_config=MambaManager.config()),
        ]
    )

    assert PreemptOffloadScheduler._get_group_is_sliding_window(kv_cache_config) == [False, True, False, False, False]
    assert PreemptOffloadScheduler._get_group_is_mamba(kv_cache_config) == [False, False, False, True, True]
    assert PreemptOffloadScheduler._get_group_has_mamba_conv(kv_cache_config) == [False, False, False, False, True]


def test_preempt_offload_connector_scheduler_h2d_mamba_align_target():
    scheduler = _make_ready_mamba_scheduler()

    prepared = scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1", num_tokens=20),
        ([0, 0, 0, 50, 51, 52, 53],),
        num_external_tokens=20,
    )

    assert prepared is True
    state = scheduler._preempted_req_states["req-1"]
    assert state.load_transfer_meta == TransferMeta([50], [103])
    assert state.load_mamba_conv_meta == [
        MambaConvLoadMeta(
            gpu_block_id=50,
            cpu_block_id=101,
            source_offset=2,
        )
    ]
    scheduler._kv_cache_manager.touch_block_ids.assert_called_once_with([50])


def test_preempt_offload_connector_scheduler_h2d_mamba_none_target():
    scheduler = _make_ready_mamba_scheduler()

    prepared = scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1", num_tokens=20),
        ([50, 51, 52, 53],),
        num_external_tokens=20,
    )

    assert prepared is True
    state = scheduler._preempted_req_states["req-1"]
    assert state.load_transfer_meta == TransferMeta([50], [103])
    assert state.load_mamba_conv_meta == [
        MambaConvLoadMeta(
            gpu_block_id=50,
            cpu_block_id=101,
            source_offset=2,
        )
    ]


def test_preempt_offload_connector_scheduler_h2d_linear_mamba_skips_conv_load():
    scheduler = _make_ready_mamba_scheduler()
    scheduler._group_has_mamba_conv = [False]

    prepared = scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1", num_tokens=20),
        ([50, 51, 52, 53],),
        num_external_tokens=20,
    )

    assert prepared is True
    state = scheduler._preempted_req_states["req-1"]
    assert state.load_transfer_meta == TransferMeta([50], [103])
    assert state.load_mamba_conv_meta == []


def test_preempt_offload_connector_scheduler_h2d_mamba_conv_uses_residual_offset_after_boundary():
    scheduler = _make_ready_mamba_scheduler()
    scheduler._preempted_req_states["req-1"].num_computed_tokens = 17

    prepared = scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req-1", num_tokens=18),
        ([50, 51, 52, 53],),
        num_external_tokens=17,
    )

    assert prepared is True
    state = scheduler._preempted_req_states["req-1"]
    assert state.load_transfer_meta == TransferMeta([50], [104])
    assert state.load_mamba_conv_meta == [
        MambaConvLoadMeta(
            gpu_block_id=50,
            cpu_block_id=101,
            source_offset=1,
        )
    ]


def test_preempt_offload_connector_scheduler_h2d_rejects_invalid_mamba_mapping():
    invalid_cases = [
        (10, [0, 0, 0, 50, 51, 52, 53]),
        (20, [50, 51, 52]),
        (20, [0, 0, 0, 0, 51, 52, 53]),
    ]
    for num_tokens, gpu_block_ids in invalid_cases:
        scheduler = _make_ready_mamba_scheduler()
        try:
            scheduler._prepare_preempt_load_after_alloc(
                SimpleNamespace(request_id="req-1", num_tokens=num_tokens),
                (gpu_block_ids,),
                num_external_tokens=20,
            )
        except RuntimeError as exc:
            assert "Invalid recompute H2D Mamba block mapping" in str(exc)
        else:
            raise AssertionError("Expected invalid Mamba block mapping")


def test_preempt_offload_connector_scheduler_build_connector_meta_assigns_events():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._store_event_counter = 4
    scheduler._load_event_counter = 7
    scheduler._preempt_store_event_to_blocks = {}
    scheduler._preempt_store_event_to_reqs = {}
    scheduler._preempt_load_event_to_reqs = {}
    scheduler._pending_hash_blocks = {"hash": MagicMock()}
    scheduler._preempted_req_states = {
        "store-req": PreemptedRequestState(
            req_id="store-req",
            cpu_block_ids=([2],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([10], [2]),
            ready=False,
        ),
        "load-req": PreemptedRequestState(
            req_id="load-req",
            cpu_block_ids=([3],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([], []),
            load_transfer_meta=TransferMeta([11], [3]),
            load_mamba_conv_meta=[
                MambaConvLoadMeta(
                    gpu_block_id=11,
                    cpu_block_id=2,
                    source_offset=1,
                )
            ],
            ready=True,
        ),
    }
    scheduler_output = SimpleNamespace(preempted_req_ids={"store-req"})

    metadata = scheduler.build_connector_meta(scheduler_output)

    assert metadata.need_flush is True
    assert metadata.preempt_store_event == 4
    assert metadata.preempt_store_gpu_blocks == [10]
    assert metadata.preempt_store_cpu_blocks == [2]
    assert metadata.preempt_load_event == 7
    assert metadata.preempt_load_gpu_blocks == [11]
    assert metadata.preempt_load_cpu_blocks == [3]
    assert metadata.preempt_load_mamba_conv == [
        MambaConvLoadMeta(
            gpu_block_id=11,
            cpu_block_id=2,
            source_offset=1,
        )
    ]
    assert metadata.preempt_load_event_to_reqs == {7: ["load-req"]}
    assert scheduler._preempted_req_states["store-req"].store_event == 4
    assert scheduler._preempted_req_states["load-req"].load_event == 7
    assert scheduler._pending_hash_blocks == {}


def test_preempt_offload_connector_scheduler_update_connector_output_marks_store_ready():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._expected_worker_count = 2
    scheduler._store_event_pending_counts = {}
    scheduler._preempted_req_states = {}
    scheduler._process_preempt_store_event = MagicMock()
    output = KVConnectorOutput(
        finished_recving=set(),
        kv_connector_worker_meta=PreemptOffloadWorkerMetadata(completed_store_events={5: 1}),
    )

    scheduler.update_connector_output(output)

    assert scheduler._store_event_pending_counts == {5: 1}
    scheduler._process_preempt_store_event.assert_not_called()

    scheduler.update_connector_output(output)

    assert scheduler._store_event_pending_counts == {}
    scheduler._process_preempt_store_event.assert_called_once_with(5)


def test_preempt_offload_connector_scheduler_request_finished_ready_and_pending():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._preempted_req_states = {
        "ready": PreemptedRequestState(
            req_id="ready",
            cpu_block_ids=([1],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([11], [1]),
            ready=True,
        ),
        "pending": PreemptedRequestState(
            req_id="pending",
            cpu_block_ids=([2],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([12], [2]),
            ready=False,
        ),
        "loading": PreemptedRequestState(
            req_id="loading",
            cpu_block_ids=([3],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([13], [3]),
            load_event=5,
            ready=True,
        ),
    }
    scheduler._cleanup_preempt_cache_request = MagicMock()

    assert scheduler.request_finished(SimpleNamespace(request_id="ready"), []) == (
        False,
        None,
    )
    assert scheduler.request_finished(SimpleNamespace(request_id="pending"), []) == (False, None)
    assert scheduler.request_finished(SimpleNamespace(request_id="loading"), []) == (False, None)

    scheduler._cleanup_preempt_cache_request.assert_called_once_with("ready")
    assert scheduler._preempted_req_states["pending"].finished is True
    assert scheduler._preempted_req_states["loading"].finished is False


def test_preempt_offload_connector_scheduler_process_store_event_finishes_pending_req():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    cpu_block = MagicMock()
    cpu_block.block_hash = None
    scheduler.cpu_block_pool = SimpleNamespace(blocks={4: cpu_block})
    scheduler._preempt_store_event_to_blocks = {7: TransferMeta([1], [4])}
    scheduler._preempt_store_event_to_reqs = {7: ["req-1"]}
    scheduler._preempted_req_states = {
        "req-1": PreemptedRequestState(
            req_id="req-1",
            cpu_block_ids=([4],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([1], [4]),
            ready=False,
            finished=True,
        )
    }
    scheduler._cleanup_preempt_cache_request = MagicMock()

    scheduler._process_preempt_store_event(7)

    assert scheduler._preempted_req_states["req-1"].ready is True
    scheduler._cleanup_preempt_cache_request.assert_called_once_with("req-1")
    assert scheduler._preempt_store_event_to_blocks == {}
    assert scheduler._preempt_store_event_to_reqs == {}


def test_preempt_offload_connector_scheduler_pending_and_reset_cache_paths():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._store_event_pending_counts = {}
    scheduler._preempt_store_event_to_blocks = {}
    scheduler._preempted_req_states = {}

    assert scheduler.has_pending_transfers() is False

    scheduler._preempted_req_states["not-ready"] = PreemptedRequestState(
        req_id="not-ready",
        cpu_block_ids=([1],),
        num_computed_tokens=8,
        store_transfer_meta=TransferMeta([11], [1]),
        ready=False,
    )
    assert scheduler.has_pending_transfers() is True

    scheduler._preempted_req_states.clear()
    scheduler._preempt_store_event_to_reqs = {"unused": []}
    scheduler._preempt_load_event_to_reqs = {1: ["req-1"]}
    scheduler._pending_hash_blocks = {"hash": MagicMock()}
    scheduler.cpu_block_pool = MagicMock()
    scheduler.cpu_block_pool.reset_prefix_cache.return_value = True
    scheduler._cleanup_preempt_cache_request = MagicMock()

    assert scheduler.reset_cache() is True
    scheduler.cpu_block_pool.reset_prefix_cache.assert_called_once_with()
    assert scheduler._preempt_store_event_to_reqs == {}
    assert scheduler._preempt_load_event_to_reqs == {}
    assert scheduler._pending_hash_blocks == {}


def test_preempt_offload_connector_scheduler_cleanup_preempt_load_request():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._preempt_load_event_to_reqs = {2: ["req-1"]}
    scheduler._preempted_req_states = {
        "req-1": PreemptedRequestState(
            req_id="req-1",
            cpu_block_ids=([4],),
            num_computed_tokens=8,
            store_transfer_meta=TransferMeta([1], [4]),
            load_event=2,
            load_transfer_meta=TransferMeta([10, 11], [4, 5]),
            ready=True,
        )
    }
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler._cleanup_preempt_cache_request = MagicMock()

    scheduler._cleanup_preempt_load_request("req-1")

    assert scheduler._preempt_load_event_to_reqs == {}
    scheduler._kv_cache_manager.free_block_ids.assert_called_once_with([10, 11])
    scheduler._cleanup_preempt_cache_request.assert_called_once_with("req-1")


def test_preempt_offload_connector_scheduler_cleanup_skips_null_cpu_blocks():
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler._preempted_req_states = {
        "req-1": PreemptedRequestState(
            req_id="req-1",
            cpu_block_ids=([0, 4], [0]),
            num_computed_tokens=32,
            store_transfer_meta=TransferMeta([10], [4]),
            ready=True,
        )
    }
    scheduler.cpu_block_pool = SimpleNamespace(blocks={4: "cpu4"}, free_blocks=MagicMock())

    scheduler._cleanup_preempt_cache_request("req-1")

    freed = list(scheduler.cpu_block_pool.free_blocks.call_args.args[0])
    assert freed == ["cpu4"]


def test_preempt_offload_connector_worker_metadata_and_empty_transfers():
    worker = PreemptOffloadWorker.__new__(PreemptOffloadWorker)
    worker._connector_metadata = None
    worker._pending_load_event_indices = set()
    worker._submitted_load_event_indices = set()
    worker._submitted_store_event_indices = {1}
    worker._completed_store_events = {}
    worker._load_events = []
    worker._load_hwm = -1
    worker.load_stream = None
    worker._load_stream_waited = False

    metadata = PreemptOffloadMetadata(
        preempt_store_event=1,
        preempt_load_event=2,
        preempt_load_event_to_reqs={2: ["req-1"]},
    )
    worker.bind_connector_metadata(metadata)
    assert worker._connector_metadata is metadata
    assert worker._pending_load_event_indices == {2}

    worker._submit_transfer([], [], 1, is_store=True)
    assert worker.build_connector_worker_meta().completed_store_events == {1: 1}
    assert worker.build_connector_worker_meta() is None

    worker._submit_transfer([], [], 2, is_store=False)
    assert worker.get_finished(set()) == (None, {"req-1"})
    assert worker.get_finished(set()) == (None, None)

    worker.clear_connector_metadata()
    assert worker._connector_metadata is None
    assert worker._submitted_store_event_indices == set()


def test_preempt_offload_connector_worker_preempt_and_load_entrypoints():
    worker = PreemptOffloadWorker.__new__(PreemptOffloadWorker)
    worker._submit_transfer = MagicMock()
    worker._flush_and_sync_all = MagicMock()
    worker._connector_metadata = None
    worker._submitted_store_event_indices = set()
    metadata = PreemptOffloadMetadata(
        need_flush=True,
        preempt_store_event=3,
        preempt_store_gpu_blocks=[1],
        preempt_store_cpu_blocks=[2],
        preempt_load_event=4,
        preempt_load_gpu_blocks=[5],
        preempt_load_cpu_blocks=[6],
    )

    worker.handle_preemptions(metadata)
    worker.handle_preemptions(metadata)

    assert worker._flush_and_sync_all.call_count == 2
    worker._submit_transfer.assert_called_once_with(
        [1],
        [2],
        3,
        is_store=True,
        sync=True,
    )
    assert worker._submitted_store_event_indices == {3}

    worker._submit_transfer.reset_mock()
    worker.start_load_kv()
    worker._submit_transfer.assert_not_called()

    worker._connector_metadata = metadata
    worker.start_load_kv()
    worker._submit_transfer.assert_called_once_with(
        [6],
        [5],
        4,
        is_store=False,
        sync=True,
        mamba_conv_loads=[],
    )


@pytest.mark.parametrize("accept_offset", [0, 1, 2, 3])
def test_preempt_offload_connector_worker_restores_only_conv_history(accept_offset):
    worker = PreemptOffloadWorker.__new__(PreemptOffloadWorker)
    conv_cpu = torch.arange(5 * 12).view(5, 12)
    conv_gpu = torch.full((6, 12), -1)
    ssm_cpu = torch.arange(5 * 8).view(5, 8)
    ssm_gpu = torch.full((6, 8), -7)
    worker.cpu_kv_caches = {"conv": conv_cpu, "ssm": ssm_cpu}
    worker.gpu_kv_caches = {"conv": conv_gpu, "ssm": ssm_gpu}
    worker.mamba_conv_cache_bindings = {"conv": MambaConvCacheBinding((6, 2), torch.int64)}
    worker.num_spec_tokens = 3

    worker._copy_mamba_conv_loads(
        [
            MambaConvLoadMeta(
                gpu_block_id=4,
                cpu_block_id=1,
                source_offset=accept_offset,
            )
        ]
    )

    restored_conv = conv_gpu[4].view(6, 2)
    source_conv = conv_cpu[1].view(6, 2)
    torch.testing.assert_close(
        restored_conv[:3],
        source_conv[accept_offset : accept_offset + 3],
    )
    assert torch.all(restored_conv[3:] == -1)
    assert torch.all(ssm_gpu == -7)


def test_preempt_offload_connector_worker_classifies_mamba_state_roles():
    spec = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    assert PreemptOffloadWorker._is_conv_state(spec, 0) is True
    assert PreemptOffloadWorker._is_conv_state(spec, 1) is False
    linear_spec = SimpleNamespace(mamba_type=MambaAttentionBackendEnum.LINEAR)
    assert PreemptOffloadWorker._is_conv_state(linear_spec, 0) is False


def test_preempt_offload_connector_worker_wait_for_layer_load_once():
    worker = PreemptOffloadWorker.__new__(PreemptOffloadWorker)
    stream = MagicMock()
    current_stream = MagicMock()
    worker.load_stream = stream
    worker._connector_metadata = PreemptOffloadMetadata(preempt_load_event=1)
    worker._load_stream_waited = False

    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker.torch.npu.current_stream",
        return_value=current_stream,
    ):
        worker.wait_for_layer_load()
        worker.wait_for_layer_load()

    current_stream.wait_stream.assert_called_once_with(stream)
    assert worker._load_stream_waited is True


def test_recompute_scheduler_remote_kv_restore_keeps_exact_token_position():
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.connector = MagicMock()
    scheduler.failed_recving_kv_req_ids = set()
    scheduler.finished_recving_kv_req_ids = {"req-1"}
    scheduler.kv_cache_manager = MagicMock()
    # vLLM main tracks prefix-replay bookkeeping on the scheduler.
    scheduler.prefix_replay_tokens = 0
    scheduler.prefix_replay_group_ids = ()

    request = SimpleNamespace(
        request_id="req-1",
        num_computed_tokens=9,
        num_tokens=9,
        num_preemptions=1,
        spec_token_ids=[],
    )

    scheduler._update_waiting_for_remote_kv(request)

    scheduler.kv_cache_manager.cache_blocks.assert_called_once_with(request, 9)
    assert request.num_computed_tokens == 8
    assert request.spec_token_ids == []
    assert scheduler.finished_recving_kv_req_ids == set()


def test_recompute_scheduler_remote_kv_restore_frees_failed_empty_load():
    scheduler = RecomputeScheduler.__new__(RecomputeScheduler)
    scheduler.connector = MagicMock()
    scheduler.failed_recving_kv_req_ids = {"req-1"}
    scheduler.finished_recving_kv_req_ids = {"req-1"}
    scheduler.kv_cache_manager = MagicMock()
    request = SimpleNamespace(
        request_id="req-1",
        num_computed_tokens=0,
    )
    # vLLM main tracks prefix-replay bookkeeping on the scheduler and
    # reads request.num_tokens to decide the full-prompt-hit rewind.
    scheduler.prefix_replay_tokens = 0
    request.num_tokens = 8

    scheduler._update_waiting_for_remote_kv(request)

    scheduler.kv_cache_manager.free.assert_called_once_with(request)
    scheduler.kv_cache_manager.cache_blocks.assert_not_called()
    assert scheduler.failed_recving_kv_req_ids == set()
    assert scheduler.finished_recving_kv_req_ids == set()


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("large_scale", [1, 2])
def test_worker_registers_largest_same_pointer_view(reverse, large_scale):
    backing = torch.arange(48).to(torch.uint8)
    small = backing.as_strided((3, 4), (16, 1))
    large = backing.view(3 * large_scale, 16 // large_scale)
    caches = {"small": small, "large": large}
    if reverse:
        caches = dict(reversed(list(caches.items())))
    caches["alias"] = small
    first_name = next(iter(caches))
    config = SimpleNamespace(
        num_blocks=3,
        kv_cache_tensors=[SimpleNamespace(size=48, layers=list(caches))],
        kv_cache_groups=[_make_group(layer_names=list(caches))],
    )
    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), config, None)
    zeros = torch.zeros

    def unpinned_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return zeros(*args, **kwargs)

    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=None),
        patch(f"{module}.torch.zeros", side_effect=unpinned_zeros),
        patch(f"{module}.torch.npu.Stream"),
    ):
        worker.register_kv_caches(caches)
        assert worker.gpu_kv_caches is not None
        assert worker.cpu_kv_caches is not None
    assert list(worker.gpu_kv_caches) == [first_name]
    assert worker.gpu_kv_caches[first_name].shape == large.shape
    assert worker.gpu_kv_caches[first_name].stride() == large.stride()
    assert worker.block_size_scale[first_name] == large_scale
    assert worker.cpu_kv_caches[first_name].shape == large.shape
    assert worker.cpu_kv_caches[first_name].numel() == 48


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("attention_scale", [1, 9])
@pytest.mark.parametrize("alias", [False, True])
def test_worker_keeps_mamba_views_separate_from_attention(reverse, attention_scale, alias):
    n, page = 3, 144
    backing = torch.arange(n * page).to(torch.uint8)
    k = backing.as_strided((n * attention_scale, 8), (page // attention_scale, 1))
    v = backing.as_strided((n * attention_scale, 8), (page // attention_scale, 1), 8)
    conv = backing.view(torch.int32).as_strided((n, 6, 4), (36, 4, 1))
    ssm = backing.view(torch.int32).as_strided((n, 3, 4), (36, 4, 1), 24)
    caches: dict[str, torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]] = {
        "attn": (k, v),
        "mamba": (conv, ssm),
    }
    if alias:
        caches["mamba_alias"] = (conv.as_strided(conv.shape, conv.stride()), ssm.as_strided(ssm.shape, ssm.stride()))
    if reverse:
        caches = dict(reversed(list(caches.items())))
    mamba_names = [name for name in caches if name.startswith("mamba")]
    first_mamba = mamba_names[0]
    # Empty RoPE caches must not enter pointer deduplication.
    caches["empty_rope"] = torch.empty(n, 0)
    spec = MambaSpec(
        block_size=16,
        shapes=((6, 4), (3, 4)),
        dtypes=(torch.int32, torch.int32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    config = SimpleNamespace(
        num_blocks=n,
        kv_cache_tensors=[SimpleNamespace(size=n * page, layers=list(caches))],
        kv_cache_groups=[_make_group(spec, manager_config=MambaManager.config(), layer_names=mamba_names)],
    )
    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), config, None)
    zeros = torch.zeros

    def unpinned_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return zeros(*args, **kwargs)

    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=None),
        patch(f"{module}.torch.zeros", side_effect=unpinned_zeros),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.torch.npu.synchronize"),
        patch(f"{module}.torch.npu.stream", side_effect=lambda stream: nullcontext()),
        patch(f"{module}.torch.npu.Event"),
    ):
        worker.register_kv_caches(caches)
        assert worker.gpu_kv_caches is not None
        assert worker.cpu_kv_caches is not None
        assert set(worker.gpu_kv_caches) == {"attn.0", "attn.1", f"{first_mamba}.0", f"{first_mamba}.1"}
        assert len({t.data_ptr() for t in worker.cpu_kv_caches.values()}) == 4
        assert worker.block_size_scale["attn.0"] == attention_scale
        assert worker.block_size_scale[f"{first_mamba}.0"] == 1
        assert list(worker.mamba_conv_cache_bindings) == [f"{first_mamba}.0"]
        before = backing.clone()
        worker._submit_transfer([2], [1], 10, is_store=True, sync=True)
        backing[:page].zero_()
        worker._submit_transfer([1], [0], 11, is_store=False, sync=True)
        torch.testing.assert_close(backing[:page], before[2 * page :])
        worker.num_spec_tokens = 3
        ssm_before = ssm[0].clone()
        worker._copy_mamba_conv_loads([MambaConvLoadMeta(0, 1, 2)])
        torch.testing.assert_close(conv[0, :3], conv[2, 2:5])
        torch.testing.assert_close(ssm[0], ssm_before)


@pytest.mark.parametrize("manager_cls", [CircularBufferManager, AscendCircularBufferManager])
@pytest.mark.parametrize("load_start", [0, 48])
def test_preempt_offload_ring_uses_single_private_block(manager_cls, load_start):
    spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
    config = SimpleNamespace(
        kv_cache_groups=[_make_group(spec, manager_config=manager_cls.config(), layer_names=["ring"])]
    )
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = 1
    scheduler.cpu_kv_cache_config = config
    scheduler._group_is_sliding_window = scheduler._get_group_is_sliding_window(config)
    scheduler._group_is_mamba = scheduler._get_group_is_mamba(config)
    assert scheduler._group_is_sliding_window == [False]
    assert scheduler._group_is_mamba == [False]
    scheduler.enable_offload_prefix_caching = True
    scheduler._pending_hash_blocks = {}
    scheduler._preempted_req_states = {}
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler.cpu_block_pool = SimpleNamespace(
        get_num_free_blocks=MagicMock(return_value=8),
        get_new_blocks=MagicMock(return_value=[SimpleNamespace(block_id=101, _block_hash=None)]),
        cached_block_hash_to_block=SimpleNamespace(get_one_block=MagicMock()),
    )
    assert scheduler._create_preempt_state("req", ([20],), 64)
    state = scheduler._preempted_req_states["req"]
    assert state.cpu_block_ids == ([101],)
    assert state.store_transfer_meta == TransferMeta([20], [101])
    scheduler.cpu_block_pool.get_new_blocks.assert_called_once_with(1)
    scheduler._kv_cache_manager.get_block_hash_info.assert_not_called()
    scheduler.cpu_block_pool.cached_block_hash_to_block.get_one_block.assert_not_called()
    state.ready = True
    state.load_start_tokens = load_start
    assert scheduler._prepare_preempt_load_after_alloc(
        SimpleNamespace(request_id="req"),
        ([30],),
        num_external_tokens=64 - load_start,
    )
    assert state.load_transfer_meta == TransferMeta([30], [101])
    scheduler._kv_cache_manager.touch_block_ids.assert_called_once_with([30])


@pytest.mark.parametrize("difference", [None, "shape", "stride", "dtype", "scale", "pointer", "role"])
def test_worker_only_deduplicates_identical_mamba_state_views(difference):
    backing = torch.arange(96, dtype=torch.int32)
    first = backing.as_strided((3, 3, 4), (24, 4, 1))
    second = first.as_strided(first.shape, first.stride())
    if difference == "shape":
        second = backing.as_strided((3, 2, 6), (24, 6, 1))
    elif difference == "stride":
        second = backing.as_strided(first.shape, (20, 4, 1))
    elif difference == "dtype":
        second = second.view(torch.float32)
    elif difference == "scale":
        second = backing.as_strided((6, 3, 4), (12, 4, 1))
    elif difference == "pointer":
        second = backing.as_strided(first.shape, first.stride(), 1)
    caches = {"first": (first,), "second": (second,)}
    groups = []
    for name, (tensor,) in caches.items():
        mamba_spec = MambaSpec(
            block_size=16,
            shapes=(tuple(tensor.shape[1:]),),
            dtypes=(tensor.dtype,),
            mamba_type=(
                MambaAttentionBackendEnum.SHORT_CONV
                if difference == "role" and name == "first"
                else MambaAttentionBackendEnum.LINEAR
            ),
        )
        groups.append(_make_group(mamba_spec, manager_config=MambaManager.config(), layer_names=[name]))
    config = SimpleNamespace(
        num_blocks=3,
        kv_cache_tensors=[SimpleNamespace(size=backing.numel() * backing.element_size(), layers=list(caches))],
        kv_cache_groups=groups,
    )
    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), config, None)
    zeros = torch.zeros

    def unpinned_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return zeros(*args, **kwargs)

    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=None),
        patch(f"{module}.torch.zeros", side_effect=unpinned_zeros),
        patch(f"{module}.torch.npu.Stream"),
    ):
        worker.register_kv_caches(caches)
        assert worker.gpu_kv_caches is not None
        assert worker.cpu_kv_caches is not None
    expected_names = {"first.0"} if difference is None else {"first.0", "second.0"}
    assert set(worker.gpu_kv_caches) == expected_names
    assert set(worker.cpu_kv_caches) == expected_names
    if difference == "role":
        assert set(worker.mamba_conv_cache_bindings) == {"first.0"}


@pytest.mark.parametrize("dcp_size,sharded,computed_tokens", [(1, True, 385), (16, True, 6145), (16, False, 385)])
def test_preempt_offload_dcp_partial_block_round_trip(dcp_size, sharded, computed_tokens):
    scheduler = PreemptOffloadScheduler.__new__(PreemptOffloadScheduler)
    scheduler.dcp_world_size = dcp_size
    scheduler._group_is_sliding_window = [False]
    scheduler._group_is_mamba = [False]
    scheduler.cpu_kv_cache_config = SimpleNamespace(kv_cache_groups=[_make_group(block_size=384, dcp_sharded=sharded)])
    scheduler.enable_offload_prefix_caching = False
    scheduler._pending_hash_blocks = {}
    scheduler._preempted_req_states = {}
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    scheduler.cpu_block_pool = SimpleNamespace(
        get_num_free_blocks=MagicMock(return_value=8),
        get_new_blocks=MagicMock(
            side_effect=lambda count: [SimpleNamespace(block_id=101 + i, _block_hash=None) for i in range(count)]
        ),
    )
    # Two computed blocks, including a partial last block; the third is speculative.
    assert scheduler._create_preempt_state("dcp", ([20, 21, 22],), computed_tokens)
    state = scheduler._preempted_req_states["dcp"]
    assert state.store_transfer_meta == TransferMeta([20, 21], [101, 102])
    state.ready = True
    state.load_start_tokens = computed_tokens - 1
    assert scheduler._prepare_preempt_load_after_alloc(SimpleNamespace(request_id="dcp"), ([30, 31, 32],), 1)
    assert state.load_transfer_meta == TransferMeta([31], [102])


@pytest.mark.parametrize(
    "pcp,tp,pp,dcp",
    [(1, 16, 1, 16), (2, 8, 1, 16), (4, 4, 1, 16), (2, 8, 1, 2), (2, 8, 1, 1), (2, 8, 2, 16)],
)
@pytest.mark.parametrize("sharded", [False, True])
def test_pcp_offload_local_round_trip_waits_for_all_workers(pcp, tp, pp, dcp, sharded):
    config = make_dyntra_test_config(block_size=384)
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="mp",
    )
    kv_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            _make_group(
                AttentionSpec(
                    block_size=384,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float16,
                    dcp_sharded=sharded,
                ),
                layer_names=["layer"],
            )
        ],
    )
    kv_config.pipeline_stages = (KVCacheStage(bytes_per_block=1536, layers=frozenset({"layer"})),)
    # Keep the real CPU coordinator and block pool; avoid host-capacity probing.
    with (
        patch.object(PreemptOffloadScheduler, "_derive_cpu_config", return_value=kv_config),
        patch.object(
            preempt_manager, "get_kv_cache_coordinator", wraps=preempt_manager.get_kv_cache_coordinator
        ) as coordinator,
    ):
        scheduler = PreemptOffloadScheduler(
            config, kv_config, cpu_capacity_bytes=1, enable_offload_prefix_caching=False
        )
    assert "pcp_world_size" not in coordinator.call_args.kwargs
    assert coordinator.call_args.kwargs["dcp_world_size"] == dcp
    assert scheduler._expected_worker_count == tp * pp * pcp
    scheduler._kv_cache_manager = _make_kv_cache_manager()
    # PCP does not multiply the local block span. Keep two computed blocks,
    # with one token in the second, and leave the speculative third block out.
    computed = 384 * (dcp if sharded else 1) + 1
    assert scheduler._create_preempt_state("pcp", ([20, 21, 22],), computed)
    state = scheduler._preempted_req_states["pcp"]
    assert state.store_transfer_meta.gpu_block_ids == [20, 21]
    assert len(state.store_transfer_meta.cpu_block_ids) == 2
    state.ready = True
    state.load_start_tokens = computed - 1
    assert scheduler._prepare_preempt_load_after_alloc(SimpleNamespace(request_id="pcp"), ([30, 31, 32],), 1)
    assert state.load_transfer_meta == TransferMeta([31], [state.store_transfer_meta.cpu_block_ids[1]])

    scheduler._process_preempt_store_event = MagicMock()
    partial = tp * pp if pcp > 1 else tp * pp - 1
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=PreemptOffloadWorkerMetadata(
                completed_store_events={5: partial},
            )
        )
    )
    scheduler._process_preempt_store_event.assert_not_called()
    assert scheduler._store_event_pending_counts == {5: partial}
    scheduler.update_connector_output(
        KVConnectorOutput(
            kv_connector_worker_meta=PreemptOffloadWorkerMetadata(
                completed_store_events={5: tp * pp * pcp - partial},
            )
        )
    )
    scheduler._process_preempt_store_event.assert_called_once_with(5)
    assert scheduler._store_event_pending_counts == {}


class _FakeAclHostRuntime:
    """In-memory aclrtMallocHost/aclrtFreeHost backed by real aligned ctypes buffers."""

    def __init__(self, fail_at_call: int | None = None):
        self.fail_at_call = fail_at_call
        self.alloc_calls: list[int] = []
        self.free_calls: list[int] = []
        self.free_rc_by_addr: dict[int, int] = {}
        self.raise_on_free: set[int] = set()
        self._buffers: dict[int, ctypes.Array] = {}

    def malloc_host(self, num_bytes: int) -> int:
        call_index = len(self.alloc_calls)
        self.alloc_calls.append(num_bytes)
        if self.fail_at_call is not None and call_index == self.fail_at_call:
            raise RuntimeError(f"injected aclrtMallocHost failure at call {call_index}")
        backing = (ctypes.c_char * (num_bytes + 4096))()
        aligned = (ctypes.addressof(backing) + 4095) & ~4095
        self._buffers[aligned] = backing
        return aligned

    def free_host(self, addr: int) -> int:
        self.free_calls.append(addr)
        if addr in self.raise_on_free:
            raise RuntimeError(f"injected aclrtFreeHost exception for 0x{addr:x}")
        rc = self.free_rc_by_addr.get(addr, 0)
        if rc != 0:
            return rc
        self._buffers.pop(addr, None)
        return 0

    def runtime(self) -> SimpleNamespace:
        return SimpleNamespace(malloc_host=self.malloc_host, free_host=self.free_host)


def _worker_register_config(layers: list[str], num_blocks: int = 3) -> SimpleNamespace:
    size = sum(num_blocks * 16 for _ in layers)
    return SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_tensors=[SimpleNamespace(size=size, layers=layers)],
        kv_cache_groups=[SimpleNamespace(layer_names=layers, kv_cache_spec=SimpleNamespace())],
    )


def test_worker_exact_pinned_host_allocation_and_shutdown_idempotent():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_tensor = torch.arange(48, dtype=torch.uint8).view(3, 16)
    fake = _FakeAclHostRuntime()
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.0"]),
        None,
    )

    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    assert fake.alloc_calls == [48]
    assert fake.free_calls == []
    assert len(worker._host_buffers) == 1
    cpu_tensor = worker.cpu_kv_caches["layer.0"]
    assert cpu_tensor.shape == gpu_tensor.shape
    assert cpu_tensor.dtype == torch.uint8
    assert cpu_tensor.is_contiguous()
    assert torch.all(cpu_tensor == 0)
    cpu_tensor.copy_(gpu_tensor)
    gpu_tensor.zero_()
    gpu_tensor.copy_(cpu_tensor)
    torch.testing.assert_close(gpu_tensor, torch.arange(48, dtype=torch.uint8).view(3, 16))

    with patch(f"{module}.torch.npu.synchronize") as npu_synchronize:
        worker.shutdown()
        worker.shutdown()
    npu_synchronize.assert_called_once_with()
    assert len(fake.free_calls) == 1
    assert worker.cpu_kv_caches is None
    assert worker.gpu_kv_caches is None
    assert worker.load_stream is None
    assert worker.store_stream is None
    assert worker._host_buffers == []

    del worker
    gc.collect()
    assert len(fake.free_calls) == 1


def test_worker_exact_pinned_allocation_partial_failure_rolls_back_and_falls_back():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_a = torch.zeros(3, 16, dtype=torch.uint8)
    gpu_b = torch.zeros(3, 24, dtype=torch.uint8)
    fake = _FakeAclHostRuntime(fail_at_call=1)
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.a", "layer.b"]),
        None,
    )
    real_zeros = torch.zeros
    zeros_calls: list[tuple[tuple[int, ...], bool]] = []
    freed_at_zeros_entry: list[int] = []

    def spy_zeros(shape, *, dtype=None, device=None, pin_memory=False):
        freed_at_zeros_entry.append(len(fake.free_calls))
        zeros_calls.append((tuple(shape), bool(pin_memory)))
        return real_zeros(shape, dtype=dtype, device=device, pin_memory=False)

    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.zeros", side_effect=spy_zeros),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.a": gpu_a, "layer.b": gpu_b})

    assert fake.alloc_calls == [48, 72]
    # The partial buffer is released before the PyTorch fallback allocates.
    assert freed_at_zeros_entry == [1, 1]
    assert len(fake.free_calls) == 1
    assert zeros_calls == [((3, 16), True), ((3, 24), True)]
    assert worker._host_buffers == []
    assert tuple(worker.cpu_kv_caches["layer.a"].shape) == (3, 16)
    assert tuple(worker.cpu_kv_caches["layer.b"].shape) == (3, 24)

    with patch(f"{module}.torch.npu.synchronize"):
        worker.shutdown()
    assert len(fake.free_calls) == 1


def test_worker_exact_pinned_frombuffer_failure_releases_once_and_falls_back():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_tensor = torch.zeros(3, 16, dtype=torch.uint8)
    fake = _FakeAclHostRuntime()
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.0"]),
        None,
    )
    real_zeros = torch.zeros

    def unpinned_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_zeros(*args, **kwargs)

    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.frombuffer", side_effect=RuntimeError("frombuffer failed")),
        patch(f"{module}.torch.zeros", side_effect=unpinned_zeros),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    assert fake.alloc_calls == [48]
    assert len(fake.free_calls) == 1
    assert worker._host_buffers == []
    assert tuple(worker.cpu_kv_caches["layer.0"].shape) == (3, 16)
    del worker
    gc.collect()
    assert len(fake.free_calls) == 1


def test_worker_exact_pinned_runtime_unavailable_falls_back_to_torch():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_tensor = torch.zeros(3, 16, dtype=torch.float16)
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.0"]),
        None,
    )
    real_zeros = torch.zeros
    zeros_calls: list[tuple[tuple[int, ...], bool]] = []

    def spy_zeros(shape, *, dtype=None, device=None, pin_memory=False):
        zeros_calls.append((tuple(shape), bool(pin_memory)))
        return real_zeros(shape, dtype=dtype, device=device, pin_memory=False)

    with (
        patch(f"{module}._get_acl_host_runtime", return_value=None),
        patch(f"{module}.torch.zeros", side_effect=spy_zeros),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    assert zeros_calls == [((3, 16), True)]
    assert worker._host_buffers == []
    assert worker.cpu_kv_caches["layer.0"].dtype == torch.float16
    assert tuple(worker.cpu_kv_caches["layer.0"].shape) == (3, 16)


def test_preempt_offload_worker_shutdown_synchronizes_and_clears_state():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    worker = PreemptOffloadWorker.__new__(PreemptOffloadWorker)
    event = MagicMock()
    worker._shutdown = False
    worker._load_events = [(2, event)]
    worker._load_hwm = 2
    worker._pending_load_event_indices = {2}
    worker._submitted_load_event_indices = {2}
    worker._submitted_store_event_indices = {5}
    worker._completed_store_events = {5: 1}
    worker._connector_metadata = PreemptOffloadMetadata(preempt_load_event=2)
    worker._load_stream_waited = True
    worker.load_stream = MagicMock()
    worker.store_stream = MagicMock()
    worker.cpu_kv_caches = {"x": torch.zeros(1)}
    worker.gpu_kv_caches = {"x": torch.zeros(1)}
    worker.mamba_conv_cache_bindings = {"x": MambaConvCacheBinding((1, 1), torch.float32)}
    worker._host_buffers = []

    with patch(f"{module}.torch.npu.synchronize") as npu_synchronize:
        worker.shutdown()
        worker.shutdown()

    event.synchronize.assert_called_once_with()
    npu_synchronize.assert_called_once_with()
    assert worker._load_events == []
    assert worker._load_hwm == -1
    assert worker._pending_load_event_indices == set()
    assert worker._submitted_load_event_indices == set()
    assert worker._submitted_store_event_indices == set()
    assert worker._completed_store_events == {}
    assert worker._connector_metadata is None
    assert worker._load_stream_waited is False
    assert worker.load_stream is None
    assert worker.store_stream is None
    assert worker.cpu_kv_caches is None
    assert worker.gpu_kv_caches is None
    assert worker.mamba_conv_cache_bindings == {}
    assert worker._host_buffers == []


def test_preempt_offload_connector_shutdown_releases_worker_once():
    connector = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    worker_handler = MagicMock()
    scheduler_manager = MagicMock()
    connector.worker_handler = worker_handler
    connector.scheduler_manager = scheduler_manager

    assert PreemptOffloadConnectorV1.release_host_memory_before_device_reset is True
    connector.shutdown()
    connector.shutdown()

    worker_handler.shutdown.assert_called_once_with()
    assert connector.worker_handler is None
    assert connector.scheduler_manager is None


def test_preempt_offload_connector_shutdown_scheduler_role_is_safe():
    connector = PreemptOffloadConnectorV1.__new__(PreemptOffloadConnectorV1)
    connector.worker_handler = None
    connector.scheduler_manager = MagicMock()

    connector.shutdown()
    connector.shutdown()

    assert connector.worker_handler is None
    assert connector.scheduler_manager is None


@pytest.mark.parametrize("failure_mode", ["return_code", "exception"])
def test_exact_pinned_buffer_release_failure_preserves_ownership_and_retries(failure_mode):
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_tensor = torch.zeros(3, 16, dtype=torch.uint8)
    fake = _FakeAclHostRuntime()
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.0"]),
        None,
    )
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    buffer = worker._host_buffers[0]
    addr = buffer._addr
    cpu_tensor = worker.cpu_kv_caches["layer.0"]
    if failure_mode == "return_code":
        fake.free_rc_by_addr[addr] = 7
        match = "failed with error code 7"
    else:
        fake.raise_on_free.add(addr)
        match = "raised during release"

    with pytest.raises(RuntimeError, match=match):
        buffer.release()

    assert buffer._released is False
    assert buffer._addr == addr
    assert buffer._finalizer is not None
    assert buffer._finalizer.alive
    assert buffer.tensor is cpu_tensor
    assert cpu_tensor[0, 0].item() == 0

    fake.free_rc_by_addr.clear()
    fake.raise_on_free.clear()
    with patch(f"{module}.torch.npu.synchronize"):
        worker.shutdown()
    assert buffer.release() is False
    assert len(fake.free_calls) == 2
    assert worker._host_buffers == []
    assert buffer._released is True
    assert buffer._addr == 0


def test_worker_shutdown_reports_only_successful_releases_and_retries_failures():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_a = torch.zeros(3, 16, dtype=torch.uint8)
    gpu_b = torch.zeros(3, 24, dtype=torch.uint8)
    fake = _FakeAclHostRuntime()
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.a", "layer.b"]),
        None,
    )
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.a": gpu_a, "layer.b": gpu_b})

    failed_buffer = worker._host_buffers[0]
    failed_addr = failed_buffer._addr
    fake.free_rc_by_addr[failed_addr] = 5

    with patch(f"{module}.torch.npu.synchronize"), patch(f"{module}.logger") as mock_logger:
        worker.shutdown()
    assert len(fake.free_calls) == 2
    assert worker._host_buffers == [failed_buffer]
    assert failed_buffer._released is False
    assert failed_buffer._addr == failed_addr
    assert failed_buffer._finalizer is not None
    assert failed_buffer._finalizer.alive
    info_call = next(call for call in mock_logger.info.call_args_list if "shutdown released" in call.args[0])
    assert info_call.args[1:] == (1, 2, pytest.approx(72 / (1024**3)))
    retained_warning = next(call for call in mock_logger.warning.call_args_list if "shutdown retained" in call.args[0])
    assert retained_warning.args[1:] == (1, 2)

    fake.free_rc_by_addr.clear()
    with patch(f"{module}.torch.npu.synchronize"), patch(f"{module}.logger") as mock_logger:
        worker.shutdown()
    assert len(fake.free_calls) == 3
    assert worker._host_buffers == []
    assert failed_buffer._released is True
    info_call = next(call for call in mock_logger.info.call_args_list if "shutdown released" in call.args[0])
    assert info_call.args[1:] == (1, 1, pytest.approx(48 / (1024**3)))


def test_worker_registration_aborts_and_preserves_old_buffers_when_release_fails():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_tensor = torch.zeros(3, 16, dtype=torch.uint8)
    fake = _FakeAclHostRuntime()
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.0"]),
        None,
    )
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    old_buffer = worker._host_buffers[0]
    old_addr = old_buffer._addr
    old_tensor = worker.cpu_kv_caches["layer.0"]
    fake.free_rc_by_addr[old_addr] = 9

    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
        pytest.raises(RuntimeError, match="Failed to release 1/1 previous PreemptOffload"),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    assert fake.alloc_calls == [48]
    assert fake.free_calls == [old_addr]
    assert worker._host_buffers == [old_buffer]
    assert worker.cpu_kv_caches is None
    assert worker.gpu_kv_caches is None
    assert old_buffer._released is False
    assert old_buffer._addr == old_addr
    assert old_buffer.tensor is old_tensor
    assert old_tensor[0, 0].item() == 0

    fake.free_rc_by_addr.clear()
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})
    assert fake.alloc_calls == [48, 48]
    assert len(fake.free_calls) == 2
    assert worker._host_buffers != [old_buffer]
    assert len(worker._host_buffers) == 1
    with patch(f"{module}.torch.npu.synchronize"):
        worker.shutdown()
    assert len(fake.free_calls) == 3


def test_worker_exact_pinned_buffers_finalizer_releases_without_shutdown():
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker"
    gpu_tensor = torch.zeros(3, 16, dtype=torch.uint8)
    fake = _FakeAclHostRuntime()
    worker = PreemptOffloadWorker(
        SimpleNamespace(speculative_config=None),
        _worker_register_config(["layer.0"]),
        None,
    )
    with (
        patch(f"{module}._get_acl_host_runtime", return_value=fake.runtime()),
        patch(f"{module}.torch.npu.Stream"),
        patch(f"{module}.get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"layer.0": gpu_tensor})

    assert fake.alloc_calls == [48]
    assert fake.free_calls == []
    cpu_tensor = worker.cpu_kv_caches["layer.0"]
    assert cpu_tensor._backing_buffer is worker._host_buffers[0]  # type: ignore[attr-defined]
    del worker
    gc.collect()
    # The tensor still owns the backing buffer, so the host allocation stays alive.
    assert fake.free_calls == []
    del cpu_tensor
    gc.collect()
    assert len(fake.free_calls) == 1
    gc.collect()
    assert len(fake.free_calls) == 1
