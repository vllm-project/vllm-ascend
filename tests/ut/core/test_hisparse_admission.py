# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# ruff: noqa: E402

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm.v1.hisparse.coordinator")

import torch
from vllm.config.attention import HiSparseConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector as CoreHiSparseConnector
from vllm.sampling_params import SamplingParams
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, HiSparseDeviceManager
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.layout import get_hisparse_page_layer_configs
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request, RequestStatus

from vllm_ascend.core.kv_cache_compat import get_group_layout, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import aligned_hisparse_allocation_config
from vllm_ascend.hisparse.binding import prepare_hisparse_cache_views
from vllm_ascend.hisparse.config import defer_colocated_hisparse, restore_colocated_hisparse


def _device_managers(coordinator):
    return coordinator.device_managers


BLOCK_SIZE = 16


def _transfer_config(pool_connector):
    source = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 1},
    }
    if pool_connector is None:
        return KVTransferConfig(**source)
    pool = {"kv_connector": pool_connector, "kv_role": "kv_both"}
    if pool_connector == "AscendStoreConnector":
        pool["kv_connector_extra_config"] = {"backend": "memcache", "load_async": True}
    return KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": [source, pool]},
    )


def _cache_configs(
    *,
    pool_connector="AscendStoreConnector",
    host_blocks=None,
    device_blocks=14,
    max_model_blocks=8,
    in_flight_blocks=2,
    block_size=BLOCK_SIZE,
    hot_units=1,
):
    # Register Core types before the combined builder adds its import-only spec.
    register_all_kvcache_specs(None)
    hf_text_config = SimpleNamespace(model_type="glm_moe_dsa", index_topk=16)
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig(device_buffer_size=2 * block_size)),
        model_config=SimpleNamespace(
            hf_config=hf_text_config,
            hf_text_config=hf_text_config,
            max_model_len=max_model_blocks * block_size,
            supports_kv_cache_grouping=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            max_dcp_size=1,
            world_size=1,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=device_blocks,
            prefix_cache_retention_interval=None,
            kv_cache_layout=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        kv_transfer_config=_transfer_config(pool_connector),
        max_in_flight_tokens=in_flight_blocks * block_size,
    )
    specs = {
        f"source{index}": MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            is_index_group_leader=True,
            cache_role=SparseCacheRole.SPARSE,
        )
        for index in range(hot_units)
    }
    specs["indexer"] = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        cache_role=SparseCacheRole.INDEXER,
    )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(
        config, {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
    )
    cache = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=device_blocks)
    if host_blocks is not None:
        # Model the number of usable Host pages left after other requests.
        cache.hisparse_host_num_blocks = host_blocks
    return config, cache


def test_colocated_hisparse_pp_revalidation():
    config, _ = _cache_configs(pool_connector=None)
    config.parallel_config.pipeline_parallel_size = 2
    config.parallel_config.use_ubatching = False
    config.speculative_config = None
    config.scheduler_config.scheduler_reserve_full_isl = True
    config.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    transfer = config.kv_transfer_config
    options = config.attention_config.hisparse_config
    for _ in range(2):  # EngineCore validates again after the handshake.
        defer_colocated_hisparse(config)
        assert config.kv_transfer_config is config.attention_config.hisparse_config is None
        restore_colocated_hisparse(config)
        assert config.kv_transfer_config is transfer
        assert config.attention_config.hisparse_config is options

    config.parallel_config.decode_context_parallel_size = 2
    defer_colocated_hisparse(config)
    assert config.kv_transfer_config is transfer
    assert config.attention_config.hisparse_config is options

    config.parallel_config.decode_context_parallel_size = 1
    config.model_config = None
    defer_colocated_hisparse(config)
    assert config.kv_transfer_config is transfer
    assert config.attention_config.hisparse_config is options


@pytest.mark.parametrize("cut", [1, 2])
def test_colocated_hisparse_pp_host_budget(monkeypatch, cut):
    from tests.ut.core.test_kv_cache_config_builder import builder_inputs, sparse_attention_specs

    config, _ = _cache_configs(pool_connector=None, block_size=128)
    config.parallel_config.pipeline_parallel_size = 2
    config.cache_config.num_gpu_blocks_override = None
    config.cache_config.enable_extensible_kv_cache = False
    config.num_reprefillable_tokens = 0
    config.model_config.original_max_model_len = config.model_config.max_model_len
    builder = AscendKVCacheConfigBuilder()
    monkeypatch.setattr(kv_cache_planning, "get_kv_cache_config_builder", lambda _: builder)
    layers = [
        builder_inputs({f"{prefix}.{name}": spec for name, spec in sparse_attention_specs().items()})
        for prefix in ("target0", "target1", "draft")
    ]
    stages = [{k: v for block in shard for k, v in block.items()} for shard in (layers[:cut], layers[cut:])]
    for stage in stages:
        stage.update(get_hisparse_page_layer_configs(config, stage))
    groups = kv_cache_planning.get_global_kv_cache_groups(config, stages)
    groups.append(groups.pop(0))  # Materialization also accepts device groups first.
    scheduler, workers = kv_cache_planning.plan_kv_cache(config, stages, [2**28, 2**28], groups)
    stride = sum(worker.hisparse_host_block_stride for worker in workers)
    assert stride == 3 * 128 * 656
    for cache in [scheduler, *workers]:
        assert cache.kv_transfer_config is config.kv_transfer_config
        assert cache.hisparse_host_num_blocks == 2**30 // stride
        assert cache.num_blocks == scheduler.num_blocks > 0

    # Nine logical blocks fit a stage in isolation, but the full replica
    # needs eight prompt blocks plus the null block and copy-on-write tail.
    config.kv_transfer_config.kv_connector_extra_config["host_pool_gib"] = 9 * stride / 2**30
    groups = kv_cache_planning.get_global_kv_cache_groups(config, stages)
    with pytest.raises(ValueError, match="HiSparse host pool holds"):
        kv_cache_planning.plan_kv_cache(config, stages, [2**28, 2**28], groups)


def _cache_manager(config, cache, *, enable_caching=False, enable_kv_cache_events=False):
    block_size = get_group_layout(cache.kv_cache_groups[0]).block_size
    scheduler_config = replace(cache, kv_cache_tensors=[])
    return KVCacheManager(
        scheduler_config,
        max_model_len=config.model_config.max_model_len,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        max_in_flight_tokens=config.max_in_flight_tokens,
        enable_caching=enable_caching,
        enable_kv_cache_events=enable_kv_cache_events,
    )


class HiSparseConnector(CoreHiSparseConnector):
    """Same name as the built-in connector, but imports external KV."""

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 128, True


def test_hybrid_hisparse_connector_admission_and_indexer_packing():
    from tests.ut.core.test_kv_cache_config_builder import builder_inputs, make_hisparse_runtime, sparse_attention_specs
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
        AscendStoreHiSparseResidentSpec,
    )

    register_all_kvcache_specs(None)
    runtime = make_hisparse_runtime(layout=KVCacheLayout.BLHNC)
    state = MambaSpec(block_size=128, shapes=((32,),), dtypes=(torch.float32,))
    inputs = builder_inputs({**sparse_attention_specs(), "state": state})
    builder = AscendKVCacheConfigBuilder()

    runtime.kv_transfer_config = _transfer_config(None)
    source, indexer, resident, hot, recurrent = builder.get_kv_cache_groups(runtime, inputs)

    # Offloading addresses individual blocks and uses Core's unadjusted Resident budget.
    runtime.kv_transfer_config = _transfer_config("OffloadingConnector")
    _, offload_indexer, offload_resident, *_ = builder.get_kv_cache_groups(runtime, inputs)
    assert offload_indexer.manager_cls is FullAttentionManager
    assert offload_resident.max_allocated_blocks_per_request(runtime) == 8

    # Only the connector that imports external KV needs the single-page layout.
    for path, expected in (("vllm_ascend.hisparse.connector", indexer), (__name__, offload_indexer)):
        child = dict(kv_connector="HiSparseConnector", kv_role="kv_both", kv_connector_module_path=path)
        runtime.kv_transfer_config = KVTransferConfig(**child)
        assert builder.get_kv_cache_groups(runtime, inputs)[1] == expected
        runtime.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector", kv_role="kv_both", kv_connector_extra_config={"connectors": [child]}
        )
        assert builder.get_kv_cache_groups(runtime, inputs)[1] == expected

    runtime.kv_transfer_config = _transfer_config("AscendStoreConnector")
    store_groups = builder.get_kv_cache_groups(runtime, inputs)

    store_source, store_indexer, store_resident, store_hot, store_recurrent = store_groups
    assert (store_source, store_hot, store_recurrent) == (source, hot, recurrent)
    assert indexer.manager_config.params.blocks_per_slab > 1
    assert store_indexer == offload_indexer
    assert store_resident.layer_names == resident.layer_names
    assert not isinstance(get_group_layout(resident), AscendStoreHiSparseResidentSpec)
    assert isinstance(get_group_layout(store_resident), AscendStoreHiSparseResidentSpec)
    assert resident.manager_cls is HiSparseDeviceManager
    assert store_resident.manager_cls is AscendStoreHiSparseResidentManager


@pytest.mark.parametrize(("window", "sizing_pages", "hot_units"), [(0, 1, 1), (2, 3, 2), (8, 8, 1), (12, 8, 1)])
def test_registry_shares_the_spec_window_and_sizes_for_the_import_tail(window, sizing_pages, hot_units):
    config, cache = _cache_configs(in_flight_blocks=window, hot_units=hot_units)
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
    )

    managers = _device_managers(get_hisparse_coordinator(_cache_manager(config, cache)))
    assert len(managers) == hot_units
    for manager in managers:
        assert type(manager) is AscendStoreHiSparseResidentManager
        group = cache.kv_cache_groups[manager.kv_cache_group_id]
        assert not group.enable_kv_transfer
        assert manager.max_admission_blocks_per_request == manager.max_admission_blocks(
            group.manager_config, group.block_size, config.max_in_flight_tokens, config.model_config.max_model_len
        )
        assert group.max_allocated_blocks_per_request(config) * group.page_size_bytes == (
            sizing_pages * group.page_size_bytes
        )
        assert manager.max_admission_blocks_per_request == min(window, 8)


@pytest.mark.parametrize(("window", "expected"), [(0, 0), (2, 2)])
def test_resident_admission_counts_existing_pages_before_partial_import(window, expected):
    block_size = 128
    config, cache = _cache_configs(block_size=block_size, in_flight_blocks=window)
    (manager,) = _device_managers(get_hisparse_coordinator(_cache_manager(config, cache)))
    request_id = "running-request"
    manager.allocate_new_blocks(request_id, 4 * block_size, 4 * block_size)

    # The import ends inside four already resident pages; its tail needs no allocation.
    assert (
        manager.get_num_blocks_to_allocate(
            request_id,
            8 * block_size,
            (),
            2 * block_size,
            0,
            8 * block_size,
            apply_admission_cap=True,
        )
        == expected
    )


@pytest.mark.parametrize("device_sizes", [(), (128, 256)], ids=["no-device-tensors", "unequal-device-sizes"])
def test_slab_reservation_requires_one_shared_device_size(device_sizes):
    host_tensor = KVCacheTensor(64, ["host"], 0, 64, host_resident=True)
    tensors = [host_tensor] + [
        KVCacheTensor(size, [f"cache{index}"], 0, 128) for index, size in enumerate(device_sizes)
    ]
    cache = KVCacheConfig(1, tensors, [])
    with pytest.raises(ValueError, match="requires one shared device slab size"):
        aligned_hisparse_allocation_config(cache)
    assert cache.kv_cache_tensors is tensors


def test_slab_reservation_preserves_runner_config_on_failed_binding():
    _, cache = _cache_configs()
    tensors = cache.kv_cache_tensors
    device_tensor = next(tensor for tensor in tensors if not tensor.host_resident)
    # The Core runner deep-copies its config and binds the views on that copy.
    core_cache = deepcopy(aligned_hisparse_allocation_config(cache))
    with pytest.raises(ValueError, match="missing its reserved alignment padding"):
        assert core_cache.kv_cache_tensors[1].size > device_tensor.size
        name = device_tensor.layers[0]
        prepare_hisparse_cache_views(core_cache, {name: torch.empty(device_tensor.size, dtype=torch.int8)}, {})
    assert cache.kv_cache_tensors is tensors
    with pytest.raises(RuntimeError, match="slab alignment reservation"):
        prepare_hisparse_cache_views(cache, {}, {})


@pytest.mark.parametrize(
    ("tokens", "computed", "local", "admission", "tail_resident", "expected"),
    [
        (129, 32, 0, True, False, 3),  # Two window pages and a writable import tail.
        (129, 32, 0, False, False, 8),  # The per-step allocation remains uncapped.
        (129, 32, 0, True, True, 2),
        (129, 31, 16, True, False, 3),  # Unaligned external hit following a local hit.
        (33, 32, 0, True, False, 2),  # Uncached suffix already fits.
        (32, 32, 0, True, False, 1),  # Full external hit.
        (128, 32, 32, True, False, 0),  # Local-only hit.
        (128, 0, 0, True, False, 2),  # Cold request.
    ],
)
def test_registered_resident_admission(tokens, computed, local, admission, tail_resident, expected):
    config, cache = _cache_configs()
    (manager,) = _device_managers(get_hisparse_coordinator(_cache_manager(config, cache)))
    request_id = "request"
    if tail_resident:
        manager.allocate_external_computed_blocks(request_id, local, computed - local)
    assert (
        manager.get_num_blocks_to_allocate(
            request_id,
            tokens,
            (),
            computed,
            local,
            tokens,
            apply_admission_cap=admission,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("pool_connector", "host_blocks", "admitted"),
    [
        pytest.param(None, None, False, id="core-baseline"),
        pytest.param("MooncakeConnector", None, False, id="other-connector"),
        pytest.param("AscendStoreConnector", 8, False, id="host-capacity-limit"),
        pytest.param("AscendStoreConnector", None, True, id="registered-partial-hit"),
    ],
)
def test_scheduler_cache_manager_admits_partial_import(pool_connector, host_blocks, admitted):
    config, cache = _cache_configs(pool_connector=pool_connector, host_blocks=host_blocks)
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.admission import (
        AscendStoreHiSparseResidentManager,
    )

    manager = _cache_manager(config, cache)
    (resident_manager,) = _device_managers(get_hisparse_coordinator(manager))
    expected_manager = (
        AscendStoreHiSparseResidentManager if pool_connector == "AscendStoreConnector" else HiSparseDeviceManager
    )
    assert type(resident_manager) is expected_manager
    request = Request(
        request_id="partial-hit",
        prompt_token_ids=list(range(8 * BLOCK_SIZE)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    result = manager.allocate_slots(
        request,
        num_new_tokens=0,
        num_external_computed_tokens=2 * BLOCK_SIZE,
        delay_cache_blocks=True,
        full_sequence_must_fit=True,
    )
    if admitted:
        assert result is not None
        source, indexer, resident, hot = manager.get_blocks(request.request_id).blocks
        assert len(source) == len(indexer) == len(resident) == len(hot) == 2
        assert resident[0].is_null and not resident[1].is_null
    else:
        assert result is None


def test_failed_resident_import_releases_reservation_and_can_retry_with_another_request():
    block = 128
    config, cache = _cache_configs(block_size=block, host_blocks=24, device_blocks=32)
    manager = _cache_manager(config, cache)
    coordinator = get_hisparse_coordinator(manager)
    (resident,) = _device_managers(coordinator)
    host = coordinator.host_manager
    assert host is not None
    pending_imports = coordinator._pending_import_tokens
    device_free = manager.block_pool.get_num_free_blocks()
    host_free = host.block_pool.get_num_free_blocks()
    requests = [Request(req_id, list(range(4 * block)), SamplingParams(max_tokens=1), None) for req_id in ("a", "b")]

    for request in requests:
        assert (
            manager.allocate_slots(
                request,
                num_new_tokens=0,
                num_external_computed_tokens=2 * block,
                delay_cache_blocks=True,
                full_sequence_must_fit=True,
            )
            is not None
        )
    assert set(pending_imports) == {request.request_id for request in requests}
    # Older Core releases keep the import ledger without a reservation counter.
    reserved_pages = getattr(coordinator, "reserved_import_pages", None)
    if reserved_pages is not None:
        assert reserved_pages > 0
    first, second = requests
    coordinator.finish_host_import(first.request_id, failed=True)
    manager.free(first)
    assert first.request_id not in host.req_to_blocks
    assert first.request_id not in resident.req_to_blocks
    assert set(pending_imports) == {second.request_id}
    reserved_pages = getattr(coordinator, "reserved_import_pages", None)
    if reserved_pages is not None:
        assert reserved_pages > 0
    assert second.request_id in host.req_to_blocks

    for computed in (0, block):
        first.num_computed_tokens = computed
        assert manager.allocate_slots(first, num_new_tokens=block, full_sequence_must_fit=True) is not None
        assert sum(not page.is_null for page in resident.get_residency_row(first.request_id)) <= (
            resident.max_admission_blocks_per_request
        )

    coordinator.finish_host_import(second.request_id, failed=True)
    for request in requests:
        manager.free(request)
        assert request.request_id not in coordinator.request_states
        assert request.request_id not in host.req_to_blocks
        assert request.request_id not in resident.req_to_blocks
    assert not pending_imports
    reserved_pages = getattr(coordinator, "reserved_import_pages", None)
    if reserved_pages is not None:
        assert reserved_pages == 0
    assert host.block_pool.get_num_free_blocks() == host_free
    assert manager.block_pool.get_num_free_blocks() == device_free


def test_hisparse_slab_padding_is_idempotent():
    _, cache = _cache_configs()
    aligned = aligned_hisparse_allocation_config(cache)
    repeated = aligned_hisparse_allocation_config(aligned)
    assert [t.size for t in repeated.kv_cache_tensors] == [t.size for t in aligned.kv_cache_tensors]
    assert [t.size for t in cache.kv_cache_tensors] != [t.size for t in aligned.kv_cache_tensors]


def _packed_cache_manager(slab_budget, in_flight=1024):
    from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes

    from tests.ut.core.test_kv_cache_config_builder import _hybrid_c8_inputs

    register_all_kvcache_specs(None)
    runtime, inputs = _hybrid_c8_inputs()
    runtime.max_in_flight_tokens = in_flight
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs)
    params = groups[1].manager_config.params
    assert params.blocks_per_slab == 2
    reserved = params.other_blocks
    # KDA states, Resident pages including the pinned tail, and Hot buffers.
    assert reserved == 69 * 2 + 3 * (in_flight // 128 + 2) + 3 * 32
    num_blocks = 1 + reserved + slab_budget
    config = KVCacheConfig(num_blocks, [], groups, hisparse_host_num_blocks=2048, prefix_cache_retention_interval=0)
    block_size, hash_size = resolve_kv_cache_block_sizes(config, runtime)
    assert block_size == hash_size == groups[0].block_size == 128
    config.hash_block_size = hash_size
    config.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(config, runtime, block_size, hash_size)
    config.needs_kv_cache_zeroing = True
    return _cache_manager(runtime, config, enable_caching=True, enable_kv_cache_events=True)


def _packed_request(req_id, length=4096):
    hashes = [i.to_bytes(4, "big") for i in range(length // 128)]
    return Request(req_id, list(range(length)), SamplingParams(max_tokens=512), None, block_hashes=hashes)


def _prefill_chunk(manager, coordinator, request, tokens):
    manager.new_step_starts()
    assert manager.allocate_slots(request, tokens) is not None
    request.num_computed_tokens += tokens
    coordinator.advance_scheduled([(request.request_id, request.num_computed_tokens)])
    return {t.transfer_id: 1 for t in coordinator.build_transfer_command().page_transfers}


def test_packed_indexer_reset_waits_for_write_back():
    manager = _packed_cache_manager(1)
    coordinator = get_hisparse_coordinator(manager)
    first = _packed_request("first", 128)
    pending = _prefill_chunk(manager, coordinator, first, 128)
    coordinator.update_transfers(pending, {})
    first.status = RequestStatus.FINISHED_STOPPED
    manager.free(first)

    # The request released its Indexer pages, but the write-back still owns device blocks.
    assert not manager.reset_prefix_cache()
    coordinator.update_transfers({}, pending)
    manager.new_step_starts()
    second = _packed_request("second", 256)
    assert manager.get_computed_blocks(second)[1] == 128
    assert manager.reset_prefix_cache()
    assert manager.get_computed_blocks(second)[1] == 0


def test_packed_indexer_reuses_second_prompt_with_sparse_kda():
    manager = _packed_cache_manager(17, in_flight=2048)
    coordinator = get_hisparse_coordinator(manager)
    # Replay the 2048-token scheduler budget. Ascend KDA only emits state
    # at chunk ends, so there is no checkpoint at the 256-token grid's 3840.
    first = _packed_request("first")
    for chunk in (2048, 1920, 128):
        completed = _prefill_chunk(manager, coordinator, first, chunk)
        coordinator.update_transfers(completed, completed)
    first_ids = manager.get_block_ids(first.request_id)[1]
    manager.free(first)
    manager.new_step_starts()
    # For 34 logical pages, a one-page hit needs 18 slabs but all 32 cached
    # pages plus two new ones fit in 17. Losing the last KDA checkpoint
    # shortens the hit to 31 pages, which would need 18 slabs again.
    longer = _packed_request("longer", 4225)
    blocks, hit, _ = manager.get_computed_blocks(longer)
    assert hit == 4096
    manager.block_pool.evict_blocks({blocks.blocks[-1][-1].block_id})
    assert manager.get_computed_blocks(longer)[1] == 0

    # Check before a second prefill can create the missing shared checkpoint.
    second = _packed_request("second")
    computed, hit, _ = manager.get_computed_blocks(second)
    assert hit == 3968

    # Each logical page must publish its own hash. Reusing the slabs after
    # draining the device queue must publish removals into the new queue.
    def indexer_hashes(event_type):
        return [
            h
            for event in manager.take_events()
            if isinstance(event, event_type) and event.group_idx == 1
            for h in event.block_hashes
        ]

    stored = indexer_hashes(BlockStored)
    assert stored == [maybe_convert_block_hash(h) for h in first.block_hashes]
    # Adopt all 31 cached pages. The replayed page must not overwrite the
    # last page of the first request, even though its sibling was a hit.
    assert manager.allocate_slots(second, 4096 - hit, hit, computed) is not None
    second_ids = manager.get_block_ids(second.request_id)[1]
    assert len(second_ids) == len(first_ids) == 32
    assert second_ids[:-1] == first_ids[:-1]
    assert second_ids[-1] != first_ids[-1]
    manager.free(second)
    stored.extend(indexer_hashes(BlockStored))
    pool = manager.block_pool
    slabs = pool.get_new_blocks(pool.get_num_free_blocks())
    assert sorted(indexer_hashes(BlockRemoved)) == sorted(stored)
    pool.free_blocks(slabs)


def _packed_indexer(slab_budget):
    return _packed_cache_manager(slab_budget).coordinator.single_type_managers[1]


def _cache_indexer_pages(pool, pages, hashes):
    request = Request("a", [1] * (128 * len(hashes)), SamplingParams(max_tokens=1), None, block_hashes=hashes)
    pool.cache_full_blocks(request, pages, 0, len(hashes), 128, 1)


@pytest.mark.parametrize(
    "cached_indices, tokens, slab_budget, alignment, expected_hit",
    [
        # A divergent fourth page needs a third slab to preserve the cached sibling.
        ([0, 1, 2, 3], 512, 2, 128, 256),
        ([0, 1, 2, 3], 512, 3, 128, 384),
        # Separate slabs. Only the first page fits, and only at 128-token alignment.
        ([0, 2], 640, 3, 128, 128),
        ([0, 2], 640, 3, 256, 0),
        # One page alone would exceed the budget but cannot be returned at this alignment.
        ([0, 1], 512, 2, 256, 256),
    ],
)
def test_packed_indexer_branch_admission(cached_indices, tokens, slab_budget, alignment, expected_hit):
    manager = _packed_indexer(slab_budget)
    pool = manager.block_pool
    device = pool.device
    # Leave only the Indexer budget available for the hit and its continuation.
    others = device.get_new_blocks(manager.manager_config.params.other_blocks)
    pages = manager.allocate_new_blocks("a", 512, 512)
    cached = [pages[i] for i in cached_indices]
    _cache_indexer_pages(pool, cached, [b"a", b"b", b"c", b"d"][: len(cached)])
    device.free_blocks(manager.pop_blocks_for_free("a"))
    assert device.get_num_free_blocks() == slab_budget

    hashes = [b"a", b"b", b"c", b"e", b"f"][: tokens // 128]
    (hits,), length = manager.find_longest_cache_hit(
        hashes, tokens - 1, [1], pool, 128, manager.manager_config, alignment, num_request_tokens=tokens
    )
    assert length == expected_hit and hits == cached[: expected_hit // 128]
    assert manager.get_num_blocks_to_allocate("b", tokens, hits, length, length, tokens) == slab_budget
    manager.add_local_computed_blocks("b", hits, length, 0)
    manager.allocate_new_blocks("b", tokens, tokens)
    assert device.get_num_free_blocks() == 0
    if length == 384:
        assert manager.req_to_blocks["b"][3] is not pages[3]
        assert pool.get_cached_block(b"d", [1]) == [pages[3]]
    device.free_blocks(manager.pop_blocks_for_free("b"))
    device.free_blocks(others)
    assert device.reset_prefix_cache()
    assert pool.get_cached_block(b"a", [1]) is None


def test_packed_indexer_null_page_does_not_pin_a_slab():
    manager = _packed_indexer(1)
    assert manager.get_num_blocks_to_allocate("a", 128, [manager.block_pool.null_block], 128, 128, 128) == 0


def test_packed_indexer_slab_lifetime():
    from vllm.v1.core.block_pool import BlockPool

    from vllm_ascend.hisparse.indexer_pool import _PackedPagePool

    k = 5  # Also exercise a non-power-of-two page count.
    device = BlockPool(4, True, 128)
    pool = _PackedPagePool(device, k)
    pages = pool.get_new_blocks(3 * k)
    hashes = [i.to_bytes(4, "big") for i in range(k)]
    _cache_indexer_pages(pool, pages[:k], hashes)
    device.free_blocks(pages)
    assert device.get_num_free_blocks() == 3

    # A hit on all pages in the first slab must take just one physical reference.
    pool.touch(pages[:k])
    assert device.blocks[1].ref_cnt == 1
    assert not pool.reset_prefix_cache()
    device.free_blocks(pages[: k - 1])
    assert device.get_num_free_blocks() == 2
    device.free_blocks([pages[k - 1]])
    assert device.get_num_free_blocks() == 3
    # The last uncached slab is reused first, followed by the other uncached
    # slab. Only reusing the cached slab should evict its logical pages.
    for block_id in (3, 2):
        assert device.get_new_blocks(1)[0].block_id == block_id
    assert pool.get_cached_block(hashes[0], [1]) == [pages[0]]
    assert device.get_new_blocks(1)[0].block_id == 1
    assert all(pool.get_cached_block(h, [1]) is None for h in hashes)
    device.free_blocks(device.blocks[1:])
    assert device.reset_prefix_cache()


def test_packed_indexer_shared_tail_allocation_and_delayed_free():
    manager = _packed_indexer(2)
    pool = manager.block_pool
    free = pool.device.get_num_free_blocks()
    prefix = manager.allocate_new_blocks("a", 128, 128)
    (slab,) = manager.take_new_block_ids()
    assert prefix[0].block_id == 2 * slab
    _cache_indexer_pages(pool, prefix, [b"a"])
    manager.new_step_starts()

    def demand(rid):
        return manager.get_num_blocks_to_allocate(rid, 256, prefix, 128, 128, 256)

    assert demand("b") == demand("c") == 0
    manager.add_local_computed_blocks("b", prefix, 128, 0)
    (b,) = manager.allocate_new_blocks("b", 256, 256)
    # The second branch must recheck the tail. Only a new slab needs zeroing.
    assert not manager.take_new_block_ids()
    assert demand("c") == 1
    manager.add_local_computed_blocks("c", prefix, 128, 0)
    (c,) = manager.allocate_new_blocks("c", 256, 256)
    assert b.block_id == prefix[0].block_id + 1
    assert c.block_id // 2 != b.block_id // 2
    assert manager.take_new_block_ids() == [c.block_id // 2]

    held = manager.pop_blocks_for_free("b")
    for rid in ("a", "c"):
        pool.device.free_blocks(manager.pop_blocks_for_free(rid))
    assert pool.device.get_num_free_blocks() == free - 1
    pool.device.free_blocks(held)
    assert pool.device.get_num_free_blocks() == free
