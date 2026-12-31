# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections import namedtuple
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core import kv_cache_planning, kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _pool_bytes_per_block_from_builder
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import RequestStatus

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.gdn_attn_builder import AscendGDNAttentionBackend
from vllm_ascend.core.dflash_kv_cache import compact_dflash_pages, get_dflash_pools
from vllm_ascend.core.dspark_block_pool import DSparkWindowManager
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import align_swa_blocks
from vllm_ascend.models.qwen_gdn_recoverssm import gdn_mamba_state_dtype_from_config, gdn_mamba_state_shape_from_config
from vllm_ascend.worker.v2 import attn_utils

MIB = 1 << 20
BLOCK = 4608
REPLAY_PAGE = 2_392_848  # TP2 GDN state rounded to 36 FP32-aligned kernel pages.


def _hybrid_config(tp, replay, prefix):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False,
            max_model_len=131072,
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            dtype=torch.bfloat16,
            use_mla=False,
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text",
                linear_num_key_heads=16,
                linear_num_value_heads=64,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        cache_config=SimpleNamespace(
            prefix_match_unit=None,
            enable_prefix_caching=prefix,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout[config.cache_config.kv_cache_layout],
            kv_cache_layout="LBHNC",
            prefix_cache_retention_interval=0,
            cache_dtype="int8",
            use_replayssm=replay,
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="float32",
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            max_dcp_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=5),
        kv_transfer_config=None,
        additional_config={},
        quant_config=SimpleNamespace(enable_qfa_int8_quant=True),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    return config


def _hybrid(monkeypatch, tp=2, *, replay=True, prefix=True, block_size=BLOCK):
    config = _hybrid_config(tp, replay, prefix)
    target = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=256, dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM
    )
    draft = AttentionSpec(block_size=block_size, num_kv_heads=8 // tp, head_size=128, dtype=torch.bfloat16)
    window = replace(draft, block_size=128)
    state = MambaSpec(
        block_size=block_size,
        shapes=gdn_mamba_state_shape_from_config(config),
        dtypes=gdn_mamba_state_dtype_from_config(config),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        # The hybrid planner sizes this page using the INT8 draft geometry.
        page_size_padded=draft.real_page_size_bytes // 2,
    )
    window_config = DFlashSlidingWindowManager.layer_config(
        window, sliding_window=4096, num_speculative_tokens=5, max_in_flight_steps=2, num_lookahead_tokens=5
    )
    layers = {
        **{f"target{i}": FullAttentionManager.layer_config(target) for i in range(15)},
        **{f"state{i}": MambaManager.layer_config(state, enable_prefix_caching=prefix) for i in range(45)},
        "draft": FullAttentionManager.layer_config(draft),
        **{f"swa{i}": window_config for i in range(5)},
    }
    return _collect_layers(monkeypatch, config, layers)


def _collect_layers(monkeypatch, config, layers):
    modules = {
        name: SimpleNamespace(
            is_draft_layer=name.startswith(("draft", "swa")),
            get_kv_cache_config=lambda _, layer=layer: layer,
            get_attn_backend=lambda layer=layer: AscendGDNAttentionBackend
            if isinstance(layer.spec, MambaSpec)
            else AscendAttentionBackend,
        )
        for name, layer in layers.items()
    }
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: modules)
    return config, attn_utils.get_kv_cache_layer_configs(config)


def _plan(config, layers, num_blocks=2):
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    budget = _pool_bytes_per_block_from_builder(builder, config, groups)
    assert {t.size for t in plan.kv_cache_tensors} == {num_blocks * budget}
    return plan


def _dspark_35b(monkeypatch, prefix=False):
    config = _hybrid_config(tp=1, replay=True, prefix=prefix)
    config.model_config.hf_text_config.linear_num_value_heads = 32
    config.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=7)
    state = MambaSpec(
        block_size=4096 if prefix else 262144,
        shapes=gdn_mamba_state_shape_from_config(config),
        dtypes=gdn_mamba_state_dtype_from_config(config),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        page_size_padded=4 * MIB,
    )
    full = AttentionSpec(
        block_size=4096, num_kv_heads=2, head_size=256, dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM
    )
    window = AttentionSpec(block_size=128, num_kv_heads=2, head_size=256, dtype=torch.bfloat16)
    draft = DFlashSlidingWindowManager.layer_config(
        window, sliding_window=2048, num_speculative_tokens=7, max_in_flight_steps=2, num_lookahead_tokens=7
    )
    layers = {
        **{f"state{i}": MambaManager.layer_config(state, enable_prefix_caching=prefix) for i in range(30)},
        **{f"target{i}": FullAttentionManager.layer_config(full) for i in range(10)},
        **{f"swa{i}": draft for i in range(5)},
    }
    return _collect_layers(monkeypatch, config, layers)


@pytest.mark.parametrize("prefix", [False, True])
def test_dspark_preserves_budget_and_kernel_views(monkeypatch, prefix):
    config, layers = _dspark_35b(monkeypatch, prefix)
    from vllm_ascend.core.kv_cache_config_builder import _annotate_dspark_groups

    raw = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    native = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        config, _annotate_dspark_groups(raw, layers), num_blocks=2
    )
    config.model_config.hf_config.model_type = "structurally_compatible"
    plan = _plan(config, layers)
    state_block = 4096 if prefix else 262144
    sizes = [state_block] * 3 + [4096]
    assert [g.block_size for g in native.kv_cache_groups] == sizes + [128]
    assert [g.block_size for g in plan.kv_cache_groups] == sizes + [2048]
    assert plan.dspark_draft_only_group_ids == native.dspark_draft_only_group_ids == (4,)
    assert plan.kv_cache_groups[-1].manager_config == native.kv_cache_groups[-1].manager_config
    assert plan.kv_cache_tensors[0].size == native.kv_cache_tensors[0].size == 2 * 10 * 4096 * 1032
    assert resolve_kv_cache_block_sizes(plan, config) == (state_block, 2048 if prefix else state_block)
    kernels = [state_block] * 3 + [128, 128]
    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBHNC, kernels)
    for view in caches["swa0"]:
        assert view.shape[0] == 2 * 16
        assert view.stride(0) * view.element_size() == 264192
    # The final draft kernel page in block 0 must not touch the next target block.
    for view in caches["target0"]:
        view[32].fill_(1)
    for view in caches["swa0"]:
        view[15].zero_()
    for view in caches["target0"]:
        assert torch.all(view[32] == 1)


@pytest.mark.parametrize("context", [65536, 131072])
def test_dspark_window_reduces_live_blocks(monkeypatch, context):
    config, layers = _dspark_35b(monkeypatch)
    budget = 64
    for span, expected in [(128, 18), (2048, 3)]:
        config.cache_config.prefix_match_unit = span
        plan = _plan(config, layers, num_blocks=budget)
        scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
        manager = KVCacheManager(
            plan, max_model_len=262144, scheduler_block_size=scheduler, hash_block_size=hashing, enable_caching=False
        )
        manager.coordinator.allocate_new_blocks("tail", context + 7, context)
        blocks = manager.coordinator.get_blocks("tail")
        assert sum(not b.is_null for b in blocks[-1]) == expected
        target_blocks = context // 4096 + 1
        assert manager.block_pool.get_num_free_blocks() == budget - 1 - 3 - target_blocks - expected


def test_dspark_native_layout_fallback(monkeypatch):
    config, layers = _dspark_35b(monkeypatch, prefix=True)
    config.cache_config.kv_cache_layout = "LBNHC"
    assert _plan(config, layers).kv_cache_groups[-1].block_size == 128


def _private_manager(config, layers, budget=64):
    config.additional_config["dspark_independent_block_pool"] = True
    plan = _plan(config, layers, num_blocks=budget)
    scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
    manager = KVCacheManager(
        plan,
        max_model_len=262144,
        scheduler_block_size=scheduler,
        hash_block_size=hashing,
        enable_caching=config.cache_config.enable_prefix_caching,
    )
    return plan, manager, manager.coordinator.single_type_managers[-1]


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
@pytest.mark.parametrize("span", [128, 2048])
def test_dspark_private_storage(monkeypatch, layout, span):
    config, layers = _dspark_35b(monkeypatch, prefix=True)
    config.cache_config.kv_cache_layout = layout.name
    if span != 128:
        config.cache_config.prefix_match_unit = span
    plan, manager, draft = _private_manager(config, layers, budget=2)
    assert isinstance(draft, DSparkWindowManager)
    assert plan.dspark_draft_only_group_ids == (4,)
    assert draft.block_pool is not manager.block_pool
    assert draft.block_pool.null_block is not manager.block_pool.null_block
    assert plan.kv_cache_tensors[0].size == 2 * (10 * 4096 * 1032 + 5 * span * 2048)
    views = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), layout, [4096] * 3 + [128, 128])
    for view in views["target0"]:
        view.fill_(1)
    for i in range(5):
        for view in views[f"swa{i}"]:
            assert view.shape[0] == 2 * span // 128
            view.zero_()
    assert all(torch.all(view == 1) for view in views["target0"])


@pytest.mark.parametrize("length", [4096, 262144])
def test_dspark_private_capacity_uses_larger_demand(monkeypatch, length):
    from vllm_ascend.patch.platform import patch_kv_cache_owner_map  # noqa: F401

    config, layers = _dspark_35b(monkeypatch)
    config.model_config.max_model_len = length
    config.max_in_flight_tokens = 32768
    config.cache_config.prefix_match_unit = 128
    native = _plan(config, layers)
    required = [g.max_allocated_blocks_per_request(config) for g in native.kv_cache_groups]
    config.additional_config["dspark_independent_block_pool"] = True
    private = _plan(config, layers)
    groups = private.kv_cache_groups
    assert [g.max_allocated_blocks_per_request(config) for g in groups] == required
    builder = AscendKVCacheConfigBuilder()
    for percent in (100, 161):
        projected = [*groups[:-1], replace(groups[-1], draft_pool_percent=percent)]
        target, draft = sum(required[:-1]), required[-1]
        demand = max(target, (draft * 100 + percent - 1) // percent)
        budget = _pool_bytes_per_block_from_builder(builder, config, projected)
        assert kv_cache_planning._max_memory_usage_bytes_from_groups(builder, config, projected) == budget * demand
        plan = SimpleNamespace(kv_cache_groups=projected, num_blocks=741)
        assert kv_cache_utils.get_max_concurrency_for_kv_cache_config(config, plan) == min(
            741 / target, (741 * percent // 100) / draft
        )


def test_dspark_private_admission_and_free(monkeypatch):
    config, layers = _dspark_35b(monkeypatch)
    _, manager, draft = _private_manager(config, layers)
    target = manager.block_pool
    pool = draft.block_pool
    assert pool.get_num_free_blocks() == target.get_num_free_blocks() == 63
    for reserve in (True, False):
        args = ("req", 131072 + 7, ((),) * 5, 0, 0, 0, 131072)
        needed = manager.coordinator.get_num_blocks_to_allocate(*args, apply_admission_cap=reserve)
        assert 0 < needed <= 36
        held = pool.get_new_blocks(62)
        assert manager.coordinator.get_num_blocks_to_allocate(*args, apply_admission_cap=reserve) > 63
        assert target.get_num_free_blocks() == 63
        pool.free_blocks(held)
    manager.coordinator.allocate_new_blocks("req", 131072 + 7, 131072)
    assert target.get_num_free_blocks() == 63 - 36
    assert pool.get_num_free_blocks() == 63 - 18
    # A deferred scheduler free can return a mixed list to the primary pool.
    blocks = manager.coordinator.pop_blocks_for_free(SimpleNamespace(request_id="req"))
    target.free_blocks(blocks)
    assert pool.get_num_free_blocks() == target.get_num_free_blocks() == 63


def test_dspark_private_zeroing_ids_leave_tables_untouched(monkeypatch):
    config, layers = _dspark_35b(monkeypatch)
    config.additional_config["dspark_independent_block_pool"] = True
    plan = _plan(config, layers, num_blocks=64)
    plan.needs_kv_cache_zeroing = True
    scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
    manager = KVCacheManager(
        plan, max_model_len=262144, scheduler_block_size=scheduler, hash_block_size=hashing, enable_caching=False
    )
    manager.coordinator.allocate_new_blocks("req", 4096 + 7, 4096)
    blocks = manager.coordinator.get_blocks("req")
    ids = manager.take_new_block_ids()
    base = plan.num_blocks
    assert [i - base for i in ids if i >= base] == [b.block_id for b in blocks[-1] if not b.is_null]
    assert all(i > 0 for i in ids) and min(ids) < base < max(ids)
    assert all(b.block_id >= 0 for group in blocks for b in group)
    assert not manager.take_new_block_ids()


def test_private_admission_accounts_for_watermark_and_live_pulls(monkeypatch):
    config, layers = _dspark_35b(monkeypatch)
    _, manager, draft = _private_manager(config, layers, budget=16)
    pool = draft.block_pool
    # A two-block parked tail owns one page. Another prefill needs two.
    request = namedtuple("Request", "request_id num_tokens status")
    parked = request("parked", 240, RequestStatus.WAITING)
    inflight = request("inflight", 240, RequestStatus.RUNNING)
    new = request("new", 240, RequestStatus.WAITING)
    held = pool.get_new_blocks(8)
    draft.req_to_blocks["parked"] = held[:1]
    assert draft.num_recyclable_hit_blocks(held[:1]) == 0
    hits = SimpleNamespace(blocks=((), (), (), (), held[:1]))

    def allocate(request, num_new_tokens, **kwargs):
        # Check both gates without committing pages between boundary cases.
        if num_new_tokens < 0:
            raise ValueError("invalid token count")
        needed = draft.get_num_blocks_to_reserve(request.request_id, request.num_tokens)
        if needed:
            return None
        return draft.get_num_blocks_to_allocate(request.request_id, request.num_tokens, (), 0, 0, request.num_tokens)

    manager.allocate_slots = allocate
    scheduler = SimpleNamespace(
        kv_cache_manager=manager,
        scheduler_config=SimpleNamespace(watermark=0.125),
        make_stats=lambda enabled=True: SimpleNamespace(kv_cache_usage=manager.usage) if enabled else None,
        _decode_step_tokens=8,
        _parked_reservations={parked: 10},
        _inflight_prefills={inflight},
        max_model_len=262144,
    )
    draft.bind_admission(scheduler)
    assert scheduler.make_stats(False) is None
    assert scheduler.make_stats().kv_cache_usage == scheduler.get_kv_cache_usage() == pool.get_usage()
    primary = manager.block_pool.get_new_blocks(10)
    assert scheduler.make_stats().kv_cache_usage == scheduler.get_kv_cache_usage() == manager.usage
    assert manager.usage > pool.get_usage()
    manager.block_pool.free_blocks(primary)
    # Seven free blocks exactly cover the two-block request, two-block
    # watermark and three outstanding private pages, regardless of target debt.
    assert manager.allocate_slots(new, 0, delay_cache_blocks=True, reserved_blocks=10) == 0
    assert manager.allocate_slots(new, 0, delay_cache_blocks=True, new_computed_blocks=hits) is None
    assert (
        manager.allocate_slots(new, 0, delay_cache_blocks=True, new_computed_blocks=hits, has_scheduled_reqs=False) == 0
    )
    held[0].ref_cnt += 1
    assert manager.allocate_slots(new, 0, delay_cache_blocks=True) is None
    scheduler._parked_reservations.clear()
    assert manager.allocate_slots(new, 0, delay_cache_blocks=True) == 0
    pool.get_new_blocks(4)
    assert manager.allocate_slots(new, 2) is None
    assert manager.allocate_slots(inflight, 2) == 0
    with pytest.raises(ValueError, match="invalid token count"):
        manager.allocate_slots(new, -1, delay_cache_blocks=True)
    # A reservation query after a rejected allocation must not leak the
    # private shortfall into the scheduler's target-only count.
    assert draft.get_num_blocks_to_reserve("another", 4096) == 0
    assert pool.get_num_free_blocks() == 3
    assert manager.block_pool.get_num_free_blocks() == 15


def test_dspark_private_cow_cannot_reach_flat_copy_list(monkeypatch):
    config, layers = _dspark_35b(monkeypatch, prefix=True)
    _, manager, draft = _private_manager(config, layers)
    target = manager.coordinator.single_type_managers[0]
    src, dst = manager.block_pool.get_new_blocks(2)
    target._pending_cow_copies.append((src, dst))
    copies, retained = manager.take_kv_cache_block_copies()
    assert [(c.src_block_id, c.dst_block_id) for c in copies] == [(src.block_id, dst.block_id)]
    assert retained == [src, dst]
    # A future change to draft hit alignment must not silently copy target pages.
    a, b = draft.block_pool.get_new_blocks(2)
    draft._pending_cow_copies.append((a, b))
    with pytest.raises(RuntimeError, match="untagged copy-on-write"):
        manager.take_kv_cache_block_copies()


def test_dspark_private_prefix_lifecycle(monkeypatch):
    config, layers = _dspark_35b(monkeypatch, prefix=True)
    _, manager, draft = _private_manager(config, layers)
    target = manager.block_pool
    pool = draft.block_pool
    req = SimpleNamespace(block_hashes=[b"a" * 32])
    blocks = pool.get_new_blocks(1)
    other = target.get_new_blocks(1)
    assert blocks[0].block_id == other[0].block_id
    pool.cache_full_blocks(req, blocks, 0, 1, draft.block_size, 4)
    assert pool.get_cached_block(req.block_hashes[0], [4]) == blocks
    assert target.get_cached_block(req.block_hashes[0], [4]) is None
    assert pool.is_block_unmaterialized(blocks[0])
    manager.coordinator.new_step_starts()
    assert not pool.is_block_unmaterialized(blocks[0])
    target.free_blocks(other)
    pool.free_blocks(blocks)
    assert manager.reset_prefix_cache()
    assert pool.get_cached_block(req.block_hashes[0], [4]) is None


@pytest.mark.parametrize("source", ["events", "transfer", "pp"])
def test_dspark_private_pool_fallback(monkeypatch, source):
    config, layers = _dspark_35b(monkeypatch)
    config.additional_config["dspark_independent_block_pool"] = True
    if source == "transfer":
        config.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer")
    elif source == "events":
        config.kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    else:
        config.parallel_config.pipeline_parallel_size = 2
    assert _plan(config, layers).kv_cache_groups[-1].manager_cls is DFlashSlidingWindowManager


@pytest.mark.parametrize("unit,span", [(None, 2048), (128, 128), (512, 512), (1024, 1024), (2048, 2048)])
def test_dspark_prefix_unit_constrains_automatic_span(monkeypatch, unit, span):
    config, layers = _dspark_35b(monkeypatch, prefix=True)
    config.cache_config.prefix_match_unit = unit
    plan = _plan(config, layers)
    assert plan.kv_cache_groups[-1].block_size == span
    assert resolve_kv_cache_block_sizes(plan, config) == (4096, span)


@pytest.mark.parametrize("tp,window", [(2, 1152), (4, 2304)])
@pytest.mark.parametrize("replay,prefix", [(True, True), (False, True), (False, False)])
def test_lbhnc_hybrid_pool(monkeypatch, tp, window, replay, prefix):
    config, layers = _hybrid(monkeypatch, tp, replay=replay, prefix=prefix)
    native = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    plan = _plan(config, layers)
    groups = plan.kv_cache_groups
    assert [g.layer_names for g in groups] == [g.layer_names for g in native]
    assert [g.manager_config for g in groups] == [g.manager_config for g in native]
    assert [g.block_size for g in groups] == [BLOCK] * 4 + [window]
    assert resolve_kv_cache_block_sizes(plan, config) == (BLOCK, window if prefix else BLOCK)

    # Full draft keeps the target block table. SWA fits in the target/state slots.
    assert {"draft", "target0"} <= groups[0].kv_cache_specs.keys()
    full = 18 * MIB // tp
    target = REPLAY_PAGE if tp == 2 and replay else BLOCK * 516
    assert {s.page_size_bytes for s in groups[-1].kv_cache_specs.values()} == {target}
    strides = [target] * 15 + [full]
    assert _pool_bytes_per_block_from_builder(DefaultKVCacheConfigBuilder(), config, native) == 16 * full
    slots = {
        (d.offset + i * d.layer_stride, d.block_stride) for d in plan.kv_cache_tensors for i in range(len(d.layers))
    }
    assert sorted(stride for _, stride in slots) == strides
    end = 0
    for offset, stride in sorted(slots):
        assert offset == end
        end += 2 * stride
    assert end == plan.kv_cache_tensors[0].size == 2 * sum(strides)


def test_full_draft_order_does_not_affect_placement(monkeypatch):
    config, layers = _hybrid(monkeypatch)
    groups = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    full = next(g for g in groups if "draft" in g.kv_cache_specs)
    specs = {"draft": full.kv_cache_specs["draft"], **full.kv_cache_specs}
    reordered = [replace(g, kv_cache_specs=specs) if g is full else g for g in groups]
    result = compact_dflash_pages(config, reordered)
    assert [g.layer_names for g in result] == [g.layer_names for g in reordered]
    assert [g.block_size for g in result] == [BLOCK] * 4 + [1152]
    plan = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, result, num_blocks=2)
    assert plan.kv_cache_tensors[0].size == _plan(config, layers).kv_cache_tensors[0].size


def test_independent_window_decode_boundary(monkeypatch):
    config, layers = _hybrid(monkeypatch)
    plan = _plan(config, layers, num_blocks=15)
    scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
    assert (scheduler, hashing) == (BLOCK, BLOCK // 4)
    manager = KVCacheManager(plan, max_model_len=8192, scheduler_block_size=scheduler, hash_block_size=hashing)
    coordinator = manager.coordinator
    pool = manager.block_pool
    request_id = "boundary"
    prompt = 4096
    lookahead = config.speculative_config.num_speculative_tokens
    assert pool.get_num_free_blocks() == 14
    coordinator.allocate_new_blocks(request_id, prompt + lookahead, prompt)
    assert [len(group) for group in coordinator.get_blocks(request_id)] == [1, 1, 1, 1, 4]
    assert pool.get_num_free_blocks() == 6
    # Lookahead crosses the boundary first. The GDN states follow committed tokens.
    coordinator.allocate_new_blocks(request_id, BLOCK + lookahead, BLOCK)
    assert [len(group) for group in coordinator.get_blocks(request_id)] == [2, 1, 1, 1, 5]
    coordinator.allocate_new_blocks(request_id, BLOCK + 1 + lookahead, BLOCK + 1)
    final_tokens = prompt + 2048
    coordinator.allocate_new_blocks(request_id, final_tokens, final_tokens)
    coordinator.remove_skipped_blocks(request_id, final_tokens, num_prompt_tokens=prompt)
    blocks = coordinator.get_blocks(request_id)
    assert [len(group) for group in blocks] == [2, 2, 2, 2, 6]
    assert all(not block.is_null for group in blocks[:-1] for block in group)
    assert sum(not block.is_null for block in blocks[-1]) == 5
    assert pool.get_num_free_blocks() == 1
    for single in coordinator.single_type_managers:
        pool.free_blocks(block for block in single.pop_blocks_for_free(request_id) if not block.is_null)
    assert pool.get_num_free_blocks() == 14


@pytest.mark.parametrize("tp,unit", [(2, None), (4, None), (2, 128), (4, 128), (2, 512)])
def test_prefix_hit_preserves_block_ownership(monkeypatch, tp, unit):
    config, layers = _hybrid(monkeypatch, tp)
    config.cache_config.prefix_match_unit = unit
    plan = _plan(config, layers, num_blocks=64)
    # Leave one prompt token for logits after the final reusable hash.
    boundary = BLOCK + (unit or 0)
    scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
    manager = KVCacheManager(plan, max_model_len=8192, scheduler_block_size=scheduler, hash_block_size=hashing)
    coordinator = manager.coordinator
    request = SimpleNamespace(
        request_id="first",
        num_prompt_tokens=boundary + 1,
        num_computed_tokens=boundary,
        num_tokens=boundary + 1,
        num_in_flight_tokens=0,
        shared_prefix_boundary=None,
        block_hashes=[f"prefix-{i}".encode() for i in range(boundary // hashing)],
    )
    lookahead = config.speculative_config.num_speculative_tokens
    coordinator.allocate_new_blocks("first", boundary + lookahead, boundary)
    coordinator.cache_blocks(request, boundary)
    coordinator.new_step_starts()
    hits, matched, *_ = coordinator.find_longest_cache_hit(request.block_hashes, boundary, boundary + 1)
    assert matched == boundary
    coordinator.allocate_new_computed_blocks("second", hits, matched, 0, boundary + 1)
    coordinator.allocate_new_blocks("second", boundary + 1 + lookahead, boundary + 1)

    if unit:
        # Full attention must copy its partial tail. A retained 4608-token
        # draft page has a partial hit as well, unlike a 512-token split.
        for idx in (0, -1):
            if boundary % plan.kv_cache_groups[idx].block_size:
                first = coordinator.get_blocks("first")[idx][1]
                second = coordinator.get_blocks("second")[idx][1]
                assert not first.is_null and not second.is_null and first.block_id != second.block_id

    # Requests may share a cached block, but only within the same group.
    owners = {}
    for request_id in ("first", "second"):
        for group_id, blocks in enumerate(coordinator.get_blocks(request_id)):
            for block in blocks:
                if not block.is_null:
                    assert owners.setdefault(block.block_id, group_id) == group_id


@pytest.mark.parametrize(
    "tp,unit,span", [(2, BLOCK, BLOCK), (2, 2304, 2304), (4, 1152, 1152), (2, 128, BLOCK), (2, 1152, 1152)]
)
def test_explicit_prefix_unit_preserves_lookup_granularity(monkeypatch, tp, unit, span):
    config, layers = _hybrid(monkeypatch, tp)
    config.cache_config.prefix_match_unit = unit
    plan = _plan(config, layers)
    assert [g.block_size for g in plan.kv_cache_groups] == [BLOCK] * 4 + [span]
    assert resolve_kv_cache_block_sizes(plan, config) == (BLOCK, unit)
    target = plan.kv_cache_groups[0].kv_cache_specs["target0"]
    window = plan.kv_cache_groups[-1].kv_cache_specs["swa0"]
    assert window.page_size_bytes == max(target.page_size_bytes, window.real_page_size_bytes)
    assert plan.kv_cache_tensors[0].size < 2 * 16 * 18 * MIB // tp


@pytest.mark.parametrize("limit,expected", [(4096, BLOCK), (131072, 512)])
def test_long_context_changes_split_cost(monkeypatch, limit, expected):
    config, layers = _hybrid(monkeypatch)
    config.model_config.max_model_len = limit
    config.cache_config.prefix_match_unit = 512
    plan = _plan(config, layers)
    assert plan.kv_cache_groups[-1].block_size == expected
    assert resolve_kv_cache_block_sizes(plan, config) == (BLOCK, 512)


@pytest.mark.parametrize("block_size,window", [(6400, 1280), (3456, 1152), (2432, 2432)])
@pytest.mark.parametrize("unit", [None, 64])
def test_window_cost_uses_bounded_tail(monkeypatch, block_size, window, unit):
    config, layers = _hybrid(monkeypatch, block_size=block_size)
    config.cache_config.prefix_match_unit = unit
    plan = _plan(config, layers)
    groups = plan.kv_cache_groups
    assert [g.block_size for g in groups] == [block_size] * 4 + [window]
    assert resolve_kv_cache_block_sizes(plan, config) == (block_size, unit or window)
    if window < block_size:
        assert groups[-1].kv_cache_specs["swa0"].page_size_bytes == groups[0].kv_cache_specs["target0"].page_size_bytes


def _register_mooncake_views(monkeypatch, config, plan, caches, tp, block_size):
    worker = MooncakeBaseConnectorWorker.__new__(MooncakeBaseConnectorWorker)
    worker.vllm_config = config
    worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    worker.pcp_rank, worker.tp_rank, worker.tp_size, worker.dcp_size = 0, 0, tp, 1
    worker.kv_cache_config = plan
    worker.engine_id, worker.te_rpc_port = "engine-d", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = block_size, "127.0.0.1", 5000
    monkeypatch.setattr(worker, "_register_transfer_buffers", lambda *_: None)
    worker.register_kv_caches(caches)
    return worker.xfer_handshake_metadata


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.parametrize("span", [128, 2048])
def test_dspark_mooncake_private_addresses(monkeypatch, role, span):
    config, layers = _dspark_35b(monkeypatch, prefix=role == "kv_producer")
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeConnectorV2",
        kv_role=role,
        kv_connector_extra_config={"prefill": {"tp_size": 1}, "decode": {"tp_size": 1, "dp_size": 2}},
    )
    config.parallel_config.cp_kv_cache_interleave_size = 16
    config.additional_config["dspark_independent_block_pool"] = True
    if span != 128:
        config.cache_config.prefix_match_unit = span
    plan = _plan(config, layers)
    assert plan.kv_cache_groups[-1].manager_cls is DSparkWindowManager
    assert plan.kv_cache_groups[-1].block_size == span
    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBHNC, [4096] * 3 + [128, 128])
    meta = _register_mooncake_views(monkeypatch, config, plan, caches, 1, 4096)

    # Both pools may hand out ID 1. Check the entire transfer range for each
    # component, including the last kernel page of a packed window.
    target_end: int | None = None
    draft_start: int | None = None
    for i, name in enumerate(meta.layer_names):
        draft = name.startswith("swa")
        assert (meta.group_indices[i] == 4) == draft
        for j, stride in enumerate(meta.block_strides[i]):
            scale = meta.block_size_scales[i][j]
            start = meta.kv_caches_base_addr[i][j] + scale * stride
            assert start == caches[name][j][scale].data_ptr()
            if draft:
                assert scale == span // 128
                draft_start = min(draft_start, start) if draft_start is not None else start
            else:
                end = start + (scale - 1) * stride + meta.block_lens[i][j]
                target_end = max(target_end, end) if target_end is not None else end
    assert target_end is not None and draft_start is not None and target_end <= draft_start


@pytest.mark.parametrize(
    "connector,options",
    [
        ("MooncakeConnectorV2", {"use_layerwise": True}),
        ("MooncakeConnectorV2", {"decode": {"tp_size": 2}}),
        ("MooncakePushConnector", {}),
    ],
)
def test_dspark_private_transfer_fallback(monkeypatch, connector, options):
    config, layers = _dspark_35b(monkeypatch)
    config.additional_config["dspark_independent_block_pool"] = True
    config.kv_transfer_config = KVTransferConfig(
        kv_connector=connector,
        kv_role="kv_consumer",
        kv_connector_extra_config={"prefill": {"tp_size": 1}, "decode": {"tp_size": 1}, **options},
    )
    assert _plan(config, layers).kv_cache_groups[-1].manager_cls is DFlashSlidingWindowManager


def _register(monkeypatch, tp, role, connector, replay):
    config, layers = _hybrid(monkeypatch, tp, replay=replay)
    config.kv_transfer_config = KVTransferConfig(kv_connector=connector, kv_role=role)
    config.parallel_config.cp_kv_cache_interleave_size = 16
    plan = _plan(config, layers, num_blocks=3)
    groups = plan.kv_cache_groups
    kernels = [BLOCK if issubclass(g.manager_cls, MambaManager) else 128 for g in groups]
    caches = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBHNC, kernels)
    _, _, attention_groups = attn_utils._resolve_cache_attention_groups(config, plan, kernels)
    target_names = {name for name in layers if name.startswith("target")}
    target_groups = [g for g in attention_groups if target_names.intersection(g.layer_names)]
    assert [set(g.layer_names) for g in target_groups] == [target_names]
    strides = {name: d.block_stride for d in plan.kv_cache_tensors for name in d.layers}
    assert len({strides[name] for name in target_names}) == 1
    meta = _register_mooncake_views(monkeypatch, config, plan, caches, tp, BLOCK)
    assert set(meta.layer_names) == set(layers)
    group_ids = {name: i for i, group in enumerate(groups) for name in group.layer_names}
    for i, name in enumerate(meta.layer_names):
        assert meta.group_indices[i] == group_ids[name]
        for j, stride in enumerate(meta.block_strides[i]):
            view = caches[name][j]
            scale = meta.block_size_scales[i][j]
            assert scale * stride == strides[name]
            assert meta.kv_caches_base_addr[i][j] + scale * stride == view[scale].data_ptr()
            assert meta.block_lens[i][j] == view[0].nbytes
            assert scale == view.shape[0] // plan.num_blocks
            if name.startswith("swa"):
                assert scale == (1152 if tp == 2 else 2304) // 128
        if name.startswith("state"):
            assert len(caches[name]) == 2 + int(replay)
            assert len(meta.block_strides[i]) == 2  # Replay is decoder-local.
    return caches, meta


@pytest.mark.parametrize(
    "replay,producer_connector,consumer_connector",
    [
        (True, "MooncakeConnectorV2", "MooncakePullConnector"),
        (False, "MooncakePushConnector", "MooncakePushConnector"),
    ],
)
def test_mooncake_unequal_tp_and_isolation(monkeypatch, replay, producer_connector, consumer_connector):
    caches, producer = _register(monkeypatch, 2, "kv_producer", producer_connector, replay)
    _, consumer = _register(monkeypatch, 4, "kv_consumer", consumer_connector, replay)
    p, d = producer.layer_names.index("swa0"), consumer.layer_names.index("swa0")
    # Two small producer blocks and one consumer block cover the same 18 kernel pages.
    local, remote = align_swa_blocks(
        [1],
        [1, 2],
        0,
        0,
        consumer.layer_block_sizes[d],
        producer.layer_block_sizes[p],
        consumer.block_size_scales[d][0],
        producer.block_size_scales[p][0],
        0,
        2304,
    )
    assert local.tolist() == list(range(18, 36))
    assert remote.tolist() == list(range(9, 27))

    # The full draft writes the same block ID as the target. The SWA manager
    # owns a different ID in the same physical slots as QFA and GDN.
    target_scale = BLOCK // 128
    swa_scale = producer.block_size_scales[p][0]
    assert caches["swa0"][0][swa_scale].data_ptr() == caches["target0"][0][target_scale].data_ptr()
    for view in caches["target0"]:
        view[target_scale : 2 * target_scale].fill_(1)
    for view in caches["draft"]:
        view.zero_()
    for view in caches["swa0"]:
        view[2 * swa_scale :].zero_()
    for view in caches["target0"]:
        assert torch.all(view[target_scale : 2 * target_scale] == 1)


def _assert_native(config, layers):
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    assert groups == DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    assert get_dflash_pools(config, groups) is None


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("speculative_config", "method", "mtp"),
        ("cache_config", "kv_cache_layout", "BLHNC"),
        ("quant_config", "enable_qfa_int8_quant", False),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "decode_context_parallel_size", 2),
        (None, "additional_config", {"enable_kvpp": True}),
    ],
)
def test_native_fallback(monkeypatch, section, field, value):
    config, layers = _hybrid(monkeypatch)
    setattr(getattr(config, section) if section else config, field, value)
    _assert_native(config, layers)


@pytest.mark.parametrize(
    "connector,options",
    [
        ("other", {}),
        ("MooncakeConnectorV2", {"kv_connector_module_path": "custom.connector"}),
        ("MooncakeConnectorV2", {"kv_connector_extra_config": {"use_layerwise": True}}),
    ],
)
def test_unsupported_transfer(monkeypatch, connector, options):
    config, layers = _hybrid(monkeypatch)
    config.kv_transfer_config = KVTransferConfig(kv_connector=connector, kv_role="kv_consumer", **options)
    _assert_native(config, layers)


def test_no_savings(monkeypatch):
    config, layers = _hybrid(monkeypatch)
    _assert_native(config, {k: v for k, v in layers.items() if v.is_draft or k in ("state0", "target0")})


@pytest.mark.parametrize("change", [{"dcp_sharded": False}, {"dtype": torch.float16}, {"is_draft": False}])
def test_incompatible_window_keeps_native_placement(monkeypatch, change):
    config, layers = _hybrid(monkeypatch)
    groups = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    window = groups[-1]
    specs = {name: replace(spec, **change) for name, spec in window.kv_cache_specs.items()}
    groups[-1] = replace(window, kv_cache_specs=specs)
    assert compact_dflash_pages(config, groups) is groups
    # A different page size alone must not select DFlash placement.
    specs = {name: replace(spec, page_size_padded=10 * MIB) for name, spec in specs.items()}
    groups[-1] = replace(window, kv_cache_specs=specs)
    assert get_dflash_pools(config, groups) is None


def _adaptive_fixture(monkeypatch, seqs=128):
    from vllm_ascend.core.kv_cache_config_builder import plan_dspark_decode_pools

    config, layers = _dspark_35b(monkeypatch)
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MooncakeConnectorV2",
        kv_role="kv_consumer",
        kv_connector_extra_config={"prefill": {"tp_size": 1}, "decode": {"tp_size": 1, "dp_size": 2}},
    )
    config.parallel_config.cp_kv_cache_interleave_size = 16
    config.additional_config["dspark_independent_block_pool"] = True
    config.scheduler_config.max_num_seqs = seqs
    config.scheduler_config.max_num_batched_tokens = 512
    config.model_config.max_model_len = 262144
    config.max_in_flight_tokens = 1024
    config.cache_config.num_gpu_blocks_override = None
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    return config, builder, groups, plan_dspark_decode_pools


@pytest.mark.parametrize("memory", [42_709_811_200, 20_000_000_000])
def test_dspark_adaptive_capacity(monkeypatch, memory):
    config, builder, groups, planner = _adaptive_fixture(monkeypatch)
    planned = planner(config, [memory], groups)
    percent = planned[-1].draft_pool_percent
    assert percent > 100 and groups[-1].draft_pool_percent == 100
    # A ratio above two exposes transfer code using the target block count.
    if memory == 20_000_000_000:
        assert percent >= 200
    plan = builder.get_kv_cache_config_from_groups(config, planned, num_blocks=5)
    scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
    manager = KVCacheManager(
        plan,
        max_model_len=262144,
        scheduler_block_size=scheduler,
        hash_block_size=hashing,
        enable_caching=False,
    )
    draft = manager.coordinator.single_type_managers[-1]
    n = 5 * percent // 100
    assert draft.block_pool.num_gpu_blocks == n and manager.block_pool.num_gpu_blocks == 5
    assert draft._target_charge(n) >= 5
    assert plan.num_blocks_per_group(5)[-1] == n
    views = attn_utils.allocate_kv_cache_main(plan, torch.device("cpu"), KVCacheLayout.LBHNC, [4096] * 3 + [128, 128])
    meta = _register_mooncake_views(monkeypatch, config, plan, views, 1, 4096)
    for v in views["target0"]:
        v.fill_(1)
    for i, name in enumerate(meta.layer_names):
        if not name.startswith("swa"):
            continue
        for j, v in enumerate(views[name]):
            assert v.shape[0] == n
            assert meta.block_size_scales[i][j] == 1
            assert meta.kv_caches_base_addr[i][j] + (n - 1) * meta.block_strides[i][j] == v[-1].data_ptr()
            v[-1].zero_()
    assert all(torch.all(v == 1) for v in views["target0"])
    broken = dict(views)
    broken["swa0"] = tuple(v[:-1] for v in views["swa0"])
    with pytest.raises(ValueError, match="draft capacity"):
        _register_mooncake_views(monkeypatch, config, plan, broken, 1, 4096)


def test_dspark_adaptive_fallback(monkeypatch):
    config, _, groups, planner = _adaptive_fixture(monkeypatch, 38)
    # The global planner hook must not read plugin settings for target-only groups.
    target_only = groups[:-1]
    assert planner(SimpleNamespace(), [], target_only) is target_only
    assert planner(config, [42_709_811_200], groups)[-1].draft_pool_percent == 100
    config.scheduler_config.max_num_seqs = 128
    assert planner(config, [1024], groups)[-1].draft_pool_percent == 100
    config.cache_config.num_gpu_blocks_override = 100
    assert planner(config, [42_709_811_200], groups) is groups
    config.cache_config.num_gpu_blocks_override = None
    config.kv_transfer_config.kv_role = "kv_producer"
    producer = planner(config, [42_709_811_200], groups)
    config.kv_transfer_config = None
    local = planner(config, [42_709_811_200], groups)
    assert producer[-1].draft_pool_percent > local[-1].draft_pool_percent > 100


def test_dspark_adaptive_planning_entry(monkeypatch):
    from vllm_ascend.patch.platform import patch_kv_cache_owner_map as owner

    config, _, groups, planner = _adaptive_fixture(monkeypatch)
    captured = []

    def capture(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
        captured.append(global_kv_cache_groups[-1].draft_pool_percent)
        return None, []

    monkeypatch.setattr(owner, "_OriginalPlanKVCache", capture)
    memory = [45_000_000_000, 42_709_811_200]
    owner._plan_kv_cache(config, [], memory, groups)
    owner._plan_kv_cache(config, layer_configs=[], available_memory=memory, global_kv_cache_groups=groups)
    assert captured[0] == captured[1] == planner(config, [min(memory)], groups)[-1].draft_pool_percent
    assert captured[0] > 100
    config.additional_config.clear()
    owner._plan_kv_cache(config, [], memory, groups)
    assert captured[-1] == 100


@pytest.mark.parametrize("steps", [3, 5, 7])
def test_dspark_adaptive_budget(monkeypatch, steps):
    config, builder, groups, planner = _adaptive_fixture(monkeypatch)
    draft = groups[-1]
    params = replace(draft.manager_config.params, num_speculative_tokens=steps, num_lookahead_tokens=steps)
    groups[-1] = replace(draft, manager_config=replace(draft.manager_config, params=params))
    for memory in [36_000_000_000, 42_709_811_200, 58_000_000_000]:
        planned = planner(config, [memory], groups)
        block = builder._get_native_pool_bytes_per_block(config, planned)
        actual = memory // block
        plan = builder.get_kv_cache_config_from_groups(config, planned, num_blocks=actual)
        assert plan.kv_cache_tensors[0].size <= memory
        assert planned[-1].draft_blocks(actual) >= 1 + (512 // (steps + 1) + 2) * 18
