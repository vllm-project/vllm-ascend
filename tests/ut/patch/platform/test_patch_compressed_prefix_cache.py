# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the compressed hybrid partial prefix-cache platform patch."""

from __future__ import annotations

import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import vllm.v1.core.block_pool as block_pool_mod
import vllm.v1.core.kv_cache_utils as kv_cache_utils_mod
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
)
from vllm_ascend.patch.platform import patch_compressed_prefix_cache as patch_mod
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator

pytestmark = pytest.mark.cpu_test

_HAS_UNMATERIALIZED_GUARD = hasattr(block_pool_mod.BlockPool, "is_block_unmaterialized")


@pytest.fixture(autouse=True)
def _init_env():
    register_all_kvcache_specs(None)
    init_none_hash(sha256)


def _make_vllm_config(
    *,
    block_size: int = 32,
    enable_prefix_caching: bool = True,
    dcp: int = 1,
    prefix_match_unit: int | None = None,
    kv_transfer_config=None,
    kv_events_config=None,
    policy: str = "fcfs",
) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=block_size,
            enable_prefix_caching=enable_prefix_caching,
            prefix_match_unit=prefix_match_unit,
            mamba_cache_mode="none",
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        scheduler_config=SimpleNamespace(policy=policy),
        kv_transfer_config=kv_transfer_config,
        kv_events_config=kv_events_config,
    )


def _make_dsv4_ascend_config(
    *,
    physical_block_size: int = 32,
    include_indexer: bool = True,
    num_blocks: int = 2048,
    c128_ratio: int = 128,
    c4_ratio: int = 4,
    swa_window: int = 128,
) -> KVCacheConfig:
    swa_spec = AscendSlidingWindowMLASpec(
        block_size=physical_block_size,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        sliding_window=swa_window,
        model_version="deepseek_v4",
    )
    c4_spec = AscendMLAAttentionSpec(
        block_size=physical_block_size * c4_ratio,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        model_version="deepseek_v4",
        tokens_per_state=c4_ratio,
    )
    c128_spec = AscendMLAAttentionSpec(
        block_size=physical_block_size * c128_ratio,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        model_version="deepseek_v4",
        tokens_per_state=c128_ratio,
    )
    groups = [
        KVCacheGroup.from_layers({"swa": SlidingWindowManager.layer_config(swa_spec, sliding_window=swa_window)}),
        KVCacheGroup.from_layers({"c4": FullAttentionManager.layer_config(c4_spec)}),
        KVCacheGroup.from_layers({"c128": FullAttentionManager.layer_config(c128_spec)}),
    ]
    if include_indexer:
        idx_spec = MLAAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=32,
            dtype=torch.float32,
            model_version="deepseek_v4",
            tokens_per_state=1,
        )
        groups.append(KVCacheGroup.from_layers({"idx": FullAttentionManager.layer_config(idx_spec)}))
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )


def _make_request(request_id: str, tokens: list[int], hash_block_size: int) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def _prefill_and_free(manager: KVCacheManager, request: Request) -> None:
    blocks, hit, junction = manager.get_computed_blocks(request)
    if junction:
        request.shared_prefix_boundary = junction
    remaining = len(request.all_token_ids) - hit
    assert manager.allocate_slots(request, remaining, hit, blocks) is not None
    manager.free(request)
    manager.new_step_starts()


def _make_scheduler_fixture(
    monkeypatch,
    *,
    num_blocks: int,
    async_sched: bool = False,
    max_num_seqs: int = 1,
    max_num_batched_tokens: int = 2048,
    long_prefill_threshold: int = 0,
    reserve_full_isl: bool = True,
    num_spec_tokens: int = 3,
    include_states: bool = True,
):
    from vllm.config import CacheConfig, ObservabilityConfig, SchedulerConfig, VllmConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig

    from vllm_ascend.patch.platform import patch_balance_schedule as bal_mod

    monkeypatch.setattr(
        bal_mod,
        "init_ascend_config",
        lambda _cfg: SimpleNamespace(
            scheduler_config=SimpleNamespace(
                enable_balance_scheduling=False,
                short_request_first_config=SimpleNamespace(enabled=False),
            )
        ),
    )
    monkeypatch.setattr(bal_mod, "_balance_scheduling_enabled", lambda _cfg: False)

    def _grp(names: str, bs: int, tps: int = 0, swa: int = 0) -> KVCacheGroup:
        kw = {"block_size": bs, "num_kv_heads": 1, "head_size": 16, "dtype": torch.float32}
        spec = MLAAttentionSpec(**kw, tokens_per_state=tps) if tps else AttentionSpec(**kw)
        conf = SlidingWindowManager.config(sliding_window=swa) if swa else FullAttentionManager.config()
        return KVCacheGroup(dict.fromkeys(names.split(), spec), conf, bs, spec.dcp_sharded)

    groups = [
        _grp("c4_attn c4_idx" if include_states else "c4_attn", 128, tps=4),
        _grp("c128_attn", 4096, tps=128),
        _grp("swa_0", 32, swa=128),
    ]
    if include_states:
        groups.extend([_grp("swa_1", 32, swa=128), _grp("c4_state", 2, swa=8), _grp("c128_state", 4, swa=128)])
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )
    cfg = VllmConfig.__new__(VllmConfig)
    cfg.additional_config = {}
    cfg.model_config = SimpleNamespace(
        max_model_len=8192,
        is_hybrid=True,
        uses_mrope=False,
        is_encoder_decoder=False,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        multimodal_config=None,
        return_sampling_mask=False,
    )
    cfg.scheduler_config = SchedulerConfig(
        max_model_len=8192,
        is_encoder_decoder=False,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        long_prefill_token_threshold=long_prefill_threshold,
        enable_chunked_prefill=True,
        async_scheduling=async_sched,
        scheduler_reserve_full_isl=reserve_full_isl,
    )
    cfg.parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        data_parallel_index=0,
        data_parallel_size=1,
        decode_context_parallel_size=1,
    )
    cfg.cache_config = CacheConfig(enable_prefix_caching=True, block_size=32)
    cfg.cache_config.num_gpu_blocks = num_blocks
    cfg.cache_config.num_gpu_blocks_override = num_blocks
    cfg.lora_config = None
    cfg.kv_events_config = None
    cfg.ec_events_config = None
    cfg.kv_transfer_config = None
    cfg.ec_transfer_config = None
    cfg.diffusion_config = None
    cfg.watermark_config = None
    cfg.ec_manager_config = SimpleNamespace(get_encoder_cache_manager_obj=lambda: None)
    cfg.profiler_config = SimpleNamespace(profiler=None)
    cfg.aux_output_config = SimpleNamespace(enabled=False)
    cfg.observability_config = ObservabilityConfig()
    cfg.attention_config = SimpleNamespace(hisparse_config=None)
    cfg.speculative_config = SimpleNamespace(
        num_speculative_tokens=num_spec_tokens,
        prefill_skip_draft_verification=False,
        num_speculative_tokens_per_batch_size=None,
        max_num_new_slots_for_drafting=0,
        prefill_context_kv_only=False,
    )
    cfg.speculative_config.speculator_config = MTPSpeculatorConfig(cfg.speculative_config)
    cfg.speculative_config.max_num_new_slots_for_drafting = (
        cfg.speculative_config.speculator_config.max_num_new_slots_for_drafting
    )
    cfg._set_max_num_scheduled_tokens()
    cfg.num_hash_lookahead_tokens = cfg._resolve_num_hash_lookahead_tokens()
    cfg.validate_block_size()

    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, cfg)
    kv_cfg.hash_block_size = hash_bs
    kv_cfg.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(kv_cfg, cfg, sched_bs, hash_bs)
    assert (sched_bs, kv_cfg.cache_hit_alignment_tokens) == (4096, 128)

    sched_cls = AsyncScheduler if async_sched else Scheduler
    sched = sched_cls(
        vllm_config=cfg,
        kv_cache_config=kv_cfg,
        structured_output_manager=SimpleNamespace(accept_tokens=lambda *a, **k: True),
        block_size=sched_bs,
        hash_block_size=hash_bs,
    )
    return sched, hash_bs


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
@pytest.mark.parametrize(
    ("physical_bs", "include_indexer", "expected_sched", "expected_hash", "expected_align"),
    [
        (32, True, 4096, 2, 128),
        (64, True, 8192, 2, 128),
        (128, True, 16384, 2, 128),
        (128, False, 16384, 128, 128),
    ],
)
def test_ascend_dsv4_block_size_and_alignment_resolution(
    physical_bs: int, include_indexer: bool, expected_sched: int, expected_hash: int, expected_align: int
) -> None:
    cfg = _make_dsv4_ascend_config(physical_block_size=physical_bs, include_indexer=include_indexer)
    vllm_cfg = _make_vllm_config(block_size=physical_bs)
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(cfg, vllm_cfg)
    align = resolve_cache_hit_alignment_tokens(cfg, vllm_cfg, sched_bs, hash_bs)
    assert (sched_bs, hash_bs, align) == (expected_sched, expected_hash, expected_align)

    if include_indexer:
        # Explicit incompatible prefix_match_unit (divides all groups, != 128) raises clearly.
        bad_cfg = _make_vllm_config(block_size=physical_bs, prefix_match_unit=2)
        with pytest.raises(ValueError, match="compressed hybrid prefix-cache hits"):
            resolve_kv_cache_block_sizes(cfg, bad_cfg)


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
@pytest.mark.parametrize(
    ("is_v0360", "policy", "kv_transfer", "kv_events", "expected_align"),
    [
        (True, "fcfs", None, None, 128),
        (True, "priority", None, None, 4096),
        (False, "priority", None, None, 128),
        (False, "fcfs", object(), None, 4096),
        (False, "fcfs", None, object(), 4096),
    ],
)
def test_compressed_partial_hits_eligibility_gates(
    monkeypatch, is_v0360: bool, policy: str, kv_transfer, kv_events, expected_align: int
) -> None:
    """Connector, KV events, and v0.36.0 priority scheduling fall back to whole-block alignment."""
    monkeypatch.setattr(patch_mod, "vllm_version_is", lambda ver: is_v0360 and ver == "0.36.0")
    cfg = _make_dsv4_ascend_config(physical_block_size=32, include_indexer=True)
    vllm_cfg = _make_vllm_config(
        block_size=32, policy=policy, kv_transfer_config=kv_transfer, kv_events_config=kv_events
    )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(cfg, vllm_cfg)
    assert sched_bs == 4096
    assert resolve_cache_hit_alignment_tokens(cfg, vllm_cfg, sched_bs, hash_bs) == expected_align


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
def test_partial_hit_cow_alias_preservation_and_unaligned_h_guard() -> None:
    """Verify interior A-aligned CoW, alias preservation across partial->full
    promotion, unaligned H hash isolation, and unmaterialized sibling guard."""
    cfg = _make_dsv4_ascend_config(physical_block_size=32, include_indexer=True, num_blocks=4096)
    vllm_cfg = _make_vllm_config(block_size=32)
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(cfg, vllm_cfg)
    cfg.cache_hit_alignment_tokens = resolve_cache_hit_alignment_tokens(cfg, vllm_cfg, sched_bs, hash_bs)
    manager = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=8192,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )
    assert manager.enable_compressed_partial_hits is True

    # Same-step sibling must not CoW an unmaterialized partial block.
    prefix_1408 = list(range(1, 1409))
    r1 = _make_request("r1", prefix_1408 + [5001, 5002], hash_block_size=hash_bs)
    assert manager.allocate_slots(r1, len(r1.all_token_ids)) is not None
    r_same = _make_request("r_same", prefix_1408 + [6001, 6002], hash_block_size=hash_bs)
    blocks_same, hit_same, _ = manager.get_computed_blocks(r_same)
    assert hit_same == 1408
    assert manager.allocate_slots(r_same, len(r_same.all_token_ids) - hit_same, hit_same, blocks_same) is None
    manager.free(r1)
    manager.new_step_starts()

    # Next step: sibling hits 1408 via CoW copy onto a distinct physical block.
    r2 = _make_request("r2", prefix_1408 + list(range(20000, 23000)), hash_block_size=hash_bs)
    blocks2, hit2, _ = manager.get_computed_blocks(r2)
    assert hit2 == 1408
    src_c128_blk = blocks2.blocks[2][0]
    assert manager.allocate_slots(r2, len(r2.all_token_ids) - hit2, hit2, blocks2) is not None
    cow_c128_blk = manager.get_blocks(r2.request_id).blocks[2][0]
    assert cow_c128_blk.block_id != src_c128_blk.block_id
    copies, retained = manager.take_kv_cache_block_copies()
    assert copies
    manager.block_pool.free_blocks(retained)
    manager.free(r2)
    manager.new_step_starts()

    # True same-block partial->full promotion (prefill 1410 caches 1408 on promo_blk;
    # subsequent decode past 4096 promotes promo_blk while preserving the 1408 alias).
    promo_prefix = list(range(50000, 51408))
    r_promo = _make_request("r_promo", promo_prefix + [5001, 5002], hash_block_size=hash_bs)
    assert manager.allocate_slots(r_promo, len(r_promo.all_token_ids)) is not None
    promo_blk = manager.get_blocks(r_promo.request_id).blocks[2][0]
    assert promo_blk.block_hash_num_tokens == 1408
    r_promo.num_computed_tokens = len(r_promo.all_token_ids)
    r_promo.append_output_token_ids(list(range(60000, 62900)))
    assert manager.allocate_slots(r_promo, 2900) is not None
    assert manager.get_blocks(r_promo.request_id).blocks[2][0].block_id == promo_blk.block_id
    assert promo_blk.block_hash_num_tokens == 4096
    manager.free(r_promo)
    manager.new_step_starts()

    r3 = _make_request("r3", promo_prefix + [7001, 7002], hash_block_size=hash_bs)
    blocks3, hit3, _ = manager.get_computed_blocks(r3)
    assert hit3 == 1408
    assert blocks3.blocks[2][0].block_id == promo_blk.block_id
    r_short = _make_request("r_short", promo_prefix[:64] + [9999] * 64, hash_block_size=hash_bs)
    assert manager.get_computed_blocks(r_short)[1] == 0


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
def test_tail_alignment_cap_swa_fallback_and_cold_miss_short_circuit(monkeypatch) -> None:
    """Verify Ascend tail-alignment cap, SWA fallback preservation, and O(1) cold-miss bypass."""
    # 1. Non-cacheable tail compression reaching scheduler_block_size disables compressed partial hits.
    swa = AscendSlidingWindowMLASpec(
        block_size=8, num_kv_heads=1, head_size=64, dtype=torch.float32, sliding_window=16, model_version="deepseek_v4"
    )
    c128 = AscendMLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        model_version="deepseek_v4",
        tokens_per_state=32,
    )
    tail = AscendIndexerKPoolTailSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float32,
        sliding_window=128,
        compress_ratio=128,
        ring_capacity=128,
    )
    tail_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["swa"], swa),
            KVCacheGroupSpec(["c128"], c128),
            KVCacheGroupSpec(["tail"], tail),
        ],
    )
    coord = AscendHybridKVCacheCoordinator(
        kv_cache_config=tail_cfg,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=128,
        hash_block_size=8,
    )
    assert coord.enable_compressed_partial_hits is False
    assert coord._cache_hit_alignment_tokens == 128

    # 2. SWA learned-junction fallback + O(1) cold-miss short-circuit.
    cfg = _make_dsv4_ascend_config(
        physical_block_size=8, include_indexer=False, num_blocks=512, c4_ratio=4, c128_ratio=32, swa_window=16
    )
    manager = KVCacheManager(
        kv_cache_config=cfg, max_model_len=1024, scheduler_block_size=256, hash_block_size=8, enable_caching=True
    )
    assert manager.coordinator._can_short_circuit_miss is True
    assert all(
        m.scheduler_block_size == 256
        for m in manager.coordinator.single_type_managers
        if isinstance(m, SlidingWindowManager)
    )

    swa_calls = 0
    orig_swa_find = SlidingWindowManager.find_longest_cache_hit

    def _counting_swa(*args, **kwargs):
        nonlocal swa_calls
        swa_calls += 1
        return orig_swa_find(*args, **kwargs)

    monkeypatch.setattr(
        SlidingWindowManager, "find_longest_cache_hit", classmethod(lambda cls, *a, **kw: _counting_swa(*a, **kw))
    )
    assert manager.get_computed_blocks(_make_request("cold", list(range(9000, 9300)), hash_block_size=8))[1:] == (0, 0)
    assert swa_calls == 0

    common = list(range(416))
    _prefill_and_free(manager, _make_request("swa_r1", common + [10001] * 220, hash_block_size=8))
    _prefill_and_free(manager, _make_request("swa_r2", common + [10002] * 220, hash_block_size=8))
    assert (
        manager.get_computed_blocks(_make_request("swa_r3", common[:300] + [10003] * 340, hash_block_size=8))[1] == 256
    )
    assert manager.get_computed_blocks(_make_request("swa_r4", common + [10004] * 220, hash_block_size=8))[1] == 416


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
def test_mamba_isolation_and_dual_lane_reachable_boundaries(monkeypatch) -> None:
    """Mamba partial hits stay isolated; v0.36.0 omits `reachable_boundaries`."""
    # 1. Mamba isolation
    attn = AttentionSpec(block_size=32, num_kv_heads=1, head_size=16, dtype=torch.float32)
    mamba = MambaSpec(shapes=((2, 4),), dtypes=(torch.float32,), block_size=32)
    m_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({"attn": FullAttentionManager.layer_config(attn)}),
            KVCacheGroup.from_layers({"mamba": MambaManager.layer_config(mamba, enable_prefix_caching=True)}),
        ],
    )
    m_mgr = KVCacheManager(
        kv_cache_config=m_cfg, max_model_len=256, scheduler_block_size=32, hash_block_size=8, enable_caching=True
    )
    assert m_mgr.coordinator.enable_partial_hash_hits is True
    assert m_mgr.enable_compressed_partial_hits is False

    owner = _make_request("m_owner", list(range(20)), hash_block_size=8)
    for chunk in (16, 4):
        m_mgr.new_step_starts()
        assert m_mgr.allocate_slots(owner, chunk) is not None
        owner.num_computed_tokens += chunk
        _, ret_copies = m_mgr.take_kv_cache_block_copies()
        m_mgr.block_pool.free_blocks(ret_copies)
    _, ret_ckpts = m_mgr.take_mamba_prefill_checkpoints()
    m_mgr.block_pool.free_blocks(ret_ckpts)
    m_mgr.free(owner)
    m_mgr.new_step_starts()
    assert m_mgr.block_pool.get_num_free_blocks() == 15

    cap_calls: list[int] = []
    monkeypatch.setattr(m_mgr, "_partial_hit_exceeds_pool_capacity", lambda *a, **k: bool(cap_calls.append(1)))
    sib = _make_request("m_sib", list(range(16)) + [9001, 9002, 9003, 9004], hash_block_size=8)
    assert m_mgr.get_computed_blocks(sib, num_extra_tokens=4)[1] == 16
    assert cap_calls == []

    # 2. Dual-lane reachable_boundaries check (v0.36.0 vs main)
    c_cfg = _make_dsv4_ascend_config(
        physical_block_size=8, include_indexer=False, num_blocks=512, c4_ratio=4, c128_ratio=32, swa_window=16
    )
    c_mgr = KVCacheManager(
        kv_cache_config=c_cfg, max_model_len=1024, scheduler_block_size=256, hash_block_size=8, enable_caching=True
    )
    base = list(range(420))
    _prefill_and_free(c_mgr, _make_request("lane_owner", base, hash_block_size=8))
    lane_sib = _make_request("lane_sib", base[:416] + [8888], hash_block_size=8)
    blocks, hit, _ = c_mgr.get_computed_blocks(lane_sib)
    assert hit == 416

    orig_get_num = c_mgr.coordinator.get_num_blocks_to_allocate
    for is_v0360 in (True, False):
        seen: list[dict] = []

        def _spy(*args, _v0360=is_v0360, _seen=seen, **kwargs):
            _seen.append(dict(kwargs))
            if _v0360 and "reachable_boundaries" in kwargs:
                raise TypeError("unexpected keyword argument 'reachable_boundaries'")
            kwargs.pop("reachable_boundaries", None)
            return orig_get_num(*args, **kwargs)

        monkeypatch.setattr(patch_mod, "vllm_version_is", lambda ver, _v0360=is_v0360: _v0360 and ver == "0.36.0")
        monkeypatch.setattr(c_mgr.coordinator, "get_num_blocks_to_allocate", _spy)
        assert (
            c_mgr._partial_hit_exceeds_pool_capacity(
                lane_sib, blocks.blocks, hit, first_step_spec=(64, 4, 5, 6, 1, None)
            )
            is False
        )
        assert seen[1]["num_tokens_main_model"] == hit + 6
        assert ("reachable_boundaries" in seen[1]) is (not is_v0360)


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
@pytest.mark.parametrize(
    ("num_blocks", "async_sched", "long_prefill_threshold", "mark_deferred", "expected_hit"),
    [
        (1780, False, 0, False, 4096),
        (1780, False, 1024, False, 4096),
        (1780, False, 1024, True, 4096),
        (1781, False, 0, False, 6016),
        (3443, True, 0, False, 6016),
    ],
)
def test_default_and_async_scheduler_tight_pool_progress(
    monkeypatch,
    num_blocks: int,
    async_sched: bool,
    long_prefill_threshold: int,
    mark_deferred: bool,
    expected_hit: int,
) -> None:
    """End-to-end tight-pool progress on default Scheduler and AsyncScheduler,
    including a single previously-deferred request (no eligible-count double counting)."""
    from vllm.v1.outputs import ModelRunnerOutput

    sched, hash_bs = _make_scheduler_fixture(
        monkeypatch, num_blocks=num_blocks, async_sched=async_sched, long_prefill_threshold=long_prefill_threshold
    )
    hasher = get_request_block_hasher(hash_bs, sha256, sched.num_hash_lookahead_tokens)
    for rid, length, exp_hit in [("seed", 6017, 0), ("extend", 8064, expected_hit)]:
        req = Request(rid, list(range(length)), SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher)
        sched.add_request(req)
        if mark_deferred and rid == "extend":
            sched.deferred_waiting.add(req)
        for step in range(8):
            out = sched.schedule()
            assert out.num_scheduled_tokens.get(rid, 0) > 0
            if step == 0:
                assert out.scheduled_new_reqs[0].num_computed_tokens == exp_hit
            sched.update_from_output(
                out, ModelRunnerOutput(req_ids=[rid], sampled_token_ids=[[] if req.is_prefill_chunk else [42]])
            )
            if req.is_finished():
                break
        assert list(req.output_token_ids) == [42]
        assert sched.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1


@pytest.mark.skipif(not _HAS_UNMATERIALIZED_GUARD, reason="requires upstream unmaterialized-block tracking")
def test_default_scheduler_two_request_tiny_threshold_spec_decode_no_assert(monkeypatch) -> None:
    """2 eligible requests + K=3 + tiny threshold=2 must not trip upstream spec-decode assert."""
    from vllm.v1.outputs import ModelRunnerOutput

    sched, hash_bs = _make_scheduler_fixture(
        monkeypatch,
        num_blocks=2048,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        long_prefill_threshold=2,
        reserve_full_isl=False,
        include_states=False,
    )
    sched.adaptive_long_prefill_threshold = False
    hasher = get_request_block_hasher(hash_bs, sha256, sched.num_hash_lookahead_tokens)

    prompt = list(range(129))
    seed = Request("seed_t", prompt, SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher)
    sched.add_request(seed)
    for _ in range(10):
        out = sched.schedule()
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=list(out.num_scheduled_tokens),
                sampled_token_ids=[
                    [] if sched.requests[r].is_prefill_chunk else [42] for r in out.num_scheduled_tokens
                ],
            ),
        )
        if not sched.has_request("seed_t"):
            break
    assert not sched.has_request("seed_t")

    sched.add_request(Request("resend", prompt, SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher))
    sched.add_request(
        Request(
            "other", list(range(5000, 5020)), SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher
        )
    )
    out = sched.schedule()
    assert out.num_scheduled_tokens["resend"] == 2
    assert "resend" not in out.scheduled_spec_decode_tokens

    # Permanently insufficient scheduling budget (max_num_scheduled_tokens=3 < 1 + K = 4) must not stall.
    sched_small, hash_bs_s = _make_scheduler_fixture(
        monkeypatch,
        num_blocks=2048,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        long_prefill_threshold=0,
        reserve_full_isl=False,
        include_states=False,
    )
    hasher_s = get_request_block_hasher(hash_bs_s, sha256, sched_small.num_hash_lookahead_tokens)
    seed_s = Request("seed_s", prompt, SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher_s)
    sched_small.add_request(seed_s)
    for _ in range(10):
        out_s = sched_small.schedule()
        sched_small.update_from_output(
            out_s,
            ModelRunnerOutput(
                req_ids=list(out_s.num_scheduled_tokens),
                sampled_token_ids=[
                    [] if sched_small.requests[r].is_prefill_chunk else [42] for r in out_s.num_scheduled_tokens
                ],
            ),
        )
        if not sched_small.has_request("seed_s"):
            break
    assert not sched_small.has_request("seed_s")

    sched_small.max_num_scheduled_tokens = 3
    sched_small.add_request(
        Request("resend_s", prompt, SamplingParams(max_tokens=1, temperature=0), None, block_hasher=hasher_s)
    )
    out_small = sched_small.schedule()
    assert out_small.num_scheduled_tokens["resend_s"] == 3
    assert "resend_s" not in out_small.scheduled_spec_decode_tokens


def test_upgrade_safe_guards_rebind_and_reload(monkeypatch) -> None:
    """Missing upstream symbols, None originals, read-only modules, and reloads stay safe."""
    orig_init = patch_mod._ORIG_HYBRID_COORDINATOR_INIT
    orig_fa_find_fn = patch_mod._ORIG_FULL_ATTENTION_FIND_LONGEST_CACHE_HIT.__func__
    orig_sched = patch_mod._ORIG_SCHEDULER_GET_LOCAL_PREFIX_CACHE_HIT
    reloaded = importlib.reload(patch_mod)
    assert reloaded._ORIG_HYBRID_COORDINATOR_INIT is orig_init
    assert reloaded._ORIG_FULL_ATTENTION_FIND_LONGEST_CACHE_HIT.__func__ is orig_fa_find_fn
    assert reloaded._ORIG_SCHEDULER_GET_LOCAL_PREFIX_CACHE_HIT is orig_sched

    assert reloaded._capture_original(SimpleNamespace(), "missing_attr") is None

    dummy = types.ModuleType("vllm_ascend._test_rebind_probe")
    monkeypatch.setitem(sys.modules, dummy.__name__, dummy)
    reloaded._rebind_imported_symbol("_never_defined", None, object())
    assert not hasattr(dummy, "_never_defined")

    orig_s, new_s = object(), object()
    dummy._target = orig_s  # type: ignore[attr-defined]
    reloaded._rebind_imported_symbol("_target", orig_s, new_s)
    assert dummy._target is new_s  # type: ignore[attr-defined]

    # Missing upstream symbol degrades cleanly without raising.
    monkeypatch.setattr(reloaded, "_partial_hash_hits_enabled", None)
    assert reloaded._apply_patch() is False

    # Native upstream support disables the bridge patch cleanly.
    monkeypatch.undo()
    monkeypatch.setattr(kv_cache_utils_mod, "resolve_partial_hash_hit_alignment", lambda *a, **k: None, raising=False)
    assert reloaded._apply_patch() is False
