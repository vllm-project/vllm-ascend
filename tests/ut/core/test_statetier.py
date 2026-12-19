#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Unit tests for StateTier ("Run Exact, Rest Compressed") configuration & runtime."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.structured_output import StructuredOutputManager

import vllm_ascend.ascend_config as ascend_config_mod
import vllm_ascend.patch.platform.patch_kv_cache_coordinator  # noqa: F401
import vllm_ascend.patch.platform.patch_statetier  # noqa: F401
from vllm_ascend.ascend_config import (
    StateTierConfig,
    is_statetier_active,
    is_statetier_enabled,
    resolve_statetier_active,
    set_statetier_active,
)
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.core.statetier_pool import StateTierGDNManager, StateTierPLEManager, StateTierPool
from vllm_ascend.ops.triton.mamba.statetier import (
    _INITIAL_OP_CAP,
    _OP_RING_SLOTS,
    StateTierBackingLayout,
    StateTierWorkerContext,
    compute_statetier_slab_capacity,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is


def _make_hashes(prefix: str, count: int) -> list[BlockHash]:
    return [BlockHash(f"{prefix}_{i}".encode().ljust(32, b"\x00")[:32]) for i in range(count)]


def _make_pool(num_blocks: int = 40, block_size: int = 128) -> tuple[BlockPool, StateTierPool]:
    bp = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=block_size, enable_kv_cache_events=False
    )
    pool = StateTierPool(
        block_pool=bp, num_gdn_groups=3, slab_capacity=4, block_size=block_size, hash_block_size=block_size
    )
    bp.statetier_pool = pool  # type: ignore[attr-defined]
    return bp, pool


def _make_hybrid_kv_config(num_blocks: int = 32, block_size: int = 128) -> KVCacheConfig:
    qsa = FullAttentionSpec(block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    gdn = MambaSpec(block_size=block_size, shapes=((3, 64), (4, 16, 64)), dtypes=(torch.bfloat16, torch.float32))
    ple = MambaSpec(block_size=block_size, shapes=((9, 64),), dtypes=(torch.bfloat16,))
    groups = [
        KVCacheGroup.from_layers({"model.layers.0.self_attn": FullAttentionManager.layer_config(qsa)}),
        KVCacheGroup.from_layers(
            {"model.layers.1.linear_attn": MambaManager.layer_config(gdn, enable_prefix_caching=True)}
        ),
        KVCacheGroup.from_layers(
            {"model.layers.2.linear_attn": MambaManager.layer_config(gdn, enable_prefix_caching=True)}
        ),
        KVCacheGroup.from_layers({"model.layers.0.ple": MambaManager.layer_config(ple, enable_prefix_caching=True)}),
    ]
    return KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups)


def test_statetier_config_validation_and_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """StateTierConfig validates typed fields, rejects unknown keys, and resolves pre/post init."""
    assert StateTierConfig().enabled is False
    assert StateTierConfig(enabled=True).enabled is True
    with pytest.raises(ValidationError):
        StateTierConfig(unknown_key=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        StateTierConfig(enabled="not-a-bool")  # type: ignore[arg-type]

    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
    for cfg, expected in (
        (None, False),
        (SimpleNamespace(additional_config=None), False),
        (SimpleNamespace(additional_config={}), False),
        (SimpleNamespace(additional_config={"statetier_config": {"enabled": False}}), False),
        (SimpleNamespace(additional_config={"statetier_config": {"enabled": True}}), True),
    ):
        assert is_statetier_enabled(cfg) is expected  # type: ignore[arg-type]

    fake_global = SimpleNamespace(statetier_config=StateTierConfig(enabled=True))
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", fake_global)
    monkeypatch.setattr(ascend_config_mod, "_is_ascend_config_initialized", lambda cfg: cfg is fake_global)
    assert is_statetier_enabled(None) is True


@pytest.mark.parametrize(
    ("num_v_heads", "conv_dim", "r0_stride"),
    [
        (16, 4096, 1_179_648),  # TP=2 (Atlas A2): 4 * 294,912 B == 1,179,648 B
        (32, 8192, 2_359_296),  # TP=1 (Atlas A5): 4 * 589,824 B == 2,359,296 B
    ],
)
def test_compute_statetier_slab_capacity_exact_4to1(num_v_heads: int, conv_dim: int, r0_stride: int) -> None:
    """compute_statetier_slab_capacity returns 4:1 packing via adapter backing and rejects planar FP8 r5."""

    class _SizedMambaSpec(MambaSpec):
        @property
        def page_size_bytes(self) -> int:
            return r0_stride

    gdn_spec = _SizedMambaSpec(
        block_size=1152, shapes=((3, conv_dim), (num_v_heads, 128, 128)), dtypes=(torch.bfloat16, torch.float32)
    )
    ple_spec = _SizedMambaSpec(block_size=1152, shapes=((9, 8192),), dtypes=(torch.bfloat16,))
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.0.linear_attn"], kv_cache_spec=gdn_spec),
            SimpleNamespace(layer_names=["model.layers.0.ple"], kv_cache_spec=ple_spec),
        ],
        kv_cache_tensors=[],
        num_blocks=16,
    )
    backing = StateTierBackingLayout(
        slot_backing_size=r0_stride * 16 + 73_728 * 16,
        slot_count=10,
        state_stride=r0_stride,
        r0_offset=0,
        r0_page_bytes=r0_stride,
        r1_offset=0,
        r2_offset=0,
        r5_offset=r0_stride * 16,
        r5_stride=73_728,
        r5_page_bytes=73_728,
        gdn_owners=(("model.layers.0.linear_attn", 0, 0),),
        ple_layer_name="model.layers.0.ple",
        supports_r5_ple_checkpoint=True,
    )
    assert compute_statetier_slab_capacity(kv_cfg, backing_layout=backing) == 4  # type: ignore[arg-type]
    ineligible = StateTierBackingLayout(**{**backing.__dict__, "supports_r5_ple_checkpoint": False})
    assert compute_statetier_slab_capacity(kv_cfg, backing_layout=ineligible) is None  # type: ignore[arg-type]
    with patch("vllm_ascend.models.qwen4_exp.cache_config.resolve_qwen4_statetier_backing", return_value=None):
        assert compute_statetier_slab_capacity(kv_cfg) is None  # type: ignore[arg-type]


def test_qwen4_adapter_declares_r5_ple_compatibility() -> None:
    """Qwen4KVCacheLayout exposes per-block r5 / PLE compatibility without leaking into core pool."""
    from vllm_ascend.models.qwen4_exp.cache_config import (
        PLE,
        QSA_COMPRESSED,
        Qwen4KVCacheLayout,
        resolve_qwen4_statetier_backing,
    )

    def make_layout(qsa_dtype: torch.dtype) -> Qwen4KVCacheLayout:
        owners: Any = (
            SimpleNamespace(
                layer_name="l0.compressed_key_cache", role=QSA_COMPRESSED, spec=SimpleNamespace(dtype=qsa_dtype)
            ),
            SimpleNamespace(layer_name="l0.ple", role=PLE, spec=SimpleNamespace(dtype=torch.bfloat16)),
        )
        return Qwen4KVCacheLayout(
            regions=(),
            owners=owners,
            slot_count=2,
            slot_backing_size=1024,
            alignment=64,
            num_blocks=4,
            private_qsa_regions={},
            backing_size=2048,
        )

    per_block_layout = make_layout(torch.bfloat16)
    assert per_block_layout.supports_per_block_r5 is True
    assert per_block_layout.supports_r5_ple_checkpoint is True

    planar_fp8_layout = make_layout(torch.uint8)
    assert planar_fp8_layout.supports_per_block_r5 is False
    assert planar_fp8_layout.supports_r5_ple_checkpoint is False
    dummy_cfg = SimpleNamespace(kv_cache_groups=[], num_blocks=4)
    with patch("vllm_ascend.models.qwen4_exp.cache_config.build_qwen4_kv_cache_layout", return_value=planar_fp8_layout):
        assert resolve_qwen4_statetier_backing(dummy_cfg) is None  # type: ignore[arg-type]


def test_statetier_pool_packing_accounting_and_eviction() -> None:
    """Verify 4:1 slab packing, reclaimable accounting, pinning, GDS eviction, and reset."""
    bp, pool = _make_pool(num_blocks=40)
    initial_free = bp.free_block_queue.num_free_blocks
    assert initial_free == 39

    units, qsa_sets = [], []
    for i in range(4):
        qsa = bp.get_new_blocks(2)
        hashes = _make_hashes(f"u{i}", 2)
        unit = pool.create_checkpoint(hashes[1], 256, qsa, hashes)
        assert unit is not None
        units.append(unit)
        qsa_sets.append(qsa)

    assert len(pool.slabs) == 1 and len(pool.partial_slabs) == 0
    assert bp.free_block_queue.num_free_blocks == initial_free - 4 * 2 - 3

    for qsa in qsa_sets:
        bp.free_blocks(reversed(qsa))
    u0_hash = _make_hashes("u0", 2)[1]
    assert bp.get_num_free_blocks() == initial_free and pool.lookup(u0_hash) is None
    pool.new_step_starts()
    assert pool.lookup(u0_hash) is units[0]

    pool.pin_unit(units[0])
    assert bp.get_num_free_blocks() == initial_free - 2 - 3
    pool.unpin_unit(units[0])
    assert bp.get_num_free_blocks() == initial_free

    for u in units[:3]:
        pool.on_hit(u)
        pool.on_hit(u)

    # Demand more than physically idle queue -> triggers transparent eviction of lowest-priority units[3].
    demand = bp.free_block_queue.num_free_blocks + 2
    alloc = bp.get_new_blocks(demand)
    assert len(alloc) == demand and units[3].evicted is True and units[0].evicted is False
    bp.free_blocks(reversed(alloc))
    assert bp.reset_prefix_cache() is True
    assert len(pool.hash_to_unit) == 0 and len(pool.slabs) == 0
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_pool_prefix_tree_split_and_reparent() -> None:
    """Inserting an intermediate ancestor splits exclusive QSA blocks cleanly."""
    bp, pool = _make_pool(num_blocks=32)
    initial_free = bp.free_block_queue.num_free_blocks
    qsa = bp.get_new_blocks(4)
    hashes = _make_hashes("tree", 4)

    deep = pool.create_checkpoint(hashes[3], 512, qsa, hashes)
    assert deep is not None and len(deep.exclusive_qsa_blocks) == 4
    mid = pool.create_checkpoint(hashes[1], 256, qsa, hashes)
    assert mid is not None and deep.parent is mid and deep in mid.children
    assert len(mid.exclusive_qsa_blocks) == 2 and len(deep.exclusive_qsa_blocks) == 2 and deep.delta_tokens == 256

    bp.free_blocks(reversed(qsa))
    pool.pin_unit(deep)
    assert pool.num_evictable_blocks() == 0
    pool.unpin_unit(deep)
    assert bp.get_num_free_blocks() == initial_free

    pool.clear_all()
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_managers_zero_block_ple_and_guards() -> None:
    """GDN allocates 1 block/req with zeroing tracking; PLE mirrors GDN0 at 0 blocks and rejects early arrival."""
    bp, _ = _make_pool(num_blocks=16)
    bp.statetier_pool = None  # type: ignore[attr-defined]
    initial_free = bp.free_block_queue.num_free_blocks

    spec = SimpleNamespace(block_size=128, dcp_sharded=False, manager_config=SimpleNamespace(params=None))
    gdn0 = StateTierGDNManager(
        spec,
        block_pool=bp,
        enable_caching=True,
        kv_cache_group_id=1,
        scheduler_block_size=128,
        needs_kv_cache_zeroing=True,
    )
    ple = StateTierPLEManager(
        spec, block_pool=bp, gdn0_manager=gdn0, enable_caching=True, kv_cache_group_id=4, scheduler_block_size=128
    )
    assert StateTierGDNManager.find_longest_cache_hit([], 256, [1], bp) == (([],), 0)

    # PLE arriving before GDN0 must raise loudly.
    with pytest.raises(AssertionError, match="Expected 1 GDN0 running block"):
        ple.allocate_new_blocks("r_early", 128, 128)

    assert gdn0.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 1
    assert ple.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 0

    gdn_blks = gdn0.allocate_new_blocks("r1", 128, 128)
    ple_blks = ple.allocate_new_blocks("r1", 128, 128)
    assert len(gdn_blks) == 1 and ple_blks == gdn_blks and gdn0.new_block_ids == [gdn_blks[0].block_id]
    assert bp.free_block_queue.num_free_blocks == initial_free - 1

    # Second call for the same request is a no-op; external alloc with record_for_zeroing=False skips zero list.
    assert gdn0.allocate_new_blocks("r1", 256, 256) == [] and ple.allocate_new_blocks("r1", 256, 256) == []
    assert gdn0.get_num_blocks_to_allocate("r1", 256, [], 128, 128, 256) == 0
    gdn0.allocate_external_computed_blocks("r2", 0, 128, record_for_zeroing=False)
    assert len(gdn0.req_to_blocks["r2"]) == 1 and len(gdn0.new_block_ids) == 1

    assert ple.pop_blocks_for_free("r1") == []
    assert bp.free_block_queue.num_free_blocks == initial_free - 2
    gdn0.free("r1")
    gdn0.free("r2")
    assert bp.free_block_queue.num_free_blocks == initial_free


def _make_worker_vllm_cfg(
    *,
    statetier_enabled: bool = True,
    enable_prefix_caching: bool = True,
    use_replayssm: bool = False,
    dcp_size: int = 1,
    pcp_size: int = 1,
    block_size: int = 1152,
    max_model_len: int = 32768,
) -> Any:
    cache_cfg = SimpleNamespace(
        enable_prefix_caching=enable_prefix_caching,
        use_replayssm=use_replayssm,
        block_size=block_size,
        prefix_cache_retention_interval=None,
    )
    return SimpleNamespace(
        additional_config={"statetier_config": {"enabled": statetier_enabled}},
        cache_config=cache_cfg,
        model_config=SimpleNamespace(
            architecture="Qwen4ExpForCausalLM", dtype=torch.bfloat16, max_model_len=max_model_len
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=pcp_size,
            pipeline_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        compilation_config=SimpleNamespace(static_forward_context={}),
        attention_config=SimpleNamespace(indexer_kv_dtype="bf16", hisparse_config=None),
        speculative_config=None,
        max_in_flight_tokens=max_model_len,
    )


def test_get_mamba_cache_mode_with_statetier() -> None:
    """get_mamba_cache_mode stays 'align' until StateTier is layout-verified active."""
    cfg_on = SimpleNamespace(enable_prefix_caching=True)
    cfg_off = SimpleNamespace(enable_prefix_caching=False)
    # Unresolved _statetier_active conservatively keeps native "align" mode.
    assert get_mamba_cache_mode(cfg_on) == "align"  # type: ignore[arg-type]
    assert get_mamba_cache_mode(cfg_off) == "none"  # type: ignore[arg-type]

    set_statetier_active(cfg_on, False)
    assert get_mamba_cache_mode(cfg_on) == "align"  # type: ignore[arg-type]
    set_statetier_active(cfg_on, True)
    assert get_mamba_cache_mode(cfg_on) == "none"  # type: ignore[arg-type]
    set_statetier_active(cfg_off, True)
    assert get_mamba_cache_mode(cfg_off) == "none"  # type: ignore[arg-type]


def test_statetier_unresolved_and_ineligible_layouts_preserve_native_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unresolved capacity and ineligible layouts retain native MambaManager quotas, widths, caching, and 'align'."""
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
    monkeypatch.setattr(ascend_config_mod, "_INIT_VLLM_CONFIG", None)
    mgr_cfg = SimpleNamespace(
        params=MambaManager.Params(
            enable_prefix_caching=True, num_speculative_blocks=2, num_prefill_checkpoint_blocks=1
        )
    )

    # Before layout capacity is verified (_statetier_active unset), keep native budgets & widths.
    unresolved_cfg = _make_worker_vllm_cfg(block_size=1152)
    assert is_statetier_active(unresolved_cfg) is False
    assert MambaManager.max_allocated_blocks_per_request(mgr_cfg, 1152, False, unresolved_cfg) == 5
    assert MambaManager.max_num_blocks_per_req(mgr_cfg, 1152, False, unresolved_cfg, 32768) == 31
    assert get_mamba_cache_mode(unresolved_cfg.cache_config) == "align"

    # Once layout resolution rejects (ReplaySSM / DCP>1 / PCP>1 / ineligible backing), keep native fallback.
    dummy_kv = SimpleNamespace(kv_cache_groups=[], kv_cache_tensors=[], num_blocks=16)
    for bad_cfg, mock_cap in (
        (_make_worker_vllm_cfg(), None),
        (_make_worker_vllm_cfg(use_replayssm=True), 4),
        (_make_worker_vllm_cfg(dcp_size=2), 4),
        (_make_worker_vllm_cfg(pcp_size=2), 4),
        (_make_worker_vllm_cfg(statetier_enabled=False), 4),
    ):
        with patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=mock_cap):
            assert resolve_statetier_active(bad_cfg, dummy_kv) is False
        assert is_statetier_active(bad_cfg) is False
        assert MambaManager.max_allocated_blocks_per_request(mgr_cfg, 1152, False, bad_cfg) == 5
        assert MambaManager.max_num_blocks_per_req(mgr_cfg, 1152, False, bad_cfg, 32768) == 31
        assert get_mamba_cache_mode(bad_cfg.cache_config) == "align"

    # Only after layout resolution confirms slab_capacity >= 1 do quotas/widths shrink (and DCP-sharded still native).
    active_cfg = _make_worker_vllm_cfg()
    with patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=4):
        assert resolve_statetier_active(active_cfg, dummy_kv) is True
    assert is_statetier_active(active_cfg) is True
    assert MambaManager.max_allocated_blocks_per_request(mgr_cfg, 1152, False, active_cfg) == 3
    assert MambaManager.max_num_blocks_per_req(mgr_cfg, 1152, False, active_cfg, 32768) == 3
    assert MambaManager.max_allocated_blocks_per_request(mgr_cfg, 1152, True, active_cfg) == 5
    assert get_mamba_cache_mode(active_cfg.cache_config) == "none"

    # MambaManager.__init__ must preserve enable_caching=True when StateTier is enabled globally.
    bp, _ = _make_pool(num_blocks=8)
    mamba_group = SimpleNamespace(
        block_size=128,
        dcp_sharded=False,
        manager_config=SimpleNamespace(
            params=MambaManager.Params(enable_prefix_caching=True, num_speculative_blocks=0)
        ),
    )
    with patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True):
        mgr = MambaManager(
            mamba_group, block_pool=bp, enable_caching=True, kv_cache_group_id=1, scheduler_block_size=128
        )
        assert mgr.enable_caching is True


@pytest.mark.parametrize(
    ("slot_count", "expected_cols", "expected_quota", "expected_mode", "expected_active"),
    [
        (7, 31, 4, "align", False),  # TP1 cap=4, ple_r5_slots=2 -> 4*2=8 > 7 -> native 31 cols & fallback
        (10, 3, 3, "none", True),  # TP1 cap=4, ple_r5_slots=2 -> 4*2=8 <= 10 -> StateTier 3 cols
    ],
)
def test_statetier_independent_worker_first_table_sizing_by_capacity(
    monkeypatch: pytest.MonkeyPatch,
    slot_count: int,
    expected_cols: int,
    expected_quota: int,
    expected_mode: str,
    expected_active: bool,
) -> None:
    """Independent worker with unset _statetier_active resolves real capacity before first block-table sizing."""
    from contextlib import nullcontext

    import vllm_ascend.worker.v2.model_runner as mr_mod
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
    monkeypatch.setattr(ascend_config_mod, "_INIT_VLLM_CONFIG", None)

    r0_stride = 2_359_296
    block_size = 1152
    max_model_len = 32768
    qsa = FullAttentionSpec(block_size=block_size, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    gdn = MambaSpec(block_size=block_size, shapes=((3, 8192), (32, 128, 128)), dtypes=(torch.bfloat16, torch.float32))
    ple = MambaSpec(block_size=block_size, shapes=((9, 8192),), dtypes=(torch.bfloat16,))
    groups = [
        KVCacheGroup.from_layers({"model.layers.0.self_attn": FullAttentionManager.layer_config(qsa)}),
        KVCacheGroup.from_layers(
            {
                "model.layers.1.linear_attn": MambaManager.layer_config(
                    gdn, enable_prefix_caching=True, num_speculative_blocks=2
                )
            }
        ),
        KVCacheGroup.from_layers(
            {"model.layers.0.ple": MambaManager.layer_config(ple, enable_prefix_caching=True, num_speculative_blocks=2)}
        ),
    ]
    kv_cfg = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    backing = StateTierBackingLayout(
        slot_backing_size=r0_stride * 16 + 73_728 * 16,
        slot_count=slot_count,
        state_stride=r0_stride,
        r0_offset=0,
        r0_page_bytes=r0_stride,
        r1_offset=0,
        r2_offset=0,
        r5_offset=r0_stride * 16,
        r5_stride=73_728,
        r5_page_bytes=73_728,
        gdn_owners=(("model.layers.1.linear_attn", 1, 0),),
        ple_layer_name="model.layers.0.ple",
        supports_r5_ple_checkpoint=True,
    )

    # Fresh independent worker CacheConfig with NO pre-populated _statetier_active flag.
    vllm_cfg = _make_worker_vllm_cfg(block_size=block_size)
    assert not hasattr(vllm_cfg.cache_config, "_statetier_active")
    # Unresolved pre-init state must keep native 31-col width, native quota 4, and "align" mode.
    assert groups[1].block_table_width(vllm_cfg, max_model_len) == 31
    assert groups[1].max_allocated_blocks_per_request(vllm_cfg) == 4
    assert get_mamba_cache_mode(vllm_cfg.cache_config) == "align"

    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.vllm_config = vllm_cfg
    state.cache_config = vllm_cfg.cache_config
    sentinel_ctx = object()
    state.prefix_caching = True
    state._mamba_ctx = sentinel_ctx  # type: ignore[assignment]
    state._mamba_state_copy_funcs = sentinel_ctx  # type: ignore[assignment]
    state._mamba_num_accepted_tokens_batch = sentinel_ctx  # type: ignore[assignment]

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.vllm_config = vllm_cfg
    runner.cache_config = vllm_cfg.cache_config
    runner.model_config = vllm_cfg.model_config
    runner.parallel_config = vllm_cfg.parallel_config
    runner.compilation_config = vllm_cfg.compilation_config
    runner.ascend_config = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(enabled=False, use_fused_copy_sfa=False),
        statetier_config=StateTierConfig(enabled=True),
    )
    runner.speculator = None
    runner.is_last_pp_rank = True
    runner.pcp_manager = None
    runner.max_num_reqs = 16
    runner.max_num_tokens = 128
    runner.attn_groups = []
    runner.block_tables = SimpleNamespace(block_tables=[])  # type: ignore[assignment]
    runner.model_state = state  # type: ignore[assignment]
    runner.device = torch.device("cpu")
    runner.statetier_ctx = None
    runner.jit_warmup_registry = None

    observed: dict[str, Any] = {}

    def _fake_upstream_init(allocation_config: KVCacheConfig, _alloc_ctx: Any = None) -> None:
        # Mirror patch_model_runner.py:76 -> BlockTables -> model_state.initialize_kv_cache order.
        runner.kv_cache_config = allocation_config
        observed["widths"] = [
            g.block_table_width(runner.vllm_config, max_model_len) for g in allocation_config.kv_cache_groups
        ]
        observed["quotas"] = [
            g.max_allocated_blocks_per_request(runner.vllm_config) for g in allocation_config.kv_cache_groups
        ]
        observed["mode_at_table_alloc"] = get_mamba_cache_mode(runner.cache_config)
        runner.model_state.initialize_kv_cache(allocation_config, None)  # type: ignore[arg-type]

    runner._initialize_kv_cache_upstream = _fake_upstream_init  # type: ignore[method-assign]
    runner._has_target_flashmla_attention = lambda: False  # type: ignore[method-assign]

    ctx_created: list[bool] = []

    class _FakeWorkerCtx:
        def __init__(self, **_kwargs: Any) -> None:
            ctx_created.append(True)
            self.enabled = True

    with (
        patch("vllm_ascend.models.qwen4_exp.cache_config.resolve_qwen4_statetier_backing", return_value=backing),
        patch.object(mr_mod, "configure_dspark_kv_transfer"),
        patch.object(mr_mod, "get_resident_dspark_layer_names", return_value=set()),
        patch.object(mr_mod, "get_layerwise_reuse_layout", return_value=None),
        patch.object(mr_mod, "is_hisparse_ascendstore_enabled", return_value=False),
        patch.object(mr_mod, "graph_manager_wrapper", return_value=nullcontext()),
        patch.object(mr_mod, "initialize_kernel_block_table_buffers"),
        patch.object(mr_mod, "bind_dspark_context_receiver"),
        patch.object(mr_mod, "prepare_v41_source_rope"),
        patch.object(mr_mod, "uses_a5_packed_cache", return_value=False),
        patch("vllm_ascend.ops.kda_state_copy_plan.initialize_kda_state_copy"),
        patch("vllm.v1.worker.gpu.model_states.mamba_hybrid.MambaHybridModelState.initialize_kv_cache"),
        patch("vllm_ascend.ops.triton.mamba.statetier.StateTierWorkerContext", _FakeWorkerCtx),
    ):
        runner.initialize_kv_cache(kv_cfg)

    assert observed["widths"][1] == expected_cols and observed["widths"][2] == expected_cols
    assert observed["quotas"][1] == expected_quota and observed["quotas"][2] == expected_quota
    assert observed["mode_at_table_alloc"] == expected_mode
    assert get_mamba_cache_mode(runner.cache_config) == expected_mode
    assert state.prefix_caching is (not expected_active)
    assert (state._mamba_ctx is None) is expected_active
    assert (runner.statetier_ctx is not None) is expected_active
    assert len(ctx_created) == (1 if expected_active else 0)

    # Coordinator with the exact same layout & backing agrees 100% with the independent worker.
    with (
        patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True),
        patch("vllm_ascend.models.qwen4_exp.cache_config.resolve_qwen4_statetier_backing", return_value=backing),
    ):
        coord = AscendHybridKVCacheCoordinator(
            kv_cache_config=kv_cfg,
            max_model_len=max_model_len,
            max_in_flight_tokens=max_model_len,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
        )
    assert (coord.statetier_pool is not None) is expected_active
    assert isinstance(coord.single_type_managers[1], StateTierGDNManager if expected_active else MambaManager)
    if not expected_active:
        assert coord.single_type_managers[1].enable_caching is True
        assert coord.take_statetier_ops() == ([], [], [])


def test_native_hybrid_coordinator_statetier_on_and_off() -> None:
    """Real AscendHybridKVCacheCoordinator routes hits when ON and stays native when OFF or ineligible."""
    kv_cfg = _make_hybrid_kv_config(num_blocks=32, block_size=128)
    coord_kwargs: dict[str, Any] = {
        "kv_cache_config": kv_cfg,
        "max_model_len": 1024,
        "max_in_flight_tokens": 1024,
        "enable_caching": True,
        "enable_kv_cache_events": False,
        "dcp_world_size": 1,
        "scheduler_block_size": 128,
        "hash_block_size": 128,
    }

    # Disabled StateTier keeps native MambaManager and leaves statetier_pool=None.
    with patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=False):
        off_coord = AscendHybridKVCacheCoordinator(**coord_kwargs)
        assert off_coord.statetier_pool is None
        assert isinstance(off_coord.single_type_managers[1], MambaManager)
        assert off_coord.single_type_managers[1].enable_caching is True

    # Enabled StateTier with ineligible layout (or DCP>1) falls back cleanly with native MambaManager caching intact.
    with (
        patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True),
        patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=None),
    ):
        fb_coord = AscendHybridKVCacheCoordinator(**coord_kwargs)
        assert fb_coord.statetier_pool is None
        assert isinstance(fb_coord.single_type_managers[1], MambaManager)
        assert fb_coord.single_type_managers[1].enable_caching is True

    with (
        patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True),
        patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=4),
    ):
        dcp_coord = AscendHybridKVCacheCoordinator(**{**coord_kwargs, "dcp_world_size": 2})
        assert dcp_coord.statetier_pool is None
        assert isinstance(dcp_coord.single_type_managers[1], MambaManager)
        assert dcp_coord.single_type_managers[1].enable_caching is True

    # Enabled StateTier installs StateTierGDN/PLE managers and delegates hits natively via attention_groups.
    with (
        patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True),
        patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=4),
    ):
        coord = AscendHybridKVCacheCoordinator(**coord_kwargs)
        assert coord.statetier_pool is not None
        assert isinstance(coord.single_type_managers[1], StateTierGDNManager)
        assert isinstance(coord.single_type_managers[3], StateTierPLEManager)
        assert any(g.manager_cls is StateTierGDNManager and g.group_ids == [1, 2, 3] for g in coord.attention_groups)

        hashes = _make_hashes("coord", 3)
        req1 = SimpleNamespace(request_id="req1", block_hashes=hashes)
        qsa_blks = coord.block_pool.get_new_blocks(3)
        coord.block_pool.cache_full_blocks(req1, qsa_blks, 0, 3, 128, 0)  # type: ignore[arg-type]
        coord.single_type_managers[0].req_to_blocks["req1"] = qsa_blks
        for g in (1, 2):
            coord.single_type_managers[g].allocate_new_blocks("req1", 256, 256)

        # Snapshot at 256 tokens (QSA has 384 cached, StateTier has 256 -> reconciled hit must trim QSA to 2 blocks).
        coord.statetier_maybe_snapshot(req1, step_end_tokens=256, num_tokens_to_cache=256)
        restores, snapshots, pinned = coord.take_statetier_ops()
        assert len(restores) == 0 and len(snapshots) == 1 and len(snapshots[0]) == 5 and len(pinned) == 1
        for u in pinned:
            coord.statetier_pool.unpin_unit(u)

        # Same-step snapshot is invisible until new_step_starts().
        assert coord.find_longest_cache_hit(hashes, 384)[1] == 0
        coord.new_step_starts()
        hit_blocks, hit_len, uncached_common = coord.find_longest_cache_hit(hashes, 384)
        assert hit_len == 256 and len(hit_blocks[0]) == 2 and all(hit_blocks[g] == [] for g in (1, 2, 3))
        assert uncached_common == 128

        per_blocks, per_lens = coord.find_longest_cache_hit_per_group(hashes, 384)
        assert per_lens == (384, 256, 256, 256) and len(per_blocks[0]) == 3

        # Pin / abort / restore op emission.
        req2 = SimpleNamespace(request_id="req2", block_hashes=hashes)
        u = coord.statetier_try_pin_hit(req2, 256)
        assert u is not None and u.pin_count == 1
        coord.statetier_abort_hit(u)
        assert u.pin_count == 0
        for g in (1, 2):
            coord.single_type_managers[g].allocate_new_blocks("req2", 256, 256)
        u = coord.statetier_try_pin_hit(req2, 256)
        assert u is not None
        coord.statetier_emit_restore("req2", u)
        restores, snapshots, pinned = coord.take_statetier_ops()
        assert len(restores) == 1 and len(snapshots) == 0 and restores[0][-1] == u.sub_slot
        for unit in pinned:
            coord.statetier_pool.unpin_unit(unit)


def test_statetier_kv_cache_manager_allocate_slots_rollback() -> None:
    """KVCacheManager.allocate_slots aborts and unpins StateTier hits on both None return and exceptions."""
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    init_none_hash(sha256)
    kv_cfg = _make_hybrid_kv_config(num_blocks=32, block_size=16)
    with (
        patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True),
        patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=4),
    ):
        kv_mgr = KVCacheManager(
            kv_cache_config=kv_cfg,
            max_model_len=128,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
    coord: Any = kv_mgr.coordinator
    assert coord.statetier_pool is not None

    block_hasher = get_request_block_hasher(16, sha256)
    req_seed = Request(
        request_id="r_seed",
        prompt_token_ids=list(range(1, 33)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=block_hasher,
    )
    assert kv_mgr.allocate_slots(req_seed, num_new_tokens=32) is not None
    _, snapshots, pinned = kv_mgr.take_statetier_ops()  # type: ignore[attr-defined]
    assert len(snapshots) == 1 and len(pinned) == 1
    kv_mgr.unpin_statetier_units(pinned)  # type: ignore[attr-defined]
    coord.new_step_starts()

    unit = coord.statetier_pool.lookup(req_seed.block_hashes[1])
    assert unit is not None and unit.pin_count == 0

    req_hit = Request(
        request_id="r_hit",
        prompt_token_ids=list(range(1, 49)),
        sampling_params=SamplingParams(max_tokens=16),
        pooling_params=None,
        block_hasher=block_hasher,
    )
    computed_blocks, num_computed = kv_mgr.get_computed_blocks(req_hit)[:2]
    assert num_computed == 32

    # Path 1: allocation returns None (e.g. OOM) -> must unpin hit and emit no ops.
    with patch.object(kv_mgr.block_pool, "get_num_free_blocks", return_value=0):
        res = kv_mgr.allocate_slots(
            req_hit,
            num_new_tokens=16,
            num_new_computed_tokens=num_computed,
            new_computed_blocks=computed_blocks,
        )
    assert res is None and unit.pin_count == 0 and coord.take_statetier_ops() == ([], [], [])

    # Path 2: underlying allocation raises -> must unpin hit before re-raising.
    with (
        patch.object(coord, "allocate_new_blocks", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        kv_mgr.allocate_slots(
            req_hit,
            num_new_tokens=16,
            num_new_computed_tokens=num_computed,
            new_computed_blocks=computed_blocks,
        )
    assert unit.pin_count == 0 and coord.take_statetier_ops() == ([], [], [])


def test_statetier_real_scheduler_end_to_end_and_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Real vLLM Scheduler activates StateTier end-to-end when eligible and stays 100% native on ineligible layouts."""
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import Request

    from tests.ut.distributed.kv_transfer.kv_connector_utils import (
        create_model_runner_output,
        create_vllm_config,
    )

    init_none_hash(sha256)
    block_hasher = get_request_block_hasher(16, sha256)

    def _make_req(req_id: str, num_tokens: int) -> Request:
        return Request(
            request_id=req_id,
            prompt_token_ids=list(range(1, num_tokens + 1)),
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            block_hasher=block_hasher,
        )

    def _build_real_scheduler(*, slab_capacity: int | None) -> Scheduler:
        def _finalize(**kwargs: Any) -> VllmConfig:
            kwargs["model_config"].max_model_len = 128
            kwargs["scheduler_config"].max_model_len = 128
            kwargs["scheduler_config"].max_num_batched_tokens = 128
            kwargs["scheduler_config"].async_scheduling = False
            kwargs["cache_config"].enable_prefix_caching = True
            kwargs["cache_config"].num_gpu_blocks = 64
            kwargs["additional_config"] = {
                "statetier_config": {"enabled": True},
                "runtime_config_path": str(tmp_path / "runtime_config.json"),
                "runtime_report_dir": str(tmp_path / "report"),
                "runtime_config_hot_reload": False,
            }
            return VllmConfig(**kwargs)

        with patch("tests.ut.distributed.kv_transfer.kv_connector_utils.VllmConfig", new=_finalize):
            vllm_cfg = create_vllm_config(max_num_batched_tokens=128, block_size=16)

        kv_cfg = _make_hybrid_kv_config(num_blocks=64, block_size=16)
        monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
        monkeypatch.setattr(ascend_config_mod, "_INIT_VLLM_CONFIG", vllm_cfg)
        with (
            patch("vllm.config.get_current_vllm_config_or_none", return_value=vllm_cfg),
            patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=slab_capacity),
        ):
            return Scheduler(
                vllm_config=vllm_cfg,
                kv_cache_config=kv_cfg,
                block_size=16,
                structured_output_manager=StructuredOutputManager(vllm_cfg),
            )

    # Case 1: Ineligible layout (slab_capacity=None) with statetier_config.enabled=True -> 100% native fallback.
    sched_fb = _build_real_scheduler(slab_capacity=None)
    assert getattr(sched_fb.kv_cache_manager.coordinator, "statetier_pool", None) is None
    assert not hasattr(sched_fb, "deferred_statetier_unpins")
    assert isinstance(sched_fb.kv_cache_manager.coordinator.single_type_managers[1], MambaManager)
    assert sched_fb.kv_cache_manager.coordinator.single_type_managers[1].enable_caching is True
    assert get_mamba_cache_mode(sched_fb.cache_config) == "align"
    req_fb = _make_req("fb-1", 32)
    sched_fb.add_request(req_fb)
    out_fb = sched_fb.schedule()
    assert out_fb.statetier_restores is None and out_fb.statetier_snapshots is None

    # Case 2: Eligible layout (slab_capacity=4) -> real Scheduler emits snapshot, unpins on update, and restores on hit.
    sched_on = _build_real_scheduler(slab_capacity=4)
    coord_on: Any = sched_on.kv_cache_manager.coordinator
    assert coord_on.statetier_pool is not None
    assert hasattr(sched_on, "deferred_statetier_unpins")
    assert sched_on.need_mamba_block_aligned_split is True
    assert sched_on.mamba_has_prefill_checkpoint_blocks is False
    assert sched_on.mamba_prefill_checkpoint_alignment is None
    assert get_mamba_cache_mode(sched_on.cache_config) == "none"

    req1 = _make_req("st-1", 32)
    sched_on.add_request(req1)
    out1 = sched_on.schedule()
    assert out1.statetier_snapshots and len(out1.statetier_snapshots) == 1
    assert out1.statetier_restores is None
    assert len(sched_on.deferred_statetier_unpins) == 1
    sched_on.update_from_output(out1, create_model_runner_output([req1]))
    assert len(sched_on.deferred_statetier_unpins) == 0

    req2 = _make_req("st-2", 48)
    sched_on.add_request(req2)
    out2 = sched_on.schedule()
    assert out2.statetier_restores and len(out2.statetier_restores) == 1


def test_statetier_runtime_patches_and_scheduler_guards() -> None:
    """Verify SchedulerOutput fields, Scheduler @wraps signatures, v0.35.0 spec blocks, and defer_block_free fence."""
    assert hasattr(SchedulerOutput, "statetier_restores")
    assert hasattr(SchedulerOutput, "statetier_snapshots")
    for name in ("__init__", "schedule", "update_from_output"):
        method = getattr(Scheduler, name)
        assert inspect.signature(method) == inspect.signature(inspect.unwrap(method))

    bp, pool = _make_pool(num_blocks=8)
    mamba_group = SimpleNamespace(
        block_size=128,
        dcp_sharded=False,
        manager_config=SimpleNamespace(
            params=MambaManager.Params(enable_prefix_caching=True, num_speculative_blocks=0)
        ),
    )

    from vllm_ascend.patch.platform.patch_statetier import _patch_scheduler

    unpinned: list[Any] = []

    class _FakeScheduler:
        def __init__(self, vllm_config: Any, kv_mgr: Any, *, spec_blocks: int = 99) -> None:
            self.vllm_config = vllm_config
            self.cache_config = vllm_config.cache_config
            self.kv_cache_manager = kv_mgr
            self.has_mamba_layers = True
            self.need_mamba_block_aligned_split = False
            self.mamba_has_prefill_checkpoint_blocks = True
            self.mamba_prefill_checkpoint_alignment: int | None = 128
            self.num_spec_tokens = 3
            self.num_lookahead_tokens = 0
            self._spec_decode_step_blocks = spec_blocks
            self.defer_block_free = True
            self.sched_step_seq = 5
            self.processed_step_seq = 4

        def schedule(self) -> Any:
            return SimpleNamespace(total_num_scheduled_tokens=4)

        def update_from_output(self, *_args: Any) -> str:
            return "ok"

    _patch_scheduler(_FakeScheduler)
    vllm_cfg_on = _make_worker_vllm_cfg(block_size=128)
    # Even with statetier_config.enabled=True, coordinator.statetier_pool=None must leave Scheduler untouched.
    kv_inactive = SimpleNamespace(
        coordinator=SimpleNamespace(statetier_pool=None, single_type_managers=()),
        take_statetier_ops=lambda: (_ for _ in ()).throw(AssertionError("called while inactive")),
    )
    sched_inactive = _FakeScheduler(vllm_cfg_on, kv_inactive)
    assert not hasattr(sched_inactive, "deferred_statetier_unpins")
    assert sched_inactive.need_mamba_block_aligned_split is False
    assert sched_inactive.mamba_has_prefill_checkpoint_blocks is True
    assert sched_inactive.mamba_prefill_checkpoint_alignment == 128
    assert sched_inactive._spec_decode_step_blocks == 99
    assert sched_inactive.schedule().total_num_scheduled_tokens == 4

    fake_qsa = SimpleNamespace(block_size=128)
    fake_gdn = StateTierGDNManager(
        mamba_group, block_pool=bp, enable_caching=True, kv_cache_group_id=1, scheduler_block_size=128
    )
    fake_ple = StateTierPLEManager(
        mamba_group,
        block_pool=bp,
        gdn0_manager=fake_gdn,
        enable_caching=True,
        kv_cache_group_id=2,
        scheduler_block_size=128,
    )
    sentinel_unit = object()
    kv_on = SimpleNamespace(
        coordinator=SimpleNamespace(statetier_pool=pool, single_type_managers=(fake_qsa, fake_gdn, fake_ple)),
        take_statetier_ops=lambda: ([(1, 2, 0)], [(3, 4, 0)], [sentinel_unit]),
        unpin_statetier_units=lambda units: unpinned.extend(units),
    )
    sched_on = _FakeScheduler(vllm_cfg_on, kv_on)
    assert sched_on.need_mamba_block_aligned_split is True and sched_on.mamba_has_prefill_checkpoint_blocks is False
    assert sched_on.mamba_prefill_checkpoint_alignment is None
    assert sched_on._spec_decode_step_blocks == (1 if vllm_version_is("0.35.0") else 99)

    out = sched_on.schedule()
    assert out.statetier_restores == [(1, 2, 0)] and out.statetier_snapshots == [(3, 4, 0)]
    assert sched_on.update_from_output() == "ok" and unpinned == []  # fence 5 > processed 4 holds pin
    sched_on.processed_step_seq = 5
    assert sched_on.update_from_output() == "ok" and unpinned == [sentinel_unit]


def test_statetier_pool_heap_compaction_generator_free_and_oracle() -> None:
    """Verify bounded _evict_heap, single-pass generator free/unpin, and O(1)/O(|pinned|) oracle parity."""
    bp, pool = _make_pool(num_blocks=64)

    def _oracle_evictable() -> int:
        if not pool.hash_to_unit:
            return 0
        protected = pool._collect_protected_units()
        qsa = sum(
            1
            for u in pool.hash_to_unit.values()
            if u not in protected and not u.evicted
            for blk in u.exclusive_qsa_blocks
            if blk.ref_cnt == 1
        )
        slabs = sum(
            len(s.blocks)
            for s in pool.slabs.values()
            if s.used_count > 0 and all(u is None or (u not in protected and not u.evicted) for u in s.slots)
        )
        return qsa + slabs

    qsa0 = bp.get_new_blocks(2)
    h0 = _make_hashes("hot", 2)
    u0 = pool.create_checkpoint(h0[1], 256, qsa0, h0)
    assert u0 is not None and pool.num_evictable_blocks() == _oracle_evictable()
    # Generator argument to free_blocks must be consumed cleanly without losing ref updates.
    bp.free_blocks(b for b in reversed(qsa0))
    assert all(b.ref_cnt == 1 for b in qsa0) and pool.num_evictable_blocks() == _oracle_evictable()

    for _ in range(2000):
        pool.on_hit(u0)
        pool.pin_unit(u0)
        pool.unpin_unit(u0)
    assert len(pool._evict_heap) <= 64

    qsa1 = bp.get_new_blocks(4)
    h1 = _make_hashes("mix", 4)
    deep = pool.create_checkpoint(h1[3], 512, qsa1, h1)
    mid = pool.create_checkpoint(h1[1], 256, qsa1, h1)
    assert deep is not None and mid is not None and pool.num_evictable_blocks() == _oracle_evictable()

    bp.touch(qsa1[:2])
    assert pool.num_evictable_blocks() == _oracle_evictable()
    # Generator argument to unpin_blocks must be materialized once and keep ref_cnt exact.
    bp.unpin_blocks((b for b in qsa1[:2]), lambda _b: None)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    bp.free_blocks(b for b in reversed(qsa1))
    assert all(b.ref_cnt == 1 for b in qsa1) and pool.num_evictable_blocks() == _oracle_evictable()

    pool.pin_unit(deep)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    pool.unpin_unit(deep)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    pool.evict_until_free(bp.free_block_queue.num_free_blocks + 3)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    pool.clear_all()
    assert pool.num_evictable_blocks() == _oracle_evictable() == 0


def test_statetier_stage_ops_wraparound_and_resize_npu_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Op staging ring synchronizes per-slot events before modulo wrap-around and stream before resize."""
    ctx = StateTierWorkerContext.__new__(StateTierWorkerContext)
    ctx.device = torch.device("cpu")
    ctx.op_stride = 7
    ctx._init_op_buffers()
    ops: list[tuple[int, ...]] = [(i, i + 1, i + 2, 10, 11, 12, i % 4) for i in range(_INITIAL_OP_CAP + 8)]
    staged = ctx._stage_ops(ops)
    assert staged.shape == (_INITIAL_OP_CAP + 8, 7) and staged.tolist() == [list(r) for r in ops]

    # Simulate an async NPU H2D queue where each slot's host pinned buffer is consumed
    # only when that slot's completion event synchronizes (or the stream drains on resize).
    stream_sync_calls: list[bool] = []
    event_sync_order: list[int] = []
    inflight_sources: dict[int, torch.Tensor] = {}
    consumed_payloads: list[list[list[int]]] = []

    class _FakeEvent:
        def __init__(self) -> None:
            self.slot: int | None = None
            self.synced = False

        def record(self, _stream: Any = None) -> None:
            slot = (ctx._ring_idx - 1) % ctx._ring_size
            self.slot = slot
            inflight_sources[slot] = ctx._ops_cpu_ring[slot][:1]

        def synchronize(self) -> None:
            assert self.slot is not None
            self.synced = True
            event_sync_order.append(self.slot)
            # Capture what the in-flight async H2D reads from pinned host memory BEFORE overwrite.
            src = inflight_sources.pop(self.slot)
            consumed_payloads.append(src.tolist())

    fake_stream = SimpleNamespace(synchronize=lambda: stream_sync_calls.append(True))
    fake_npu = SimpleNamespace(current_stream=lambda _dev: fake_stream, Event=_FakeEvent)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    ctx_npu = StateTierWorkerContext.__new__(StateTierWorkerContext)
    ctx_npu.device = SimpleNamespace(type="npu")  # type: ignore[assignment]
    ctx_npu.op_stride = 7
    ctx_npu._ring_size = _OP_RING_SLOTS
    ctx_npu._ring_idx = 0
    ctx_npu._buf_cap = _INITIAL_OP_CAP
    ctx_npu._ops_slot_events = [None] * _OP_RING_SLOTS

    def _fake_alloc_ring(cap: int) -> None:
        ctx_npu._ops_cpu_ring = [torch.empty((cap, 7), dtype=torch.int32) for _ in range(ctx_npu._ring_size)]
        ctx_npu._ops_npu_ring = [torch.empty((cap, 7), dtype=torch.int32) for _ in range(ctx_npu._ring_size)]
        ctx_npu._ops_slot_events = [None] * ctx_npu._ring_size

    ctx_npu._alloc_ring = _fake_alloc_ring  # type: ignore[method-assign]
    ctx_npu._alloc_ring(_INITIAL_OP_CAP)
    ctx = ctx_npu

    # First 8 submissions fill slots 0..7 without blocking host.
    for i in range(_OP_RING_SLOTS):
        out = ctx._stage_ops([(i, 0, 0, 0, 0, 0, 0)])
        assert out.tolist() == [[i, 0, 0, 0, 0, 0, 0]]
    assert event_sync_order == [] and stream_sync_calls == []

    # 9th & 10th submissions wrap around to slots 0 & 1 WITHOUT resizing -> must synchronize
    # slot 0 & slot 1 events BEFORE overwriting host pinned memory, preserving in-flight 0 & 1.
    out8 = ctx._stage_ops([(8, 0, 0, 0, 0, 0, 0)])
    out9 = ctx._stage_ops([(9, 0, 0, 0, 0, 0, 0)])
    assert event_sync_order == [0, 1]
    assert consumed_payloads == [[[0, 0, 0, 0, 0, 0, 0]], [[1, 0, 0, 0, 0, 0, 0]]]
    assert out8.tolist() == [[8, 0, 0, 0, 0, 0, 0]] and out9.tolist() == [[9, 0, 0, 0, 0, 0, 0]]
    assert stream_sync_calls == []

    # Oversized submission triggers stream.synchronize() before reallocating the ring.
    ctx._stage_ops([(i, i + 1, i + 2, 10, 11, 12, i % 4) for i in range(ctx._buf_cap + 4)])
    assert len(stream_sync_calls) == 1


def test_statetier_mamba_hybrid_disables_align_copy() -> None:
    """AscendMambaHybridModelState disables align-mode copy only when StateTier activates."""
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.vllm_config = SimpleNamespace(
        additional_config={"statetier_config": {"enabled": True}},
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
    )  # type: ignore[assignment]
    state.cache_config = SimpleNamespace(enable_prefix_caching=True, use_replayssm=False)  # type: ignore[assignment]
    dummy_kv = SimpleNamespace(hisparse_host_num_blocks=None)

    for cap, expected_pc, expected_active in ((4, False, True), (None, True, False)):
        sentinel = object()
        state.prefix_caching = True
        state._mamba_ctx = sentinel  # type: ignore[assignment]
        state._mamba_state_copy_funcs = sentinel  # type: ignore[assignment]
        state._mamba_num_accepted_tokens_batch = sentinel  # type: ignore[assignment]
        with (
            patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=cap),
            patch("vllm.v1.worker.gpu.model_states.mamba_hybrid.MambaHybridModelState.initialize_kv_cache"),
        ):
            state.initialize_kv_cache(dummy_kv, None)  # type: ignore[arg-type]
        assert state.prefix_caching is expected_pc
        assert (state._mamba_ctx is None) is (not expected_pc)
        assert getattr(state.cache_config, "_statetier_active", None) is expected_active
