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
"""Runtime patches and coordinator mixin integrating StateTier with upstream vLLM.

Integrates with the unified native KV-cache coordinator and ``MambaManager``
interfaces shared by both pinned vLLM baselines (``v0.35.0`` and
``vllm-main-verified.commit``), gating the ``v0.35.0``-only
``_spec_decode_step_blocks`` override via ``vllm_version_is("0.35.0")``.
Upstream removal tracker: https://github.com/vllm-project/vllm-ascend/issues/26324
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from functools import wraps
from typing import Any

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    KVCacheBlock,
    resolve_block_hashes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, ManagerConfig, PrefixLookupGroup

from vllm_ascend.ascend_config import is_statetier_active, is_statetier_enabled, set_statetier_active
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.utils import vllm_version_is


def _identify_statetier_groups(
    kv_cache_config: KVCacheConfig,
) -> tuple[list[int], list[int], int | None]:
    """Identify GDN (2-tensor Mamba), PLE (1-tensor Mamba), and full-attention group IDs."""
    gdn_gids: list[int] = []
    ple_gids: list[int] = []
    qsa_gid: int | None = None
    for i, group in enumerate(kv_cache_config.kv_cache_groups):
        first_spec = next(iter(get_group_layer_layouts(group).values()), None)
        if isinstance(first_spec, MambaSpec):
            if len(first_spec.shapes) == 2:
                gdn_gids.append(i)
            elif len(first_spec.shapes) == 1:
                ple_gids.append(i)
        elif qsa_gid is None and issubclass(group.manager_cls, FullAttentionManager):
            qsa_gid = i
    return gdn_gids, ple_gids, qsa_gid


def _resolve_aligned_hash(pool: Any, block_hashes: BlockHashList, num_tokens: int) -> BlockHash | None:
    if num_tokens <= 0 or num_tokens % pool.block_size != 0:
        return None
    resolved = resolve_block_hashes(block_hashes, pool.hash_block_size, pool.block_size)
    blk_idx = num_tokens // pool.block_size - 1
    return resolved[blk_idx] if 0 <= blk_idx < len(resolved) else None


class _StateTierCoordinatorMixin:
    """Shared StateTier lifecycle mixin for Ascend's HybridKVCacheCoordinator."""

    block_pool: Any
    kv_cache_config: Any
    single_type_managers: tuple[Any, ...]
    group_block_sizes: tuple[int, ...]
    attention_groups: list[PrefixLookupGroup]
    scheduler_block_size: Any
    retention_interval: Any
    enable_partial_hash_hits: bool
    statetier_pool: Any = None
    _statetier_gdn_gids: Sequence[int] = ()
    _statetier_ple_gids: Sequence[int] = ()
    _statetier_qsa_gid: int | None = None
    _pending_st_restores: list[tuple[int, ...]]
    _pending_st_snapshots: list[tuple[int, ...]]
    _pending_st_pinned_units: list[Any]

    def _init_statetier_defaults(self) -> None:
        self.statetier_pool = None
        self._statetier_gdn_gids = []
        self._statetier_ple_gids = []
        self._statetier_qsa_gid = None
        self._pending_st_restores = []
        self._pending_st_snapshots = []
        self._pending_st_pinned_units = []

    def _init_statetier_native(
        self,
        kv_cache_config: KVCacheConfig,
        enable_caching: bool,
        hash_block_size: int,
    ) -> None:
        self._init_statetier_defaults()
        if not enable_caching or not is_statetier_enabled():
            return
        from vllm.config import get_current_vllm_config_or_none

        from vllm_ascend.ascend_config import _INIT_VLLM_CONFIG

        vllm_config = get_current_vllm_config_or_none() or _INIT_VLLM_CONFIG
        cache_cfg = getattr(vllm_config, "cache_config", None)

        if getattr(self, "dcp_world_size", 1) != 1:
            set_statetier_active(cache_cfg, False)
            return
        if vllm_config is not None:
            parallel_cfg = getattr(vllm_config, "parallel_config", None)
            if (
                getattr(cache_cfg, "use_replayssm", False)
                or (parallel_cfg is not None and getattr(parallel_cfg, "decode_context_parallel_size", 1) != 1)
                or (parallel_cfg is not None and getattr(parallel_cfg, "prefill_context_parallel_size", 1) != 1)
            ):
                set_statetier_active(cache_cfg, False)
                return

        gdn_gids, ple_gids, qsa_gid = _identify_statetier_groups(kv_cache_config)
        if not gdn_gids or qsa_gid is None:
            set_statetier_active(cache_cfg, False)
            return

        from vllm_ascend.core.statetier_pool import StateTierGDNManager, StateTierPLEManager, StateTierPool
        from vllm_ascend.ops.triton.mamba.statetier import compute_statetier_slab_capacity

        slab_capacity = compute_statetier_slab_capacity(kv_cache_config)
        if slab_capacity is None or slab_capacity < 1:
            set_statetier_active(cache_cfg, False)
            return

        gdn0_bs = kv_cache_config.kv_cache_groups[gdn_gids[0]].block_size
        self.statetier_pool = StateTierPool(
            block_pool=self.block_pool,
            num_gdn_groups=len(gdn_gids),
            slab_capacity=slab_capacity,
            block_size=gdn0_bs,
            hash_block_size=hash_block_size,
        )
        self.block_pool.statetier_pool = self.statetier_pool
        self._statetier_gdn_gids = gdn_gids
        self._statetier_ple_gids = ple_gids
        self._statetier_qsa_gid = qsa_gid

        common_kwargs: dict[str, Any] = {
            "block_pool": self.block_pool,
            "enable_caching": enable_caching,
            "scheduler_block_size": self.scheduler_block_size,
            "dcp_world_size": 1,
            "retention_interval": self.retention_interval,
        }
        managers = list(self.single_type_managers)
        for gid in gdn_gids:
            managers[gid] = StateTierGDNManager(
                kv_cache_config.kv_cache_groups[gid],
                kv_cache_group_id=gid,
                needs_kv_cache_zeroing=kv_cache_config.needs_kv_cache_zeroing,
                **common_kwargs,
            )
        for gid in ple_gids:
            managers[gid] = StateTierPLEManager(
                kv_cache_config.kv_cache_groups[gid],
                gdn0_manager=managers[gdn_gids[0]],
                kv_cache_group_id=gid,
                needs_kv_cache_zeroing=False,
                **common_kwargs,
            )
        self.single_type_managers = tuple(managers)
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)
        self.enable_partial_hash_hits = False
        alignment = self._cache_hit_alignment_tokens  # type: ignore[attr-defined]
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = alignment

        # Route StateTier GDN/PLE groups through StateTierGDNManager.find_longest_cache_hit
        # so native HybridKVCacheCoordinator.find_longest_cache_hit(_per_group) executes
        # unmodified across both vLLM baselines without duplicating upstream loops.
        st_gids = set(gdn_gids) | set(ple_gids)
        rebuilt: list[PrefixLookupGroup] = []
        st_lookup_ids: list[int] = []
        st_params: Any = None
        for group in self.attention_groups:
            kept = [gid for gid in group.group_ids if gid not in st_gids]
            taken = [gid for gid in group.group_ids if gid in st_gids]
            if kept:
                rebuilt.append(PrefixLookupGroup(group.manager_config, group.block_size, kept))
            if taken:
                st_lookup_ids.extend(taken)
                st_params = st_params or group.manager_config.params
        if st_lookup_ids and st_params is not None:
            rebuilt.append(PrefixLookupGroup(ManagerConfig(StateTierGDNManager, st_params), gdn0_bs, st_lookup_ids))
        self.attention_groups = rebuilt
        set_statetier_active(cache_cfg, True)

        logger.info(
            "StateTier active: gdn_gids=%s, ple_gids=%s, qsa_gid=%d, slab_capacity=%d",
            gdn_gids,
            ple_gids,
            qsa_gid,
            slab_capacity,
        )

    def new_step_starts(self) -> None:
        super().new_step_starts()  # type: ignore[misc]
        if self.statetier_pool is not None:
            self.statetier_pool.new_step_starts()

    def statetier_try_pin_hit(self, request: Any, num_new_computed_tokens: int) -> Any:
        pool = self.statetier_pool
        if pool is None:
            return None
        target_hash = _resolve_aligned_hash(pool, request.block_hashes, num_new_computed_tokens)
        unit = pool.lookup(target_hash) if target_hash is not None else None
        if unit is None:
            return None
        pool.pin_unit(unit)
        self._pending_st_pinned_units.append(unit)
        return unit

    def statetier_abort_hit(self, unit: Any) -> None:
        pool = self.statetier_pool
        if pool is None or unit is None:
            return
        pool.unpin_unit(unit)
        for idx in range(len(self._pending_st_pinned_units) - 1, -1, -1):
            if self._pending_st_pinned_units[idx] is unit:
                self._pending_st_pinned_units.pop(idx)
                break

    def statetier_emit_restore(self, request_id: str, unit: Any) -> None:
        pool = self.statetier_pool
        if pool is None or unit is None:
            return
        pool.on_hit(unit)
        run_blks = [
            self.single_type_managers[g].req_to_blocks[request_id][0].block_id for g in self._statetier_gdn_gids
        ]
        self._pending_st_restores.append((*run_blks, *(b.block_id for b in unit.slab.blocks), unit.sub_slot))

    def statetier_maybe_snapshot(self, request: Any, step_end_tokens: int, num_tokens_to_cache: int) -> None:
        pool = self.statetier_pool
        if pool is None or self._statetier_qsa_gid is None or step_end_tokens > num_tokens_to_cache:
            return
        target_hash = _resolve_aligned_hash(pool, request.block_hashes, step_end_tokens)
        if target_hash is None or pool.has_hash(target_hash):
            return
        qsa_blocks = self.single_type_managers[self._statetier_qsa_gid].req_to_blocks.get(request.request_id)
        if not qsa_blocks or len(qsa_blocks) < step_end_tokens // pool.block_size:
            return
        gdn_blocks = [
            self.single_type_managers[g].req_to_blocks.get(request.request_id) for g in self._statetier_gdn_gids
        ]
        if not all(gdn_blocks):
            return
        unit = pool.create_checkpoint(target_hash, step_end_tokens, qsa_blocks, request.block_hashes)
        if unit is None:
            return
        pool.pin_unit(unit)
        self._pending_st_pinned_units.append(unit)
        run_blks = (blks[0].block_id for blks in gdn_blocks)
        self._pending_st_snapshots.append((*run_blks, *(b.block_id for b in unit.slab.blocks), unit.sub_slot))

    def take_statetier_ops(self) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[Any]]:
        res = (self._pending_st_restores, self._pending_st_snapshots, self._pending_st_pinned_units)
        self._pending_st_restores = []
        self._pending_st_snapshots = []
        self._pending_st_pinned_units = []
        return res


def _patch_mamba_manager() -> None:
    _orig_alloc = MambaManager.max_allocated_blocks_per_request.__func__  # type: ignore[attr-defined]
    _orig_num = MambaManager.max_num_blocks_per_req.__func__  # type: ignore[attr-defined]

    def _running_slots(config: Any, dcp_sharded: bool, vllm_config: Any) -> int | None:
        if not dcp_sharded and is_statetier_active(vllm_config):
            return 1 + int(getattr(config.params, "num_speculative_blocks", 0))
        return None

    @classmethod  # type: ignore[misc]
    def _st_max_alloc(cls, config, block_size, dcp_sharded, vllm_config) -> int:
        slots = _running_slots(config, dcp_sharded, vllm_config)
        return slots if slots is not None else _orig_alloc(cls, config, block_size, dcp_sharded, vllm_config)

    @classmethod  # type: ignore[misc]
    def _st_max_num(cls, config, block_size, dcp_sharded, vllm_config, max_len) -> int:
        slots = _running_slots(config, dcp_sharded, vllm_config)
        return slots if slots is not None else _orig_num(cls, config, block_size, dcp_sharded, vllm_config, max_len)

    MambaManager.max_allocated_blocks_per_request = _st_max_alloc  # type: ignore[assignment]
    MambaManager.max_num_blocks_per_req = _st_max_num  # type: ignore[assignment]


def _patch_block_pool() -> None:
    _orig_init = BlockPool.__init__
    _orig_free = BlockPool.get_num_free_blocks
    _orig_new = BlockPool.get_new_blocks
    _orig_reset = BlockPool.reset_prefix_cache
    _orig_touch = BlockPool.touch
    _orig_free_blocks = BlockPool.free_blocks
    _orig_unpin_blocks = BlockPool.unpin_blocks

    def _update_block_refs(bp: BlockPool, op, blocks, /, *args, **kwargs) -> None:
        ref = getattr(bp, "_statetier_ref_pool", None)
        pool = ref() if ref is not None else None
        if pool is None or not pool.qsa_blk_to_unit:
            return op(bp, blocks, *args, **kwargs)
        # Only touch takes a reusable Sequence; free_blocks and unpin_blocks may consume generators.
        if op is not _orig_touch:
            blocks = list(blocks)
        owned = pool.qsa_blk_to_unit
        before: dict[int, tuple[KVCacheBlock, bool]] = {}
        for blk in blocks:
            if not blk.is_null and blk.block_id in owned and blk.block_id not in before:
                before[blk.block_id] = (blk, blk.ref_cnt == 1)
        op(bp, blocks, *args, **kwargs)
        if before:
            pool.on_qsa_blocks_ref_delta(before)

    def _bp_init(self, *args, **kwargs) -> None:
        _orig_init(self, *args, **kwargs)
        self.statetier_pool = None
        self._statetier_ref_pool = None

    def _bp_free(self) -> int:
        pool = getattr(self, "statetier_pool", None)
        return _orig_free(self) + (pool.num_evictable_blocks() if pool is not None else 0)

    def _bp_new(self, num_blocks: int):
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            if num_blocks > self.get_num_free_blocks():
                raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
            if self.free_block_queue.num_free_blocks < num_blocks:
                pool.evict_until_free(num_blocks)
        return _orig_new(self, num_blocks)

    def _bp_reset(self) -> bool:
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            pool.clear_all()
        return _orig_reset(self)

    def _bp_touch(self, blocks) -> None:
        return _update_block_refs(self, _orig_touch, blocks)

    def _bp_free_blocks(self, ordered_blocks, *args, **kwargs) -> None:
        return _update_block_refs(self, _orig_free_blocks, ordered_blocks, *args, **kwargs)

    def _bp_unpin_blocks(self, blocks, *args, **kwargs) -> None:
        return _update_block_refs(self, _orig_unpin_blocks, blocks, *args, **kwargs)

    BlockPool.__init__ = _bp_init  # type: ignore[method-assign]
    BlockPool.get_num_free_blocks = _bp_free  # type: ignore[method-assign]
    BlockPool.get_new_blocks = _bp_new  # type: ignore[method-assign]
    BlockPool.reset_prefix_cache = _bp_reset  # type: ignore[method-assign]
    BlockPool.touch = _bp_touch  # type: ignore[method-assign]
    BlockPool.free_blocks = _bp_free_blocks  # type: ignore[method-assign]
    BlockPool.unpin_blocks = _bp_unpin_blocks  # type: ignore[method-assign]


def _patch_kv_cache_manager() -> None:
    _orig_alloc = KVCacheManager.allocate_slots

    def _kv_alloc(self, request, num_new_tokens: int, num_new_computed_tokens: int = 0, *args, **kwargs):
        st_pin = getattr(self.coordinator, "statetier_try_pin_hit", None)
        st_unit = st_pin(request, num_new_computed_tokens) if st_pin and num_new_computed_tokens > 0 else None
        num_ext = kwargs.get("num_external_computed_tokens", 0)
        delay_cache = kwargs.get("delay_cache_blocks", False)
        total_comp = min(request.num_computed_tokens + num_new_computed_tokens + num_ext, self.max_model_len)
        try:
            res = _orig_alloc(self, request, num_new_tokens, num_new_computed_tokens, *args, **kwargs)
        except Exception:
            if st_unit is not None:
                self.coordinator.statetier_abort_hit(st_unit)
            raise
        if res is None:
            if st_unit is not None:
                self.coordinator.statetier_abort_hit(st_unit)
            return None
        if st_unit is not None:
            self.coordinator.statetier_emit_restore(request.request_id, st_unit)
        if not delay_cache and num_new_tokens > 0:
            st_snap = getattr(self.coordinator, "statetier_maybe_snapshot", None)
            if st_snap is not None:
                step_end = total_comp + num_new_tokens
                st_snap(request, step_end_tokens=step_end, num_tokens_to_cache=min(step_end, request.num_tokens))
        return res

    def _kv_take(self) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[Any]]:
        take_fn = getattr(self.coordinator, "take_statetier_ops", None)
        return take_fn() if take_fn is not None else ([], [], [])

    def _kv_unpin(self, units: list[Any]) -> None:
        pool = getattr(self.block_pool, "statetier_pool", None)
        if pool is not None:
            for unit in units:
                pool.unpin_unit(unit)

    KVCacheManager.allocate_slots = _kv_alloc  # type: ignore[method-assign]
    KVCacheManager.take_statetier_ops = _kv_take  # type: ignore[attr-defined]
    KVCacheManager.unpin_statetier_units = _kv_unpin  # type: ignore[attr-defined]


def _patch_scheduler(scheduler_cls: type[Any] = Scheduler) -> None:
    _orig_init = scheduler_cls.__init__
    _orig_sched = scheduler_cls.schedule
    _orig_update = scheduler_cls.update_from_output

    @wraps(_orig_init)
    def _sched_init(self, *args, **kwargs) -> None:
        _orig_init(self, *args, **kwargs)
        from vllm_ascend.core.statetier_pool import StateTierPool

        coordinator = getattr(getattr(self, "kv_cache_manager", None), "coordinator", None)
        if not isinstance(getattr(coordinator, "statetier_pool", None), StateTierPool):
            if is_statetier_enabled(self.vllm_config):
                set_statetier_active(self.cache_config, False)
            return
        set_statetier_active(self.cache_config, True)
        self.deferred_statetier_unpins = deque()
        if self.has_mamba_layers:
            self.need_mamba_block_aligned_split = True
            self.mamba_has_prefill_checkpoint_blocks = False
            self.mamba_prefill_checkpoint_alignment = None
            if vllm_version_is("0.35.0"):
                # v0.35.0 checks isinstance(manager, MambaManager) on single_type_managers,
                # whereas vLLM main checks group.manager_cls on kv_cache_groups (already MambaManager).
                from vllm_ascend.core.statetier_pool import StateTierGDNManager, StateTierPLEManager

                num_spec_toks = 1 + self.num_spec_tokens + self.num_lookahead_tokens if self.num_spec_tokens else 0
                self._spec_decode_step_blocks = sum(
                    cdiv(num_spec_toks, m.block_size)
                    for m in self.kv_cache_manager.coordinator.single_type_managers
                    if not isinstance(m, (MambaManager, StateTierGDNManager, StateTierPLEManager))
                )

    @wraps(_orig_sched)
    def _sched_schedule(self, *args, **kwargs):
        out = _orig_sched(self, *args, **kwargs)
        if not hasattr(self, "deferred_statetier_unpins"):
            return out
        take_fn = getattr(self.kv_cache_manager, "take_statetier_ops", None)
        if take_fn is not None:
            restores, snapshots, pinned = take_fn()
            if pinned:
                fence = self.sched_step_seq if (self.defer_block_free and out.total_num_scheduled_tokens > 0) else 0
                self.deferred_statetier_unpins.append((fence, pinned))
            if restores:
                out.statetier_restores = restores
            if snapshots:
                out.statetier_snapshots = snapshots
        return out

    @wraps(_orig_update)
    def _sched_update(self, *args, **kwargs):
        res = _orig_update(self, *args, **kwargs)
        while getattr(self, "deferred_statetier_unpins", None):
            fence, _ = self.deferred_statetier_unpins[0]
            if self.defer_block_free and fence > self.processed_step_seq:
                break
            _, units = self.deferred_statetier_unpins.popleft()
            self.kv_cache_manager.unpin_statetier_units(units)
        return res

    scheduler_cls.__init__ = _sched_init  # type: ignore[method-assign]
    scheduler_cls.schedule = _sched_schedule  # type: ignore[method-assign]
    scheduler_cls.update_from_output = _sched_update  # type: ignore[method-assign]


def _install_statetier_patches() -> None:
    if getattr(BlockPool, "_statetier_patched", False):
        return
    _patch_mamba_manager()
    _patch_block_pool()
    if not hasattr(SchedulerOutput, "statetier_restores"):
        SchedulerOutput.statetier_restores = None  # type: ignore[attr-defined]
    if not hasattr(SchedulerOutput, "statetier_snapshots"):
        SchedulerOutput.statetier_snapshots = None  # type: ignore[attr-defined]
    _patch_kv_cache_manager()
    _patch_scheduler()
    BlockPool._statetier_patched = True  # type: ignore[attr-defined]


_install_statetier_patches()
