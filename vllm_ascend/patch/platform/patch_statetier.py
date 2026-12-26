# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Thin runtime hooks wiring StateTier onto upstream vLLM core managers and scheduler.

Business logic, elastic slab pool, and lifecycle helpers live in ``vllm_ascend.core.statetier_pool``.
Upstream removal tracker: https://github.com/vllm-project/vllm-ascend/issues/26324
"""

from __future__ import annotations

from functools import wraps
from typing import Any

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

from vllm_ascend.core import statetier_pool as st


def _patch_mamba_manager() -> None:
    _al = MambaManager.max_allocated_blocks_per_request.__func__  # type: ignore[attr-defined]
    _nm = MambaManager.max_num_blocks_per_req.__func__  # type: ignore[attr-defined]
    _sl = st.statetier_mamba_running_slots

    @wraps(_al)
    def _max_allocated(cls: Any, config: Any, block_size: int, dcp_sharded: bool, vllm_config: Any) -> int:
        return _sl(config, dcp_sharded, vllm_config) or _al(cls, config, block_size, dcp_sharded, vllm_config)

    @wraps(_nm)
    def _max_num(cls: Any, config: Any, block_size: int, dcp_sharded: bool, vllm_config: Any, max_len: int) -> int:
        return _sl(config, dcp_sharded, vllm_config) or _nm(cls, config, block_size, dcp_sharded, vllm_config, max_len)

    MambaManager.max_allocated_blocks_per_request = classmethod(_max_allocated)  # type: ignore[assignment]
    MambaManager.max_num_blocks_per_req = classmethod(_max_num)  # type: ignore[assignment]


def _patch_block_pool() -> None:
    _i, _f = BlockPool.__init__, BlockPool.get_num_free_blocks
    _n, _r = BlockPool.get_new_blocks, BlockPool.reset_prefix_cache
    _t, _fb, _u = BlockPool.touch, BlockPool.free_blocks, BlockPool.unpin_blocks
    _ref, _w = st.statetier_update_block_refs, wraps
    BlockPool.__init__ = _w(_i)(lambda self, *a, **k: st.statetier_init_block_pool(self, _i, *a, **k))  # type: ignore[method-assign]
    BlockPool.get_num_free_blocks = _w(_f)(lambda self: st.statetier_get_num_free_blocks(self, _f))  # type: ignore[method-assign]
    BlockPool.get_new_blocks = _w(_n)(lambda self, num_blocks: st.statetier_get_new_blocks(self, _n, num_blocks))  # type: ignore[method-assign]
    BlockPool.reset_prefix_cache = _w(_r)(lambda self: st.statetier_reset_block_pool(self, _r))  # type: ignore[method-assign]
    BlockPool.touch = _w(_t)(  # type: ignore[method-assign]
        lambda self, blocks, *a, **k: _ref(self, _t, blocks, False, *a, **k)
    )
    BlockPool.unpin_blocks = _w(_u)(  # type: ignore[method-assign]
        lambda self, blocks, *a, **k: _ref(self, _u, blocks, True, *a, **k)
    )
    BlockPool.free_blocks = _w(_fb)(  # type: ignore[method-assign]
        lambda self, ordered_blocks, *a, **k: _ref(self, _fb, ordered_blocks, True, *a, **k)
    )


def _patch_scheduler(cls: type[Any] = Scheduler) -> None:
    _i, _sc, _up, _rs = cls.__init__, cls.schedule, cls.update_from_output, cls.reset_prefix_cache
    cls.__init__ = wraps(_i)(lambda self, *a, **k: st.statetier_sched_init(self, _i, *a, **k))  # type: ignore[method-assign]
    _rf = wraps(_rs)(
        lambda self, reset_running_requests=False, *a, **k: st.statetier_sched_reset(
            self, _rs, reset_running_requests, *a, **k
        )
    )
    for attr, fn in (
        ("schedule", wraps(_sc)(lambda self, *a, **k: st.statetier_sched_schedule(self, _sc, *a, **k))),
        ("update_from_output", wraps(_up)(lambda self, *a, **k: st.statetier_sched_update(self, _up, *a, **k))),
        ("reset_prefix_cache", _rf),
    ):
        fn._statetier_hook_fn = fn  # type: ignore[attr-defined]
        setattr(cls, attr, fn)


def _install_statetier_patches() -> None:
    if getattr(BlockPool, "_statetier_patched", False):
        return
    _patch_mamba_manager()
    _patch_block_pool()
    for attr, default in (("statetier_restores", None), ("statetier_snapshots", None), ("_statetier_step_seq", 0)):
        if not hasattr(SchedulerOutput, attr):
            setattr(SchedulerOutput, attr, default)
    _al, _st_al = KVCacheManager.allocate_slots, st.statetier_allocate_slots
    KVCacheManager.allocate_slots = wraps(_al)(  # type: ignore[method-assign]
        lambda self, request, num_new_tokens, num_new_computed_tokens=0, *a, **k: _st_al(
            self, _al, request, num_new_tokens, num_new_computed_tokens, *a, **k
        )
    )
    KVCacheManager.filter_statetier_ops = st.statetier_filter_manager_ops  # type: ignore[attr-defined]
    KVCacheManager.take_statetier_ops = st.statetier_take_manager_ops  # type: ignore[attr-defined]
    KVCacheManager.unpin_statetier_units = st.statetier_unpin_manager_units  # type: ignore[attr-defined]
    _patch_scheduler()
    BlockPool._statetier_patched = True  # type: ignore[attr-defined]


_install_statetier_patches()
