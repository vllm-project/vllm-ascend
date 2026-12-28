# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""310P block-boundary Mamba checkpoints, confined to the 310P package."""

from __future__ import annotations

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import KVCacheBlock, MambaManager

from vllm_ascend._310p.gdn_prefill_checkpoint_policy import gdn_prefill_checkpoints_enabled
from vllm_ascend.utils import vllm_version_is


def _block_boundary_checkpoints_enabled(self) -> bool:
    if not vllm_version_is("0.35.0"):
        return False
    if not getattr(self, "prefix_caching", False):
        return False
    if not getattr(self, "has_prefill_checkpoint_blocks", False):
        return False
    if not hasattr(self, "_checkpoints"):
        return False
    alignment = getattr(self, "prefill_checkpoint_alignment", None)
    if alignment is None or alignment <= 0 or self.block_size % alignment != 0:
        return False
    if getattr(self.block_pool, "hash_block_size", None) != self.block_size:
        return False
    from vllm_ascend import ascend_config as ascend_config_module
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    if not get_current_hardware_profile().supports(HardwareCapability.GDN_COMPATIBILITY):
        return False
    ascend_config = ascend_config_module.get_ascend_config()
    vllm_config = getattr(ascend_config_module, "_INIT_VLLM_CONFIG", None)
    return gdn_prefill_checkpoints_enabled(vllm_config, ascend_config.gdn_internal_prefill_checkpoints)


_original_get_num_blocks_to_allocate = MambaManager.get_num_blocks_to_allocate
_original_allocate_new_blocks = MambaManager.allocate_new_blocks
_original_cache_blocks = MambaManager.cache_blocks
_original_pop_blocks_for_free = MambaManager.pop_blocks_for_free


def _get_num_blocks_to_allocate(
    self,
    request_id: str,
    num_tokens: int,
    new_computed_blocks: Sequence[KVCacheBlock],
    total_computed_tokens: int,
    num_local_computed_tokens: int | None = None,
    num_tokens_main_model: int | None = None,
    apply_admission_cap: bool = False,
    prefill_end: int = 0,
    num_prompt_tokens: int | None = None,
    retention_interval: int | None = None,
) -> int:
    num_new_blocks = _original_get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=apply_admission_cap,
        prefill_end=prefill_end,
        num_prompt_tokens=num_prompt_tokens,
        retention_interval=retention_interval,
    )
    local_hit_tokens = (
        num_local_computed_tokens
        if num_local_computed_tokens is not None
        else len(new_computed_blocks) * self.block_size
    )
    if (
        not apply_admission_cap
        and num_tokens_main_model is not None
        and total_computed_tokens == local_hit_tokens
        and total_computed_tokens < num_tokens_main_model <= prefill_end
        and self.num_speculative_blocks == 0
        and _block_boundary_checkpoints_enabled(self)
    ):
        block_size = self.block_size
        start = total_computed_tokens
        end = num_tokens_main_model
        prev_len = len(self.req_to_blocks.get(request_id, []))
        if start % block_size == 0 and prev_len == start // block_size:
            end_cols = cdiv(end, block_size)
            plans = getattr(self, "_ascend_block_boundary_plans", None)
            if plans is None:
                plans = self._ascend_block_boundary_plans = {}
            plans[request_id] = (start, end)
            evictable = self._get_num_evictable_blocks(new_computed_blocks)
            return (end_cols - prev_len) + evictable
    plans = getattr(self, "_ascend_block_boundary_plans", None)
    if plans is not None:
        plans.pop(request_id, None)
    return num_new_blocks


def allocate_new_blocks(
    self, request_id: str, num_tokens: int, num_tokens_main_model: int
) -> list[KVCacheBlock]:
    plans = getattr(self, "_ascend_block_boundary_plans", None)
    plan = plans.pop(request_id, None) if plans is not None else None
    if plan is None or not _block_boundary_checkpoints_enabled(self):
        return _original_allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model)
    _start, end = plan
    block_size = self.block_size
    req_blocks = self.req_to_blocks.get(request_id, [])
    prev_len = len(req_blocks)
    _original_allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model)
    req_blocks = self.req_to_blocks[request_id]
    end_cols = cdiv(end, block_size)
    if len(req_blocks) < end_cols:
        req_blocks.extend([self._null_block] * (end_cols - len(req_blocks)))
    missing_cols = [idx for idx in range(prev_len, end_cols) if req_blocks[idx].is_null]
    if missing_cols:
        new_blocks = self.block_pool.get_new_blocks(len(missing_cols))
        for idx, block in zip(missing_cols, new_blocks):
            req_blocks[idx] = block
    return list(req_blocks[prev_len:])


def cache_blocks(
    self,
    request,
    num_tokens: int,
    retention_interval: int | None = None,
    *,
    replay_boundaries: Sequence[int],
) -> None:
    if _block_boundary_checkpoints_enabled(self) and num_tokens <= request.num_prompt_tokens:
        retention_interval = None
    return _original_cache_blocks(
        self,
        request,
        num_tokens,
        retention_interval=retention_interval,
        replay_boundaries=replay_boundaries,
    )


def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
    plans = getattr(self, "_ascend_block_boundary_plans", None)
    if plans is not None:
        plans.pop(request_id, None)
    return _original_pop_blocks_for_free(self, request_id)


def install_310p_mamba_manager_patch() -> None:
    if not vllm_version_is("0.35.0"):
        return
    if getattr(MambaManager, "_ascend_310p_block_boundary_installed", False):
        return
    MambaManager.get_num_blocks_to_allocate = _get_num_blocks_to_allocate
    MambaManager.allocate_new_blocks = allocate_new_blocks
    MambaManager.cache_blocks = cache_blocks
    MambaManager.pop_blocks_for_free = pop_blocks_for_free
    MambaManager._ascend_310p_block_boundary_installed = True
