# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Admit a HiSparse import only when the pool can keep it resident.

Core's ``HiSparseSourceManager.get_num_blocks_to_allocate`` admits an import
when the pool has enough free pages. Pages that live requests released to the
pool while they stay resident also count as free, so a long-context request
was admitted although restoring it would evict those pages. The request then
decoded from Host rows and the whole batch ran on the slower row-fetch decode
graph.

With ``VLLM_ASCEND_HISPARSE_ADMISSION_HOLD=1`` (default) the admission compares
the pages of the import with the free pages minus the transition watermark and
the pages that all live requests still have resident. A request whose pages do
not fit into the pool next to the watermark is admitted as before, so an idle
engine never waits for it.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import HiSparseSourceManager

from vllm_ascend import envs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.v1.core.kv_cache_utils import KVCacheBlock

# Lines of the Core method that the copy below is derived from. The patch is
# skipped when Core changes them, so an upstream update never produces a mix
# of old and new admission logic.
_UPSTREAM_ANCHORS = (
    "available -= self.coordinator.reserved_import_pages",
    "self.coordinator.size_import(",
    "cdiv(num_tokens, self.block_size)",
)
_PATCH_APPLIED = "_ascend_admission_hold_applied"


def _live_resident_pages(coordinator: Any) -> int:
    """Pages of live requests that are still resident on the device."""
    # These pages count as free in the pool. Restoring a new import evicts
    # them and moves the batch to the row-fetch decode graph, so the import
    # has to leave them untouched.
    resident = coordinator.resident_managers[0]
    return sum(1 for blocks in resident.req_to_blocks.values() for block in blocks if not block.is_null)


def _admission_hold(coordinator: Any, pages: int, pool_blocks: int) -> int:
    """Pages the pool must keep for live requests and the watermark."""
    watermark = coordinator.transition_watermark
    if not watermark or pages + watermark > pool_blocks:
        # The pool can never hold the request next to the watermark. Admit it
        # when the free pages alone are enough, as Core does.
        return 0
    return watermark + _live_resident_pages(coordinator)


def get_num_blocks_to_allocate(
    self: HiSparseSourceManager,
    request_id: str,
    num_tokens: int,
    new_computed_blocks: Sequence[KVCacheBlock],
    total_computed_tokens: int,
    num_local_computed_tokens: int,
    num_tokens_main_model: int,
    apply_admission_cap: bool = False,
    prefill_end: int = 0,
) -> int:
    """Core's admission with the hold on imports (``VLLM_ASCEND_HISPARSE_ADMISSION_HOLD``)."""
    assert self.coordinator is not None
    available = self.block_pool.get_num_free_blocks()
    if apply_admission_cap and total_computed_tokens > num_local_computed_tokens:
        num_tokens += self.coordinator.import_step_tokens
        available -= self.coordinator.reserved_import_pages
        if envs.VLLM_ASCEND_HISPARSE_ADMISSION_HOLD:
            available -= _admission_hold(
                self.coordinator,
                cdiv(num_tokens, self.block_size),
                self.block_pool.num_gpu_blocks,
            )
        self.coordinator.size_import(request_id, cdiv(num_tokens, self.block_size))
    required = super(HiSparseSourceManager, self).get_num_blocks_to_allocate(
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
    )
    # Host blocks come from a private pool, so they never count against
    # the GPU pool. Use the same admission sentinel as Mamba instead.
    if required > available:
        assert self.coordinator.gpu_pool is not None
        return self.coordinator.gpu_pool.num_gpu_blocks + 1
    return 0


def _upstream_unchanged(function: Any) -> bool:
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        # Without source access the patch cannot be checked; keep the behaviour
        # validated on the supported vLLM version.
        return True
    return all(anchor in source for anchor in _UPSTREAM_ANCHORS)


def _apply_patch() -> None:
    original = HiSparseSourceManager.get_num_blocks_to_allocate
    if getattr(original, _PATCH_APPLIED, False):
        return
    if not _upstream_unchanged(original):
        logger.warning(
            "vllm_ascend: HiSparse admission hold is not applied because Core's "
            "HiSparseSourceManager.get_num_blocks_to_allocate changed; update "
            "patch_hisparse_admission_hold.py."
        )
        return
    setattr(get_num_blocks_to_allocate, _PATCH_APPLIED, True)
    HiSparseSourceManager.get_num_blocks_to_allocate = get_num_blocks_to_allocate


_apply_patch()
