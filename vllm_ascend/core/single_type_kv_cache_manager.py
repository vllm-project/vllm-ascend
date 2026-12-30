# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend circular and retained Window cache managers."""

from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, SlidingWindowManager


class AscendCircularBufferManager(CircularBufferManager):
    # Ring allocations can reuse pages previously owned by attention groups.
    # Report those IDs to the worker so it zeros the shared backing.
    zeroes_new_blocks = True


class _PushWindowLookup(SlidingWindowManager):
    """Only the attended history must be present at a reusable checkpoint."""

    @classmethod
    def sliding_window_reach(cls, config):
        return config.params.sliding_window - 1


class HiSparsePushWindowManager(SlidingWindowManager):
    """Retain extra pages while Push is in flight, without requiring them for a hit."""

    @classmethod
    def find_longest_cache_hit(cls, *args, **kwargs):
        return _PushWindowLookup.find_longest_cache_hit(*args, **kwargs)

    @classmethod
    def reachable_block_mask(cls, *args, **kwargs):
        return _PushWindowLookup.reachable_block_mask(*args, **kwargs)
