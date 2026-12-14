# SPDX-License-Identifier: Apache-2.0
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class _CopyOwnership:
    """Observe group provenance before Core drains the copy queues."""

    def __init__(self, manager):
        self._manager = manager
        self.owners = ()

    def __getattr__(self, key):
        return getattr(self._manager, key)

    def take_kv_cache_block_copies(self):
        managers = self._manager.coordinator.single_type_managers
        tagged = tuple(
            (src.block_id, dst.block_id, m.kv_cache_group_id)
            for m in managers
            for src, dst in getattr(m, "_pending_cow_copies", ())
        )
        copies, retained = self._manager.take_kv_cache_block_copies()
        if (
            tagged
            and len(tagged) == len(copies)
            and all(c.src_block_id == src and c.dst_block_id == dst for c, (src, dst, _) in zip(copies, tagged))
        ):
            self.owners = tagged
        return copies, retained


class AscendCopyScheduler(AsyncScheduler):
    def schedule(self, *args, **kwargs):
        manager = self.kv_cache_manager
        probe = _CopyOwnership(manager)
        self.kv_cache_manager = probe
        try:
            out = super().schedule(*args, **kwargs)
        finally:
            self.kv_cache_manager = manager
        if probe.owners and out.kv_cache_block_copies:
            out._ascend_cow_owners = probe.owners
        return out
