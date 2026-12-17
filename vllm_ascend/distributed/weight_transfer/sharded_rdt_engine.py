# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIXL READ transport for the upstream sharded RDT load plan."""

from typing import Any

import ray
import torch
from vllm.distributed.weight_transfer.sharded_rdt_engine import (
    ShardedRDTWeightTransferEngine,
    _Bucket,
    _PullHooks,
)

from vllm_ascend.distributed.weight_transfer.hixl_session import HixlSession


class ShardedRDTHixlWeightTransferEngine(ShardedRDTWeightTransferEngine):
    """Use the same plan, registrations, pull window and reload as vLLM."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._hixl: HixlSession | None = None
        self._copied: dict[int, Any] = {}
        self._pending: dict[Any, tuple[Any, int, int]] = {}

    def update_weights(self, update_info: dict[str, Any]) -> None:
        # Event recording and the base engine's final synchronize use the current device.
        with torch.npu.device(self.device):
            try:
                super().update_weights(update_info)
            except BaseException:
                # Discard control refs only. Never acknowledge unconfirmed READs.
                # Require re-init (or worker restart if disconnect is unsafe).
                self._pending.clear()
                self._hooks = None
                raise

    def _pin_arena(self, buckets: list[_Bucket]) -> None:
        self._slot_bytes = slot = max((b.nbytes for b in buckets), default=0)
        if not slot:
            return
        self._hixl = HixlSession(self.device)
        arena = self._arena = self._hixl.allocate(self._num_buffers * slot)
        for b in buckets:
            b.targets = [arena[i * slot : i * slot + b.nbytes] for i in range(self._num_buffers)]
            b.srcs = [self._source_views(b, target) for target in b.targets]
        ray.get([actor.attach.remote(self._consumer_id, self._hixl.endpoint) for actor in self._producers])

    def _ray_hooks(self) -> _PullHooks:
        for actor in self._producers:
            # _resolve_producers enables Ray tensor transport for NIXL. HIXL
            # sends only small descriptors and performs its own READs.
            actor._ray_enable_tensor_transport = False
        hooks = super()._ray_hooks()

        def issue(bucket: _Bucket, sync_idx: int, target: torch.Tensor) -> Any:
            # The upstream loop refills before applying the previous bucket.
            # Fetch a descriptor here, never write to the slot until get().
            actor = self._producers[bucket.producer]
            ref = actor.bucket.remote(self._consumer_id, bucket.seq, sync_idx)
            self._pending[ref] = actor, sync_idx, bucket.seq
            return ref

        def get(refs: list[Any], targets: list[torch.Tensor]) -> None:
            assert self._hixl is not None
            descriptors = ray.get(refs)
            for (_, _, size), target in zip(descriptors, targets, strict=True):
                if size != target.nbytes:
                    raise ValueError(f"HIXL bucket size {size} does not match target {target.nbytes}")
            reads = []
            for (endpoint, address, size), target in zip(descriptors, targets, strict=True):
                event = self._copied.get(target.data_ptr())
                if event is not None:
                    event.synchronize()
                reads.append(self._hixl.read(endpoint, target, address, size))
            releases = []
            for ref, request in zip(refs, reads, strict=True):
                self._hixl.wait(request)
                actor, sync_idx, seq = self._pending.pop(ref)
                releases.append(actor.release_bucket.remote(sync_idx, self._consumer_id, seq))
            ray.get(releases)

        return _PullHooks(issue=issue, wait=hooks.wait, get=get, register=hooks.register)

    def _apply(self, bucket: _Bucket, slot: int) -> None:
        pointer = bucket.targets[slot].data_ptr()
        if pointer not in self._copied:
            self._copied[pointer] = torch.npu.Event()
        try:
            super()._apply(bucket, slot)
        finally:
            self._copied[pointer].record()

    def _drop_plan(self) -> None:
        for event in self._copied.values():
            event.synchronize()
        self._copied.clear()
        self._pending.clear()
        if self._hixl is not None:
            self._hixl.close()
            ray.get([actor.detach.remote(self._consumer_id, self._hixl.endpoint) for actor in self._producers])
            self._hixl = None
        self._arena = None  # HixlSession owns registration, not Ray.
        super()._drop_plan()
