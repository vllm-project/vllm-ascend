# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HIXL READ transport for the upstream sharded RDT load plan."""

import uuid
from typing import TYPE_CHECKING, Any

import ray
import torch
from vllm.distributed.weight_transfer.sharded_rdt_engine import ShardedRDTWeightTransferEngine

from vllm_ascend.distributed.weight_transfer.hixl_session import HixlSession
from vllm_ascend.distributed.weight_transfer.sharded_rdt_compat import SPLIT

if TYPE_CHECKING or SPLIT:
    from vllm.distributed.weight_transfer.sharded_engine import _Bucket
    from vllm.distributed.weight_transfer.sharded_rdt_engine import RDTConsumerAPI

    class _HixlConsumer(RDTConsumerAPI):
        """Reuse Ray registration and wait. HIXL owns memory and READs."""

        def __init__(self, engine):
            super().__init__()
            self.engine = engine

        def connect(self, init_info, consumer_id):
            if not init_info.trainer_actor_names:
                raise ValueError("Empty HIXL producer list")
            self._consumer_id = consumer_id
            self._producers = [
                ray.get_actor(name, namespace=init_info.trainer_actor_namespace)
                for name in init_info.trainer_actor_names
            ]
            self.engine._producers = self._producers

        def issue(self, bucket, sync_idx, target):
            return self.engine._issue(bucket, sync_idx, target)

        def get(self, handles, targets):
            self.engine._get(handles, targets)
else:
    from vllm.distributed.weight_transfer.sharded_rdt_engine import _Bucket, _PullHooks


class ShardedRDTHixlWeightTransferEngine(ShardedRDTWeightTransferEngine):
    """Use the same plan, registrations, pull window and reload as vLLM."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if SPLIT:
            self._api = _HixlConsumer(self)
        self._failed = False
        self._generation = ""
        self.slot_waits = 0
        self._hixl: HixlSession | None = None
        self._copied: dict[int, Any] = {}
        self._pending: dict[Any, tuple[Any, int, int]] = {}

    def init_transfer_engine(self, init_info: Any) -> None:
        # The split API connects before dropping the old plan. Disconnect
        # first so a re-init can never detach from the replacement actors.
        if self._hixl is not None:
            self._drop_plan()
        super().init_transfer_engine(init_info)
        self._failed = False

    def update_weights(self, update_info: dict[str, Any]) -> None:
        if self._failed:
            raise RuntimeError("Reinitialize HIXL and reload all weights before retrying")
        # Event recording and the base engine's final synchronize use the current device.
        with torch.npu.device(self.device):
            try:
                super().update_weights(update_info)
            except BaseException:
                # Discard control refs only. Never acknowledge unconfirmed READs.
                # Require re-init (or worker restart if disconnect is unsafe).
                self._pending.clear()
                self._failed = True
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
        self._generation = uuid.uuid4().hex
        ray.get([actor.attach.remote(self._consumer_id, self._generation) for actor in self._producers])

    if not TYPE_CHECKING and not SPLIT:

        def _ray_hooks(self) -> Any:
            for actor in self._producers:
                actor._ray_enable_tensor_transport = False
            hooks = super()._ray_hooks()
            return _PullHooks(issue=self._issue, wait=hooks.wait, get=self._get, register=hooks.register)

    def _issue(self, bucket: _Bucket, sync_idx: int, target: torch.Tensor) -> Any:
        # The upstream loop refills before applying the previous bucket.
        # Fetch a descriptor here, never write to the slot until get().
        actor = self._producers[bucket.producer]
        ref = actor.bucket.remote(self._consumer_id, bucket.seq, sync_idx, self._generation)
        self._pending[ref] = actor, sync_idx, bucket.seq
        return ref

    def _get(self, refs: list[Any], targets: list[torch.Tensor]) -> None:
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
                self.slot_waits += 1
            reads.append(self._hixl.read(endpoint, target, address, size))
        releases = []
        for ref, request in zip(refs, reads, strict=True):
            self._hixl.wait(request)
            actor, sync_idx, seq = self._pending.pop(ref)
            releases.append(actor.release_bucket.remote(sync_idx, self._consumer_id, seq, self._generation))
        ray.get(releases)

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
            ray.get([actor.detach.remote(self._consumer_id, self._generation) for actor in self._producers])
            self._hixl = None
        self._arena = None  # HixlSession owns registration, not Ray.
        super()._drop_plan()
