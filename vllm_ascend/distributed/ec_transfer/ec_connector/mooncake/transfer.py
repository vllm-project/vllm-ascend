# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""Ascend Direct initialization for an ECMooncake TransferEngine."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.distributed.ec_transfer.ec_connector.mooncake.transfer import (
    MooncakeTransfer,
)

from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import (
    global_te,
)

if TYPE_CHECKING:
    from mooncake.engine import TransferEngine  # type: ignore[import-not-found, import-untyped]


class AscendMooncakeTransfer(MooncakeTransfer):
    """Use only fixed registered slabs with the process-wide Ascend engine."""

    _engine: TransferEngine | None

    def __init__(self, hostname: str, device_index: int, *, worker_managed: bool = True) -> None:
        """Record the NPU device and owners retained by the shared engine."""
        super().__init__(hostname, "ascend")
        self._device_index = device_index
        self._worker_managed = worker_managed
        self._retained_owners: list[object] = []

    def _ensure_engine(self) -> TransferEngine:
        """Lazily initialize the Ascend engine with the selected EC transport."""
        with self._engine_lock:
            if self._engine is None:
                torch.npu.set_device(self._device_index)
                self._engine = global_te.get_transfer_engine(
                    self._hostname, device_name=None, worker_managed=self._worker_managed
                )
            return self._engine

    def retain_owners(self, owners: list[object]) -> None:
        """Keep allocations alive while native channels may still reference them."""
        self._retained_owners.extend(owners)

    def register_memory(self, tensor: torch.Tensor) -> int:
        # Even an unconfirmed partial registration must keep its allocation.
        """Register fixed storage and retain it even if registration is uncertain."""
        self.retain_owners([tensor])
        return super().register_memory(tensor)

    def unregister_memory(self, tensor: torch.Tensor) -> bool:
        if not super().unregister_memory(tensor):
            return False
        self._retained_owners = [owner for owner in self._retained_owners if owner is not tensor]
        return True

    def close(self) -> None:
        """Release a drained EC worker's engine while Ascend Direct is still live."""
        if self._retained_owners:
            raise RuntimeError("Cannot release Mooncake EC engine with unconfirmed memory registrations")
        if self._engine is not None and self._worker_managed:
            global_te.release_worker_engine(self._engine)
            self._engine = None
