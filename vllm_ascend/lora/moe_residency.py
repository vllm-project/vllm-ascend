# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compare actual single-slot expert LoRA residency without managing adapters."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_ep_group
from vllm.lora.request import LoRARequest, _TensorLoRARequest

if TYPE_CHECKING:
    from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager

_Identity = tuple[int, str, str, bool]


def _identity(request: LoRARequest) -> _Identity | None:
    if isinstance(request, _TensorLoRARequest):
        return None
    return request.lora_int_id, request.lora_name, request.lora_path, request.is_3d_lora_weight


class MoELoRAResidency:
    """Track checkpoint provenance across native LRU activation, pinning and RPC loads."""

    def __init__(self, manager: LRUCacheWorkerLoRAManager):
        self._model_manager = manager._adapter_manager
        self._known: dict[int, tuple[_Identity, int]] = {}
        self._reloads: dict[int, int] = {}

    def snapshot(self) -> dict[int, Any]:
        # get_adapter() touches the LRU. list_adapters() returns a shallow copy.
        return self._model_manager.list_adapters()

    def record_loads(self, before: dict[int, Any], requests: Iterable[LoRARequest]) -> None:
        after = self.snapshot()
        # A cache hit by ID must never relabel old weights with a new path.
        self._known = {i: key for i, key in self._known.items() if i in after and before.get(i) is after[i]}
        for request in requests:
            i = request.lora_int_id
            identity = _identity(request)
            if i not in after or before.get(i) is after[i] or identity is None:
                continue
            if request.load_inplace:
                self._reloads[i] = self._reloads.get(i, 0) + 1
            self._known[i] = identity, self._reloads.get(i, 0)

    def check(self, requests: Iterable[LoRARequest], *, failed: bool = False) -> None:
        # The active slot can differ from the CPU cache, especially after a pin
        # or on idle ranks. Never send weights or tensor-backed requests.
        slots = self._model_manager.lora_index_to_id
        slot = slots[0] if len(slots) == 1 else None
        resident = self._known.get(slot) if slot is not None else None
        valid = not failed and len(slots) == 1 and (slot is None or resident is not None)
        active = False
        for request in requests:
            active = True
            valid = valid and resident is not None and _identity(request) == resident[0]

        group = get_ep_group().cpu_group
        states: list[Any] = [None] * dist.get_world_size(group)
        with torch.inference_mode(False):
            dist.all_gather_object(states, (resident, active, valid), group=group)
        if not all(ok for _, _, ok in states):
            raise ValueError("Cross-DP MoE LoRA activation failed or the active slot does not match the request.")
        if any(used for _, used, _ in states) and any(key is None or key != resident for key, _, _ in states):
            raise ValueError("Cross-DP MoE LoRA requires the same active adapter in slot 0 on every expert owner.")
