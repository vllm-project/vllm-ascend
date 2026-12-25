# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Coordinate expert LoRA residency before a cross-DP MoE forward.

Device slots are worker-local cache entries, not adapter identities. Expert
communication carries global adapter IDs and translates them at the receiver.
The CPU control collective also makes each receiver load its own expert shard;
exchanging IDs alone cannot make an absent adapter's weights available.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_ep_group
from vllm.lora.request import LoRARequest, _TensorLoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager, WorkerLoRAManager

if TYPE_CHECKING:
    from vllm.lora.layers import LoRAMapping

    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def lora_slots_to_ids(indices: torch.Tensor, slot_ids: torch.Tensor | None) -> torch.Tensor:
    if slot_ids is None:
        return indices
    return torch.where(indices >= 0, slot_ids[indices.clamp(min=0)], -1)


def lora_ids_to_slots(adapter_ids: torch.Tensor, slot_ids: torch.Tensor | None) -> torch.Tensor:
    if slot_ids is None:
        return adapter_ids
    # A fixed max_loras dimension keeps this usable during graph replay.
    matches = (adapter_ids.unsqueeze(-1) == slot_ids) & (adapter_ids.unsqueeze(-1) > 0)
    return torch.where(matches.any(dim=-1), matches.to(torch.long).argmax(dim=-1), -1)


_AdapterIdentity = tuple[str, int, str, bool]
_TENSOR_REQUEST_ERROR = "Cross-DP MoE LoRA does not support worker-local _TensorLoRARequest."


def _adapter_identity(request: LoRARequest) -> _AdapterIdentity:
    # base_model_name describes the serving model. load_inplace is a per-step
    # activation policy, independent of the checkpoint and its weight layout.
    return request.lora_name, request.lora_int_id, request.lora_path, request.is_3d_lora_weight


def _request_metadata(requests: Iterable[LoRARequest]) -> dict[_AdapterIdentity, bool] | None:
    metadata: dict[_AdapterIdentity, bool] = {}
    for request in requests:
        # Worker-local tensor requests must never enter all_gather_object.
        # Signal rejection in the same collective, even for an otherwise idle peer.
        if isinstance(request, _TensorLoRARequest):
            return None
        key = _adapter_identity(request)
        metadata[key] = metadata.get(key, False) or request.load_inplace
    return metadata


class MoELoRACoordinator:
    """One coordinator per runner, used only by MoE LoRA with DP > 1.

    All ranks in the MoE group, including idle DP ranks, must call synchronize
    once per forward. It runs before graph dispatch, never inside a graph or a
    per-layer hot path. The existing worker manager owns loading and eviction.
    """

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        worker_manager: WorkerLoRAManager,
        *,
        dp_size: int,
    ) -> MoELoRACoordinator | None:
        if dp_size <= 1:
            return None
        # Reuse the contexts installed by the existing MoE LoRA wrapper. The
        # runner need not depend on a particular expert wrapper or quantizer.
        wrappers = {
            context.punica_wrapper
            for module in model.modules()
            if (context := getattr(module, "_ascend_moe_lora_context", None)) is not None
        }
        if not wrappers:
            return None
        # Mapping-only updates pass an empty request set. The base manager
        # would evict all adapters, including those needed by remote tokens.
        if not isinstance(worker_manager, LRUCacheWorkerLoRAManager):
            raise TypeError(
                "Cross-DP MoE LoRA requires LRUCacheWorkerLoRAManager to preserve resident adapters "
                f"during mapping updates, got {type(worker_manager).__name__}."
            )
        # EP's CPU group spans all ranks sharing experts, including flattened
        # MoE-TP execution without expert parallelism.
        return cls(worker_manager, list(wrappers), get_ep_group().cpu_group)

    def __init__(
        self,
        worker_manager: LRUCacheWorkerLoRAManager,
        wrappers: list[PunicaWrapperNPU],
        cpu_group: dist.ProcessGroup,
    ) -> None:
        self.worker_manager = worker_manager
        # Upstream does not expose slot identities through the worker manager.
        # Keep access to its model manager here until it provides that API.
        self.model_manager = worker_manager._adapter_manager
        self.cpu_group = cpu_group
        self._active_union: dict[int, LoRARequest] | None = None
        self.slot_ids = torch.full((self.model_manager.lora_slots,), -1, dtype=torch.long, device=worker_manager.device)
        self._last_slot_ids: tuple[int | None, ...] | None = None
        for wrapper in wrappers:
            wrapper.moe_lora_slot_ids = self.slot_ids

    def _gather(self, value):
        values = [None] * dist.get_world_size(self.cpu_group)
        dist.all_gather_object(values, value, group=self.cpu_group)
        return values

    def _required_adapters(self, requests: Iterable[LoRARequest]) -> dict[int, LoRARequest]:
        local = _request_metadata(requests)
        error = None
        if local == {}:
            # A base-only step has no activation barrier. Report refresh errors
            # in the request collective so peers cannot enter MoE alone.
            try:
                self._refresh_slot_ids()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        gathered = self._gather((local, error))
        errors = [failure for _, failure in gathered if failure is not None]
        if errors:
            raise RuntimeError(f"Cross-DP MoE LoRA slot refresh failed on peer ranks: {errors}")
        if any(metadata is None for metadata, _ in gathered):
            raise NotImplementedError(_TENSOR_REQUEST_ERROR)
        by_id: dict[int, LoRARequest] = {}
        for metadata, _ in gathered:
            for identity, reload_requested in metadata.items():
                name, adapter_id, path, is_3d = identity
                previous = by_id.get(adapter_id)
                if previous is not None:
                    if _adapter_identity(previous) != identity:
                        raise ValueError(f"Conflicting LoRA requests across MoE ranks for adapter {adapter_id}.")
                    previous.load_inplace |= reload_requested
                else:
                    # Merge reloads on a fresh request without mutating the scheduler's objects.
                    by_id[adapter_id] = LoRARequest(
                        name, adapter_id, path, load_inplace=reload_requested, is_3d_lora_weight=is_3d
                    )
        if len(by_id) > self.model_manager.lora_slots:
            raise ValueError(
                f"Cross-DP MoE needs {len(by_id)} simultaneous LoRA adapters, "
                f"but --max-loras={self.model_manager.lora_slots}. "
                "Set --max-loras to cover the union of adapters scheduled across DP ranks."
            )

        return by_id

    def synchronize(self, requests: Iterable[LoRARequest]) -> None:
        self._active_union = None
        by_id = self._required_adapters(requests)
        if not by_id:
            # All ranks agreed no adapters are needed. Keep mapping guards active.
            self._active_union = by_id
            return
        error = None
        try:
            self.worker_manager.set_active_adapters(set(by_id.values()), None)
            missing = by_id.keys() - set(self.model_manager.lora_index_to_id)
            if missing:
                raise RuntimeError(f"LoRA adapters are not resident after activation: {sorted(missing)}")
            self._refresh_slot_ids()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        # A missing checkpoint or pinned-cache eviction must fail every peer
        # before any rank enters the MoE device collectives.
        errors = self._gather(error)
        if any(errors):
            raise RuntimeError(f"Cross-DP MoE LoRA activation failed on peer ranks: {errors}")
        self._active_union = by_id

    def finish_step(self) -> None:
        self._active_union = None

    @contextmanager
    def requests_for_local_mapping(self, requests: set[LoRARequest]) -> Iterator[set[LoRARequest]]:
        if self._active_union is not None:
            for request in requests:
                active = self._active_union.get(request.lora_int_id)
                if isinstance(request, _TensorLoRARequest):
                    raise NotImplementedError(_TENSOR_REQUEST_ERROR)
                if active is None or _adapter_identity(active) != _adapter_identity(request):
                    raise ValueError(
                        f"LoRA request {request.lora_int_id} does not match the synchronized MoE adapters."
                    )
            # The LRU worker manager still applies the mapping with an empty
            # request set. Reactivating requests here would reload load_inplace.
            yield set()
        else:
            # Dummy/capture setup outside a synchronized forward may change
            # residency. Publish its new slots after upstream activation.
            yield requests
            self._refresh_slot_ids()

    def _refresh_slot_ids(self) -> None:
        # The manager mutates its list in place. Snapshot CPU metadata without
        # reading the device buffer, whose address must stay fixed for replay.
        slots = tuple(self.model_manager.lora_index_to_id)
        if len(slots) != self.slot_ids.numel():
            raise RuntimeError(f"Expected LoRA slot table length {self.slot_ids.numel()}, got {len(slots)}.")
        if slots == self._last_slot_ids:
            return
        ids = [adapter_id if adapter_id is not None else -1 for adapter_id in slots]
        self.slot_ids.copy_(torch.tensor(ids, dtype=torch.long, device="cpu"))
        self._last_slot_ids = slots


class CoordinatedLoRAManager:
    """Route language, tower and connector mappings through the same step guard.

    The coordinator keeps the original manager for the collective activation.
    Only the runner uses this view, including its direct multimodal calls.
    """

    def __init__(self, coordinator: MoELoRACoordinator) -> None:
        self._coordinator = coordinator

    def __getattr__(self, name: str) -> Any:
        return getattr(self._coordinator.worker_manager, name)

    def set_active_adapters(self, requests: set[LoRARequest], mapping: LoRAMapping | None) -> None:
        with self._coordinator.requests_for_local_mapping(requests) as pending:
            self._coordinator.worker_manager.set_active_adapters(pending, mapping)
