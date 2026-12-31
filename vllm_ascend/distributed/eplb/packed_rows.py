# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Zero-copy byte rows for tightly packed, stacked NZ expert weights."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
import torch_npu

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, is_internal_npu_format

_NZ_C0_16 = 50
_C0 = 16
_FIELDS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def _compact(tensor: torch.Tensor) -> bool:
    return (
        tensor.is_contiguous() and tensor.storage_offset() == 0 and tensor.untyped_storage().nbytes() == tensor.nbytes
    )


def _byte_rows(weight: torch.Tensor) -> torch.Tensor:
    # TODO: use a public torch_npu raw storage alias when available. A normal
    # view keeps the NZ descriptor and format_cast would reorder the payload.
    rows = weight.size(0)
    width = weight.nbytes // rows
    core = torch_npu._C
    storage = core._construct_storage_from_data_pointer(weight.data_ptr(), weight.device, weight.nbytes)
    if storage._cdata == weight.untyped_storage()._cdata:
        raise ValueError("EPLB byte rows need independent storage metadata")
    alias = core._construct_NPU_Tensor_From_Storage_And_Metadata(
        {
            "size": (rows, width),
            "stride": (width, 1),
            "dtype": torch.uint8,
            "storage_offset": 0,
            "npu_format": ACL_FORMAT_FRACTAL_ND,
        },
        storage,
    )
    if (
        alias.data_ptr() != weight.data_ptr()
        or alias.device != weight.device
        or alias.dtype != torch.uint8
        or alias.shape != (rows, width)
        or not _compact(alias)
        or torch_npu.get_npu_format(alias) != ACL_FORMAT_FRACTAL_ND
        or torch_npu.get_npu_format(weight) != _NZ_C0_16
    ):
        raise ValueError("Invalid EPLB NZ byte alias")
    return alias


class PackedExpertRows(list[torch.Tensor]):
    """Hold the owners of the non-owning aliases for the whole registration."""

    def __init__(self, views: Sequence[torch.Tensor], layer: Any, owners: tuple[torch.Tensor, ...]):
        super().__init__(views)
        self.layer = layer
        self.owners = owners
        self.layout = [(t.shape, t.dtype, torch_npu.get_npu_format(t)) for t in owners]
        self.validate()

    def validate(self) -> None:
        for name, owner, row, layout in zip(_FIELDS, self.owners, self, self.layout, strict=True):
            if (
                getattr(self.layer, name) is not owner
                or not _compact(owner)
                or (owner.shape, owner.dtype, torch_npu.get_npu_format(owner)) != layout
                or row.data_ptr() != owner.data_ptr()
                or row.nbytes != owner.nbytes
                or row.device != owner.device
                or row.dtype != torch.uint8
                or row.ndim != 2
                or row.size(0) != owner.size(0)
                or not _compact(row)
                or is_internal_npu_format(row)
            ):
                raise RuntimeError("Packed EPLB weights changed, register the layer again")


# Limit alias creation to the model currently being registered. vLLM performs
# another view(torch.uint8) which does not propagate Python tensor attributes.
_PENDING: ContextVar[dict[int, tuple[Any, tuple[torch.Tensor, ...]]] | None] = ContextVar(
    "pending_packed_experts", default=None
)


@contextmanager
def register_packed_rows(model: Any) -> Iterator[None]:
    pending: dict[int, tuple[Any, tuple[torch.Tensor, ...]]] = {}
    token = _PENDING.set(pending)
    try:
        yield
        if not pending:
            return
        for idx, views in enumerate(model.expert_weights):
            if views and isinstance(views[0], torch.Tensor):
                binding = pending.pop(views[0].data_ptr(), None)
                if binding is not None:
                    model.expert_weights[idx] = PackedExpertRows(views, *binding)
        if pending:
            raise RuntimeError("EPLB registration replaced a packed weight alias")
    finally:
        _PENDING.reset(token)


def packed_expert_views(layer: Any, weights: list[Any]) -> list[torch.Tensor] | None:
    """Opt in only when every expert occupies a whole number of NZ tiles."""
    pending = _PENDING.get()
    if pending is None or len(weights) != len(_FIELDS) or getattr(layer, "_deepgemm_mega_moe", None) is None:
        return None
    core = getattr(torch_npu, "_C", None)
    if not all(
        callable(getattr(core, name, None))
        for name in ("_construct_storage_from_data_pointer", "_construct_NPU_Tensor_From_Storage_And_Metadata")
    ):
        return None
    slots = layer.local_num_experts
    for name, w in zip(_FIELDS, weights, strict=True):
        if (
            not isinstance(w, torch.Tensor)
            or getattr(layer, name, None) is not w
            or w.device.type != "npu"
            or w.device != weights[0].device
            or not w.numel()
            or not w.ndim
            or w.size(0) != slots
            or w.element_size() != 1
            or not _compact(w)
        ):
            return None
    for w in weights[:2]:
        if (
            w.dtype != torch.uint8
            or w.ndim != 3
            or torch_npu.get_npu_format(w) != _NZ_C0_16
            or w.size(1) % _C0
            or w.size(2) % _C0
        ):
            return None
    if any(is_internal_npu_format(w) for w in weights[2:]):
        return None
    views = [_byte_rows(w) for w in weights[:2]]
    views.extend(w.detach().view(torch.uint8).view(slots, -1) for w in weights[2:])
    if views[0].data_ptr() in pending:
        raise ValueError("EPLB cannot migrate two layers sharing packed expert storage")
    pending[views[0].data_ptr()] = (layer, tuple(weights))
    return views
