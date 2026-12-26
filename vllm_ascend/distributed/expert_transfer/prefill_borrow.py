# SPDX-License-Identifier: Apache-2.0
"""Non-owning W4A8 MXFP expert lists for single-pass eager decode."""

from __future__ import annotations

from copy import copy

import torch
from vllm.logger import logger

from vllm_ascend.quantization.quant_type import QuantType

from .decode_groups import MAX_LIST_EXPERTS
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView


class BorrowedExpertView(ExpertWeightView):
    """The list-mode scheme is private to overflow calls. Native loading stays batched."""

    def __init__(self, layer, scheme, tensors):
        super().__init__(layer, tensors)
        self.scheme = scheme


class BorrowWeights:
    def __init__(self, binding, scratch, mapping):
        self.scheme = copy(binding.adapter.quant_scheme)
        self.scheme.use_expert_weight_list = True
        self.resident = expert_lists(binding, binding.resident, binding.num_slots)
        self.scratch = scratch
        self.mapping = mapping

    def view(self, layer, count: int) -> BorrowedExpertView:
        tensors = {name: views + self.scratch[name][:count] for name, views in self.resident.items()}
        return BorrowedExpertView(layer, self.scheme, tensors)


def _supports_lists(binding) -> bool:
    scheme = binding.adapter.quant_scheme
    activation = binding.adapter.activation
    return (
        binding.device.type == "npu"
        and binding.num_slots < MAX_LIST_EXPERTS
        and scheme.quant_type == QuantType.W4A8MXFP
        and getattr(scheme, "group_size", None) == 32
        and getattr(activation, "value", activation) == "silu"
        and getattr(scheme, "use_expert_weight_list", True) is False
    )


def prepare_borrow_weights(bindings, buffer) -> None:
    """Build non-owning views before inference. Never retry after submitting a copy."""
    scratch = None
    for binding in bindings:
        if not _supports_lists(binding):
            continue
        try:
            if scratch is None:
                capacity = min(binding.num_experts, MAX_LIST_EXPERTS) - binding.num_slots
                scratch = expert_lists(binding, buffer, capacity)
                mapping = ExpertMapBuffer(binding.num_experts, binding.device)
            binding.borrow_weights = BorrowWeights(binding, scratch, mapping)
        except torch.OutOfMemoryError:
            raise
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            # Missing torch_npu constructors or incompatible physical layouts.
            # All layers share the same layout. No pool contents have changed.
            logger.warning("Skipping prefill borrowing for expert offload: %s", exc)
            return


def _nz_alias(t: torch.Tensor) -> torch.Tensor:
    """Give one packed expert its own NZ descriptor without copying the bytes.

    Unbinding a 3D NZ tensor retains the parent storage descriptor. The GMM
    tensor-list kernel requires a 2D matrix with an independent descriptor.
    Both the layer and the pool own the underlying tensors for the worker lifetime.
    """
    import torch_npu

    if not hasattr(torch_npu._C, "_construct_storage_from_data_pointer") or not hasattr(
        torch_npu._C, "_construct_NPU_Tensor_From_Storage_And_Metadata"
    ):
        raise RuntimeError("torch_npu does not support per-expert NZ storage aliases")
    raw = t.transpose(-2, -1)
    addr, size = raw.data_ptr(), raw.numel() * raw.element_size()
    backing = raw.untyped_storage()
    if not raw.is_contiguous() or not (
        backing.data_ptr() <= addr and addr + size <= backing.data_ptr() + backing.nbytes()
    ):
        raise ValueError("Borrowed NZ expert is not an independently packed storage slice")
    fmt = torch_npu.get_npu_format(raw)
    meta = dict(
        size=raw.shape,
        stride=raw.stride(),
        nbytes=size,
        dtype=raw.dtype,
        data_ptr=addr,
        storage_offset=0,
        device=raw.device,
        npu_format=fmt,
        layout=raw.layout,
        memory_format=torch.contiguous_format,
        requires_grad=False,
    )
    storage = torch_npu._C._construct_storage_from_data_pointer(addr, raw.device, size)
    out = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(meta, storage)
    if (
        out.data_ptr() != addr
        or torch_npu.get_npu_format(out) != fmt
        or torch_npu.get_storage_size(out) * out.element_size() != size
    ):
        raise RuntimeError("Failed to preserve borrowed NZ storage")
    return out.transpose(-2, -1)


def expert_lists(binding, weights: dict[str, torch.Tensor], count: int) -> dict[str, list[torch.Tensor]]:
    """Build once at allocation time. Slots may change contents, never addresses."""
    result = {}
    for name, src in weights.items():
        size = binding.host_store.prepared[name].expert_bytes
        if src.storage_offset() or count > len(src) or src.stride(0) * src.element_size() != size:
            raise ValueError(f"Unexpected physical expert stride for {name}")
        views = list(src.unbind(0)[:count])
        for i, view in enumerate(views):
            if view.data_ptr() != src.data_ptr() + i * size or view.numel() * view.element_size() != size:
                raise ValueError(f"Expected tightly packed expert weights for {name}")
        if not name.endswith("_scale"):
            views = [_nz_alias(view) for view in views]
        # Native W4A8 list mode expects the pre-transpose layout for both weights and scales.
        result[name + "_list"] = [view.transpose(0, 1) for view in views]
    return result
