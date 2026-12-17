#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Physical expert-major views for fixed placement, including CANN MegaMoE payloads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch_npu

from vllm_ascend.quantization.nz import fp4_nz_for_dtype
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

from .expert_offload_utils import PreparedExpertTensor
from .expert_weight_transfer import ACL_MEMCPY_DEVICE_TO_DEVICE, ACL_MEMCPY_DEVICE_TO_HOST, copy_physical

VERIFY_CHUNK_BYTES = 16 << 20
_ND_FORMATS = (0, 2)  # ACL_FORMAT_UNDEFINED / ACL_FORMAT_ND


def npu_format_of(t: torch.Tensor) -> int:
    if t.device.type != "npu":
        return 0
    return int(torch_npu.get_npu_format(t))


def is_nz_tensor(t: torch.Tensor) -> bool:
    return npu_format_of(t) not in _ND_FORMATS


def bytes_per_expert(t: torch.Tensor) -> int:
    """Storage bytes occupied by one expert row; dim 0 must be storage-major."""
    num_experts = t.shape[0]
    total = t.untyped_storage().nbytes()
    if t.storage_offset() or num_experts == 0 or total == 0 or total % num_experts != 0:
        raise ValueError(
            f"expert tensor '{tuple(t.shape)}' storage ({total}B) is not divisible by "
            f"num_experts={num_experts}; this quantization layout is not supported by "
            "expert rotation yet."
        )
    return total // num_experts


def _replace_layer_tensor(layer: torch.nn.Module, attr: str, new_tensor: torch.Tensor) -> None:
    cur = getattr(layer, attr)
    if isinstance(cur, torch.nn.Parameter):
        cur.data = new_tensor
    else:
        setattr(layer, attr, new_tensor)


def _nz_cast_like(quant_type: QuantType, new: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Cast a fresh allocation to the same internal format as ``ref``.

    The cast must happen while the allocation's pointer is still private (no
    view has been handed out), mirroring what process_weights_after_loading
    does for the original tensor.
    """
    if quant_type in (QuantType.W4A8MXFP, QuantType.W4A4MXFP):
        return fp4_nz_for_dtype(ref.dtype).cast(new)
    if quant_type == QuantType.W4A8:
        # ModelSlim casts the packed int8 tensor to NZ BEFORE viewing it as
        # int32. Recreate that physical layout; casting int32 directly would
        # use a different C0 tile and corrupt the packed expert bytes.
        if new.dtype != torch.int32:
            raise ValueError("W4A8 rotation expects processed int32-packed weights")
        return torch_npu.npu_format_cast(new.view(torch.int8), npu_format_of(ref)).view(torch.int32).contiguous()
    if quant_type == QuantType.W8A8:
        return torch_npu.npu_format_cast(new, ACL_FORMAT_FRACTAL_NZ)
    # Unquantized weights: maybe_trans_nz may or may not have cast them.
    return torch_npu.npu_format_cast(new, npu_format_of(ref))


@dataclass(frozen=True)
class _RoleSpec:
    attrs: tuple[str, ...]  # layer attr candidates, first hit wins
    transposed_view: bool = False  # NZ weight consumed as a transpose(1,2) view


_ROLE_SPECS: dict[tuple[QuantType, str], _RoleSpec] = {
    (QuantType.W4A4MXFP, "w1"): _RoleSpec(attrs=("w13_weight",), transposed_view=True),
    (QuantType.W4A4MXFP, "w2"): _RoleSpec(attrs=("w2_weight",), transposed_view=True),
    (QuantType.W4A4MXFP, "w1_scale"): _RoleSpec(attrs=("w13_weight_scale",)),
    (QuantType.W4A4MXFP, "w2_scale"): _RoleSpec(attrs=("w2_weight_scale",)),
    (QuantType.W4A8MXFP, "w1"): _RoleSpec(attrs=("w13_weight_packed", "w13_weight"), transposed_view=True),
    (QuantType.W4A8MXFP, "w2"): _RoleSpec(attrs=("w2_weight_packed", "w2_weight"), transposed_view=True),
    (QuantType.W4A8MXFP, "w1_scale"): _RoleSpec(attrs=("w13_weight_scale",)),
    (QuantType.W4A8MXFP, "w2_scale"): _RoleSpec(attrs=("w2_weight_scale",)),
    (QuantType.W4A8, "w1"): _RoleSpec(attrs=("w13_weight",)),
    (QuantType.W4A8, "w2"): _RoleSpec(attrs=("w2_weight",)),
    (QuantType.W4A8, "w1_scale"): _RoleSpec(attrs=("w13_weight_scale",)),
    (QuantType.W4A8, "w2_scale"): _RoleSpec(attrs=("w2_weight_scale",)),
    (QuantType.W4A8, "w1_scale_bias"): _RoleSpec(attrs=("w13_scale_bias",)),
    (QuantType.W4A8, "w2_scale_bias"): _RoleSpec(attrs=("w2_scale_bias",)),
    (QuantType.W8A8, "w1"): _RoleSpec(attrs=("w13_weight",)),
    (QuantType.W8A8, "w2"): _RoleSpec(attrs=("w2_weight",)),
    (QuantType.W8A8, "w1_scale"): _RoleSpec(attrs=("w13_weight_scale_fp32",)),
    (QuantType.W8A8, "w2_scale"): _RoleSpec(attrs=("w2_weight_scale",)),
    (QuantType.NONE, "w1"): _RoleSpec(attrs=("w13_weight",)),
    (QuantType.NONE, "w2"): _RoleSpec(attrs=("w2_weight",)),
}

SUPPORTED_QUANT_TYPES = tuple(dict.fromkeys(qt for qt, _ in _ROLE_SPECS))


def supported_quant_type(quant_type: QuantType) -> bool:
    return any(qt == quant_type for qt, _ in _ROLE_SPECS)


_MEGA_ROLE_SPECS: dict[tuple[QuantType, str], _RoleSpec] = {
    (QuantType.W4A8MXFP, "w1"): _RoleSpec(attrs=("cann_mega_moe_w13_weight_list",)),
    (QuantType.W4A8MXFP, "w2"): _RoleSpec(attrs=("cann_mega_moe_w2_weight_list",)),
    (QuantType.W4A8MXFP, "w1_scale"): _RoleSpec(attrs=("cann_mega_moe_w13_weight_scale_list",)),
    (QuantType.W4A8MXFP, "w2_scale"): _RoleSpec(attrs=("cann_mega_moe_w2_weight_scale_list",)),
}


def allocate_rows(t, rows, spec, quant_type):
    """Recreate the original pre-transpose NZ cast or scale strides without copying dummy slot contents."""
    if is_nz_tensor(t):
        shape = (rows, t.shape[2], t.shape[1]) if spec.transposed_view else (rows, *t.shape[1:])
        raw = torch.empty(shape, dtype=t.dtype, device=t.device)
        result = _nz_cast_like(quant_type, raw, t)
        if spec.transposed_view:
            result = result.transpose(1, 2)
    else:
        if t.stride(0) * t.element_size() != bytes_per_expert(t):
            raise ValueError("expert weights must be storage-major along dimension zero")
        result = torch.empty_strided((rows, *t.shape[1:]), t.stride(), dtype=t.dtype, device=t.device)
    if bytes_per_expert(result) != bytes_per_expert(t):
        raise ValueError("native expert stride changed when resizing the device allocation")
    return result


def _payload(layer, attr, mega):
    value = getattr(layer, attr)
    if mega:
        if not isinstance(value, list) or len(value) != 1:
            raise ValueError(f"{attr} must contain one expert-major CANN payload")
        value = value[0]
    return value.detach()


def _check_copy(expected, target, size, offset=0, scratch=None):
    if scratch is None:
        scratch = torch.empty(min(size, VERIFY_CHUNK_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True)
    if target.numel() != size or scratch.numel() == 0:
        raise ValueError("invalid expert verification size")
    for start in range(0, size, scratch.numel()):
        count = min(scratch.numel(), size - start)
        host = scratch[:count]
        copy_physical(host, expected, count, ACL_MEMCPY_DEVICE_TO_HOST, src_offset=offset + start)
        if not torch.equal(host, target[start : start + count]):
            raise RuntimeError(f"expert split failed byte verification at offset {offset + start}")


def prepare_fixed_weights(layer, staging, quant_type, *, mega, static, rotating, allocate, reuse, verify, scratch=None):
    """Own only the suffix on the host. Reuse direct checkpoint allocations after conversion has completed."""
    source = layer if staging is None else staging
    offset = static if staging is None else 0
    specs = _MEGA_ROLE_SPECS if mega else _ROLE_SPECS
    resident, host, layouts = {}, {}, {}
    for (kind, role), spec in specs.items():
        if kind != quant_type:
            continue
        attr = next((key for key in spec.attrs if getattr(source, key, None) is not None), None)
        if attr is None:
            continue
        tensor = _payload(source, attr, mega)
        if tensor.shape[0] != offset + rotating:
            raise ValueError(f"{attr} has {tensor.shape[0]} rows, expected {offset + rotating}")
        per_expert = bytes_per_expert(tensor)
        size = per_expert * rotating
        name = attr.removeprefix("cann_mega_moe_").removesuffix("_list").removesuffix("_packed")
        if allocate is None and reuse is None:
            prepared = PreparedExpertTensor.allocate_pinned(rotating, per_expert, first_local_expert=static)
        else:
            dst = reuse.pop(name) if reuse is not None else allocate(size)
            if dst.device.type != "cpu" or dst.dtype != torch.uint8 or dst.numel() != size or not dst.is_contiguous():
                raise ValueError(f"{attr} changed storage size or layout during conversion")
            prepared = PreparedExpertTensor(dst.view(rotating, per_expert), per_expert, first_local_expert=static)
        byte_offset = offset * per_expert
        for chunk in (prepared.data, *prepared.extra_data):
            copy_physical(chunk, tensor, chunk.numel(), ACL_MEMCPY_DEVICE_TO_HOST, src_offset=byte_offset)
            if verify:
                _check_copy(tensor, chunk.view(-1), chunk.numel(), byte_offset, scratch)
            byte_offset += chunk.numel()
        if staging is None:
            prefix = allocate_rows(tensor, static, spec, quant_type)
            # NZ allocation can enqueue a cast that writes the destination.
            torch.npu.current_stream(tensor.device).synchronize()
            copy_physical(prefix, tensor, static * per_expert, ACL_MEMCPY_DEVICE_TO_DEVICE)
            if verify:
                snapshot = torch.empty(static * per_expert, dtype=torch.uint8, device="cpu", pin_memory=True)
                copy_physical(snapshot, prefix, snapshot.numel(), ACL_MEMCPY_DEVICE_TO_HOST)
                _check_copy(tensor, snapshot, snapshot.numel())
            if mega:
                setattr(layer, attr, [prefix])
            else:
                _replace_layer_tensor(layer, attr, prefix)
        prefix = _payload(layer, attr, mega)
        if (
            prefix.shape[0] != static
            or prefix.dtype != tensor.dtype
            or prefix.shape[1:] != tensor.shape[1:]
            or prefix.stride()[1:] != tensor.stride()[1:]
            or npu_format_of(prefix) != npu_format_of(tensor)
            or bytes_per_expert(prefix) != per_expert
        ):
            raise ValueError(f"incompatible static and rotating native layout for {attr}")
        host[role] = prepared
        resident[role] = prefix
        layouts[role] = spec
    required = {role for kind, role in specs if kind == quant_type}
    # W4A8 may omit both scale biases. A single bias cannot be used alone.
    if quant_type == QuantType.W4A8 and not {"w1_scale_bias", "w2_scale_bias"}.intersection(host):
        required -= {"w1_scale_bias", "w2_scale_bias"}
    if not required or host.keys() != required or reuse:
        raise ValueError("incomplete expert weight bundle")
    return resident, host, layouts
