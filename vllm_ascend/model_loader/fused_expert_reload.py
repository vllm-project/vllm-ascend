# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint views for online direct reload of fused Ascend experts."""

from contextlib import contextmanager

import torch_npu
from vllm.config import get_current_vllm_config
from vllm.model_executor.utils import retire_parameter

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, transpose_expert_weight_last_two_dims


def can_borrow_expert_storage(param, runtime, expected_format):
    ckpt = getattr(param, "_ckpt", None)
    if ckpt is None or runtime.device.type != "npu" or runtime.ndim != 3:
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.EXPERT_RELOAD_STORAGE_ALIAS):
        return False
    if not all(
        hasattr(torch_npu._C, name)
        for name in (
            "_construct_storage_from_data_pointer",
            "_construct_NPU_Tensor_From_Storage_And_Metadata",
        )
    ):
        return False
    shape, stride, dtype, offset = ckpt[1]
    if len(shape) != 3:
        return False
    experts, rows, cols = shape
    # Each aligned expert plane occupies the same byte range in ND and NZ.
    return (
        min(shape) > 0
        and rows % 16 == cols % 16 == 0
        and offset == runtime.storage_offset() == 0
        and dtype == runtime.dtype
        and tuple(stride) == (rows * cols, cols, 1)
        and runtime.is_contiguous()
        and tuple(runtime.shape) == (experts, cols, rows)
        and runtime.untyped_storage().nbytes() == runtime.numel() * runtime.element_size()
        and torch_npu.get_npu_format(runtime) == expected_format
    )


def borrow_nd(owner, shape, stride):
    # set_(owner.untyped_storage()) would share its format descriptor. Create a
    # non-owning StorageImpl with its own ND descriptor. The caller holds owner
    # throughout the transaction; an alias must never outlive its allocation.
    storage = owner.untyped_storage()
    desc = torch_npu._C._construct_storage_from_data_pointer(storage.data_ptr(), owner.device, storage.nbytes())
    metadata = dict(
        size=tuple(shape),
        stride=tuple(stride),
        storage_offset=0,
        dtype=owner.dtype,
        npu_format=ACL_FORMAT_FRACTAL_ND,
    )
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, desc)


def refill_expert_planes(param):
    owner = param._ascend_expert_runtime
    if param.data_ptr() != owner.data_ptr() or param.untyped_storage()._cdata == owner.untyped_storage()._cdata:
        raise RuntimeError("expert reload requires an active checkpoint view")
    if torch_npu.get_npu_format(owner) == ACL_FORMAT_FRACTAL_ND:
        for target, source in zip(owner.unbind(0), param.data.unbind(0), strict=True):
            target.copy_(source.transpose(0, 1).contiguous())
    else:
        for expert in param.data.unbind(0):
            # The contiguous transpose owns its bytes before this plane is
            # overwritten. TorchNPU performs the format conversion.
            packed = torch_npu.npu_format_cast(expert.T.contiguous().unsqueeze(0), ACL_FORMAT_FRACTAL_NZ)
            n = expert.numel()
            if packed.untyped_storage().nbytes() != n * expert.element_size():
                raise ValueError("unexpected physical size for aligned NZ expert")
            expert.view(-1).copy_(borrow_nd(packed, (n,), (1,)))
            del packed
    param.data = owner


def process_fused_expert_weights(layer, pad_weight):
    """Build the kernel layout once, then refill the same expert planes after each update."""
    if hasattr(layer.w13_weight, "_ascend_expert_runtime"):
        refill_expert_planes(layer.w13_weight)
        refill_expert_planes(layer.w2_weight)
        return

    mega = use_cann_megamoe(get_current_vllm_config())
    if mega and get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP):
        raise RuntimeError("Direct reload requires MegaMoE support for unquantized experts")
    expected_format = ACL_FORMAT_FRACTAL_ND if mega else ACL_FORMAT_FRACTAL_NZ
    for name in ("w13_weight", "w2_weight"):
        param = getattr(layer, name)
        runtime = transpose_expert_weight_last_two_dims(pad_weight(param.data))
        if not mega:
            runtime = torch_npu.npu_format_cast(runtime, ACL_FORMAT_FRACTAL_NZ)
        if not can_borrow_expert_storage(param, runtime, expected_format):
            raise RuntimeError(f"Direct reload cannot reuse {name} storage for the checkpoint layout")
        param.data = runtime
        param._ascend_expert_runtime = runtime
        if mega:
            setattr(layer, name + "_list", list(runtime.unbind(0)))
            retire_parameter(layer, name)


@contextmanager
def expert_checkpoint_views(model):
    """Expose ND expert views before vLLM plans its remaining checkpoint views."""
    views = []
    for name, param in model.named_parameters():
        owner = getattr(param, "_ascend_expert_runtime", None)
        if owner is None:
            continue
        expected = ACL_FORMAT_FRACTAL_ND if getattr(param, "retired", False) else ACL_FORMAT_FRACTAL_NZ
        if (
            param._ckpt[0] is not model._ckpt_owner
            or param.device != owner.device
            or param.data_ptr() != owner.data_ptr()
            or not can_borrow_expert_storage(param, owner, expected)
        ):
            raise RuntimeError(f"Direct reload cannot reuse expert storage for {name}")
        shape, stride, _, _ = param._ckpt[1]
        views.append((param, param.data, borrow_nd(owner, shape, stride)))

    # Let the upstream lifecycle validate all other tensors. Restore bindings
    # when the engine refuses to start, including on a reentrant start.
    try:
        for param, _, view in views:
            param.data = view
        yield
    except BaseException:
        for param, previous, _ in views:
            param.data = previous
        raise
