# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 AIV token collectives for unquantized linear projections."""

import torch
import torch_npu
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod

from vllm_ascend.device import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, is_internal_npu_format

# Group sizes supported by the AIV projection operators, independent of the
# hardware capability that enables their use.
_AIV_PROJECTION_GROUP_SIZES = (2, 4, 8)


def _can_fuse_projection(layer, x: torch.Tensor, group: GroupCoordinator) -> bool:
    if x.device.type != "npu" or x.ndim != 2 or not x.numel() or torch.is_grad_enabled():
        return False
    if x.dtype not in (torch.float16, torch.bfloat16) or not 256 <= x.shape[1] < 65535:
        return False
    if layer.bias is not None or not isinstance(layer.quant_method, UnquantizedLinearMethod):
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.AIV_PROJECTION_COLLECTIVES):
        return False
    if group.world_size not in _AIV_PROJECTION_GROUP_SIZES:
        return False
    weight = layer.weight
    if weight.device != x.device or weight.dtype != x.dtype or weight.ndim != 2 or not weight.numel():
        return False
    if weight.shape[1] != x.shape[1] or not (weight.is_contiguous() or weight.t().is_contiguous()):
        return False
    return torch_npu.get_npu_format(weight) in (ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ)


def _collective_args(layer, x: torch.Tensor, group: GroupCoordinator) -> tuple[torch.Tensor, torch.Tensor, str, int]:
    # Padding can give ranks different strides. Keep the choice of collective independent of them.
    if is_internal_npu_format(x):
        x = torch_npu.npu_format_cast(x, ACL_FORMAT_FRACTAL_ND)
    backend = group.device_group._get_backend(x.device)
    return x.contiguous(), layer.weight.t(), backend.get_hccl_comm_name(group.rank_in_group), group.world_size


def gather_and_project(
    projection, hidden: torch.Tensor, group: GroupCoordinator, *, restore_idx: torch.Tensor | None = None
) -> torch.Tensor:
    """Gather token rows and apply a column projection in request order."""
    op = getattr(torch_npu, "npu_all_gather_base_mm", None)
    plain_column = isinstance(projection, ColumnParallelLinear) and not projection.gather_output
    can_fuse = plain_column and getattr(projection, "custom_op", None) is None
    if not can_fuse or not callable(op) or not _can_fuse_projection(projection, hidden, group):
        gathered = group.all_gather(hidden, dim=0)
    else:
        # AIV requires gather_output. Local hooks can reuse it without a second collective.
        projected, gathered = op(*_collective_args(projection, hidden, group), gather_output=True, comm_mode="aiv")
        module = torch.nn.modules.module
        local_hooks = projection._forward_hooks or projection._forward_pre_hooks
        global_hooks = module._global_forward_hooks or module._global_forward_pre_hooks
        overridden = "forward" in vars(projection) or "apply" in vars(projection.quant_method)
        compiled = projection._compiled_call_impl is not None
        if not (local_hooks or global_hooks or overridden or compiled or torch.is_autocast_enabled("npu")):
            del gathered
            return projected if restore_idx is None else projected[restore_idx]
        del projected

    if restore_idx is not None:
        gathered = gathered[restore_idx]
    result = projection(gathered)
    return result[0] if isinstance(result, tuple) else result


def try_matmul_reduce_scatter(
    layer, x: torch.Tensor, group: GroupCoordinator, *, indices: torch.Tensor | None = None
) -> torch.Tensor | None:
    """Scatter projected rows on the token group, leaving any TP reduction to the caller."""
    if not _can_fuse_projection(layer, x, group) or not callable(
        getattr(torch_npu, "npu_mm_reduce_scatter_base", None)
    ):
        return None
    rows = x.shape[0] if indices is None else indices.numel()
    if not rows or rows % group.world_size:
        return None
    args = _collective_args(layer, x if indices is None else x[indices], group)
    return DeviceOperator.npu_mm_reduce_scatter_base(*args, comm_mode="aiv")
