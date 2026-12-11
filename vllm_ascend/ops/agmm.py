# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8 AllGather Matmul for sequence-parallel column projections."""

import torch
import torch_npu
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym

from vllm_ascend.models.common.ops.fused_norm_quant import get_ascend_input_quant_key
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


def is_agmm_supported(layer) -> bool:
    """Check the projection once, before selecting the AIV communication path."""
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

    # AIV tiling accepts 2, 4 or 8 ranks. The kernel has eight peer address slots.
    # The activation key alone does not guarantee INT8 projection weights.
    scheme = getattr(layer.quant_method, "quant_method", None)
    return (
        get_ascend_device_type() == AscendDeviceType.A3
        and callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
        and layer.tp_size in (2, 4, 8)
        and layer.custom_op is None
        and 256 <= layer.input_size_per_partition < 65535
        and layer.bias is None
        and not layer.gather_output
        and type(scheme) is AscendW8A8DynamicLinearMethod
        and get_ascend_input_quant_key(layer) == kInt8DynamicTokenSym
    )


def all_gather_matmul(
    x: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    """Gather INT8 token shards and return this rank's BF16 output columns, including padding."""
    group = get_tp_group()
    backend = group.device_group._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    output, _ = torch_npu.npu_all_gather_base_mm(
        x,
        weight,
        hcom,
        group.world_size,
        x1_scale=x_scale.reshape(-1, 1),
        x2_scale=weight_scale.reshape(1, -1),
        gather_output=True,
        output_dtype=torch.bfloat16,
        comm_mode="aiv",
    )
    return output
