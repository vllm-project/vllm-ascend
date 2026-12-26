# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INT8, BF16 and MXFP8 AllGather Matmul for sequence-parallel column projections."""

import torch
import torch_npu
from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kMxfp8Dynamic
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.models.common.ops.fused_norm_quant import get_ascend_input_quant_key
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, AscendDeviceType, get_ascend_device_type

try:
    from cann_ops_transformer import all_gather_quant_matmul
    from cann_ops_transformer.ops.mc2.common import CommChannelBuilderManager
except ImportError:
    all_gather_quant_matmul = None

_ACL_FLOAT8_E8M0 = 293
_ACL_BF16 = 15
_MX_GROUP_SIZE = 32
_HCCL_RESERVED_BYTES = 2 * 1024 * 1024


def agmm_with_residual(
    x: torch.Tensor, residual: torch.Tensor, positions: torch.Tensor, layer_name: str, output_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch the projection to the layer that owns the fusion and fallback policy."""
    layer = get_forward_context().no_compile_layers[layer_name]
    return layer.agmm_with_residual(x, residual, positions)


def agmm_with_residual_fake(
    x: torch.Tensor, residual: torch.Tensor, positions: torch.Tensor, layer_name: str, output_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # The projection has one row per unpadded position. The residual stays local.
    return x.new_empty((positions.shape[0], output_size)), residual.new_empty(residual.shape)


direct_register_custom_op(
    op_name="agmm_with_residual",
    op_func=agmm_with_residual,
    mutates_args=[],
    fake_impl=agmm_with_residual_fake,
    dispatch_key="PrivateUse1",
)


def is_agmm_supported(layer) -> bool:
    """Check the projection once, before selecting the AIV communication path."""
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

    # AIV tiling accepts 2, 4 or 8 ranks. The kernel has eight peer address slots.
    # The activation key alone does not guarantee INT8 projection weights.
    scheme = getattr(layer.quant_method, "quant_method", None)
    if not (
        get_ascend_device_type() == AscendDeviceType.A3
        and callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
        and layer.tp_size in (2, 4, 8)
        and layer.custom_op is None
        and 256 <= layer.input_size_per_partition < 65535
        and layer.bias is None
        and not layer.gather_output
    ):
        return False
    if isinstance(layer.quant_method, UnquantizedLinearMethod):
        return layer.weight.dtype == torch.bfloat16
    return (
        callable(getattr(torch.ops.npu, "npu_add_rms_norm_dynamic_quant", None))
        and type(scheme) is AscendW8A8DynamicLinearMethod
        and get_ascend_input_quant_key(layer) == kInt8DynamicTokenSym
    )


def try_pcp_all_gather_matmul(layer, x: torch.Tensor, group: GroupCoordinator) -> torch.Tensor | None:
    if not isinstance(layer, ColumnParallelLinear) or layer.gather_output or layer.bias is not None:
        return None
    if not isinstance(layer.quant_method, UnquantizedLinearMethod) or getattr(layer, "custom_op", None) is not None:
        return None
    if group.world_size not in (2, 4, 8) or not callable(getattr(torch_npu, "npu_all_gather_base_mm", None)):
        return None
    if torch.is_grad_enabled() or x.device.type != "npu" or x.dtype != torch.bfloat16:
        return None
    if x.ndim != 2 or not x.numel() or not 256 <= x.shape[1] < 65535:
        return None
    weight = getattr(layer, "weight", None)
    if weight is None or weight.device != x.device or weight.dtype != x.dtype or weight.ndim != 2 or not weight.numel():
        return None
    if weight.shape[1] != x.shape[1] or not (weight.is_contiguous() or weight.t().is_contiguous()):
        return None
    if torch_npu.get_npu_format(x) == torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_ND:
        return all_gather_matmul(x.contiguous(), weight.t(), group=group)
    return None


def is_agmm_v3_supported(layer) -> bool:
    """The caller checks MX fusion capability and the packed W8A8 MXFP8 scheme."""
    # The V3 kernel is optional and may be missing from the installed CANN package.
    if all_gather_quant_matmul is None:
        return False

    # V3 supports only these TP group sizes.
    if layer.tp_size not in (2, 4, 8, 16):
        return False

    # The fused projection does not apply a bias.
    if layer.bias is not None:
        return False

    # Calling V3 directly would bypass the layer's custom projection.
    if layer.custom_op is not None:
        return False

    # The fused norm must produce MXFP8 activations and their dynamic scales.
    if get_ascend_input_quant_key(layer) != kMxfp8Dynamic:
        return False

    # V3 consumes one E8M0 scale per group of 32 values along K.
    if layer.quant_method.quant_method.group_size != _MX_GROUP_SIZE:
        return False

    # The V3 kernel limits the input width of each TP partition.
    k = layer.input_size_per_partition
    if not 256 <= k < 65535:
        return False

    # Each packed scale pair covers two 32-element groups without padding.
    if k % 64 != 0:  # noqa: SIM103 - Keep each V3 eligibility check explicit.
        return False

    return True


def init_agmm_v3_context(k: int, min_rows: int) -> int | None:
    """Set up V3 channels before profiling and return the supported local row limit."""
    group = get_tp_group()
    backend = group.device_group._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    builder = CommChannelBuilderManager(hcom)
    buffer_bytes = builder.get_hccl_buffer_size()
    # K is 64-aligned. Each group of 32 FP8 values adds one E8M0 scale byte.
    row_bytes = group.world_size * (k + k // _MX_GROUP_SIZE)
    max_rows = (buffer_bytes - _HCCL_RESERVED_BYTES) // row_bytes
    if max_rows < min_rows:
        return None

    # Match CANN's all_gather_quant_matmul tag so the first forward reuses the URMA/UBMEM channels.
    builder.create_context(hcom + "all_gather_matmul")
    return max_rows


def supports_agmm_with_input(world_size: int) -> bool:
    """Check availability and the group-size limits of the AI CPU collective."""
    return (
        2 <= world_size <= 64
        and (world_size & (world_size - 1)) == 0
        and callable(getattr(torch_npu, "npu_all_gather_quant_mm", None))
    )


def all_gather_matmul_with_input(
    x: torch.Tensor, weight: torch.Tensor, group: GroupCoordinator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (gathered @ weight, gathered) for a BF16 shard and a [K, N] weight.

    The caller selects a compatible layout before entering this collective.
    Resolve the live communicator on every call so group replacement is safe.
    """
    backend = group.device_group._get_backend(x.device)
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    output, gathered, _ = torch_npu.npu_all_gather_quant_mm(
        x.contiguous(), weight, hcom, group.world_size, gather_output=True, comm_mode="ai_cpu"
    )
    return output, gathered


def all_gather_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor | None = None,
    weight_scale: torch.Tensor | None = None,
    group: GroupCoordinator | None = None,
) -> torch.Tensor:
    """Gather INT8 token shards and return this rank's BF16 output columns, including padding."""
    group = get_tp_group() if group is None else group
    backend = group.device_group._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    if x_scale is None and weight_scale is None:
        output, _ = torch_npu.npu_all_gather_base_mm(
            x, weight, hcom, group.world_size, gather_output=True, comm_mode="aiv"
        )
        return output
    if x_scale is None or weight_scale is None:
        raise ValueError("x_scale and weight_scale must be provided together")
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


def all_gather_matmul_v3(
    x: torch.Tensor, weight: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor
) -> torch.Tensor:
    """Gather MXFP8 shards and project with the ND weight using AGMM V3."""
    output, _, _ = all_gather_quant_matmul(
        x,
        weight,
        get_tp_group().device_group,
        x1_scale=x_scale,
        x2_scale=weight_scale,
        group_sizes=[1, 1, _MX_GROUP_SIZE],
        x1_scale_dtype=_ACL_FLOAT8_E8M0,
        x2_scale_dtype=_ACL_FLOAT8_E8M0,
        y_dtype=_ACL_BF16,
        comm_mode="aiv_urma",
    )
    return output
