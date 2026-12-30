# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 GDN SP projection with exact gather/linear fallback."""

import torch
import torch_npu
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.gdn_prefill_policy import is_exact_prefill
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather


def _projection(x: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    rows = positions.shape[-1]
    group = get_tp_group()
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX

    eligible = (
        get_ascend_device_type() == AscendDeviceType.A3
        and group.world_size == 4
        and x.ndim == weight.ndim == 2
        and tuple(weight.shape) == (3088, 2048)
        and x.shape[1] == 2048
        and x.dtype == weight.dtype == torch.bfloat16
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and 2048 < x.shape[0] <= 4096
        and rows == group.world_size * x.shape[0]
        and not torch.npu.is_current_stream_capturing()
        and not torch.is_grad_enabled()
        and not _EXTRA_CTX.in_profile_run
        and not _EXTRA_CTX.is_draft_model
        and is_exact_prefill(get_forward_context().attn_metadata, rows)
        and torch_npu.get_npu_format(x) == 2
        and torch_npu.get_npu_format(weight) == 2
    )
    if eligible:
        backend = group.device_group._get_backend(torch.device("npu"))
        comm = backend.get_hccl_comm_name(group.rank_in_group)
        output, _ = torch_npu.npu_all_gather_base_mm(
            x, weight.t(), comm, group.world_size, gather_output=True, comm_mode="ai_cpu"
        )
        return output
    # Decode, graph capture, mixed/padded/unknown metadata and other shapes
    # retain exactly the former gather -> trim -> local BF16 projection.
    return torch.nn.functional.linear(sp_all_gather(x)[:rows], weight)


def _fake(x: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return x.new_empty((positions.shape[-1], weight.shape[0]))


direct_register_custom_op(
    op_name="ascend_gdn_sp_projection",
    op_func=_projection,
    fake_impl=_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
