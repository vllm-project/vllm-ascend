# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional DeepGEMM output projection for DeepSeek V4.1 decode."""

import torch
import torch_npu
from vllm.config import get_current_vllm_config

from vllm_ascend.device.device_config import is_950
from vllm_ascend.utils import is_deepseek_v41, oproj_tp_enable

# Validated graph sizes for the target and draft. Other graphs use ordinary Wo.
_DECODE_ROWS = (192, 256)


def prepare_wo_weight(layer) -> None:
    """Prepare native weight views after the official MXFP8 weights are loaded."""
    config = get_current_vllm_config()
    parallel = config.parallel_config
    if (
        not is_950()
        or not is_deepseek_v41(config.model_config.hf_config)
        or config.kv_transfer_config is None
        or not config.kv_transfer_config.is_kv_consumer
        or config.model_config.enforce_eager
        or parallel.tensor_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.use_sequence_parallel_moe
        or oproj_tp_enable()
        or layer.bias is not None
    ):
        return
    weight, scale = layer.weight.detach(), layer.weight_scale.detach()
    if weight.device.type != "npu" or weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
        return
    if layer.prefix.endswith(".wo_a") and weight.shape == (8, 4096, 1024) and scale.shape == (8, 64, 1024, 2):
        dims = (1, 2)
    elif layer.prefix.endswith(".wo_b") and weight.shape == (8192, 5120) and scale.shape == (128, 5120, 2):
        dims = (0, 1)
    else:
        return

    from vllm_ascend.third_party.deepgemm import load_deepgemm

    if load_deepgemm().get_num_sms() != 32:
        return
    weight = weight.transpose(*dims)
    scale = scale.contiguous().view(torch.int16).squeeze(-1).transpose(*dims)
    if hasattr(layer, "_deepgemm_wo_weight"):
        # Graphs retain the original addresses across an in-place weight reload.
        layer._deepgemm_wo_weight[0].copy_(weight)
        layer._deepgemm_wo_weight[1].copy_(scale)
    else:
        layer._deepgemm_wo_weight = (weight.contiguous(), scale)


def pack_activation_scale(scale: torch.Tensor) -> torch.Tensor:
    """Pack adjacent E8M0 bytes with the token dimension at stride one."""
    words = scale.view(torch.uint8).view(torch.int16).squeeze(-1)
    return words.permute(1, 2, 0).contiguous().permute(2, 0, 1)


def try_project_wo(projector, x: torch.Tensor, out: torch.Tensor) -> bool:
    """Consume BF16 after inverse RoPE and write BF16 into the caller's output."""
    m = x.shape[0]
    if (
        m not in _DECODE_ROWS
        or not projector.support_fp8_attention
        or projector.enable_pcp_o_proj_weight_sharding
        or x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or x.shape != (m, 64, 512)
        or not x.is_contiguous()
        or out.dtype != torch.bfloat16
        or out.shape != (m, 5120)
        or not out.is_contiguous()
        or out.storage_offset() % 16
    ):
        return False
    wo_a = getattr(projector.wo_a, "_deepgemm_wo_weight", None)
    wo_b = getattr(projector.wo_b, "_deepgemm_wo_weight", None)
    if wo_a is None or wo_b is None or any(t.device != x.device for t in (out, *wo_a, *wo_b)):
        return False

    from vllm_ascend.third_party.deepgemm import load_deepgemm

    fp8, scale = torch_npu.npu_dynamic_mx_quant(x.view(m, 8, 4096), dst_type=torch.float8_e4m3fn)
    load_deepgemm().experimental.v41f_wv_o_proj((fp8, pack_activation_scale(scale)), wo_a, wo_b, out)
    return True
