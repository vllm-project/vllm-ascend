# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDN input projection for Qwen3.5 sequence-parallel prefill."""

import os

import torch
import torch_npu
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.device.device_config import is_950


def try_gdn_agmm(layer, shard: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return QKVZ and the unprojected full sequence, or leave both to the caller."""
    if (
        rows < 4096
        or rows % 2
        or shard.shape != (rows // 2, 4096)
        or shard.dtype != torch.bfloat16
        or not is_forward_context_available()
        or not is_950()
        or getattr(layer, "disable_tp_for_ba_proj", False)
        or layer.gqa_interleaved_layout
        or hasattr(layer, "in_proj_qkv")
        or getattr(layer.out_proj, "pcp_group", None) is not None
        or "sole{" in os.getenv("HCCL_ALGO", "")
        or not callable(getattr(torch_npu, "npu_all_gather_quant_mm", None))
    ):
        return None
    config = layer.vllm_config
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 4
        or parallel.tensor_parallel_size != 2
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not config.model_config.enforce_eager
        or config.lora_config is not None
    ):
        return None
    projection = layer.in_proj_qkvz
    weight = getattr(projection, "weight", None)
    if (
        not isinstance(projection.quant_method, UnquantizedLinearMethod)
        or projection.bias is not None
        or getattr(projection, "gather_output", False)
        or getattr(projection, "disable_tp", False)
        or getattr(projection, "out_dtype", None) is not None
        or "forward" in vars(layer)
        or "forward" in vars(projection)
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or getattr(projection, "custom_op", None) is not None
        or weight is None
        or weight.dtype != torch.bfloat16
        or weight.shape != (10240, 4096)
        or not weight.is_contiguous()
        or any(m._forward_hooks or m._forward_pre_hooks for m in (layer, projection))
    ):
        return None

    metadata_by_layer = get_forward_context().attn_metadata
    if not isinstance(metadata_by_layer, dict):
        return None
    metadata = metadata_by_layer.get(layer.prefix)
    if not getattr(metadata, "num_prefills", 0) or getattr(metadata, "num_decodes", 0):
        return None
    group = get_tp_group()
    if group.world_size != 2:
        return None
    backend = group.device_group._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    qkvz, gathered, _ = torch_npu.npu_all_gather_quant_mm(
        shard.contiguous(), weight.t(), hcom, 2, gather_output=True, comm_mode="ai_cpu"
    )
    return qkvz, gathered
