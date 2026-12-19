# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager sequence-parallel GDN input projection for Qwen3.5."""

import os

import torch
import torch_npu
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import is_internal_npu_format

# Limit dispatch to the measured BF16 prefill tile. In particular the
# gathered rows must not include SP padding or the BA projection sees it.
_TP_SIZE = 8
_PREFILL_TOKENS = 16384
_HIDDEN_SIZE = 4096
_LOCAL_QKVZ_SIZE = 2560


def try_gdn_agmm(layer, shard: torch.Tensor, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return the gathered input and local QKVZ, or leave both operations to the caller."""
    if (
        num_tokens != _PREFILL_TOKENS
        or shard.shape != (_PREFILL_TOKENS // _TP_SIZE, _HIDDEN_SIZE)
        or shard.dtype != torch.bfloat16
        or not get_current_hardware_profile().supports(HardwareCapability.ALL_GATHER_MATMUL_CCU)
        or os.getenv("HCCL_OP_EXPANSION_MODE") != "CCU_SCHED"
        or not callable(getattr(torch_npu, "npu_all_gather_base_mm", None))
    ):
        return None

    config = layer.vllm_config
    parallel = config.parallel_config
    if (
        not config.model_config.enforce_eager
        or config.lora_config is not None
        or parallel.tensor_parallel_size != _TP_SIZE
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or layer.gqa_interleaved_layout
        or hasattr(layer, "in_proj_qkv")
        or getattr(layer.out_proj, "pcp_group", None) is not None
        or not is_forward_context_available()
    ):
        return None

    metadata = get_forward_context().attn_metadata
    meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    if meta is None or meta.num_prefills <= 0 or meta.num_decodes or meta.num_spec_decodes:
        return None

    proj = layer.in_proj_qkvz
    weight = getattr(proj, "weight", None)
    if (
        weight is None
        or weight.shape != (_LOCAL_QKVZ_SIZE, _HIDDEN_SIZE)
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or not isinstance(proj.quant_method, UnquantizedLinearMethod)
        or proj.bias is not None
        or proj.gather_output
        or getattr(proj, "custom_op", None) is not None
        or proj._forward_hooks
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or proj._forward_pre_hooks
        or is_internal_npu_format(weight)
    ):
        return None

    group = get_tp_group()
    if group.world_size != _TP_SIZE:
        return None
    if not hasattr(layer, "_agmm_hcom"):
        backend = group.device_group._get_backend(torch.device("npu"))
        layer._agmm_hcom = backend.get_hccl_comm_name(group.rank_in_group)
    projected, gathered = torch_npu.npu_all_gather_base_mm(
        shard.contiguous(), weight.t(), layer._agmm_hcom, group.world_size, gather_output=True, comm_mode="ccu"
    )
    return gathered, projected
