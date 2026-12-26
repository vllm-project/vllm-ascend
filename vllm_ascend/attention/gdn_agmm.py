# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel GDN prefill with fused AllGather and QKVZ projection."""

import torch
from vllm.distributed.parallel_state import GroupCoordinator, get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.attention.utils import is_dcp_enabled, is_pcp_enabled
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops import agmm

# Small prefills keep the ordinary gather. This is a token threshold, independent of hidden width.
_MIN_PREFILL_TOKENS = 4096


def supports_layer(layer, config) -> bool:
    """Check the native GDN layout once, before installing a decoder adapter."""
    if (
        layer is None
        or not config.model_config.enforce_eager
        or config.lora_config is not None
        or is_pcp_enabled(config)
        or is_dcp_enabled(config)
        or not is_950()
        or not agmm.supports_agmm_with_input(getattr(layer, "tp_size", 0))
    ):
        return False
    out_proj = getattr(layer, "out_proj", None)
    return (
        getattr(getattr(layer, "forward", None), "__func__", None) is AscendGatedDeltaNetAttention.forward
        and not getattr(layer, "gqa_interleaved_layout", True)
        and not hasattr(layer, "in_proj_qkv")
        and hasattr(layer, "in_proj_qkvz")
        and hasattr(layer, "in_proj_ba")
        and not getattr(layer, "disable_tp_for_ba_proj", False)
        and getattr(out_proj, "pcp_group", None) is None
        and not getattr(out_proj, "reduce_results", True)
    )


def select_group(layer, shard: torch.Tensor, positions: torch.Tensor | None) -> GroupCoordinator | None:
    """Choose the live TP group before normalization or any collective starts."""
    if positions is None or torch.compiler.is_compiling():
        return None
    group = get_tp_group()
    if group is None or not _can_fuse(layer, shard, positions.shape[-1], group):
        return None
    return group


def _can_fuse(layer, shard: torch.Tensor, rows: int, group: GroupCoordinator) -> bool:
    size = group.world_size
    if (
        size != layer.tp_size
        or rows < _MIN_PREFILL_TOKENS
        or shard.ndim != 2
        or shard.shape[0] * size != rows
        or shard.dtype != torch.bfloat16
        or shard.device.type != "npu"
        or torch.is_grad_enabled()
        or not is_forward_context_available()
    ):
        return False
    metadata = get_forward_context().attn_metadata
    meta = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    if (
        getattr(meta, "num_prefills", 0) <= 0
        or getattr(meta, "num_decodes", 0) > 0
        or getattr(meta, "num_spec_decodes", 0) > 0
    ):
        return False

    # Weight loading, quantization and user hooks can change after construction.
    proj = layer.in_proj_qkvz
    weight = getattr(proj, "weight", None)
    return (
        isinstance(getattr(proj, "quant_method", None), UnquantizedLinearMethod)
        and proj.bias is None
        and not getattr(proj, "gather_output", False)
        and getattr(proj, "tp_size", None) == size
        and getattr(proj, "tp_rank", None) == group.rank_in_group
        and not getattr(proj, "disable_tp", False)
        and getattr(proj, "out_dtype", None) is None
        and getattr(proj, "custom_op", None) is None
        and weight is not None
        and weight.device == shard.device
        and weight.dtype == shard.dtype
        and weight.shape == (getattr(proj, "output_size_per_partition", None), shard.shape[1])
        and weight.is_contiguous()
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not any("forward" in vars(m) or m._forward_hooks or m._forward_pre_hooks for m in (layer, proj))
    )


class _ProjectedGDN:
    """Per-call view for the native packed and unpacked GDN implementations."""

    def __init__(self, layer, qkvz: torch.Tensor):
        self._layer = layer
        self._qkvz = qkvz

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def in_proj_qkvz(self, _hidden_states):
        return self._qkvz, None


def project_and_attend(layer, shard: torch.Tensor, group: GroupCoordinator) -> torch.Tensor:
    """Project QKVZ once and feed the same collective's gathered rows to BA."""
    qkvz, gathered = agmm.all_gather_matmul_with_input(shard, layer.in_proj_qkvz.weight.t(), group)
    # The installer verifies the native forward. Bind its implementation to
    # a per-call view so BA sees full rows without replacing the real projection.
    return layer.forward.__func__(_ProjectedGDN(layer, qkvz), gathered)
