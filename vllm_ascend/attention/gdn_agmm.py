# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager GDN prefill using the active sequence-parallel token group."""

from types import MethodType

import torch
import torch_npu
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend import envs
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.attention.utils import is_dcp_enabled, is_pcp_enabled
from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter

# Small prefills keep the ordinary gather. This is a token threshold, independent of hidden width.
_MIN_PREFILL_TOKENS = 4096


def install_gdn_agmm(decoder, config) -> None:
    """Select the adapter once, after the decoder has chosen its SP layout."""
    layer = getattr(decoder, "linear_attn", None)
    if (
        layer is None
        or not decoder.use_attn_reduce_scatter_for_moe
        or not getattr(decoder.mlp, "is_sequence_parallel", False)
        or decoder.layer_scale
        or "forward" in vars(decoder)
        or not config.model_config.enforce_eager
        or config.lora_config is not None
        or is_pcp_enabled(config)
        or is_dcp_enabled(config)
        or not is_950()
        or not callable(getattr(torch_npu, "npu_all_gather_quant_mm", None))
        or "sole{" in envs.HCCL_ALGO.lower()
    ):
        return
    if (
        getattr(getattr(layer, "forward", None), "__func__", None) is not AscendGatedDeltaNetAttention.forward
        or getattr(layer, "gqa_interleaved_layout", True)
        or hasattr(layer, "in_proj_qkv")
        or not hasattr(layer, "in_proj_qkvz")
        or getattr(layer, "disable_tp_for_ba_proj", False)
        or getattr(layer.out_proj, "pcp_group", None) is not None
        or getattr(layer.out_proj, "reduce_results", True)
    ):
        return
    # Do not modify the decoder class, the GDN module or either projection.
    decoder.forward = MethodType(_forward_sp_gdn, decoder)


def _can_fuse(layer, shard: torch.Tensor, rows: int, group) -> bool:
    size = group.world_size
    # The torch_npu operator accepts power-of-two communication groups up to 64.
    if (
        not 2 <= size <= 64
        or size & (size - 1)
        or size != layer.tp_size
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
    if not getattr(meta, "num_prefills", 0) or getattr(meta, "num_decodes", 0) or getattr(meta, "num_spec_decodes", 0):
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


def _project_and_attend(layer, shard: torch.Tensor, group) -> torch.Tensor:
    backend = group.device_group._get_backend(shard.device)
    hcom = backend.get_hccl_comm_name(group.rank_in_group)
    qkvz, gathered, _ = torch_npu.npu_all_gather_quant_mm(
        shard.contiguous(),
        layer.in_proj_qkvz.weight.t(),
        hcom,
        group.world_size,
        gather_output=True,
        comm_mode="ai_cpu",
    )
    # BA consumes the gathered rows. The view supplies QKVZ without caching
    # activations on the module or replacing any projection during a forward.
    return AscendGatedDeltaNetAttention.forward(_ProjectedGDN(layer, qkvz), gathered)


def _forward_sp_gdn(self, hidden_states, residual, positions=None, **kwargs):
    # Decide before normalization changes the residual or a collective starts.
    group = None if torch.compiler.is_compiling() or positions is None else get_tp_group()
    if group is None or not _can_fuse(self.linear_attn, hidden_states, positions.shape[-1], group):
        return type(self).forward(self, hidden_states, residual, positions, **kwargs)

    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)

    hidden_states = sp_reduce_scatter(_project_and_attend(self.linear_attn, hidden_states, group))
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    return self.mlp(hidden_states, already_sequence_parallel=True), residual
