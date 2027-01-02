#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Quantize BF16 weights at load time for Ascend INT8 (W8A8_DYNAMIC and W8A16) schemes."""

from __future__ import annotations

import torch
from vllm.distributed import get_tp_group
from vllm.model_executor.layers.linear import register_weight_loader_v2_supported_method
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, weight_amax
from vllm.model_executor.utils import replace_parameter

from vllm_ascend.quantization.method_adapters import (
    AscendOnlineFusedMoEMethod,
    AscendOnlineLinearMethod,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    AscendW8A8DynamicLinearMethod,
)
from vllm_ascend.quantization.methods.wna16.w8a16 import AscendW8A16LinearMethod

__all__ = [
    "AscendInt8PerChannelOnlineLinearMethod",
    "AscendInt8PerChannelOnlineMoEMethod",
    "AscendOnlineW8A16LinearMethod",
    "quantize_last_dim_to_int8",
]

# Symmetric INT8: the representable magnitudes are -127..127 and the dequant
# scale is ``amax / 127``, matching ModelSlim and llm-compressor's
# INT8 W8A8_DYNAMIC recipe.
_INT8_MAX = torch.iinfo(torch.int8).max
# Limit each FP32 encoding tile to 16 MiB for large expert stacks.
_QUANT_CHUNK_ELEMS = 4 * 1024 * 1024


def _reduce_amax(amax: torch.Tensor, reduce_group) -> torch.Tensor:
    """Take the max amax across the ranks that shard the weight."""
    if reduce_group is None or reduce_group.world_size <= 1:
        return amax
    torch.distributed.all_reduce(
        amax,
        op=torch.distributed.ReduceOp.MAX,
        group=reduce_group.device_group,
    )
    return amax


def quantize_last_dim_to_int8(
    weight: torch.Tensor,
    *,
    reduce_group=None,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode [..., K] rows with one symmetric scale per output channel.

    Reduce amax over the ranks sharing K, then encode against the stored
    [..., 1] scale. A scale that rounds to zero produces an all-zero row.
    """
    if weight.dtype == torch.int8:
        raise NotImplementedError(
            f"Refusing to re-quantize an already-int8 online-quantized weight of shape {tuple(weight.shape)}. "
            "Reloading weights into an online-quantized model is not supported."
        )

    original_shape = weight.shape
    reduction_shape = (*original_shape[:-1], 1)
    contraction_dim = original_shape[-1] if original_shape else 0
    if weight.numel() == 0 or contraction_dim == 0:
        return (
            torch.empty(original_shape, dtype=torch.int8, device=weight.device),
            torch.zeros(reduction_shape, dtype=scale_dtype, device=weight.device),
        )

    flat = weight.reshape(-1, contraction_dim)
    rows = flat.shape[0]

    # ``weight_amax`` reduces with ``aminmax``, so no full-size ``|weight|`` is
    # ever materialized and the amax pass needs no chunking.
    amax = weight_amax(flat, dim=-1, keepdim=True).float()
    amax = _reduce_amax(amax, reduce_group)

    # Avoid tensor division by a device scalar here: on A5 that can flush
    # representable BF16 subnormal scales. Encode against the stored scale.
    scale = (amax / _INT8_MAX).to(scale_dtype)
    stored = scale.float()
    valid = stored > 0
    # A subnormal divisor can overflow the device reciprocal. Rescale both
    # operands by the same power of two, and use a neutral divisor for zero.
    shift = torch.where(stored < torch.finfo(torch.float32).tiny, 2.0**64, 1.0)
    divisor = torch.where(valid, stored * shift, 1.0)
    row_step = max(1, _QUANT_CHUNK_ELEMS // contraction_dim)
    qweight = torch.empty_like(flat, dtype=torch.int8)
    for start in range(0, rows, row_step):
        tile = slice(start, start + row_step)
        codes = flat[tile].float() * shift[tile]
        codes.div_(divisor[tile]).round_().clamp_(-_INT8_MAX, _INT8_MAX)
        qweight[tile] = torch.where(valid[tile], codes, 0.0).to(torch.int8)
    return qweight.view(original_shape), scale.view(reduction_shape)


def _linear_reduce_group(layer: torch.nn.Module):
    """Only a split input dimension needs an amax reduction."""
    k = getattr(layer, "input_size", None)
    local_k = getattr(layer, "input_size_per_partition", None)
    # ReplicatedLinear(disable_tp=True) has no group and sets tp_size to None.
    if local_k == k:
        return None
    if k is None or local_k is None or (getattr(layer, "tp_size", None) or 0) <= 1:
        raise ValueError("Missing TP metadata for an INT8 input shard.")

    # Custom ops own the actual partition (including shared-expert TP).
    # Layer names alone cannot identify the correct communicator.
    op = getattr(layer, "custom_op", None)
    group = op.comm_group if op is not None else get_tp_group()
    if group is None:
        raise ValueError("Missing TP group for an INT8 input shard.")
    return group


def _check_shards(layer, group, weights: tuple[torch.Tensor, ...], error: str | None = None) -> None:
    """Check load order and local shapes before entering a device MAX collective."""
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", "")
    shapes = tuple((tuple(w.shape), w.dtype) for w in weights)
    if any(w.is_meta or w.dtype != torch.bfloat16 or not w.numel() for w in weights):
        error = "expected nonempty materialized BF16 weights"
    elif len(weights) == 1:
        w = weights[0]
        if w.ndim != 2 or w.shape != (
            getattr(layer, "output_size_per_partition", w.shape[0]),
            getattr(layer, "input_size_per_partition", w.shape[1]),
        ):
            error = "invalid linear shard"
        elif group is not None and (
            group.world_size != layer.tp_size
            or group.rank_in_group != layer.tp_rank
            or group.world_size * w.shape[1] != layer.input_size
        ):
            error = "linear communication group disagrees with K partition"
    else:
        w13, w2 = weights
        cfg = layer.moe_config
        if (
            w13.ndim != 3
            or w2.ndim != 3
            or w13.shape != (w2.shape[0], 2 * w2.shape[2], w2.shape[1])
            or w2.shape
            != (
                getattr(layer, "num_experts", w2.shape[0]),
                getattr(cfg, "hidden_dim", w2.shape[1]),
                getattr(cfg, "intermediate_size_per_partition", w2.shape[2]),
            )
        ):
            error = "invalid gated expert shards"
        elif group is not None and (group.world_size != cfg.tp_size or group.rank_in_group != cfg.tp_rank):
            error = "expert communication group disagrees with TP configuration"

    if group is not None:
        # A malformed shard must not leave its peers waiting in HCCL.
        state = (name, shapes, error)
        peers = [None] * group.world_size
        torch.distributed.all_gather_object(peers, state, group=group.cpu_group)
        if any(peer != state for peer in peers):
            raise ValueError(f"{name}: inconsistent INT8 shards or load order: {peers}")
    if error:
        raise ValueError(f"{name}: {error}: {shapes}")


def _moe_reduce_group(moe_config):
    """With EP, each rank owns whole experts. Only TP splits the K of w2."""
    tp_size = getattr(moe_config, "tp_size", 1)
    if tp_size <= 1:
        return None
    dp_size = getattr(moe_config, "dp_size", 1)
    pcp_size = getattr(moe_config, "pcp_size", 1)
    if dp_size > 1 or pcp_size > 1:
        raise NotImplementedError(
            "Online int8 quantization of tensor-sharded MoE experts is only supported "
            "when the flattened expert TP group is the plain TP group, but got "
            f"tp_size={tp_size}, dp_size={dp_size}, pcp_size={pcp_size}. "
            "Enable expert parallelism (--enable-expert-parallel) or use "
            "--tensor-parallel-size 1 for the expert weights."
        )

    return get_tp_group()


def _convert_weight(layer: torch.nn.Module, name: str, buffers: dict[str, torch.Tensor], group) -> None:
    # The offline scheme defines the runtime scale and offset layout.
    scale_buffer = buffers[name + "_scale"]
    codes, scale = quantize_last_dim_to_int8(getattr(layer, name), reduce_group=group, scale_dtype=scale_buffer.dtype)
    scale_buffer.copy_(scale.reshape_as(scale_buffer))
    replace_parameter(layer, name, codes)
    replace_parameter(layer, name + "_scale", scale_buffer)
    replace_parameter(layer, name + "_offset", buffers[name + "_offset"].zero_())


class _AscendInt8PerChannelOnlineLinearBase(AscendOnlineLinearMethod):
    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        group = _linear_reduce_group(layer)
        weight = layer.weight
        _check_shards(layer, group, (weight,), error=self.get_linear_load_error(layer))
        with torch.device(weight.device):
            buffers = self.quant_method.get_perchannel_param(weight.shape[0], weight.dtype)
        _convert_weight(layer, "weight", buffers, group)


@register_weight_loader_v2_supported_method
class AscendInt8PerChannelOnlineLinearMethod(_AscendInt8PerChannelOnlineLinearBase):
    activation_quant_key = kInt8DynamicTokenSym
    scheme_cls = AscendW8A8DynamicLinearMethod


@register_weight_loader_v2_supported_method
class AscendOnlineW8A16LinearMethod(_AscendInt8PerChannelOnlineLinearBase):
    activation_quant_key = None
    scheme_cls = AscendW8A16LinearMethod


class AscendInt8PerChannelOnlineMoEMethod(AscendOnlineFusedMoEMethod):
    activation_quant_key = kInt8DynamicTokenSym
    scheme_cls = AscendW8A8DynamicFusedMoEMethod
    quant_method: AscendW8A8DynamicFusedMoEMethod

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        group = _moe_reduce_group(layer.moe_config)
        _check_shards(layer, group, (layer.w13_weight, layer.w2_weight), error=self.get_expert_load_error(layer))
        self._zero_padding(layer)
        num_experts, hidden_size, intermediate_size = layer.w2_weight.shape
        with torch.device(layer.w2_weight.device):
            buffers = self.quant_method.get_dynamic_quant_param(
                num_experts, intermediate_size, hidden_size, layer.w2_weight.dtype
            )

        # Replace each projection in turn. Only w2 contracts over a TP shard.
        _convert_weight(layer, "w13_weight", buffers, None)
        _convert_weight(layer, "w2_weight", buffers, group)
