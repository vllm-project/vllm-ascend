# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
"""Ascend NPU optimizations for Muse Glimmer.

1. TP-aware packed QKVG projection (`qkv_proj` + `output_gate_proj` -> 1 GEMM
   whenever `num_key_value_heads % tp_size == 0`, e.g., Ascend A3 TP2),
   supporting both unquantized BF16 and uniform online quantization.
2. Pre-baked `+1.0` GemmaRMSNorm weights + native AscendC `npu_add_rms_norm`
   cross-layer sandwich norm fusion (eliminates 208 `weight.float() + 1.0` ops
   and fuses 104 residual-add + RMSNorm pairs per decode step).
3. Merged Q+K weightless RMSNorm (`npu_rms_norm` on contiguous `[q, k]` slice)
   and absorption of `qk_scale_factor` into `Attention.impl.scale` (eliminates
   52 separate K-norm ops, 52 `q * scale` Muls ops, and 104 dtype casts per step).
"""

from collections.abc import Iterable

import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.models.muse_glimmer.common import model as upstream_muse
from vllm.models.muse_glimmer.common.model import MuseGlimmerForCausalLM, _text_config

_SANDWICH_NORM_NAMES = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
)


def _ascend_fused_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse post-RMSNorm, residual add, and pre-RMSNorm using native AscendC kernels.

    Expects `post_weight` and `pre_weight` to already have the Gemma `+1.0`
    offset baked in at weight-loading time.
    """
    post_out, _ = torch_npu.npu_rms_norm(x, post_weight, post_eps)
    y, _, residual_out = torch_npu.npu_add_rms_norm(post_out, residual, pre_weight, pre_eps)
    return y, residual_out


def _ascend_apply_packed_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(gate) * x


def _prebaked_rms_norm_forward(
    self,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
):
    if residual is not None:
        y, _, residual_out = torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
        return y, residual_out
    y, _ = torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
    return y


def _ascend_muse_attn_forward(
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """Ascend-optimized attention forward: merged Q+K RMSNorm and absorbed query pre-scale."""
    qkv, _ = self.qkv_proj(hidden_states)
    qk_size = self.q_size + self.kv_size
    if self.output_gate_proj is None:
        qk, v, gate = qkv.split([qk_size, self.kv_size, self.q_size], dim=-1)
    else:
        qk, v = qkv.split([qk_size, self.kv_size], dim=-1)
        gate = None

    # Normalize Q and K together in a single AscendC npu_rms_norm call.
    orig_shape = qk.shape
    qk_normed, _ = torch_npu.npu_rms_norm(
        qk.reshape(-1, self.head_dim),
        self._ascend_qk_ones,
        self.qk_norm.variance_epsilon,
    )
    q, k = qk_normed.view(orig_shape).split([self.q_size, self.kv_size], dim=-1)

    if self.rotary_emb is not None:
        q, k = self.rotary_emb(positions, q, k)

    attn_output = self.attn(q, k, v)

    if gate is None:
        assert self.output_gate_proj is not None
        gate, _ = self.output_gate_proj(hidden_states)
    attn_output = torch.sigmoid(gate) * attn_output

    output, _ = self.o_proj(attn_output)
    return output


def _can_pack_output_gate_ascend(vllm_config: VllmConfig) -> bool:
    if vllm_config.lora_config is not None or vllm_config.model_config.dtype != torch.bfloat16:
        return False
    quant_config = vllm_config.quant_config
    if quant_config is not None:
        # Allow packing under uniform online quantization (no per-target rules
        # or ignore patterns that could split qkv_proj and output_gate_proj).
        if not isinstance(quant_config, OnlineQuantizationConfig):
            return False
        if quant_config.args.targets is not None:
            return False
    config = _text_config(vllm_config.model_config.hf_config)
    tp_size = get_tensor_model_parallel_world_size()
    return config.num_attention_heads % tp_size == 0 and config.num_key_value_heads % tp_size == 0


class AscendMuseGlimmerForCausalLM(MuseGlimmerForCausalLM):
    """Muse Glimmer text & multimodal model with Ascend NPU native fusions."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        upstream_muse.fused_sandwich_norm = _ascend_fused_sandwich_norm
        upstream_muse.apply_packed_gate = _ascend_apply_packed_gate
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        self._ascend_norms_baked = False
        self.model.fuse_across_layers = False
        self.model.pack_output_gate = False
        is_bf16 = vllm_config.model_config.dtype == torch.bfloat16

        # 1. Enable cross-layer sandwich norm fusion via native AscendC npu_add_rms_norm.
        if is_bf16:
            self.model.fuse_across_layers = True
            for layer in self.model.layers:
                for norm_name in _SANDWICH_NORM_NAMES:
                    norm = getattr(layer, norm_name, None)
                    if norm is not None:
                        norm.forward = _prebaked_rms_norm_forward.__get__(norm, type(norm))

        # 2. Enable TP-aware packed QKVG projection (qkv_proj + output_gate_proj -> 1 GEMM).
        pack_gate = _can_pack_output_gate_ascend(vllm_config)
        if pack_gate:
            self.model.pack_output_gate = True

        # 3. Optimize per-layer attention (merged Q+K RMSNorm, absorbed qk_scale_factor).
        for layer in self.model.layers:
            if not hasattr(layer, "self_attn"):
                continue
            attn = layer.self_attn
            if pack_gate and attn.output_gate_proj is not None:
                total_q = attn.total_num_heads * attn.head_dim
                total_kv = attn.total_num_kv_heads * attn.head_dim
                qkv_prefix = attn.qkv_proj.prefix
                attn.qkv_proj = MergedColumnParallelLinear(
                    attn.hidden_size,
                    [total_q, total_kv, total_kv, total_q],
                    bias=False,
                    quant_config=vllm_config.quant_config,
                    prefix=qkv_prefix,
                )
                attn.output_gate_proj = None

            if is_bf16:
                # Absorb qk_scale_factor into attention softmax scale (eliminates 52 Muls ops/step).
                combined_scale = float(attn.scaling * attn.scale_query_by)
                if hasattr(attn.attn, "impl") and hasattr(attn.attn.impl, "scale"):
                    attn.attn.impl.scale = combined_scale
                if hasattr(attn.attn, "scale"):
                    attn.attn.scale = combined_scale
                attn.register_buffer(
                    "_ascend_qk_ones",
                    torch.ones(attn.head_dim, dtype=torch.bfloat16),
                    persistent=False,
                )
                attn.forward = _ascend_muse_attn_forward.__get__(attn, type(attn))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        if self.model.fuse_across_layers and not self._ascend_norms_baked:
            with torch.no_grad():
                for layer in self.model.layers:
                    for norm_name in _SANDWICH_NORM_NAMES:
                        norm = getattr(layer, norm_name, None)
                        if norm is not None and hasattr(norm, "weight"):
                            norm.weight.copy_((norm.weight.float() + 1.0).to(norm.weight.dtype))
            self._ascend_norms_baked = True
        return loaded
