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

import torch
from vllm.logger import logger
from vllm.model_executor.models.qwen2_vl import Qwen2VisionAttention

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_ORIGINAL_FORWARD = Qwen2VisionAttention.forward


def _get_fused_op():
    if "_fused_op" not in Qwen2VisionAttention.__dict__:
        supported = get_current_hardware_profile().supports(HardwareCapability.VIT_QKV_ROPE_FUSION)
        Qwen2VisionAttention._fused_op = getattr(torch.ops.vllm, "vit_qkv_rope", None) if supported else None
    return Qwen2VisionAttention._fused_op


def _fused_qwen2_vision_attention_forward(
    self,
    x,
    cu_seqlens,
    rotary_pos_emb_cos,
    rotary_pos_emb_sin,
    max_seqlen=None,
):
    op = _get_fused_op()
    head_dim = self.hidden_size_per_attention_head
    if op is None or self.tp_size != 1 or head_dim % 2 != 0:
        return _ORIGINAL_FORWARD(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen)

    qkv, _ = self.qkv(x)
    num_heads = self.num_attention_heads_per_partition

    try:
        q, k, v = op(
            qkv=qkv,
            cos=rotary_pos_emb_cos.contiguous(),
            sin=rotary_pos_emb_sin.contiguous(),
            num_q_heads=num_heads,
            num_kv_heads=num_heads,
            head_size=head_dim,
        )
    except Exception as exc:
        Qwen2VisionAttention._fused_op = None
        logger.warning_once("Qwen2-VL fused QKV+RoPE failed, falling back to the upstream forward: %s", exc)
        return _ORIGINAL_FORWARD(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen)

    context_layer = self.attn(
        query=q,
        key=k,
        value=v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )
    context_layer = context_layer.transpose(0, 1).flatten(2)
    output, _ = self.proj(context_layer)
    return output


Qwen2VisionAttention.forward = _fused_qwen2_vision_attention_forward
