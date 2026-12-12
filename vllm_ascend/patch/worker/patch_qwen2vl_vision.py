#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Fuse QKV split + RoPE in the Qwen2-VL vision encoder.

The upstream :class:`Qwen2VisionAttention` forward materialises four
intermediates per block before the attention op consumes them::

    qkv split copy  ->  torch.cat([q, k])  ->  cos/sin concat  ->  rotary

``vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope`` performs the split and
the rotary in one pass and returns ``[b, s, n, d]``-ready tensors, removing
those intermediate buffers and their kernel launches.

The patch is fail-safe (no opt-in flag, matching the sibling
``split_qkv_rmsnorm_rope`` fused-kernel patches). The upstream forward
runs unchanged when:

* the device profile does not enable the fusion (``VIT_QKV_ROPE_FUSION``
  is currently granted to the Atlas A2 / 910B family, where the kernel is
  validated; other device families keep the upstream forward);
* the Triton op is not registered (``HAS_TRITON`` is false on this build);
* tensor parallelism is enabled -- the upstream ``split_qkv`` all-gathers the
  local shard across TP ranks, which the fused kernel does not do;
* the head dimension is odd, or the fused kernel raises on its first call
  (a one-shot fallback, logged once).

Applies to every model built on ``Qwen2VisionAttention`` (Qwen2-VL family,
e.g. MinerU2.5-Pro).
"""

from __future__ import annotations

import torch
from einops import rearrange
from vllm.logger import logger
from vllm.model_executor.models.qwen2_vl import Qwen2VisionAttention

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

_ORIGINAL_FORWARD = Qwen2VisionAttention.forward

# Logged at import time so a missing log line unambiguously means "this
# module was not imported", instead of "the first vision forward did not run".
logger.info("Qwen2-VL fused QKV+RoPE patch installed; it activates on the first vision forward.")


def _disable_fused_op(reason: object) -> None:
    Qwen2VisionAttention._fused_op = None
    logger.warning_once(
        "Qwen2-VL fused QKV+RoPE disabled, falling back to the upstream forward: %s",
        reason,
    )


def _get_fused_op():
    """Resolve the fused op once and cache it on the patched class.

    The class attribute doubles as the resolved marker: the attribute is
    absent until the first resolution attempt, and ``None`` afterwards
    when the fused path was disabled (device profile, missing op, or a
    first-call kernel exception).
    """
    if "_fused_op" in Qwen2VisionAttention.__dict__:
        return Qwen2VisionAttention._fused_op
    if not get_current_hardware_profile().supports(HardwareCapability.VIT_QKV_ROPE_FUSION):
        _disable_fused_op("the current device profile does not enable VIT_QKV_ROPE_FUSION")
        return None
    op = getattr(torch.ops.vllm, "vit_qkv_rope", None)
    if op is None:
        _disable_fused_op("torch.ops.vllm.vit_qkv_rope is not registered")
        return None
    Qwen2VisionAttention._fused_op = op
    logger.info_once("Qwen2-VL fused QKV+RoPE is enabled.")
    return op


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

    qkv, _ = self.qkv(x)  # [T, 1, 3 * H * D]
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
    except Exception as exc:  # noqa: BLE001 - experimental path, never break serving
        _disable_fused_op(exc)
        return _ORIGINAL_FORWARD(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen)

    context_layer = self.attn(
        query=q,
        key=k,
        value=v,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
    )
    context_layer = rearrange(context_layer, "b s h d -> s b (h d)")
    output, _ = self.proj(context_layer)
    return output


Qwen2VisionAttention.forward = _fused_qwen2_vision_attention_forward
