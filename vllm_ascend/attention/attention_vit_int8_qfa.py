#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""ViT INT8 C8 attention backend using quant_flash_attn (QFA) mode=12.

This module provides a drop-in replacement for MMEncoderAttention that
calls the CANN quant_flash_attn operator in INT8 GQA prefill mode
(quant_mode=12). It is designed for vision encoders (ViT) whose weights
have been quantized to W8A8C8 by msmodelslim.

Key characteristics:
- Q/K/V are quantized to INT8 at runtime (per_token for Q/K, per_head for V)
- v_descale is loaded from the checkpoint (fa_v.scale, per_head)
- Uses TND layout with cu_seqlens for variable-length packed sequences
- head_dim=72 is supported via the D72 padding path in the kernel
- Non-causal mask (ViT attention is bidirectional)
- No KV cache (encoder-only, single forward pass)
"""

import torch
import torch_npu
from vllm.logger import logger
from vllm.model_executor.layers.attention.mm_encoder_attention import (
    MMEncoderAttention,
)

QFA_QUANT_MODE_INT8_GQA = 12
QFA_MASK_MODE_NO_MASK = 0
QFA_MASK_MODE_CAUSAL = 3
QFA_LAYOUT_TND = "TND"


class MMEncoderAttentionInt8QFA(MMEncoderAttention):
    """ViT encoder attention using quant_flash_attn INT8 mode=12."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float | None = None,
        num_kv_heads: int | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
        )
        self.int8_qfa_enabled = False
        self._v_descale = None
        self._p_scale = None
        self._qfa_device_checked = False
        logger.info_once(
            "MMEncoderAttentionInt8QFA initialized for ViT INT8 C8 "
            "(QFA mode=12, head_size=%d, num_heads=%d).",
            head_size, num_heads,
        )

    def enable_int8_qfa(self, v_descale, p_scale=127.0):
        self.int8_qfa_enabled = True
        if v_descale.dim() > 1:
            v_descale = v_descale.squeeze(-1)
        # v_descale is the per-head fa_v.scale from checkpoint [num_kv_heads].
        # Used directly as npu_quantize scale with div_mode=True, axis=1
        # (matching the LM-layer QFA implementation in attention_int8_gqa.py).
        self._v_descale = v_descale.to(torch.float32)
        self._p_scale = torch.tensor([p_scale], dtype=torch.float32)
        self._qfa_device_checked = False
        logger.debug(
            "INT8 QFA enabled for %s: v_descale shape=%s, p_scale=%.1f",
            self.layer_name, tuple(self._v_descale.shape), p_scale,
        )

    def _quantize_to_int8_per_token(self, x):
        # npu_dynamic_quant already returns FP32 descale, no cast needed
        int8_x, descale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        return int8_x, descale

    def _forward_int8_qfa(self, query, key, value, cu_seqlens=None, max_seqlen=None):
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        is_reshaped = query.dim() != 4
        if is_reshaped:
            query, key, value = self.view_qkv_to_4d(query, key, value, bsz, q_len, kv_len)

        if cu_seqlens is not None:
            # cu_seqlens is already int32 from qwen2_5_vl.py (line 805)
            cu_seqlens_q = cu_seqlens.to(query.device)
            cu_seqlens_kv = cu_seqlens_q
            total_tokens = int(cu_seqlens[-1])
            # Use max_seqlen passed by caller (qwen2_5_vl.py already computed it)
            max_seqlen_q = int(max_seqlen) if max_seqlen is not None else (
                int((cu_seqlens[1:] - cu_seqlens[:-1]).max()) if len(cu_seqlens) >= 2 else q_len
            )
            q_tnd = query.reshape(total_tokens, self.num_heads, self.head_size)
            k_tnd = key.reshape(total_tokens, self.num_kv_heads, self.head_size)
            v_tnd = value.reshape(total_tokens, self.num_kv_heads, self.head_size)
        else:
            total_tokens = bsz * q_len
            cu_seqlens_q = torch.tensor(list(range(0, total_tokens + 1, q_len)), dtype=torch.int32, device=query.device)
            cu_seqlens_kv = cu_seqlens_q
            max_seqlen_q = q_len
            q_tnd = query.reshape(total_tokens, self.num_heads, self.head_size)
            k_tnd = key.reshape(total_tokens, self.num_kv_heads, self.head_size)
            v_tnd = value.reshape(total_tokens, self.num_kv_heads, self.head_size)

        # Lazy device migration — aligned with LM-layer QFA (attention_int8_gqa.py):
        # v_scale stays FP32 directly (no BF16 copy), matching npu_quantize usage.
        if not self._qfa_device_checked:
            q_device = query.device
            self._v_descale = self._v_descale.to(q_device).contiguous()
            self._p_scale = self._p_scale.to(q_device)
            self._qfa_device_checked = True

        # Q/K: dynamic per-token quantization
        # q_descale stays [T, H] for TND layout (LM-layer NT transpose is for paged-attn only)
        q_int8, q_descale = self._quantize_to_int8_per_token(q_tnd)
        k_int8, k_descale = self._quantize_to_int8_per_token(k_tnd)

        # V: static per-head quantization — FP32 scale directly (aligned with LM-layer QFA)
        v_int8 = torch_npu.npu_quantize(
            v_tnd, self._v_descale, None, torch.int8,
            axis=1, div_mode=True
        )

        from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata

        metadata = quant_flash_attn_metadata(
            self.num_heads, self.num_kv_heads, self.head_size,
            QFA_QUANT_MODE_INT8_GQA,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_kv=cu_seqlens_kv,
            max_seqlen_q=max_seqlen_q, max_seqlen_kv=max_seqlen_q,
            mask_mode=QFA_MASK_MODE_NO_MASK,
            layout_q=QFA_LAYOUT_TND, layout_q_descale=QFA_LAYOUT_TND,
            layout_kv=QFA_LAYOUT_TND, layout_out=QFA_LAYOUT_TND,
            is_grad_enabled=False,
        )

        result = quant_flash_attn(
            q_int8, k_int8, v_int8,
            q_descale, k_descale, self._v_descale,
            QFA_QUANT_MODE_INT8_GQA,
            block_table=None, p_scale=self._p_scale,
            cu_seqlens_q=cu_seqlens_q, cu_seqlens_kv=cu_seqlens_kv,
            seqused_q=None, seqused_kv=None, sinks=None, attn_mask=None,
            metadata=metadata, softmax_scale=self.scale,
            mask_mode=QFA_MASK_MODE_NO_MASK,
            max_seqlen_q=max_seqlen_q, max_seqlen_kv=max_seqlen_q,
            layout_q=QFA_LAYOUT_TND, layout_kv=QFA_LAYOUT_TND,
            layout_out=QFA_LAYOUT_TND, return_softmax_lse=False,
        )

        attn_output = result[0] if isinstance(result, (tuple, list)) else result
        attn_output = attn_output.view(bsz, q_len, self.num_heads, self.head_size)
        if is_reshaped:
            attn_output = attn_output.reshape(bsz, q_len, -1)
        return attn_output

    def forward_cuda(self, query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None):
        if self.int8_qfa_enabled:
            return self._forward_int8_qfa(query, key, value, cu_seqlens, max_seqlen)
        return super().forward_cuda(query, key, value, cu_seqlens, max_seqlen, sequence_lengths)

    def forward_native(self, query, key, value, cu_seqlens=None, max_seqlen=None, sequence_lengths=None):
        if self.int8_qfa_enabled:
            return self._forward_int8_qfa(query, key, value, cu_seqlens, max_seqlen)
        return super().forward_native(query, key, value, cu_seqlens)
