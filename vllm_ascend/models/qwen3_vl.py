# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager

import torch
from torch import nn
from vllm.compilation.decorators import should_torch_compile_mm_encoder, support_torch_compile
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionBlock,
    Qwen3_VisionTransformer,
    Qwen3VLForConditionalGeneration,
)
from vllm.model_executor.models.qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration
from vllm.triton_utils import HAS_TRITON

if HAS_TRITON:
    from vllm_ascend.ops.triton.qwen_prefill import pack_vision_qk, vision_add_norm


@support_torch_compile(
    dynamic_arg_dims={"x": 0, "cu_seqlens": 0, "rotary_pos_emb_cos": 0, "rotary_pos_emb_sin": 0, "sequence_lengths": 0},
    enable_if=should_torch_compile_mm_encoder,
    is_encoder=True,
)
class AscendQwen3VisionBlock(Qwen3_VisionBlock):
    def __init__(self, *, block: Qwen3_VisionBlock):
        # The upstream tower constructs its blocks directly. Adopt the initialized
        # children so quantized weights, loader hooks and checkpoint paths are preserved.
        nn.Module.__init__(self)
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.attn = block.attn
        self.mlp = block.mlp

    def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, max_seqlen, sequence_lengths):
        cos, sin = rotary_pos_emb_cos, rotary_pos_emb_sin
        attention = self.attn
        dim = attention.hidden_size_per_attention_head
        if not (
            x.device.type == "npu"
            and x.ndim == 3
            and x.shape[1:] == (1, 1152)
            and x.size(0) > 0
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and dim == 72
            and cos is not None
            and sin is not None
            and cos.shape == sin.shape == (x.size(0), dim // 2)
            and cos.is_contiguous()
            and sin.is_contiguous()
            and cos.device == sin.device == x.device
            and cos.dtype == sin.dtype == x.dtype
            and hasattr(torch.ops.npu, "npu_add_layer_norm")
            and isinstance(self.norm2, torch.nn.LayerNorm)
            and self.norm2.normalized_shape == (1152,)
            and self.norm2.weight is not None
            and self.norm2.bias is not None
            and self.norm2.weight.is_contiguous()
            and self.norm2.bias.is_contiguous()
        ):
            return super().forward(x, cu_seqlens, cos, sin, max_seqlen, sequence_lengths)

        tokens = x.size(0)
        heads = attention.num_attention_heads_per_partition
        packed, _ = attention.qkv(self.norm1(x))
        qkv = packed.reshape(tokens, 3, heads, dim)
        rotated = attention.apply_rotary_emb(pack_vision_qk(qkv), cos, sin)
        q, k = rotated.reshape(2, 1, tokens, heads, dim).unbind(0)
        context = attention.attn(
            query=q,
            key=k,
            value=qkv[:, 2].unsqueeze(0),
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        projected, _ = attention.proj(context.reshape(tokens, 1, heads * dim).contiguous())
        residual, normalized = vision_add_norm(x, projected.contiguous(), self.norm2)
        return residual + self.mlp(normalized)


class AscendQwen3VisionMixin:
    @contextmanager
    def _mark_tower_model(self, vllm_config, modalities, **kwargs):
        with super()._mark_tower_model(vllm_config, modalities, **kwargs):
            yield
            # Install before upstream offloading runs. Text-only/PP stages
            # can have a placeholder in place of the actual vision tower.
            visual = getattr(self, "visual", None)
            if HAS_TRITON and isinstance(visual, Qwen3_VisionTransformer):
                for index, block in enumerate(visual.blocks):
                    if type(block) is Qwen3_VisionBlock:
                        visual.blocks[index] = AscendQwen3VisionBlock(block=block, vllm_config=vllm_config)


class AscendQwen3VLForConditionalGeneration(AscendQwen3VisionMixin, Qwen3VLForConditionalGeneration):
    pass


class AscendQwen3VLMoeForConditionalGeneration(AscendQwen3VisionMixin, Qwen3VLMoeForConditionalGeneration):
    pass
