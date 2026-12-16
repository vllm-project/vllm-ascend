# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""BF16 MLA projection for HY4 DFly on Ascend 950."""

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
import torch_npu
from vllm.model_executor.layers.rotary_embedding.mrope import apply_interleaved_rope
from vllm.triton_utils import triton

from vllm_ascend.models.hy_v4_flash.attention_utils import ACL_FORMAT_ND
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

if TYPE_CHECKING:
    from .dfly_attention import DFlyAttention

# Smallest BF16 Q projection rank supported by MLA Prolog V3 on 950.
_MIN_Q_RANK = 1536


class PrologInputs(NamedTuple):
    sin: torch.Tensor
    cos: torch.Tensor
    slots: torch.Tensor

    @classmethod
    def prepare(cls, rotary_emb, hidden: torch.Tensor, positions: torch.Tensor) -> "PrologInputs":
        cos, sin = rotary_emb._match_cos_sin_cache_dtype(hidden)[positions].chunk(2, dim=-1)
        if positions.ndim == 2:
            cos, sin = (apply_interleaved_rope(x, rotary_emb.mrope_section) for x in (cos, sin))
        slots = torch.arange(hidden.shape[0], dtype=torch.int64, device=hidden.device)
        return cls(sin.repeat(1, 2), cos.repeat(1, 2), slots)


class DFlyMlaProlog:
    @staticmethod
    def supports(attn: "DFlyAttention") -> bool:
        projections = (attn.q_a_proj, attn.q_b_proj, attn.kv_a_proj_with_mqa, attn.kv_b_proj)
        return (
            attn.use_fp8_cache
            and hasattr(torch_npu, "npu_mla_prolog_v3")
            and attn._decode_key_projection is not None
            and attn._decode_value_projection is not None
            and attn.q_a_proj.weight.shape[0] <= _MIN_Q_RANK
            and all(proj.weight.dtype == torch.bfloat16 for proj in projections)
            and hasattr(attn.rotary_emb, "mrope_section")
        )

    def __init__(self, attn: "DFlyAttention") -> None:
        rank = attn.q_a_proj.weight.shape[0]
        self.pad = _MIN_Q_RANK - rank
        # Zero padding changes the RMS denominator. Scale epsilon before
        # normalization and both Q components afterwards to preserve the RMS.
        ratio = rank / _MIN_Q_RANK
        self.q_epsilon = attn.q_a_layernorm.variance_epsilon * ratio
        self.q_scale = math.sqrt(ratio)
        # V3 emits split rotary halves. HY4 stores interleaved pairs.
        device = attn.q_a_proj.weight.device
        self.interleave = torch.arange(attn.rope_dim, device=device).view(2, -1).T.reshape(-1)
        self.weights = self._pack_weights(attn)

    def _pack_weights(self, attn: "DFlyAttention") -> tuple[torch.Tensor, ...]:
        q_a, q_b, kv_a = (
            torch_npu.npu_format_cast(proj.weight.detach(), ACL_FORMAT_ND)
            for proj in (attn.q_a_proj, attn.q_b_proj, attn.kv_a_proj_with_mqa)
        )
        dq, uq, dkv = (
            torch_npu.npu_format_cast(weight.T.contiguous(), ACL_FORMAT_FRACTAL_NZ)
            for weight in (F.pad(q_a, (0, 0, 0, self.pad)), F.pad(q_b, (0, self.pad)), kv_a)
        )
        return dq, uq, dkv, F.pad(attn.q_a_layernorm.weight.detach(), (0, self.pad))

    def reload_weights(self, attn: "DFlyAttention") -> None:
        # Captured ACLGraphs retain these addresses across weight reloads.
        for dst, src in zip(self.weights, self._pack_weights(attn), strict=True):
            dst.copy_(src)

    def __call__(
        self, attn: "DFlyAttention", hidden: torch.Tensor, inputs: PrologInputs, block_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = hidden.shape[0]
        # Only draft tokens are written into these local BF16 pages.
        shape = (triton.cdiv(rows, block_size), block_size, 1)
        kv = hidden.new_empty((*shape, attn.latent_dim))
        rope = hidden.new_empty((*shape, attn.rope_dim))
        dq, uq, dkv, q_norm = self.weights
        query, query_rope, *_ = torch_npu.npu_mla_prolog_v3(
            hidden,
            dq,
            uq,
            attn._decode_key_projection,
            dkv,
            q_norm,
            attn.kv_a_layernorm.weight,
            inputs.sin,
            inputs.cos,
            kv,
            rope,
            cache_index=inputs.slots,
            rmsnorm_epsilon_cq=self.q_epsilon,
            rmsnorm_epsilon_ckv=attn.kv_a_layernorm.variance_epsilon,
            qc_qr_scale=self.q_scale,
            weight_quant_mode=0,
            kv_cache_quant_mode=0,
            cache_mode="PA_BSND",
        )
        key_rope = rope.flatten(0, 1)[:rows, 0].index_select(-1, self.interleave)
        return query, query_rope.index_select(-1, self.interleave), kv.flatten(0, 1)[:rows, 0], key_rope
