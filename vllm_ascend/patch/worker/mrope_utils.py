from typing import TypeGuard

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.rotary_embedding import AscendMRotaryEmbedding


def can_use_fused_mrope(
    rotary_emb: torch.nn.Module,
    num_kv_heads: int,
    num_q_heads: int,
    positions: torch.Tensor,
    qkv: torch.Tensor,
) -> TypeGuard[AscendMRotaryEmbedding]:
    if not HAS_TRITON or not isinstance(rotary_emb, AscendMRotaryEmbedding):
        return False
    sections = rotary_emb.mrope_section
    # The query-head tile is padded internally; the other vector dimensions stay power-of-two.
    return (
        rotary_emb.is_neox_style
        and positions.device == qkv.device
        and positions.dtype in (torch.int32, torch.int64)
        and positions.shape in ((qkv.shape[0],), (3, qkv.shape[0]))
        and rotary_emb.inv_freq.device == qkv.device
        and rotary_emb.inv_freq.dtype == torch.float32
        # The original cache rounds to the model dtype before any QKV cast.
        and rotary_emb.cos_sin_cache.dtype == qkv.dtype
        and sections is not None
        and len(sections) == 3
        and min(sections) >= 0
        and 2 * sum(sections) == rotary_emb.rotary_dim
        and 0 < rotary_emb.rotary_dim <= rotary_emb.head_size
        and num_q_heads > 0
        and all(
            size > 0 and (size & (size - 1)) == 0
            for size in (rotary_emb.head_size, rotary_emb.rotary_dim, num_kv_heads)
        )
    )
