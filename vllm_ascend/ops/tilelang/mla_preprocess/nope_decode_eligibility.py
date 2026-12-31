# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

Q_WIDTH = 1536
KV_WIDTH = 512
KV_SCALE_GROUP = 128
PACKED_KV_BYTES = KV_WIDTH + (KV_WIDTH // KV_SCALE_GROUP) * torch.float32.itemsize
_COPY_ALIGNMENT = 32


def supports_decode_norm_layer(
    q_width: int, kv_width: int, rope_width: int, q_weight: torch.Tensor, kv_weight: torch.Tensor
) -> bool:
    return (
        (q_width, kv_width, rope_width) == (Q_WIDTH, KV_WIDTH, 0)
        and q_weight.device == kv_weight.device
        and q_weight.shape == (Q_WIDTH,)
        and kv_weight.shape == (KV_WIDTH,)
        and q_weight.dtype == kv_weight.dtype == torch.bfloat16
        and q_weight.is_contiguous()
        and kv_weight.is_contiguous()
    )


def supports_decode_norm(qkv: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor, packed_head_dim: int) -> bool:
    """Check the packed write layout without reading slot values during graph capture."""
    return (
        qkv.ndim == 2
        and qkv.shape[0] > 0
        and qkv.shape[1] == Q_WIDTH + KV_WIDTH
        and qkv.dtype == torch.bfloat16
        and qkv.is_contiguous()
        and qkv.storage_offset() * qkv.element_size() % _COPY_ALIGNMENT == 0
        and slots.device == qkv.device == cache.device
        and slots.ndim == 1
        and slots.numel() > 0
        and slots.dtype in (torch.int32, torch.int64)
        and slots.is_contiguous()
        and packed_head_dim == PACKED_KV_BYTES
        and cache.ndim == 4
        and cache.numel() > 0
        and cache.shape[-2:] == (1, PACKED_KV_BYTES)
        and cache.dtype == torch.float8_e4m3fn
        and cache.is_contiguous()
        and cache.storage_offset() % _COPY_ALIGNMENT == 0
    )
