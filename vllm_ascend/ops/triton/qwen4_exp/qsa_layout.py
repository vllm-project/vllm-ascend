# SPDX-License-Identifier: Apache-2.0
"""Qwen4 QSA layout shared by cache planning and Triton kernels."""

import torch

# LI-v2 selects complete token groups and stores the incomplete tail separately.
GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = GBSA_COMPRESS_RATIO - 1
GBSA_PAGE_SIZE = 128

# MXFP8 and MXFP4 store one E8M0 key scale per group of channels.
MXFP8_HEAD_DIM = 256
MX_GROUP_SIZE = 32
MXFP4_VALUES_PER_BYTE = 2
# GBSA keeps adjacent E8M0 scale bytes together in the innermost dimension.
MX_SCALE_PACK_SIZE = 2
INDEXER_HEAD_DIM = 128
INDEXER_INT4_KEY_BYTES = INDEXER_HEAD_DIM // 2
INDEXER_MXFP4_KEY_BYTES = INDEXER_HEAD_DIM // MXFP4_VALUES_PER_BYTE
INDEXER_MXFP4_SCALE_BYTES = INDEXER_HEAD_DIM // MX_GROUP_SIZE


def resolve_qsa_kv_layout(key_cache: torch.Tensor) -> tuple[int, str]:
    """Return ``(num_kv_heads, layout_kv)`` for paged QSA NHD or HND caches."""
    if key_cache.shape[1] == GBSA_PAGE_SIZE:
        return key_cache.shape[2], "PA_BBND"
    if key_cache.shape[2] == GBSA_PAGE_SIZE:
        return key_cache.shape[1], "PA_BNBD"
    raise ValueError("QSA GBSA requires 128-token paged KV cache in NHD or HND layout")
