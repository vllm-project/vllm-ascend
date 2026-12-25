# SPDX-License-Identifier: Apache-2.0
"""QSA layout shared by cache planning and Triton kernels."""

import torch

# LI-v2 selects complete token groups and stores the incomplete tail separately.
GBSA_COMPRESS_RATIO = 4
GBSA_RESIDUAL_TOKENS = GBSA_COMPRESS_RATIO - 1
GBSA_PAGE_SIZE = 128
GBSA_GROUPS_PER_PAGE = GBSA_PAGE_SIZE // GBSA_COMPRESS_RATIO
# The Ascend sort primitive operates on padded, power-of-two tiles.
GBSA_MIN_SORT_BLOCK = 32
# CANN GBSA requires V-scale pages to start on a 512-byte boundary.
GBSA_V_SCALE_ALIGNMENT_BYTES = 512
# The fused decode layout and LRU kernels specialize the LI-v2 top-2048
# token selection. Residual tokens occupy separate columns after these groups.
GBSA_DECODE_GROUPS = 2048 // GBSA_COMPRESS_RATIO

# MXFP8 and MXFP4 store one E8M0 key scale per group of channels.
MXFP8_HEAD_DIM = 256
MX_GROUP_SIZE = 32
MXFP4_VALUES_PER_BYTE = 2
# GBSA keeps adjacent E8M0 scale bytes together in the innermost dimension.
MX_SCALE_PACK_SIZE = 2
MX_V_SCALE_TILES = GBSA_PAGE_SIZE // (MX_GROUP_SIZE * MX_SCALE_PACK_SIZE)

# Native resident pages hold K, V and both scale planes. C4 packs these
# tightly. C8 reserves a whole aligned row even for the final partial block.
QSA_ROW_ALIGNMENT_BYTES = 32
_MX_SCALE_BYTES = MXFP8_HEAD_DIM // MX_GROUP_SIZE
_MX_C8_PAYLOAD_BYTES = 2 * (MXFP8_HEAD_DIM + _MX_SCALE_BYTES)
MX_C8_ROW_BYTES = -(-_MX_C8_PAYLOAD_BYTES // QSA_ROW_ALIGNMENT_BYTES) * QSA_ROW_ALIGNMENT_BYTES
MX_C4_ROW_BYTES = 2 * (MXFP8_HEAD_DIM // MXFP4_VALUES_PER_BYTE + _MX_SCALE_BYTES)

# A positive int32 queue entry packs (group + 1) above the slot bits. Zero is
# empty, negative entries are tombstones. The group count limit is exclusive.
LRU_SLOT_BITS = 12
LRU_GROUP_LIMIT = 1 << (31 - LRU_SLOT_BITS)
# One target row plus up to three speculative rows in each LRU launch.
LRU_MAX_ROWS = 4
LRU_MAX_GROUPS = LRU_MAX_ROWS * GBSA_DECODE_GROUPS

# Refill counters are groups read, bytes read, bytes offloaded and missing
# mappings. The LRU kernel appends cache hits and transient overflow groups.
REFILL_STATS_SIZE = 4
LRU_STATS_SIZE = REFILL_STATS_SIZE + 2

INDEXER_HEAD_DIM = 128
INDEXER_MXFP4_KEY_BYTES = INDEXER_HEAD_DIM // MXFP4_VALUES_PER_BYTE
INDEXER_MXFP4_SCALE_BYTES = INDEXER_HEAD_DIM // MX_GROUP_SIZE


def resolve_qsa_kv_layout(key_cache: torch.Tensor) -> tuple[int, str]:
    """Return ``(num_kv_heads, layout_kv)`` for paged QSA NHD or HND caches."""
    if key_cache.shape[1] == GBSA_PAGE_SIZE:
        return key_cache.shape[2], "PA_BBND"
    if key_cache.shape[2] == GBSA_PAGE_SIZE:
        return key_cache.shape[1], "PA_BNBD"
    raise ValueError("QSA GBSA requires 128-token paged KV cache in NHD or HND layout")
