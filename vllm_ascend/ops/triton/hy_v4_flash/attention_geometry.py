# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash attention geometry."""

from __future__ import annotations

import torch

ACL_FORMAT_ND = 2

BF16_QUERY_PROJECTION_LAYER = 1

QUERY_CHUNK = 16

# Larger gathers benefit from the bulk CANN copy/cast path.
MAX_FUSED_C8_READ_ROWS = 4096

# The bulk CANN writer has lower latency for large sparse prefill batches.
MAX_FUSED_C8_WRITE_TOKENS = 4096

# 512 captured decode tokens with 16 index heads fit in this bound.
MAX_FUSED_INDEXPOOL_ROWS = 8192

# One anchor plus up to seven proposals.
BATCH_VERIFY_MAX_QUERIES = 8

# Shared SWA reads retain the six-position layout. Compact C8 also handles DFly 7.
BATCH_VERIFY_FIXED_QUERIES = 6
BATCH_VERIFY_COMPACT_QUERIES = (BATCH_VERIFY_FIXED_QUERIES, 8)

BATCH_VERIFY_SWA_SHAPE = (8, 512)

BATCH_VERIFY_SPARSE_SHAPE = (4, 2048)

# Queries, index heads, compression ratio, and complete groups recalled.
PAGED_POOL_DECODE_SHAPE = (6, 16, 4, 511)

# Store three int64 MRoPE coordinates in the BF16 sidecar by bit reinterpretation.
POSITION_LANES = 3 * torch.int64.itemsize // torch.bfloat16.itemsize

GATE_BLOCK_SIZE = 1024

_SELECTION_RATIO = 4

_SELECTION_BUDGET = 511


INDEX_DIM = 128


FP8_MAX = 448.0


RATIO = 4


BUDGET = 511


WIDTH = 128


_MIN_AMAX = 1e-4
