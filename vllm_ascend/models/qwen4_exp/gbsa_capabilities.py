# SPDX-License-Identifier: Apache-2.0
"""Detect the installed 950DT GBSA head-width support before graph capture."""

from functools import lru_cache

import torch
from vllm.logger import logger

from vllm_ascend.ops.gbsa import generic_block_sparse_attention_metadata


@lru_cache
def gbsa_rejects_256(device: torch.device, num_heads: int, kv_heads: int) -> bool:
    """Probe the installed operator once before graph capture."""
    indices = torch.zeros((kv_heads, 1, 1), device=device, dtype=torch.int32)
    counts = torch.ones((kv_heads, 1), device=device, dtype=torch.int32)
    try:
        generic_block_sparse_attention_metadata(
            indices,
            counts,
            num_heads,
            kv_heads,
            256,
            [1, 4],
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int64, device=device),
            seqused_kv=torch.tensor([4], dtype=torch.int32, device=device),
            max_seqlen_q=1,
            max_seqlen_kv=4,
            residual_block_mode=1,
        )
    except RuntimeError as exc:
        if "headDim currently only supports 128" in str(exc):
            return True
        logger.debug("Cannot determine the GBSA head width from the probe: %s", exc)
    return False
