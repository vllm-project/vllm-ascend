# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission policy shared by the KDA metadata builder and TileLang operator."""

KDA_PREFILL_HEAD_DIM = 128
KDA_CHUNK_SIZE = 64
KDA_PREFILL_HEADS = (2, 4, 8, 16, 32, 64)


def use_tilelang_kda_direct_state(tokens, heads, head_dim, cu_seqlens_host):
    """Return whether the A5 KDA path supports this batch."""
    return (
        head_dim == KDA_PREFILL_HEAD_DIM
        and heads in KDA_PREFILL_HEADS
        and tokens > 0
        and len(cu_seqlens_host) >= 2
        and cu_seqlens_host[0] == 0
        and cu_seqlens_host[-1] == tokens
        and all(end > start for start, end in zip(cu_seqlens_host, cu_seqlens_host[1:]))
    )
