# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental direct-paged C8 attention for HY4 sparse Decode."""

import torch
from vllm.logger import init_logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_config import is_950

logger = init_logger(__name__)


def attend(query, cache, table, block_size, selected, seq_lens, sink, scale):
    if not get_ascend_config().enable_sparse_decode_catlass or selected.ndim != 3:
        return None
    batch, queries, width = selected.shape
    if not (
        batch > 0
        and queries > 0
        and query.device.type == "npu"
        and is_950()
        and query.dtype == torch.bfloat16
        and query.shape == (batch * queries, 32, 576)
        and width == 2048
        and block_size in (64, 128)
        and query.ndim == 3
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[1] >= 656
        and cache.shape[1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and cache.shape[0] % block_size == 0
        and table.dtype == torch.int32
        and table.ndim == 2
        and table.shape[0] == batch
        and 0 < table.shape[1] * (block_size // 64) <= 4096
        and sink.shape == (32,)
        and sink.dtype == torch.float32
        and seq_lens.shape == (batch,)
        and seq_lens.dtype in (torch.int32, torch.int64)
        and selected.dtype == torch.int32
        and all(t.device == query.device for t in (cache, table, selected, seq_lens, sink))
    ):
        return None
    from .sparse_catlass_kernel import _run_quant_mode2

    if block_size == 128:
        table = torch.stack((table * 2, table * 2 + 1), dim=-1).flatten(1)
    offsets = torch.arange(batch + 1, dtype=torch.int32, device=query.device) * queries
    lengths = seq_lens.to(torch.int32).contiguous()
    # Causal visibility advances separately for every speculative query.
    # Keep validity checks: short sequences and graph-padding requests may
    # have -1 indices anywhere, unlike the Prefill full-history guarantee.
    result, _ = _run_quant_mode2(
        query.contiguous(),
        cache.view(-1, 64, 1, cache.shape[-1]),
        selected.reshape(batch * queries, 1, width).to(torch.int32).contiguous(),
        table.contiguous(),
        offsets,
        None,
        lengths,
        None,
        sink.contiguous(),
        scale,
        3,
        False,
        host_query_offsets=list(range(0, (batch + 1) * queries, queries)),
        full_history=False,
    )
    logger.info_once("HYV4 sparse Decode uses direct-paged CATLASS: B=%d Q=%d H=32 K=2048", batch, queries)
    return result.masked_fill((lengths <= 0).repeat_interleave(queries)[:, None, None], 0)
