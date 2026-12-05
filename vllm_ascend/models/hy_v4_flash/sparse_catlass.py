"""Experimental HY4 32-head C8 prefill backend."""

from functools import lru_cache

import torch

from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)


@lru_cache(maxsize=32)
def _metadata(device, rows, pages, seq_len):
    return (
        torch.arange(pages, dtype=torch.int32, device=device).view(1, pages),
        torch.tensor([0, rows], dtype=torch.int32, device=device),
        torch.tensor([seq_len], dtype=torch.int32, device=device),
    )


def attend(query, packed, indices, sink, scale, seq_len):
    from .sparse_catlass_kernel import _run_quant_mode2

    logger.info_once("HY4 sparse prefill uses CATLASS 32-head C8 kernel.")
    pages = packed.shape[0]
    table, offsets, lengths = _metadata(query.device, query.shape[0], pages, seq_len)
    result, _ = _run_quant_mode2(
        query.contiguous(),
        packed,
        indices.contiguous(),
        table,
        offsets,
        None,
        lengths,
        None,
        sink.contiguous(),
        scale,
        0,
        False,
        host_query_offsets=[0, query.shape[0]],
    )
    return result
