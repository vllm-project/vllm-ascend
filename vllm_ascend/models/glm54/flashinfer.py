# SPDX-License-Identifier: Apache-2.0
"""Optional FlashInfer Ascend QLI for the GLM-5.4 MXFP8 indexer."""

from functools import lru_cache
from importlib import import_module

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

PAGE_SIZE = 128
TOPK = 2048
INDEX_HEADS = 32
INDEX_DIM = 128
MAX_QLI_ROWS = 4096


@lru_cache(maxsize=1)
def catlass_available() -> bool:
    if not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        return False
    # The wheel exports both Python entry points even without the optional DSL.
    # Check before selecting a kernel, since retrying after a KV write is unsafe.
    try:
        if import_module("flashinfer.config").jit_disabled():
            return False
        import_module("catlass.tla")
    except (ImportError, AttributeError, OSError):
        return False
    return True


@lru_cache(maxsize=1)
def load_qli():
    if not catlass_available():
        return None
    try:
        from flashinfer.attention import quant_lightning_indexer
    except (ImportError, AttributeError, OSError):
        logger.warning_once("FlashInfer lacks quant_lightning_indexer. Using native MXFP8 Top-K.")
        return None
    return quant_lightning_indexer


@lru_cache(maxsize=2)
def can_capture(path):
    try:
        from flashinfer.npu import GraphCapability, graph_requirements
        from flashinfer.runtime import SchemaError
    except ImportError:
        return False
    try:
        capability, updates = graph_requirements(f"catlass_dsl/{path}/Ascend950")
    except (SchemaError, KeyError, ValueError, RuntimeError):
        return False
    return capability == GraphCapability.CAPTURE_SAFE and not updates


class QliSelector:
    """Only capture shapes warmed with this layer's cache and page layout."""

    def __init__(self):
        self.ready: set[tuple] = set()
        self.capture_safe = can_capture("attention/quant_lightning_indexer")

    def __call__(self, query, query_scale, weights, key, key_scale, metadata, topk):
        capturing = torch.npu.is_current_stream_capturing()
        signature = (query.shape, metadata.block_table.shape, key.shape, key.stride(), key_scale.stride())
        if capturing and signature not in self.ready:
            return None
        result = select_indices(query, query_scale, weights, key, key_scale, metadata, topk)
        if result is not None and self.capture_safe and not capturing:
            if len(self.ready) >= 512:
                self.ready.clear()
            self.ready.add(signature)
        return result


def _qli_tile_lengths(starts, lengths, begin, end):
    """Rebase the queries and trim the unseen suffix of each request on device."""
    tile_starts = (starts - begin).clamp_(0, end - begin)
    # Visibility is right-aligned. A request crossing the tile end must not
    # attend to tokens computed in subsequent tiles. Keep the source views
    # unchanged for shared layers and graph replay.
    unseen = (starts[1:] - end).clamp_min_(0)
    tile_lengths = (lengths - unseen).masked_fill_(tile_starts[1:] == tile_starts[:-1], 0)
    return tile_starts, tile_lengths


def select_indices(query, query_scale, weights, key, key_scale, metadata, topk):
    """Run all live MXFP8 Top-K rows through the public CATLASS wheel entry."""
    rows = query.shape[0]
    table = metadata.block_table
    starts = metadata.query_start_loc
    lengths = metadata.actual_seq_lengths_key
    if rows == 0 or topk != TOPK:
        return None
    if (
        query.shape != (rows, INDEX_HEADS, INDEX_DIM)
        or query.dtype != torch.float8_e4m3fn
        or query_scale.shape != (rows, INDEX_HEADS, 2, 2)
        or query_scale.dtype != torch.float8_e8m0fnu
        or weights.shape != (rows, INDEX_HEADS)
        or key.shape[1:] != (PAGE_SIZE, 1, INDEX_DIM)
        or key.dtype != torch.float8_e4m3fn
        or key_scale.shape != (*key.shape[:3], 2, 2)
        or key_scale.dtype != torch.float8_e8m0fnu
    ):
        raise ValueError("MXFP8 CATLASS QLI requires E4M3 Q/K, grouped E8M0 scales and 128-token pages")
    if (
        table.ndim != 2
        or not 0 < table.shape[0] <= 256
        or not 0 < table.shape[1] <= 32768
        or table.dtype != torch.int32
        or starts is None
        or starts.shape != (table.shape[0] + 1,)
        or lengths is None
        or lengths.shape != (table.shape[0],)
    ):
        return None

    op = load_qli()
    if op is None:
        return None
    starts = starts.int().contiguous()
    lengths = lengths.int().contiguous()
    table = table.contiguous()
    outputs = []
    for begin in range(0, rows, MAX_QLI_ROWS):
        end = min(begin + MAX_QLI_ROWS, rows)
        cu_q, used_k = starts, lengths
        if rows > MAX_QLI_ROWS:
            cu_q, used_k = _qli_tile_lengths(starts, lengths, begin, end)
        indices, _ = op(
            query[begin:end].contiguous(),
            key,
            weights[begin:end].float().contiguous(),
            query_scale[begin:end].contiguous(),
            key_scale,
            cu_q,
            used_k,
            table,
            topk=TOPK,
            backend="catlass_dsl",
        )
        outputs.append(indices)
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    logger.info_once("GLM-5.4 FlashInfer CATLASS QLI (indexer_kv_dtype=mxfp8, backend=catlass_dsl)")
    return output
