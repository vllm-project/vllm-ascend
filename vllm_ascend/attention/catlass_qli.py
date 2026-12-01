# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional CATLASS MXFP8 lightning indexer dispatch."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.indexer import AscendSFAIndexerMetadata

CATLASS_QLI_VERSION = "2.3.0"
CATLASS_QLI_HEADS = 32
CATLASS_QLI_HEAD_DIM = 128
CATLASS_QLI_PAGE_SIZE = 128
CATLASS_QLI_TOPK = 2048


def check_catlass_qli_version() -> None:
    try:
        installed = version("ascend-catlass")
    except PackageNotFoundError:
        installed = None
    if installed != CATLASS_QLI_VERSION:
        raise RuntimeError(
            f"CATLASS QLI requires ascend-catlass=={CATLASS_QLI_VERSION}; found {installed!r}. "
            f"Install it with: pip install ascend-catlass=={CATLASS_QLI_VERSION}"
        )


def supports_catlass_qli(config: "VllmConfig", heads: int, head_dim: int, topk: int) -> bool:
    parallel = config.parallel_config
    return (
        is_950()
        and parallel.tensor_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and heads == CATLASS_QLI_HEADS
        and head_dim == CATLASS_QLI_HEAD_DIM
        and topk == CATLASS_QLI_TOPK
    )


def _is_npu(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu"


def try_catlass_qli(
    query: torch.Tensor,
    query_scale: torch.Tensor | None,
    query_shape: tuple[int, ...] | None,
    weights: torch.Tensor,
    kv_cache: tuple[torch.Tensor, ...],
    metadata: "AscendSFAIndexerMetadata",
) -> torch.Tensor | None:
    """Use live device sequence lengths; preserve the native MXFP8 fallback."""
    if query_shape is None or len(query_shape) != 3 or len(kv_cache) != 2 or query_scale is None:
        return None
    rows, heads, head_dim = query_shape
    key, key_scale = kv_cache
    table = metadata.block_table
    starts = metadata.query_start_loc
    lengths = metadata.actual_seq_lengths_key
    if (
        rows <= 0
        or (heads, head_dim) != (CATLASS_QLI_HEADS, CATLASS_QLI_HEAD_DIM)
        or query.numel() != rows * heads * head_dim
        or query.dtype != torch.float8_e4m3fn
        or not query.is_contiguous()
        or query_scale.dtype != torch.float8_e8m0fnu
        or query_scale.shape != (rows, heads, 2, 2)
        or key.dtype != torch.float8_e4m3fn
        or key.ndim != 4
        or key.shape[1:] != (CATLASS_QLI_PAGE_SIZE, 1, CATLASS_QLI_HEAD_DIM)
        or key_scale.dtype != torch.float8_e8m0fnu
        or key_scale.shape != (*key.shape[:3], 2, 2)
        or weights.shape != (rows, heads)
        or table.ndim != 2
        or table.shape[0] <= 0
        or table.shape[1] <= 0
        or table.dtype != torch.int32
        or starts is None
        or starts.shape != (table.shape[0] + 1,)
        or starts.dtype != torch.int32
        or lengths is None
        or lengths.shape != (table.shape[0],)
        or lengths.dtype != torch.int32
        or not _is_npu(query)
        or any(t.device != query.device for t in (query_scale, key, key_scale, weights, table, starts, lengths))
    ):
        return None
    # Pages may share an allocation with their scales. Preserve their strides
    # instead of copying the complete KV pool for every indexer layer.
    if (
        key.stride()[1:] != (128, 128, 1)
        or key_scale.stride()[1:] != (4, 4, 2, 1)
        or key.stride(0) < CATLASS_QLI_PAGE_SIZE * CATLASS_QLI_HEAD_DIM
        or key_scale.stride(0) < CATLASS_QLI_PAGE_SIZE * 4
    ):
        return None
    from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single import quant_lightning_indexer_v2_single

    workers = min(36, int(torch_npu.npu.get_device_properties(query.device).cube_core_num))
    indices, _ = quant_lightning_indexer_v2_single(
        query.view(query_shape),
        key,
        weights.to(torch.float32).contiguous(),
        query_scale.contiguous(),
        key_scale,
        cu_seqlens_q=starts.contiguous(),
        seqused_k=lengths.contiguous(),
        block_table=table.contiguous(),
        topk=CATLASS_QLI_TOPK,
        quant_mode=3,
        mask_mode=3,
        cmp_ratio=1,
        layout_q="TND",
        layout_k="PA_BBND",
        workers=workers,
        return_value=False,
    )
    logger.info_once("Executing CATLASS MXFP8 lightning indexer.")
    return indices
