# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Optional CATLASS MXFP8 lightning indexer dispatch."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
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
CATLASS_QLI_QUERY_BUCKET_MIN = 64
CATLASS_QLI_BATCH_BUCKET_MIN = 8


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


def _forward_metadata_plan(metadata, starts, lengths, rows, capacity, workers, device, layer_name):
    """Share a read-only plan within one forward and one compatible cache group.

    The first consuming layer refreshes on every visit, including warmup and
    capture under the same ForwardContext. Standalone calls and piecewise
    captures keep their invocation-local producer. No device values are read.
    """
    if layer_name is None or not is_forward_context_available():
        return None
    context = get_forward_context()
    capturing = torch.npu.is_current_stream_capturing()
    # Different piecewise graphs must not retain a plan from another capture.
    if capturing and context.cudagraph_runtime_mode != CUDAGraphMode.FULL:
        return None
    stream = torch.npu.current_stream(device).npu_stream
    key = (
        id(metadata),
        id(metadata.query_start_loc),
        id(metadata.actual_seq_lengths_key),
        rows,
        starts.numel() - 1,
        capacity,
        workers,
        device,
        stream,
        capturing,
    )
    cache = getattr(context, "catlass_qli_metadata_plans", None)
    if cache is None:
        cache = {}
        context.catlass_qli_metadata_plans = cache
    cached = cache.get(key)
    if cached is None or cached[0] == layer_name:
        from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_plan import (
            alloc_qli_v2_metadata_plan,
            run_qli_v2_metadata_plan,
        )

        plan = alloc_qli_v2_metadata_plan(
            starts.numel() - 1,
            rows,
            capacity,
            num_heads=CATLASS_QLI_HEADS,
            workers=workers,
            topk=CATLASS_QLI_TOPK,
            device=device,
        )
        run_qli_v2_metadata_plan(
            plan,
            cu_seqlens_q=starts,
            seqused_k=lengths,
            mask_mode=3,
            cmp_ratio=1,
            layout_k="PA_BBND",
            stream=stream,
        )
        # Retain input identities and any PCP padding for the plan's lifetime.
        cached = (
            layer_name,
            plan,
            metadata,
            metadata.query_start_loc,
            metadata.actual_seq_lengths_key,
            starts,
            lengths,
        )
        cache[key] = cached
    return cached[1]


def _pad_quantized_rows(tensor: torch.Tensor, rows: int) -> torch.Tensor:
    """Pad one-byte quantized values without converting their numeric format."""
    padded = torch.zeros((rows, *tensor.shape[1:]), dtype=torch.uint8, device=tensor.device)
    padded[: tensor.shape[0]].copy_(tensor.view(torch.uint8))
    return padded.view(tensor.dtype)


def try_catlass_qli(
    query: torch.Tensor,
    query_scale: torch.Tensor | None,
    query_shape: tuple[int, ...] | None,
    weights: torch.Tensor,
    kv_cache: tuple[torch.Tensor, ...],
    metadata: "AscendSFAIndexerMetadata",
    *,
    layer_name: str | None = None,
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

    # PCP chunk tails otherwise specialize both programs for every exact local
    # query extent. Bound that family without modifying the live sequence ends:
    # the device planner already masks physical rows beyond query_start_loc[-1].
    # Keep decode's existing graph shapes and avoid copying full-size PCP chunks.
    physical_rows = rows
    if getattr(metadata, "uses_pcp_sharded_layout", False):
        physical_rows = max(CATLASS_QLI_QUERY_BUCKET_MIN, 1 << (rows - 1).bit_length())
        batch = table.shape[0]
        physical_batch = max(CATLASS_QLI_BATCH_BUCKET_MIN, 1 << (batch - 1).bit_length())
        if physical_batch != batch:
            # Empty trailing sequences make both the planner's ABI and its
            # derived workspace capacities invariant within a batch bucket.
            # Read the live final query boundary on device, including replay.
            padding = physical_batch - batch
            starts = torch.cat((starts, starts[-1:].expand(padding)))
            lengths = torch.nn.functional.pad(lengths, (0, padding))
            table = torch.nn.functional.pad(table, (0, 0, 0, padding))
        logger.info_once(
            "CATLASS_QLI_PCP_BUCKET query_rows=%d batch=%d key_pages=%d table_columns=%d",
            physical_rows,
            physical_batch,
            key.shape[0],
            table.shape[1],
            scope="process",
        )
    q = query.view(query_shape)
    scales = query_scale.contiguous()
    if physical_rows != rows:
        q = _pad_quantized_rows(q, physical_rows)
        scales = _pad_quantized_rows(scales, physical_rows)
        row_weights = torch.zeros((physical_rows, heads), dtype=torch.float32, device=weights.device)
        row_weights[:rows].copy_(weights)
    else:
        row_weights = weights.to(torch.float32).contiguous()
    workers = min(36, int(torch_npu.npu.get_device_properties(query.device).cube_core_num))
    starts, lengths = starts.contiguous(), lengths.contiguous()
    plan = _forward_metadata_plan(
        metadata,
        starts,
        lengths,
        physical_rows,
        table.shape[1] * CATLASS_QLI_PAGE_SIZE,
        workers,
        query.device,
        layer_name,
    )
    indices, _ = quant_lightning_indexer_v2_single(
        q,
        key,
        row_weights,
        scales,
        key_scale,
        cu_seqlens_q=starts,
        seqused_k=lengths,
        block_table=table.contiguous(),
        topk=CATLASS_QLI_TOPK,
        quant_mode=3,
        mask_mode=3,
        cmp_ratio=1,
        layout_q="TND",
        layout_k="PA_BBND",
        workers=workers,
        return_value=False,
        metadata_plan=plan,
    )
    logger.info_once("Executing CATLASS MXFP8 lightning indexer.")
    return indices[:rows] if physical_rows != rows else indices
