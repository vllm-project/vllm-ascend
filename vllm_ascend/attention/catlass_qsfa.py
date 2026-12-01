# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Eligibility and dispatch for the optional CATLASS paged FP8 SFA kernel."""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import torch

from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata

CATLASS_VERSION = "2.3.0"
CATLASS_PAGE_SIZE = 128
CATLASS_QSFA_TABLE_WIDTH = 1280
CATLASS_TOPK = 2048
CATLASS_QUERY_HEADS = 64
CATLASS_LATENT_DIM = 512
CATLASS_ROPE_DIM = 64
CATLASS_RECORD_BYTES = 656


def check_catlass_version() -> None:
    """Validate the optional DSL dependency once, when the builder enables it."""
    try:
        installed = version("ascend-catlass")
    except PackageNotFoundError:
        try:
            # Existing QSFA-only installations may retain the original DSL.
            installed = version("ascend-catlass-dsl")
            if installed == "2.2.1":
                return
        except PackageNotFoundError:
            installed = None
    if installed != CATLASS_VERSION:
        raise RuntimeError(
            f"CATLASS QSFA requires ascend-catlass=={CATLASS_VERSION}; found {installed!r}. "
            f"Install it with: pip install ascend-catlass=={CATLASS_VERSION}"
        )


def supports_catlass_qsfa(vllm_config: "VllmConfig") -> bool:
    parallel = vllm_config.parallel_config
    # The imported kernel is compiled specifically for architecture 3510.
    # Tensor geometry and the packed FP8 cache ABI are checked at dispatch.
    return parallel.tensor_parallel_size == 1 and parallel.decode_context_parallel_size == 1 and is_950()


def get_catlass_qsfa_query_offsets(
    metadata: "AscendCommonAttentionMetadata", table_width: int
) -> tuple[int, ...] | None:
    """Accept causal prefill, decode and mixed batches using their live offsets.

    The kernel supports variable query lengths. Attention state is not an
    eligibility constraint: V2 also labels MTP verification as ChunkedPrefill.
    PCP retains the indexer's global causal sparse indices after KV exchange.
    """
    batch = metadata.num_reqs
    lengths = metadata.seq_lens_cpu_upper_bound
    if (
        batch <= 0
        or table_width <= 0
        or metadata.causal is not True
        or not 0 <= metadata.num_actual_tokens <= metadata.num_input_tokens
        or lengths is None
        or lengths.numel() < batch
        or not bool(
            (
                (lengths[:batch] >= 0)
                & (lengths[:batch] <= min(table_width, CATLASS_QSFA_TABLE_WIDTH) * CATLASS_PAGE_SIZE)
            ).all()
        )
    ):
        return None
    # Reuse the scheduler's host metadata; never read device lengths/offsets.
    offsets = tuple(metadata.query_start_loc_cpu[: batch + 1].tolist())
    if (
        len(offsets) != batch + 1
        or offsets[0] != 0
        or offsets[-1] > metadata.num_input_tokens
        or any(start > end for start, end in zip(offsets, offsets[1:]))
        or metadata.num_actual_tokens not in offsets
    ):
        return None
    if offsets[-1] > metadata.num_actual_tokens:
        # FULL graph metadata can append nonempty dummy request boundaries.
        # Eager MTP calls must use only the live request prefix of those buffers.
        live_end = offsets.index(metadata.num_actual_tokens)
        offsets = offsets[: live_end + 1]
    if len(offsets) > 1 and all(
        lengths[i] > 0 or start == end for i, (start, end) in enumerate(zip(offsets, offsets[1:]))
    ):
        return offsets
    return None


def _is_npu(query: torch.Tensor) -> bool:
    return query.device.type == "npu"


def try_qsfa(
    q_latent: torch.Tensor,
    q_rope: torch.Tensor | None,
    cache: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    scale: float,
    *,
    query_start_loc: torch.Tensor | None,
    catlass_query_offsets: tuple[int, ...],
) -> torch.Tensor | None:
    """Run supported sparse attention, or return None for DeviceOperator fallback."""
    rows = q_latent.shape[0]
    if table.ndim != 2:
        return None
    table_batch, width = table.shape
    batch = len(catlass_query_offsets) - 1
    if (
        rows <= 0
        or batch <= 0
        or batch > table_batch
        or width <= 0
        or q_latent.shape != (rows, CATLASS_QUERY_HEADS, CATLASS_LATENT_DIM)
        or q_latent.dtype != torch.bfloat16
        or q_rope is None
        or q_rope.shape != (rows, CATLASS_QUERY_HEADS, CATLASS_ROPE_DIM)
        or q_rope.dtype != torch.bfloat16
        or indices.shape != (rows, 1, CATLASS_TOPK)
        or indices.dtype != torch.int32
        or cache.shape[1:] != (CATLASS_PAGE_SIZE, 1, CATLASS_RECORD_BYTES)
        or cache.dtype != torch.float8_e4m3fn
        or not cache.is_contiguous()
        or table.dtype != torch.int32
        or lengths.shape != (table_batch,)
        or lengths.dtype != torch.int32
        or catlass_query_offsets[0] != 0
        or not 0 <= catlass_query_offsets[-1] <= rows
        or any(start > end for start, end in zip(catlass_query_offsets, catlass_query_offsets[1:]))
        or query_start_loc is None
        or query_start_loc.shape != (table_batch + 1,)
        or query_start_loc.dtype != torch.int32
        or not _is_npu(q_latent)
        or any(tensor.device != q_latent.device for tensor in (q_rope, cache, indices, table, lengths, query_start_loc))
    ):
        return None

    # Import lazily so ordinary SFA use does not depend on the CATLASS wheel.
    from vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2 import run

    if batch < table_batch:
        table = table[:batch]
        query_start_loc = query_start_loc[: batch + 1]
        lengths = lengths[:batch]
    output, _ = run(
        torch.cat((q_latent, q_rope), dim=-1),
        2,
        ori_kv=cache,
        ori_sparse_indices=indices.contiguous(),
        ori_block_table=table[:, :CATLASS_QSFA_TABLE_WIDTH].contiguous(),
        cu_seqlens_q=query_start_loc.contiguous(),
        seqused_ori_kv=lengths.contiguous(),
        softmax_scale=scale,
        ori_mask_mode=3,
        layout_q="TND",
        layout_kv="PA_BSND",
        query_offsets_cpu=catlass_query_offsets,
    )
    return output
