# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""GLM-5.4 INT8 sparse attention through FlashInfer Ascend."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view
from vllm_ascend.models.glm54.catlass import _history_pages, _window_pages
from vllm_ascend.models.glm54.config import GLM54_INDEX_TOPK

_PAGE = 128
_HEADS = (4, 8, 16, 64)
PCP_WINDOW_LAYOUT_ATTR = "pcp_window_layout"


@lru_cache(maxsize=1)
def load_op():
    """An FP8-only wheel also exports the Python symbol."""
    if get_current_hardware_profile().device_adaptor_family != DeviceAdaptorFamily.STANDARD:
        return None
    try:
        from flashinfer import get_global_registry, glm_v5

        if any(
            desc.backend == "ascendc" and "/glm_v5/mixed_quant_sparse_flash_mla/" in desc.kernel_id
            for desc in get_global_registry().descriptors()
        ):
            return glm_v5.mixed_quant_sparse_flash_mla
    except (ImportError, AttributeError, OSError) as error:
        logger.warning_once("FlashInfer Ascend INT8 QSMLA unavailable (%s). Using native SFA.", error)
    return None


def _supported_query(q, rope, groups=1):
    return (
        q.device.type == "npu"
        and q.ndim == 3
        and 0 < q.shape[0] < 2**31
        and 0 < q.shape[1] * groups <= _HEADS[-1]
        and q.shape[2] == 512
        and q.dtype == torch.bfloat16
        and rope is not None
        and rope.shape == (*q.shape[:2], 64)
        and rope.dtype == q.dtype
        and rope.device == q.device
    )


def _supported_bank(q, kv, table, batch):
    return (
        kv.shape[1:] == (_PAGE, 1, C8_ROW_BYTES)
        and 0 < kv.shape[0] < 2**25
        and kv.dtype == torch.int8
        and kv.is_contiguous()
        and table is not None
        and table.ndim == 2
        and table.shape[0] == batch
        and 1 <= table.shape[1] <= 8192
        and table.dtype == torch.int32
        and table.device == kv.device == q.device
    )


def _run(
    op,
    q,
    rope,
    window,
    main,
    window_table,
    main_table,
    indices,
    window_lengths,
    main_lengths,
    offsets,
    scale,
    *,
    sharded=False,
):
    tokens, heads, _ = q.shape
    query = torch.cat((q, rope), dim=-1)
    # TODO: Remove padding when the INT8 kernel accepts arbitrary local head
    # counts and Top-K widths. The extra heads never reach the projection.
    padded = next(n for n in _HEADS if n >= heads)
    if padded != heads:
        query = F.pad(query, (0, 0, 0, padded - heads))
    indices = indices.reshape(tokens, -1)
    if indices.shape[1] < GLM54_INDEX_TOPK:
        indices = F.pad(indices, (0, GLM54_INDEX_TOPK - indices.shape[1]), value=-1)
    output, lse = op(
        query,
        window,
        main,
        window_table.contiguous(),
        main_table.contiguous(),
        indices.contiguous(),
        window_lengths.contiguous(),
        main_lengths.contiguous(),
        cu_seqlens_q=offsets.contiguous(),
        softmax_scale=scale,
        return_softmax_lse=sharded,
        backend="ascendc",
    )
    if padded != heads:
        output = output[:, :heads].contiguous()
        if sharded:
            lse = lse[..., :heads].contiguous()
    return output, lse


def pcp_window_layout(config, common, metadata) -> tuple[tuple[int, int, int], ...] | None:
    """Return (global request, local query end, sequence length bound) for each verified segment."""
    parallel = config.parallel_config
    ctx = common.pcp_context
    ranks = getattr(ctx, "segments_by_rank", None)
    if (
        not config.model_config.enforce_eager
        or config.cache_config.cache_dtype != "int8"
        or parallel.prefill_context_parallel_size != 16
        or parallel.decode_context_parallel_size != 1
        or not ranks
        or len(ranks) != parallel.prefill_context_parallel_size
        or ctx.global_batch.is_dummy
        or ctx.global_batch.num_draft_tokens
        or not metadata.num_actual_tokens
        or metadata.positions is None
        or metadata.query_start_loc is None
    ):
        return None

    from vllm.distributed import get_pcp_group

    group = get_pcp_group()
    if group.world_size != len(ranks):
        return None
    segments = ranks[group.rank_in_group]
    offsets, bounds = common.query_start_loc_cpu, metadata.seq_lens_cpu
    if (
        not segments
        or len(segments) != common.num_reqs
        or offsets is None
        or bounds is None
        or offsets.device.type != "cpu"
        or bounds.device.type != "cpu"
        or bounds.shape != (len(segments),)
    ):
        return None

    # A rank can own both ends of a request. QSMLA right-aligns each segment
    # independently using its device length. CPU lengths are only upper bounds.
    cu = offsets[: len(segments) + 1].tolist()
    if len(cu) != len(segments) + 1 or cu[0] != 0 or cu[-1] != metadata.num_actual_tokens:
        return None
    batch = ctx.global_batch
    starts = batch.query_start_loc_np
    layout = []
    for i, (segment, bound) in enumerate(zip(segments, bounds.tolist())):
        req = segment.global_batch_req_idx
        src, dst = segment.global_batch_slice, segment.rank_local_batch_slice
        if (
            not 0 <= req < batch.num_reqs
            or src.step not in (None, 1)
            or dst.step not in (None, 1)
            or not starts[req] <= src.start < src.stop <= starts[req + 1]
            or (dst.start, dst.stop) != (cu[i], cu[i + 1])
            or src.stop - src.start != dst.stop - dst.start
            or bound != int(batch.num_computed_tokens_np[req]) + src.stop - int(starts[req])
        ):
            return None
        layout.append((req, dst.stop, bound))
    return tuple(layout)


def try_window(impl, q, rope, indices, main, window, metadata, local, window_size):
    """Fuse the retained main Top-K and the current sliding window."""
    context = getattr(metadata, "dcp_context", None)
    gather_kv = context is not None and context.kv_gather_block_ids is not None
    sharded = context is not None and not gather_kv
    groups = impl.dcp_size if sharded else 1
    if not _supported_query(q, rope, groups) or window_size != _PAGE or impl.sfa_qsfa_tile_size != _PAGE:
        return None
    layout = None
    if metadata.pcp_partitioned and metadata.pcp_has_global_prefill:
        layout = getattr(metadata, PCP_WINDOW_LAYOUT_ATTR, None)
        if (
            context is not None
            or not layout
            or layout != getattr(local, PCP_WINDOW_LAYOUT_ATTR, None)
            or q.shape[0] != layout[-1][1]
        ):
            return None
    table, lengths = metadata.block_table, metadata.seq_lens
    offsets, local_lengths = metadata.query_start_loc, local.seq_lens
    if context is not None:
        if gather_kv:
            table = context.kv_gather_block_table
        else:
            table, lengths = context.block_table, context.seq_lens
    batch = lengths.numel()
    if (
        not 0 < batch < 2**31
        or offsets is None
        or offsets.shape != (batch + 1,)
        or lengths.ndim != 1
        or lengths.shape != local_lengths.shape
        or indices.shape[:-1] not in ((q.shape[0],), (q.shape[0], 1))
        or indices.shape[-1] > GLM54_INDEX_TOPK
        or any(x.dtype != torch.int32 or x.device != q.device for x in (indices, offsets, lengths, local_lengths))
        or not _supported_bank(q, main, table, batch)
        or not _supported_bank(q, window, local.block_table, batch)
    ):
        return None
    if layout and (
        batch != len(layout)
        or max(end for _, _, end in layout) > min(table.shape[1], local.block_table.shape[1]) * _PAGE
    ):
        return None
    op = load_op()
    if op is None:
        return None
    local_table = local.block_table
    # Leave pending collectives intact until we have selected this path.
    if gather_kv:
        main = impl._finish_dcp_kv_gather((main,), metadata)[0].contiguous()
    elif context is not None:
        handle = context.gather_context
        context.gather_context = None
        if handle is None:
            handle = impl._start_dcp_query_gather(q, rope)
        if not impl._local_topk:
            indices = impl._remap_sparse_indices(indices)
        q, rope = impl._finish_dcp_gather(handle)
        # Remapped Top-K is already causal. Present each query as a separate
        # request to keep the shard-local CMP length fixed across draft tokens.
        rows = torch.arange(q.shape[0], device=q.device, dtype=torch.int32)
        requests = torch.searchsorted(offsets[1:], rows, right=True).clamp_max(batch - 1)
        padded = rows >= offsets[-1]
        table = table[requests]
        lengths = lengths[requests].masked_fill(padded, 0)
        local_table = local_table[requests]
        if impl.dcp_rank == 0:
            local_lengths = local_lengths[requests] - offsets[requests + 1] + rows + 1
            local_lengths = local_lengths.clamp_min_(0).masked_fill_(padded, 0)
        else:
            # Count the replicated window only once in the joint softmax.
            local_lengths = torch.zeros_like(lengths)
        offsets = torch.arange(q.shape[0] + 1, device=q.device, dtype=torch.int32)
    output, lse = _run(
        op,
        q,
        rope,
        window,
        main,
        local_table,
        table,
        indices,
        local_lengths,
        lengths,
        offsets,
        impl.scale,
        sharded=sharded,
    )
    if sharded:
        output = impl._merge_dcp_outputs(output, lse.permute(1, 2, 0).contiguous()).to(output.dtype)
        logger.info_once("GLM-5.4 INT8 QSMLA Loop2 executed with sharded DCP history")
    elif layout:
        logger.info_once("GLM-5.4 INT8 QSMLA Loop2 executed with segmented PCP prefill")
    else:
        logger.info_once("GLM-5.4 INT8 QSMLA Loop2 executed with full history")
    return output


def decode_op(impl, metadata):
    if (
        metadata is not None
        and getattr(impl, "c8_cache_dtype", None) == torch.int8
        and not metadata.num_prefills
        and not metadata.pcp_partitioned
        and metadata.num_decode_tokens
    ):
        return load_op()
    return None


def supports_logical_pages(cache, stride):
    return (
        cache.shape[1:] == (_PAGE, C8_ROW_BYTES)
        and stride > _PAGE
        and stride % _PAGE == 0
        and cache.shape[0] <= 8192
        and load_op() is not None
    )


def _logical_pages(slots, count, stride, metadata, table):
    # Reuse the same compact Hot page table across layers. A single query per
    # row keeps the last selected slot visible under Ascend C's causal mask.
    workspace = (
        get_forward_context().additional_kwargs.setdefault("hisparse_qsmla", {})
        if is_forward_context_available()
        else {}
    )
    tokens = slots.shape[0]
    key = (slots.device, tokens, count, stride)
    if key not in workspace:
        pages = torch.arange(count, device=slots.device, dtype=torch.int32) * (stride // _PAGE)
        offsets = torch.arange(tokens + 1, device=slots.device, dtype=torch.int32)
        lengths = slots.new_full((tokens,), count * _PAGE)
        workspace[key] = pages.expand(tokens, count).contiguous(), offsets, lengths, slots.new_zeros(tokens)
    pages, offsets, lengths, empty = workspace[key]
    if table is None:
        return pages, slots, empty[:, None], empty, lengths, offsets, None
    # The same request metadata can serve multiple window layers in one forward.
    window_key = (key, table, metadata.req_id_per_token, metadata.query_start_loc, metadata.seq_lens)
    if window_key not in workspace:
        local, ends, live = _window_pages(metadata, table, tokens, rebase_first_page=True)
        workspace[window_key] = local, ends, live, lengths.masked_fill(~live, 0)
    local, ends, live, visible = workspace[window_key]
    return pages, slots, local, ends, visible, offsets, live


def try_decode(op, q, rope, selection, scale, *, metadata=None, window=None, table=None):
    """Reuse the resolved rows. Loop1 has an empty window and Loop2 adds its local pages."""
    if selection is None or not _supported_query(q, rope):
        return None
    tokens = q.shape[0]
    cache, slots, mapped = selection
    if slots.ndim == 3 and slots.shape[1] == 1:
        slots = slots.squeeze(1)
    if slots.ndim != 2 or slots.shape[0] != tokens or slots.shape[1] > GLM54_INDEX_TOPK:
        return None
    if slots.shape[-1] < GLM54_INDEX_TOPK:
        slots = F.pad(slots, (0, GLM54_INDEX_TOPK - slots.shape[-1]), value=-1)

    if window is not None:
        if metadata is None or metadata.req_id_per_token is None:
            return None
        batch = metadata.seq_lens.numel()
        if tokens != metadata.num_decode_tokens or not batch or not _supported_bank(q, window, table, batch):
            return None

    if (
        cache.device != q.device
        or cache.dtype != torch.int8
        or cache.ndim != 3
        or cache.shape[-1] != C8_ROW_BYTES
        or slots.device != q.device
        or slots.dtype != torch.int32
    ):
        return None
    flat, _, stride, _ = c8_storage_view(cache)
    if flat.shape[0] % _PAGE:
        return None
    if not mapped and supports_logical_pages(cache, stride):
        main = flat.view(-1, _PAGE, 1, C8_ROW_BYTES)
        pages, indices, local_pages, ends, lengths, offsets, live = _logical_pages(
            slots, cache.shape[0], stride, metadata, table if window is not None else None
        )
        logger.info_once("HiSparse INT8 QSMLA using logical Hot rows")
    else:
        history = _history_pages(q, cache, slots, mapped, dtype=torch.int8)
        if history is None:
            return None
        main, pages, indices = history
        offsets = torch.arange(tokens + 1, device=q.device, dtype=torch.int32)
        lengths = indices.new_full((tokens,), GLM54_INDEX_TOPK * _PAGE)
        if window is None:
            local_pages = pages.new_zeros((tokens, 1))
            ends = lengths.new_zeros(tokens)
        else:
            local_pages, ends, live = _window_pages(metadata, table, tokens, rebase_first_page=True)
            lengths.masked_fill_(~live, 0)
    include_window = window is not None
    if not include_window:
        # Ascend C can share the pre-dequantized pages of the two banks.
        window = main
    output, _ = _run(op, q, rope, window, main, local_pages, pages, indices, ends, lengths, offsets, scale)
    if include_window:
        # Padded graph rows can have unwritten outputs when both banks are empty.
        output = output.masked_fill(~live[:, None, None], 0)
        logger.info_once("HiSparse INT8 QSMLA Loop2 executed with FlashInfer Ascend C")
    else:
        logger.info_once("HiSparse INT8 QSMLA Loop1 executed with FlashInfer Ascend C")
    return output
