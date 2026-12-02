from __future__ import annotations

import catlass.tla as tla
import torch

from vllm_ascend.ops.catlass.qli.compile import compile_kernel
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_ld_merge_slots import choose_parts_per_round
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_local_topk import choose_local_trunk
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_plan import (
    QliV2MetadataPlan,
    alloc_qli_v2_metadata_plan,
    run_qli_v2_metadata_plan,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_s1 import (
    S1_ARENA_BYTES,
    S1_EPI_MODE,
    S1_HAS_BF16_FMA,
    S1_MXFP8,
    _s1_6q256_keys_views,
    qli_v2_s1_6q256_arena_body,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_s1_role import (
    ROLE_S1_ARENA_BYTES,
    qli_v2_s1_role_body,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_topk import (
    LD_ARENA_BYTES,
    TOPK_ARENA_BYTES,
    _coprime_row_stride,
    ld_arena_offsets,
    qli_v2_ld_body,
    qli_v2_topk_body,
    row_stride,
    topk_arena_bytes,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_strict_plan import CONTROL_SLOT_COUNT, QUERY_ROWS

INIT_STAGE = 2048


INIT_IDX_OFFSET = 0


INIT_VAL_OFFSET = INIT_IDX_OFFSET + INIT_STAGE * 4


INIT_PIDX_OFFSET = INIT_VAL_OFFSET + INIT_STAGE * 2


INIT_PBITS_OFFSET = INIT_PIDX_OFFSET + INIT_STAGE * 4


INIT_ARENA_BYTES = INIT_PBITS_OFFSET + INIT_STAGE * 2


@tla.jit
def qli_v2_single_init(
    out_idx: tla.Tensor,  # i32 [rows, out_stride]
    out_val: tla.Tensor,  # bf16 [rows, out_stride]
    part_idx: tla.Tensor,  # i32 [slot_rows, part_stride]
    part_bits: tla.Tensor,  # u16 [slot_rows, part_stride]
    arena,  # UInt8 UB base
    rows: tla.Constexpr[int],
    out_stride: tla.Constexpr[int],
    part_stride: tla.Constexpr[int],
    live_slot_rows,
) -> None:
    """Fill all output/partial rows with the invalid pair through UB DMA."""
    idx_ptr = tla.recast_ptr(arena + INIT_IDX_OFFSET, dtype=tla.Int32)
    val_ptr = tla.recast_ptr(arena + INIT_VAL_OFFSET, dtype=tla.BFloat16)
    pidx_ptr = tla.recast_ptr(arena + INIT_PIDX_OFFSET, dtype=tla.Int32)
    pbits_ptr = tla.recast_ptr(arena + INIT_PBITS_OFFSET, dtype=tla.UInt16)

    idx_stage = tla.make_tensor(idx_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1)))
    val_stage = tla.make_tensor(val_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1)))
    pidx_stage = tla.make_tensor(pidx_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1)))
    pbits_stage = tla.make_tensor(pbits_ptr, tla.make_layout(tla.make_shape(INIT_STAGE), tla.make_stride(1)))

    with tla.vec.func(mode="simt", thread_block_dim=256):
        fill_tid, _, _ = tla.arch.thread_idx()
        for fill_pos in tla.range(fill_tid, INIT_STAGE, 256):
            idx_stage[fill_pos] = tla.Int32(-1)
            pidx_stage[fill_pos] = tla.Int32(-1)
            val_stage[fill_pos] = tla.Float32(float("-inf")).to(tla.BFloat16)
            pbits_stage[fill_pos] = tla.Int16(-128).bitcast(tla.UInt16)
    tla.pipe_barrier(tla.pipes.ALL)

    sub_num = tla.arch.sub_block_num().to(tla.Int32)
    aiv = tla.arch.block_idx() * sub_num + tla.arch.sub_block_idx()
    aiv_total = tla.arch.block_num() * sub_num

    for row in tla.range(aiv, rows, aiv_total):
        row64 = row.to(tla.Int64)
        for obase in tla.range(0, out_stride, INIT_STAGE):
            ocount = out_stride - obase
            if ocount > INIT_STAGE:
                ocount = INIT_STAGE
            gm_idx = tla.make_tensor(
                out_idx.ptr + row64 * tla.Int64(out_stride) + obase.to(tla.Int64),
                tla.make_layout(tla.make_shape(ocount), tla.make_stride(1)),
            )
            gm_val = tla.make_tensor(
                out_val.ptr + row64 * tla.Int64(out_stride) + obase.to(tla.Int64),
                tla.make_layout(tla.make_shape(ocount), tla.make_stride(1)),
            )
            tla.copy(
                gm_idx,
                tla.tile_view(idx_stage, tla.make_shape(ocount), tla.make_coord(0)),
            )
            tla.copy(
                gm_val,
                tla.tile_view(val_stage, tla.make_shape(ocount), tla.make_coord(0)),
            )
    for slot_row in tla.range(aiv, live_slot_rows, aiv_total):
        sr64 = slot_row.to(tla.Int64)
        for sbase in tla.range(0, part_stride, INIT_STAGE):
            scount = part_stride - sbase
            if scount > INIT_STAGE:
                scount = INIT_STAGE
            gm_pidx = tla.make_tensor(
                part_idx.ptr + sr64 * tla.Int64(part_stride) + sbase.to(tla.Int64),
                tla.make_layout(tla.make_shape(scount), tla.make_stride(1)),
            )
            gm_pbits = tla.make_tensor(
                part_bits.ptr + sr64 * tla.Int64(part_stride) + sbase.to(tla.Int64),
                tla.make_layout(tla.make_shape(scount), tla.make_stride(1)),
            )
            tla.copy(
                gm_pidx,
                tla.tile_view(pidx_stage, tla.make_shape(scount), tla.make_coord(0)),
            )
            tla.copy(
                gm_pbits,
                tla.tile_view(pbits_stage, tla.make_shape(scount), tla.make_coord(0)),
            )
    tla.pipe_barrier(tla.pipes.ALL)


@tla.kernel(core_ratio=tla.arch.C1V2)
def qli_v2_single_main(
    q: tla.Tensor,
    k: tla.Tensor,
    sq: tla.Tensor,
    sk: tla.Tensor,
    w: tla.Tensor,
    s1_tasks: tla.Tensor,
    keys: tla.Tensor,  # u16 [T1,max_k]
    block_table: tla.Tensor,
    s1_control: tla.Tensor,
    seg_valid: tla.Tensor,
    seg_qrow: tla.Tensor,
    seg_visible: tla.Tensor,
    seg_row_visible: tla.Tensor,
    seg_kbegin: tla.Tensor,
    seg_klocal: tla.Tensor,
    seg_active: tla.Tensor,
    seg_slot: tla.Tensor,
    plan_control: tla.Tensor,
    ld_base: tla.Tensor,
    ld_parts: tla.Tensor,
    ld_m: tla.Tensor,
    out_idx: tla.Tensor,  # i32 [T1,out_stride]
    out_val: tla.Tensor,  # bf16 [T1,out_stride]
    part_idx: tla.Tensor,  # i32 [slot_rows,part_stride]
    part_bits: tla.Tensor,  # u16 [slot_rows,part_stride]
    offsets: tla.Tensor,  # i32 [T1] or dummy
    rows: tla.Constexpr[int],
    slot_rows: tla.Constexpr[int],
    arena_bytes: tla.Constexpr[int],
    topk: tla.Constexpr[int],
    out_stride: tla.Constexpr[int],
    part_stride: tla.Constexpr[int],
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
    trunk: tla.Constexpr[int],
    local_trunk: tla.Constexpr[int],
    parts_per_round: tla.Constexpr[int],
    layout_k: tla.Constexpr[str],
    page_size: tla.Constexpr[int],
    max_k: tla.Constexpr[int],
    worker_count: tla.Constexpr[int],
    has_offset: tla.Constexpr[bool],
    local_topk: tla.Constexpr[bool],
    ld_row_stride: tla.Constexpr[int],
    data_stride: tla.Constexpr[int],
    role_pipeline: tla.Constexpr[bool],
    k_prefetch: tla.Constexpr[bool],
    short_k: tla.Constexpr[bool],
    key_page_stride: tla.Constexpr[int],
    scale_page_stride: tla.Constexpr[int],
) -> None:
    arena = tla.allocate(arena_bytes, tla.UInt8, tla.AddressSpace.ub, 256)

    # Phase 0: initialize every output/partial row (DMA), then barrier #1.
    with tla.cube():
        tla.sync_all()
    with tla.vector():
        live_slot_rows = tla.Int32(slot_rows)
        if tla.const_expr(short_k):
            # The planner bounds every valid LD slot by its final cursor.
            planned_rows = plan_control[CONTROL_SLOT_COUNT] * QUERY_ROWS
            if planned_rows >= 0 and planned_rows < live_slot_rows:
                live_slot_rows = planned_rows
        qli_v2_single_init(
            out_idx,
            out_val,
            part_idx,
            part_bits,
            arena,
            rows,
            out_stride,
            part_stride,
            live_slot_rows,
        )
        tla.sync_all()

    # Phase 1: 6Qx256 S1 (own cube+vector regions) writes u16 keys.
    if tla.const_expr(role_pipeline):
        qli_v2_s1_role_body(
            q,
            k,
            sq,
            sk,
            w,
            s1_tasks,
            keys,
            block_table,
            s1_control,
            arena,
            seg_valid,
            seg_qrow,
            seg_visible,
            seg_row_visible,
            seg_kbegin,
            seg_klocal,
            seg_active,
            seg_slot,
            offsets,
            out_idx,
            out_val,
            part_idx,
            part_bits,
            layout_k,
            page_size,
            max_k,
            32,
            128,
            6,
            worker_count,
            topk,
            local_trunk,
            max_segments,
            max_slots,
            has_offset,
            data_stride,
            k_prefetch,
            key_page_stride,
            scale_page_stride,
        )
    else:
        qli_v2_s1_6q256_arena_body(
            q,
            k,
            sq,
            sk,
            w,
            s1_tasks,
            keys,
            block_table,
            s1_control,
            arena,
            seg_valid,
            seg_qrow,
            seg_visible,
            seg_row_visible,
            seg_kbegin,
            seg_klocal,
            seg_active,
            seg_slot,
            offsets,
            out_idx,
            out_val,
            part_idx,
            part_bits,
            layout_k,
            page_size,
            max_k,
            32,
            128,
            6,
            worker_count,
            topk,
            local_trunk,
            out_stride,
            out_stride,
            max_segments,
            max_slots,
            has_offset,
            local_topk,
            data_stride,
            key_page_stride,
            scale_page_stride,
        )

    # Task-local TopK already consumed its keys; the pre-LD barrier suffices.
    if tla.const_expr(not short_k):
        with tla.cube():
            tla.sync_all()
        with tla.vector():
            tla.sync_all()

    # Phase 2: segmented local TopK over the global key matrix.  In local
    # mode the S1 body already consumed each task's keys.
    if tla.const_expr(not local_topk):
        with tla.vector():
            qli_v2_topk_body(
                keys,
                seg_valid,
                seg_qrow,
                seg_visible,
                seg_row_visible,
                seg_kbegin,
                seg_klocal,
                seg_active,
                seg_slot,
                plan_control,
                offsets,
                out_idx,
                out_val,
                part_idx,
                part_bits,
                arena,
                max_k,
                max_segments,
                max_slots,
                topk,
                trunk,
                True,
                has_offset,
                0,
                False,
                False,
            )

    # Barrier #3: all direct/partial writes are visible before LD.
    with tla.cube():
        tla.sync_all()
    with tla.vector():
        tla.sync_all()
        qli_v2_ld_body(
            part_idx,
            part_bits,
            ld_base,
            ld_parts,
            ld_m,
            offsets,
            out_idx,
            out_val,
            arena,
            rows,
            ld_row_stride,
            topk,
            worker_count,
            parts_per_round,
            slot_rows,
            has_offset,
        )


def single_arena_bytes(topk: int, trunk: int, parts_per_round: int) -> int:
    return max(
        INIT_ARENA_BYTES,
        S1_ARENA_BYTES,
        TOPK_ARENA_BYTES,
        LD_ARENA_BYTES,
    )


def _view(tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _infer_batch(q, cu_seqlens_q, seqused_q):
    if cu_seqlens_q is not None:
        return int(cu_seqlens_q.numel()) - 1
    if seqused_q is not None:
        return int(seqused_q.numel())
    return 1


def _capacity(k, block_table, layout_k, max_seqlen_k):
    if layout_k == "PA_BBND":
        page = int(k.shape[1])
        if block_table is not None:
            capacity = int(block_table.shape[1]) * page
        else:
            capacity = int(k.shape[0]) * page
        return capacity, page
    capacity = int(max_seqlen_k) if max_seqlen_k is not None and int(max_seqlen_k) > 0 else int(k.shape[0])
    return capacity, 128


def _align256(value: int) -> int:
    return (int(value) + 255) // 256 * 256


_MAIN_CACHE: dict[tuple, object] = {}


def quant_lightning_indexer_v2_single(
    q,
    k,
    w,
    descale_q,
    descale_k,
    *,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    seqused_q=None,
    seqused_k=None,
    cmp_residual_k=None,
    block_table=None,
    output_idx_offset=None,
    topk: int,
    quant_mode: int = 3,
    max_seqlen_q: int = -1,
    max_seqlen_k: int = -1,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_q: str = "TND",
    layout_k: str = "PA_BBND",
    return_value: bool = False,
    workers: int = 32,
    stream=None,
    metadata_plan: QliV2MetadataPlan | None = None,
):
    """Run the whole main operator in one kernel launch.

    Without metadata_plan, enqueue a separate LI/LD planner first. A supplied
    plan is read-only and must have been refreshed for these live sequence
    lengths on this stream (or with an explicit producer dependency).
    """
    quant_mode = int(quant_mode)
    if (
        quant_mode != 3
        or layout_q != "TND"
        or layout_k
        not in (
            "TND",
            "PA_BBND",
        )
    ):
        raise ValueError("the single-kernel path supports only MXFP8 quant_mode=3, Q=TND, K=TND/PA_BBND")
    if not 1 <= int(topk) <= 8192:
        raise ValueError("topk must be in [1,8192]")
    # Task-local TopK is the fast path for topk=2048. The role split is
    # enabled only for the validated PA128 BF16 dyn6 configuration.
    local_topk = int(topk) == 2048
    data_dim = 128 if quant_mode == 3 else 64
    if q.ndim != 3 or tuple(q.shape[1:]) != (32, data_dim):
        raise ValueError(f"q must be packed [T1,32,{data_dim}]")
    if w.shape != q.shape[:2] or w.dtype != torch.float32:
        raise ValueError("w must be FP32 [T1,32]")
    if not 1 <= int(workers) <= 36:
        raise ValueError("workers must be in [1,36]")
    if stream is None:
        stream = torch.npu.current_stream(q.device).npu_stream

    batch = _infer_batch(q, cu_seqlens_q, seqused_q)
    total_q = int(q.shape[0])
    capacity, page = _capacity(k, block_table, layout_k, max_seqlen_k)
    role_pipeline = (
        local_topk
        and layout_k == "PA_BBND"
        and page == 128
        and not S1_MXFP8
        and S1_HAS_BF16_FMA
        and S1_EPI_MODE == "dyn6"
    )
    if layout_k == "PA_BBND":
        if block_table is None:
            if batch != 1:
                raise ValueError("multi-batch PA K requires block_table")
            block_table = torch.arange(k.shape[0], dtype=torch.int32, device=k.device).reshape(1, -1)
        if block_table.dtype != torch.int32 or block_table.ndim != 2:
            raise ValueError("block_table must be int32[B,max_pages]")
    elif block_table is not None:
        raise ValueError("TND K does not accept block_table")

    if output_idx_offset is not None:
        if output_idx_offset.dtype != torch.int32 or output_idx_offset.shape not in (
            (total_q,),
            (total_q, 1),
        ):
            raise ValueError("output_idx_offset must be int32[T1] or int32[T1,1]")
        offsets = output_idx_offset.reshape(-1)
        has_offset = True
    else:
        offsets = torch.empty((total_q,), dtype=torch.int32, device=q.device)
        has_offset = False

    meta_plan = metadata_plan
    if meta_plan is None:
        meta_plan = alloc_qli_v2_metadata_plan(
            batch, total_q, capacity, num_heads=32, workers=int(workers), topk=int(topk), device=q.device
        )
        run_qli_v2_metadata_plan(
            meta_plan,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            mask_mode=mask_mode,
            cmp_ratio=cmp_ratio,
            layout_k=layout_k,
            total_k=int(k.shape[0]) if layout_k == "TND" else None,
            stream=stream,
        )
    elif not isinstance(meta_plan, QliV2MetadataPlan) or (
        meta_plan.batch_size,
        meta_plan.total_q,
        meta_plan.capacity,
        meta_plan.num_heads,
        meta_plan.workers,
        meta_plan.topk,
        meta_plan.device,
    ) != (batch, total_q, capacity, 32, int(workers), int(topk), q.device):
        raise ValueError("metadata_plan geometry does not match the QLI invocation")

    max_k = max(256, _align256(capacity))
    out_stride = row_stride(int(topk))
    slot_rows = int(meta_plan.max_slots) * 6
    keys = torch.empty((total_q, max_k), dtype=torch.uint16, device=q.device)
    out_idx = torch.empty((total_q, out_stride), dtype=torch.int32, device=q.device)
    out_val = torch.empty((total_q, out_stride), dtype=torch.bfloat16, device=q.device)
    part_idx = torch.empty((slot_rows, out_stride), dtype=torch.int32, device=q.device)
    part_bits = torch.empty((slot_rows, out_stride), dtype=torch.uint16, device=q.device)

    trunk = choose_local_trunk(int(topk))
    ppr = choose_parts_per_round(int(topk))
    ld_row_stride = _coprime_row_stride(total_q)
    # The vectorized LD selector keeps the full merge array in UB, so clamp
    # the number of parts merged per round to the shared-arena bound.
    while ppr > 1 and ld_arena_offsets(int(topk), ppr)["total"] > LD_ARENA_BYTES:
        ppr -= 1
    arena_bytes = single_arena_bytes(int(topk), trunk, ppr)
    local_trunk = 8192
    if local_topk:
        # Separate AIVs have separate arenas in the role pipeline.
        s1_bytes = 0 if role_pipeline else S1_ARENA_BYTES
        if role_pipeline:
            arena_bytes = max(arena_bytes, ROLE_S1_ARENA_BYTES)
        candidates = (22528, 20480, 16384, 8192)
        for cand in candidates:
            if cand < topk or cand % 128 or cand + topk > 32767:
                raise ValueError("local trunk must be 128-aligned and fit the Int16 selector")
            if s1_bytes + topk_arena_bytes(int(topk), cand) <= arena_bytes:
                local_trunk = cand
                break
        else:
            raise ValueError("local TopK trunk does not fit the shared UB arena")

    short_k = role_pipeline and max_k <= 16384
    k_prefetch = role_pipeline

    q_u8 = q if q.dtype == torch.uint8 else q.view(torch.uint8)
    k_u8 = k if k.dtype == torch.uint8 else k.view(torch.uint8)
    sq_u8 = descale_q if descale_q.dtype == torch.uint8 else descale_q.view(torch.uint8)
    sk_u8 = descale_k if descale_k.dtype == torch.uint8 else descale_k.view(torch.uint8)
    s1_views = _s1_6q256_keys_views(
        q_u8,
        k_u8,
        sq_u8,
        sk_u8,
        w,
        meta_plan.s1_tasks,
        keys,
        block_table=block_table,
        control=meta_plan.s1_control,
        layout_k=layout_k,
        page_size=page,
        quant_mode=quant_mode,
    )
    views = list(s1_views)
    views.extend(
        _view(x)
        for x in (
            meta_plan.seg_valid,
            meta_plan.seg_qrow,
            meta_plan.seg_visible,
            meta_plan.seg_row_visible,
            meta_plan.seg_kbegin,
            meta_plan.seg_klocal,
            meta_plan.seg_active,
            meta_plan.seg_slot,
            meta_plan.control,
            meta_plan.ld_base,
            meta_plan.ld_parts,
            meta_plan.ld_m,
            out_idx,
            out_val,
            part_idx,
            part_bits,
            offsets,
        )
    )
    main_key = (
        total_q,
        tuple(k.shape),
        max_k,
        int(topk),
        out_stride,
        slot_rows,
        int(meta_plan.max_segments),
        int(meta_plan.max_slots),
        trunk,
        local_trunk,
        ppr,
        arena_bytes,
        layout_k,
        page,
        int(workers),
        has_offset,
        None if block_table is None else tuple(block_table.shape),
        str(q.device),
        bool(local_topk),
        bool(role_pipeline),
        k_prefetch,
        short_k,
        quant_mode,
        k.stride(0),
        descale_k.stride(0),
    )
    artifact = _MAIN_CACHE.get(main_key)
    if artifact is None:
        artifact = compile_kernel(
            qli_v2_single_main,
            *views,
            total_q,
            slot_rows,
            arena_bytes,
            int(topk),
            out_stride,
            out_stride,
            int(meta_plan.max_segments),
            int(meta_plan.max_slots),
            trunk,
            local_trunk,
            ppr,
            layout_k,
            page,
            max_k,
            int(workers),
            has_offset,
            bool(local_topk),
            int(ld_row_stride),
            data_dim,
            bool(role_pipeline),
            k_prefetch,
            short_k,
            k.stride(0),
            descale_k.stride(0),
            options="--npu-arch 3510",
        )
        if len(_MAIN_CACHE) >= 128:
            _MAIN_CACHE.clear()
        _MAIN_CACHE[main_key] = artifact
    artifact(*views, block_num=int(workers), stream=stream)

    indices = out_idx[:, : int(topk)].unsqueeze(1)
    values = out_val[:, : int(topk)].unsqueeze(1) if return_value else out_val.reshape(-1)[:0]
    return indices, values
