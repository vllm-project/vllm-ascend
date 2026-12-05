# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Unified shape-independent A3 BF16 Compact with UB table caching and active-row filtering."""

from functools import lru_cache, wraps

import tilelang
import torch
from tilelang import language as T

from ._launch import is_npu_device, launch_prebuilt

_COMPACT_UB_LIMIT_BYTES = 184 * 1024
_COMPACT_METADATA_BYTES = 3 * 64 * 8 + 256 * 4
_COMPACT_TILE_CANDIDATES = (2560, 1024, 512, 256, 128)


def select_compact_tile(channels: int, history: int, align: bool) -> int | None:
    """Choose the largest channel tile dividing ``channels`` within the A3 UB budget."""
    if channels <= 0 or history <= 0:
        return None
    buffers = 2 if align else 1
    for tile in _COMPACT_TILE_CANDIDATES:
        if channels % tile == 0 and buffers * history * tile * 2 + _COMPACT_METADATA_BYTES <= _COMPACT_UB_LIMIT_BYTES:
            return tile
    return None


def build_compact(
    channels: int, history: int, align: bool, index_dtype: str, tile: int | None = None, platform: str = "A3"
):
    """Build a dynamic-shape multilayer A3 BF16 Compact kernel."""
    if tile is None:
        tile = select_compact_tile(channels, history, align)
    if tile is None or channels % tile != 0:
        raise ValueError(f"Unsupported A3 compact geometry: channels={channels}, history={history}, align={align}")
    partitions = channels // tile
    boundary_read = (
        r"""
        const int64_t edge = boundaries.GetValue(row);
        const int prefix = lengths.GetValue(row);
        if (edge > null_page && prefix > 0) {
            AscendC::DataCopyPad(edge_snapshot[0], page[int64_t(prefix - 1) * token_stride + channel],
                                load, AscendC::DataCopyPadExtParams<bfloat16_t>());
        }
        """
        if align
        else ""
    )
    boundary_write = (
        r"""
        if (edge > null_page && prefix > 0) {
            page.SetGlobalBuffer(base + edge * page_stride);
            AscendC::DataCopyPad(page[channel], edge_snapshot[0], store);
            AscendC::PipeBarrier<PIPE_MTE3>();
        }
        """
        if align
        else ""
    )
    code = r"""
    const int lane = AscendC::GetBlockIdx() / 2 * 2 + AscendC::GetSubBlockIdx();
    AscendC::GlobalTensor<bfloat16_t> page;

    const bool cache_tables = layers > 0 && layers <= 64;
    if (cache_tables) {
        const uint32_t bytes = uint32_t(layers * sizeof(int64_t));
        const AscendC::DataCopyExtParams tcopy(1, bytes, 0, 0, 0);
        const AscendC::DataCopyPadExtParams<int64_t> tpad(false, 0, 0, 0);
        AscendC::DataCopyPad(base_ub[0], base_addr[0], tcopy, tpad);
        AscendC::DataCopyPad(bstride_ub[0], block_strides[0], tcopy, tpad);
        AscendC::DataCopyPad(tstride_ub[0], token_strides[0], tcopy, tpad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(1);
    }

    int num_active = 0;
    const bool use_active_ub = rows <= 256;
    if (use_active_ub) {
        for (int r = 0; r < rows; ++r) {
            const int64_t from = source.GetValue(r * src_stride);
            const int n = counts.GetValue(r);
            const int64_t to = finals.GetValue(r);
            if (from > null_page && n > 0 && to > null_page) {
                active_ub.SetValue(num_active, r);
                ++num_active;
            }
        }
    }

    const int64_t effective_rows = use_active_ub ? int64_t(num_active) : int64_t(rows);
    const int64_t total_jobs = effective_rows * layers * @PARTS@;
    for (int64_t job = lane; job < total_jobs; job += 48) {
        const int r_idx = int(job / (layers * @PARTS@));
        const int row = use_active_ub ? active_ub.GetValue(r_idx) : r_idx;
        const int layer = int(job / @PARTS@ % layers);
        const int channel = int(job % @PARTS@) * @TILE@;
        const int64_t from = source.GetValue(row * src_stride);
        const int n = counts.GetValue(row);
        const int64_t to = finals.GetValue(row);
        if (!use_active_ub && (from <= null_page || n <= 0 || to <= null_page)) continue;

        auto base = (__gm__ bfloat16_t*)(cache_tables ? base_ub.GetValue(layer) : base_addr.GetValue(layer));
        const int64_t page_stride = cache_tables ? bstride_ub.GetValue(layer) : block_strides.GetValue(layer);
        const int64_t token_stride = cache_tables ? tstride_ub.GetValue(layer) : token_strides.GetValue(layer);
        const uint32_t gap = uint32_t((token_stride - @TILE@) * 2);
        const AscendC::DataCopyExtParams load(@HISTORY@, @TILE_BYTES@, gap, 0, 0);
        const AscendC::DataCopyExtParams store(@HISTORY@, @TILE_BYTES@, 0, gap, 0);
        page.SetGlobalBuffer(base + from * page_stride);
        AscendC::DataCopyPad(snapshot[0], page[int64_t(n - 1) * token_stride + channel],
                            load, AscendC::DataCopyPadExtParams<bfloat16_t>());
        @BOUNDARY_READ@
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
        @BOUNDARY_WRITE@
        page.SetGlobalBuffer(base + to * page_stride);
        AscendC::DataCopyPad(page[channel], snapshot[0], store);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    """
    elements = history * tile
    elem_bytes = {"bfloat16_t": 2, "int64_t": 8, "int32_t": 4}
    layout = [
        ("snapshot", "bfloat16_t", elements),
        ("base_ub", "int64_t", 64),
        ("bstride_ub", "int64_t", 64),
        ("tstride_ub", "int64_t", 64),
        ("active_ub", "int32_t", 256),
    ]
    if align:
        layout.insert(1, ("edge_snapshot", "bfloat16_t", elements))
    offset, bindings = 0, []
    for name, dtype, count in layout:
        bindings.append(f"auto {name} = ascend_ub.GetWithOffset<{dtype}>({count}, {offset});")
        offset += count * elem_bytes[dtype]
    assert offset <= _COMPACT_UB_LIMIT_BYTES
    code = (
        "\n".join(bindings)
        + "\n"
        + code.replace("@PARTS@", str(partitions))
        .replace("@TILE@", str(tile))
        .replace("@TILE_BYTES@", str(tile * 2))
        .replace("@HISTORY@", str(history))
        .replace("@BOUNDARY_READ@", boundary_read)
        .replace("@BOUNDARY_WRITE@", boundary_write)
    )

    @T.prim_func
    def compact_history(
        base_addr: T.Tensor((1,), "int64"),
        block_strides: T.Tensor((1,), "int64"),
        token_strides: T.Tensor((1,), "int64"),
        source: T.Tensor((1,), index_dtype),
        counts: T.Tensor((1,), "int32"),
        finals: T.Tensor((1,), "int32"),
        boundaries: T.Tensor((1,), "int32"),
        lengths: T.Tensor((1,), "int32"),
        rows: T.int32,
        layers: T.int32,
        src_stride: T.int32,
        null_page: T.int32,
    ):
        with T.Kernel(24, is_npu=True) as (core, sub):  # noqa: SIM117
            with T.Scope("V"):
                T._src_code(code)

    return tilelang.compile(
        compact_history.with_attr(
            "global_symbol", f"gdn_compact_dyn_{channels}_{history}_{tile}_{int(align)}_{index_dtype}"
        ),
        target="ascendc",
        platform=platform,
    )


@lru_cache(maxsize=32)
def _compact_kernel(channels: int, history: int, align: bool, index_dtype: str, tile: int, platform: str):
    return build_compact(channels, history, align, index_dtype, tile=tile, platform=platform)


def _match_compact_tile(
    ref, tables, source, plan, *, conv_history_len, align_mode, dim_stride, check_device: bool
) -> int | None:
    rows, layers = source.numel(), tables[0].numel()
    contiguous = dim_stride == 1 or (dim_stride is None and layers == 1 and ref.stride(1) == 1)
    tile = select_compact_tile(ref.shape[1], conv_history_len, align_mode) if ref.ndim == 3 else None
    if (
        (not check_device or is_npu_device(ref.device))
        and ref.ndim == 3
        and ref.dtype == torch.bfloat16
        and ref.shape[0] > 0
        and tile is not None
        and ref.shape[2] >= conv_history_len + 3
        and contiguous
        and ref.stride(1) == 1
        and ref.stride(2) >= ref.shape[1]
        and rows > 0
        and layers > 0
        and source.ndim == 1
        and source.stride(0) > 0
        and source.dtype in (torch.int32, torch.int64)
        and all(t.shape == (layers,) and t.dtype == torch.int64 and t.is_contiguous() for t in tables)
        and all(t.ndim == 1 and t.numel() >= rows and t.dtype == torch.int32 and t.is_contiguous() for t in plan)
        and all(t.device == ref.device for t in (*tables, source, *plan))
    ):
        return tile
    return None


def _dispatch_compact(
    ref, tables, source, plan, *, tile, conv_history_len, align_mode, null_block_id, platform="A3"
) -> None:
    index_dtype = "int32" if source.dtype == torch.int32 else "int64"
    kernel = _compact_kernel(ref.shape[1], conv_history_len, align_mode, index_dtype, tile, platform)
    launch_prebuilt(
        kernel,
        tables[0],
        tables[1],
        tables[3],
        source,
        *plan,
        source.numel(),
        tables[0].numel(),
        source.stride(0),
        null_block_id,
    )


def _run_compact(
    conv_state_ref,
    conv_state_base_addrs,
    conv_state_block_strides,
    conv_state_dim_strides,
    conv_state_token_strides,
    state_indices,
    commit_lens,
    final_state_indices,
    boundary_state_indices,
    boundary_recovery_lens,
    *,
    conv_history_len,
    align_mode,
    dim_stride,
    null_block_id,
    platform="A3",
    fallback=None,
):
    tables = (conv_state_base_addrs, conv_state_block_strides, conv_state_dim_strides, conv_state_token_strides)
    plan = (commit_lens, final_state_indices, boundary_state_indices, boundary_recovery_lens)
    tile = (
        _match_compact_tile(
            conv_state_ref,
            tables,
            state_indices,
            plan,
            conv_history_len=conv_history_len,
            align_mode=align_mode,
            dim_stride=dim_stride,
            check_device=fallback is not None,
        )
        if (fallback is not None or null_block_id == 0)
        else None
    )
    if tile is None:
        if fallback is not None:
            return fallback(
                conv_state_ref,
                *tables,
                state_indices,
                *plan,
                conv_history_len=conv_history_len,
                align_mode=align_mode,
                dim_stride=dim_stride,
                null_block_id=null_block_id,
            )
        raise ValueError("Compact requires BF16 channel-contiguous convolution pages with supported tile")
    _dispatch_compact(
        conv_state_ref,
        tables,
        state_indices,
        plan,
        tile=tile,
        conv_history_len=conv_history_len,
        align_mode=align_mode,
        null_block_id=null_block_id,
        platform=platform,
    )
    return None


def compact_conv(*args, platform="A3", **kwargs):
    """Strict dynamic multilayer BF16 Compact entry (no silent fallback)."""
    return _run_compact(*args, platform=platform, fallback=None, **kwargs)


def wrap_compact(original, *, platform="A3"):
    """Bind the dynamic multilayer Compact operator with Triton fallback."""

    @wraps(original)
    def compact(*args, **kwargs):
        return _run_compact(*args, platform=platform, fallback=original, **kwargs)

    return compact
