# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shape-independent A3 Compact with UB table caching and active-row filtering."""

import tilelang
from tilelang import language as T


def build(channels: int, history: int, align: bool, index_dtype: str):
    tile = 2560
    partitions = channels // tile
    boundary_read = (
        r"""
        const int64_t edge = boundaries.GetValue(row);
        if (edge > null_page) {
            const int prefix = lengths.GetValue(row);
            AscendC::DataCopyPad(edge_snapshot[0], page[int64_t(prefix - 1) * token_stride + channel],
                                load, AscendC::DataCopyPadExtParams<bfloat16_t>());
        }
        """
        if align
        else ""
    )
    boundary_write = (
        r"""
        if (edge > null_page) {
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
        const int channel = int(job % @PARTS@) * 2560;
        const int64_t from = source.GetValue(row * src_stride);
        const int n = counts.GetValue(row);
        const int64_t to = finals.GetValue(row);
        if (!use_active_ub && (from <= null_page || n <= 0 || to <= null_page)) continue;

        auto base = (__gm__ bfloat16_t*)(cache_tables ? base_ub.GetValue(layer) : base_addr.GetValue(layer));
        const int64_t page_stride = cache_tables ? bstride_ub.GetValue(layer) : block_strides.GetValue(layer);
        const int64_t token_stride = cache_tables ? tstride_ub.GetValue(layer) : token_strides.GetValue(layer);
        const uint32_t gap = uint32_t((token_stride - 2560) * 2);
        const AscendC::DataCopyExtParams load(@HISTORY@, 5120, gap, 0, 0);
        const AscendC::DataCopyExtParams store(@HISTORY@, 5120, 0, gap, 0);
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
    offset = 0
    bindings = []
    for name, dtype, count in layout:
        bindings.append(f"auto {name} = ascend_ub.GetWithOffset<{dtype}>({count}, {offset});")
        offset += count * elem_bytes[dtype]
    assert offset <= 184 * 1024
    code = "\n".join(bindings) + "\n" + code
    code = (
        code.replace("@PARTS@", str(partitions))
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
        compact_history.with_attr("global_symbol", f"a3_compact_v3_1_{channels}_{history}_{int(align)}_{index_dtype}"),
        target="ascendc",
        platform="A3",
    )
