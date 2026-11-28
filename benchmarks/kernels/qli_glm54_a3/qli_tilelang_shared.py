# SPDX-License-Identifier: Apache-2.0
"""AscendC fragments shared by the A3 TileLang QLI schedules."""

from functools import partial
from textwrap import indent

ROWS_PER_REQUEST = 6
CONTEXT = 131072
PAGE_SIZE = 128
CORES = 20

# Reserve the two K panel event IDs above the compiler's events.
_KEY_EVENT_BASE = 4

# The historical AscendC TileLang target has no INT32 L0C -> FP16 L1
# operation. Keep the intermediate on chip with the native FixPipe sequence.
_QK_FIXPIPE = """
{
    using namespace AscendC;
    AscendC::DataCopyCO12DstParams cfg;
    cfg.mSize = cube_m;
    cfg.nSize = 128;
    // Keep the L1 layout expected by the score LoadData3D in every M variant.
    cfg.dstStride = 128;
    cfg.srcStride = cube_m;
    cfg.quantPre = QuantMode_t::DEQF16;
    cfg.reluPre = 1;
    cfg.channelSplit = 0;
    cfg.nz2ndEn = 0;
    AscendC::SetFixpipePreQuantFlag(0x3a800000);
    AscendC::DataCopy(qk_l1, qk_l0c, cfg);
}
"""

_LOAD_SCORE_B = """
{
    AscendC::LoadData3DParamsV2<half> cfg;
    cfg.l1H = 8;
    cfg.l1W = 16;
    cfg.channelSize = 128;
    cfg.padList[0] = 0;
    cfg.padList[1] = 0;
    cfg.padList[2] = 0;
    cfg.padList[3] = 255;
    cfg.mExtension = 32;
    cfg.kExtension = 128;
    cfg.mStartPt = cube_row * 32;
    cfg.kStartPt = 0;
    cfg.strideW = 1;
    cfg.strideH = 1;
    cfg.filterW = 1;
    cfg.filterSizeW = 0;
    cfg.filterH = 1;
    cfg.filterSizeH = 0;
    cfg.dilationFilterW = 1;
    cfg.dilationFilterH = 1;
    cfg.enTranspose = 1;
    cfg.fMatrixCtrl = 0;
    AscendC::LoadData<half, Catlass::Gemm::Tile::CONV3D_LOAD3DV2_DEFAULT_CONFIG>(score_b, qk_l1, cfg);
}
"""

_INIT_TOPK = """
{
    auto topk_bits = topk.ReinterpretCast<int32_t>();
    uint64_t value_mask[2] = {0x5555555555555555ULL, 0};
    uint64_t index_mask[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
    AscendC::Duplicate(topk_bits, static_cast<int32_t>(0xff800000U), value_mask, 64, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Duplicate(topk_bits, -1, index_mask, 64, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();
}
"""

_MASK_TILE = """
{
    const int32_t valid_lanes = score_mask_values.GetValue(0);
    const int32_t tile_offset = score_mask_values.GetValue(1);
    auto local_score = score_ub[score_mask_values.GetValue(2)];
    auto ids = tile_pairs[2048].ReinterpretCast<int32_t>();
    AscendC::Mul(local_score, local_score, float_scale, valid_lanes);
    if (valid_lanes < 2048) {
        auto value_bits = tile_pairs.ReinterpretCast<int32_t>();
        AscendC::Duplicate(value_bits, static_cast<int32_t>(0xff800000U), 2048);
        AscendC::Duplicate(ids, -1, 2048);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tile_pairs, local_score, 0.0f, valid_lanes);
    AscendC::Adds(ids, seq, tile_offset, valid_lanes);
    AscendC::PipeBarrier<PIPE_V>();
}
"""


_SORT_TILE = """
{
    AscendC::Sort32(tmp_pairs, tile_pairs, tile_pairs[2048].ReinterpretCast<uint32_t>(), 64);
    AscendC::PipeBarrier<PIPE_V>();
    for (int level = 0; level < 3; ++level) {
        auto source = level % 2 == 0 ? tmp_pairs : tile_pairs;
        auto dest = level % 2 == 0 ? tile_pairs : tmp_pairs;
        const int length = 32 << (2 * level);
        AscendC::MrgSort4Info config;
        for (int i = 0; i < 4; ++i) {
            config.elementLengths[i] = length;
        }
        config.ifExhaustedSuspension = false;
        config.validBit = 15;
        config.repeatTimes = 16 >> (2 * level);
        AscendC::MrgSortSrcList<float> list;
        list.src1 = source;
        list.src2 = source[2 * length];
        list.src3 = source[4 * length];
        list.src4 = source[6 * length];
        AscendC::MrgSort<float>(dest, list, config);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
"""

_EXTRACT = """
{
    auto index_bits = index_ub.ReinterpretCast<uint32_t>();
    auto pairs = topk.ReinterpretCast<uint32_t>();
    AscendC::GatherMaskParams cfg;
    cfg.repeatTimes = 64;
    cfg.src0BlockStride = 1;
    cfg.src0RepeatStride = 8;
    cfg.src1RepeatStride = 0;
    uint64_t count = 0;
    AscendC::GatherMask(index_bits, pairs, static_cast<uint8_t>(2), false,
                        static_cast<uint32_t>(0), cfg, count);
}
"""


# FP16 NZ uses one 32-byte block per C0, so the L1 Z stride is M.
_QK_FIXPIPE_PACKED = _QK_FIXPIPE.replace("cube_m", "192").replace("cfg.dstStride = 128;", "cfg.dstStride = 192;")
_LOAD_SCORE_B_PACKED = (
    _LOAD_SCORE_B.replace("cfg.l1H = 8;", "cfg.l1H = 12;")
    .replace("cfg.mExtension = 32;", "cfg.mExtension = 192;")
    .replace("cfg.mStartPt = cube_row * 32;", "cfg.mStartPt = 0;")
)
_COMPUTE_SCORE_PACKED = """
{
    AscendC::MmadParams cfg;
    cfg.m = 16;
    cfg.n = 128;
    cfg.k = 192;
    cfg.cmatrixSource = false;
    cfg.cmatrixInitVal = true;
    cfg.unitFlag = 0;
    AscendC::Mmad(score_l0c, weight_a, score_b, cfg);
}
"""
_STORE_SCORE_PACKED = """
{
    using namespace AscendC;
    DataCopyCO12DstParams cfg;
    cfg.mSize = 6;
    cfg.nSize = 128;
    cfg.dstStride = 2048;
    cfg.srcStride = 16;
    cfg.quantPre = QuantMode_t::NoQuant;
    cfg.reluPre = 0;
    cfg.channelSplit = 0;
    cfg.nz2ndEn = true;
    SetFixpipeNz2ndFlag(1, 1, 1);
    const uint32_t workspace_row = (GetBlockIdx() * 2 + score_slot) * 6;
    DataCopy(score_ws[workspace_row * 2048 + cube_panel * 128], score_l0c, cfg);
}
"""
_PACK_WEIGHT = """
{
    using namespace AscendC;
    auto packed = score_ub.ReinterpretCast<half>();
    PipeBarrier<PIPE_V>();
    Duplicate(packed, static_cast<half>(0.0f), 16 * 32);
    PipeBarrier<PIPE_V>();
    DataCopy(packed[row * 32], weight_ub, 32);
}
"""
_STORE_WEIGHT = """
{
    // Mixed mode launches two AIVs per Cube. The workspace uses the Cube ID.
    const uint32_t cube = AscendC::GetBlockIdx() / 2U;
    const uint32_t weight_base = (cube * 6 + row) * 16 * 32;
    AscendC::DataCopy(weights_out[weight_base], score_ub.ReinterpretCast<half>(), 16 * 32);
}
"""


_PRUNED_TOPK = """
{
    constexpr uint32_t k = 2048;
    const int32_t row_offset = score_mask_values.GetValue(2);
    const int32_t unordered_slot = 3 + row_offset / k;
    auto prior = row_topk[2 * row_offset];
    auto mask = merged[2 * k].ReinterpretCast<uint32_t>();
    mask.SetSize(k / 32);
    auto mask_bytes = mask.ReinterpretCast<uint8_t>();
    auto values = tile_pairs.ReinterpretCast<uint32_t>();
    auto compact_values = merged.ReinterpretCast<uint32_t>();
    auto compact_ids = merged[k].ReinterpretCast<uint32_t>();
    const AscendC::GatherMaskParams gather_config{1, 1, 8, 0};
    bool unordered = score_mask_values.GetValue(unordered_slot) != 0;
    uint64_t kept = k;

    if (!unordered) {
        // A NaN disables pruning for all later tiles in this row fragment.
        uint64_t unordered_count = 0;
        AscendC::Compare(mask_bytes, tile_pairs, tile_pairs, AscendC::CMPMODE::NE, k);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::GatherMask(compact_values, values, mask, true, k, gather_config, unordered_count);
        AscendC::PipeBarrier<PIPE_ALL>();
        unordered = unordered_count != 0;
        if (unordered) {
            score_mask_values.SetValue(unordered_slot, 1);
        }
    }

    if (!unordered) {
        const uint32_t rank_lane = 2 * (k - 1);
        const uint32_t rank_bits = prior.ReinterpretCast<uint32_t>().GetValue(rank_lane);
        if ((rank_bits & 0x7f800000U) != 0x7f800000U) {
            // A finite Kth score certifies k prior candidates. Incoming
            // scores equal to this threshold retain priority over prior ties.
            const float cutoff = prior.GetValue(rank_lane);
            AscendC::CompareScalar(mask_bytes, tile_pairs, cutoff, AscendC::CMPMODE::GE, k);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::GatherMask(compact_values, values, mask, true, k, gather_config, kept);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (kept > 512) {
        $original_sort
        tl::ascend::MergeSort(merged, tile_pairs, prior, k, k);
        AscendC::Adds(prior.ReinterpretCast<int32_t>(), merged.ReinterpretCast<int32_t>(), 0, 2 * k);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (kept != 0) {
        // GatherMask preserves physical lane order. Sort32 and MrgSort
        // prioritize the earlier lane or run on equal scores.
        uint64_t kept_ids = 0;
        AscendC::GatherMask(compact_ids, values[k], mask, true, k, gather_config, kept_ids);
        AscendC::PipeBarrier<PIPE_V>();

        const uint32_t count = static_cast<uint32_t>(kept);
        const uint32_t capacity = count <= 32 ? 32 : (count <= 128 ? 128 : 512);
        auto value_bits = compact_values.ReinterpretCast<int32_t>();
        auto index_bits = compact_ids.ReinterpretCast<int32_t>();
        if (count < capacity) {
            const uint32_t repeat_base = count & ~63U;
            const uint32_t partial = count & 63U;
            const uint32_t full_base = repeat_base + (partial == 0 ? 0 : 64);
            if (partial != 0) {
                const uint64_t valid_span = capacity == 32 ? 0xffffffffULL : ~0ULL;
                uint64_t pad[2] = {(valid_span << partial) & valid_span, 0};
                AscendC::Duplicate(value_bits[repeat_base], static_cast<int32_t>(0xff800000U),
                                   pad, 1, 1, 8);
                AscendC::Duplicate(index_bits[repeat_base], -1, pad, 1, 1, 8);
            }
            if (full_base < capacity) {
                AscendC::Duplicate(value_bits[full_base], static_cast<int32_t>(0xff800000U),
                                   capacity - full_base);
                AscendC::Duplicate(index_bits[full_base], -1, capacity - full_base);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Sort32(tmp_pairs, merged, compact_ids, capacity / 32);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t width = 32; width < capacity; width *= 4) {
            auto source = width == 32 ? tmp_pairs : tile_pairs;
            auto dest = width == 32 ? tile_pairs : tmp_pairs;
            AscendC::MrgSort4Info config;
            for (int run = 0; run < 4; ++run) {
                config.elementLengths[run] = width;
            }
            config.ifExhaustedSuspension = false;
            config.validBit = 15;
            config.repeatTimes = capacity / (4 * width);
            AscendC::MrgSortSrcList<float> runs(
                source, source[2 * width], source[4 * width], source[6 * width]);
            AscendC::MrgSort<float>(dest, runs, config);
            AscendC::PipeBarrier<PIPE_V>();
        }
        auto ordered = capacity == 128 ? tile_pairs : tmp_pairs;
        tl::ascend::MergeSort(merged, ordered, prior, count, k);
        AscendC::Adds(prior.ReinterpretCast<int32_t>(), merged.ReinterpretCast<int32_t>(), 0, 2 * k);
        AscendC::PipeBarrier<PIPE_V>();
    }
}
""".replace("$original_sort", _SORT_TILE)


def _key_panel_source(panel, guard="true", *, request=None, first_tile=None):
    if request is None:
        owner = "const uint32_t cube = GetBlockIdx();"
        request = "cube / 2"
        first_tile = "(cube & 1U) * 32"
    else:
        owner = ""
    return f"""
{{
    using namespace AscendC;
    if ({guard}) {{
        {owner}
        const uint32_t tile = {first_tile} + local_tile;
        const uint32_t panel = {panel};
        const uint32_t physical_page = table.GetValue(({request}) * 1024 + tile * 16 + panel);
        const uint32_t slot = panel & 1U;
        const uint32_t event = {_KEY_EVENT_BASE} + slot;
        WaitFlag<HardEvent::MTE1_MTE2>(event);
        tl::ascend::copy_gm_to_l1<int8_t, 128, 128>(
            key_l1[slot * 16384], key[physical_page * 16384], 128);
        SetFlag<HardEvent::MTE2_MTE1>(event);
    }}
}}
"""


_PANELS_PER_TILE = 2048 // PAGE_SIZE
_K_PANEL_ELEMENTS = PAGE_SIZE * 128
_QK_L1_SLOT_ELEMENTS = ROWS_PER_REQUEST * 32 * PAGE_SIZE

# IDs are scoped to each producer and consumer pipe pair. IDs below 4
# remain available to the TileLang sync pass.
_K_BANK_EVENT = 4
_SCORE_B_EVENT = 5
_QK_C_EVENT = 5
_SCORE_C_EVENT = 7
_QK_L1_EVENT_BASE = 4


def _ownership_flags(op):
    return f"""
{{
    AscendC::{op}<AscendC::HardEvent::M_MTE1>({_K_BANK_EVENT});
    AscendC::{op}<AscendC::HardEvent::M_MTE1>({_SCORE_B_EVENT});
    AscendC::{op}<AscendC::HardEvent::FIX_M>({_QK_C_EVENT});
    AscendC::{op}<AscendC::HardEvent::FIX_M>({_SCORE_C_EVENT});
}}
"""


def _load_key(panel):
    return f"""
{{
    const uint32_t k_slot = ({panel}) & 1U;
    const uint32_t k_event = {_KEY_EVENT_BASE} + k_slot;
    WaitFlag<HardEvent::M_MTE1>({_K_BANK_EVENT});
    WaitFlag<HardEvent::MTE2_MTE1>(k_event);
    tl::ascend::copy_l1_to_l0b<int8_t, 128, 128, true>(
        key_b[0], key_l1[k_slot * {_K_PANEL_ELEMENTS}], 128, 128);
    SetFlag<HardEvent::MTE1_MTE2>(k_event);
    SetFlag<HardEvent::MTE1_M>({_K_BANK_EVENT});
}}
"""


_QK_MMAD = "tl::ascend::mma<int8_t, int32_t, 192, 128>(query_a[0], key_b[0], qk_l0c[0], true, 128);"


def _issue_qk():
    return f"""
WaitFlag<HardEvent::MTE1_M>({_K_BANK_EVENT});
WaitFlag<HardEvent::FIX_M>({_QK_C_EVENT});
{_QK_MMAD}
SetFlag<HardEvent::M_MTE1>({_K_BANK_EVENT});
SetFlag<HardEvent::M_FIX>({_QK_C_EVENT});
"""


def _with_qk_l1_slot(panel, body):
    return f"""
{{
    const uint32_t l1_slot = ({panel}) & 1U;
    const uint32_t l1_event = {_QK_L1_EVENT_BASE} + l1_slot;
    auto slot_l1 = qk_l1[l1_slot * {_QK_L1_SLOT_ELEMENTS}];
{indent(body.strip(), "    ")}
}}
"""


def _convert_qk(panel):
    return _with_qk_l1_slot(
        panel,
        f"""
WaitFlag<HardEvent::M_FIX>({_QK_C_EVENT});
{_QK_FIXPIPE_PACKED.replace("qk_l1", "slot_l1").strip()}
SetFlag<HardEvent::FIX_M>({_QK_C_EVENT});
SetFlag<HardEvent::FIX_MTE1>(l1_event);
""",
    )


# FixPipe writes [head, token] zN with successive head fractals contiguous.
# L0B expects nZ, so each token block advances through head fractals with a
# destination stride equal to the number of token blocks. Load2D transposes
# the elements inside each 16x16 fractal.
_LOAD_SCORE_B_2D = """
{
    constexpr uint32_t fractal_elements = 16U * 16U;
    constexpr uint32_t head_blocks = 192U / 16U;
    constexpr uint32_t token_blocks = 128U / 16U;
    AscendC::LoadData2DParams cfg;
    cfg.startIndex = 0;
    cfg.repeatTimes = head_blocks;
    cfg.srcStride = 1;
    cfg.dstGap = token_blocks - 1;
    cfg.sid = 0;
    cfg.ifTranspose = true;
    cfg.addrMode = 0;
    #pragma unroll
    for (uint32_t token_block = 0; token_block < token_blocks; ++token_block) {
        AscendC::LoadData(score_b[token_block * fractal_elements],
                          qk_l1[token_block * head_blocks * fractal_elements], cfg);
    }
}
"""


def _load_score(panel, source):
    return _with_qk_l1_slot(
        panel,
        f"""
WaitFlag<HardEvent::M_MTE1>({_SCORE_B_EVENT});
WaitFlag<HardEvent::FIX_MTE1>(l1_event);
{source.replace("qk_l1", "slot_l1").strip()}
SetFlag<HardEvent::MTE1_M>({_SCORE_B_EVENT});
""",
    )


_ISSUE_SCORE = f"""
WaitFlag<HardEvent::MTE1_M>({_SCORE_B_EVENT});
WaitFlag<HardEvent::FIX_M>({_SCORE_C_EVENT});
{_COMPUTE_SCORE_PACKED.strip()}
SetFlag<HardEvent::M_MTE1>({_SCORE_B_EVENT});
SetFlag<HardEvent::M_FIX>({_SCORE_C_EVENT});
"""


def _store_score(panel):
    return f"""
{{
    const uint32_t cube_panel = {panel};
    WaitFlag<HardEvent::M_FIX>({_SCORE_C_EVENT});
{indent(_STORE_SCORE_PACKED.strip(), "    ")}
    SetFlag<HardEvent::FIX_M>({_SCORE_C_EVENT});
}}
"""


def _panel_code(*blocks, spaces=4):
    return indent("\n".join(block.strip() for block in blocks), " " * spaces)


def _score_ring(*, key_panel_source=_key_panel_source, score_load_2d=False):
    issue_qk = _issue_qk()
    load_score = partial(_load_score, source=_LOAD_SCORE_B_2D if score_load_2d else _LOAD_SCORE_B_PACKED)
    prologue = _panel_code(
        key_panel_source("0U"),
        key_panel_source("1U"),
        _load_key("0U"),
        issue_qk,
        _convert_qk("0U"),
    )
    # FIX order is Convert(0), Convert(1), StoreScore(0), Convert(2), ... .
    # StoreScore(p-2) waits for Score(p-2), which waits for LoadScore(p-2).
    # This releases the converted L1 slot before Convert(p) overwrites it.
    steady = _panel_code(
        _load_key("score_panel + 1U"),
        key_panel_source("score_panel + 2U", f"score_panel + 2U < {_PANELS_PER_TILE}U"),
        issue_qk,
        load_score("score_panel"),
        _ISSUE_SCORE,
        _convert_qk("score_panel + 1U"),
        _store_score("score_panel"),
        spaces=8,
    )
    epilogue = _panel_code(
        load_score(f"{_PANELS_PER_TILE - 1}U"),
        _ISSUE_SCORE,
        _store_score(f"{_PANELS_PER_TILE - 1}U"),
    )
    tile = f"""
{{
    using namespace AscendC;
{prologue}
    for (uint32_t score_panel = 0; score_panel + 1U < {_PANELS_PER_TILE}U; ++score_panel) {{
{steady}
    }}
{epilogue}
}}
"""
    return _ownership_flags("SetFlag"), tile, _ownership_flags("WaitFlag")
