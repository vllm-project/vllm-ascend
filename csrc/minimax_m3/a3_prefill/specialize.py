# SPDX-License-Identifier: Apache-2.0
"""Specialize local P253 MSA and GBSA headers in the temporary build tree.

Read the SDK headers from the caller's installation. Every slice uses the
unmodified P253 line offsets, checked by SHA-256 before editing. Apply edits
from the end so that earlier offsets stay valid. Validate each result against
the corresponding A3-tested header before compiling it.
"""

import argparse
import shutil
from hashlib import sha256
from pathlib import Path

from megamoe import specialize as megamoe


def quantized_epilogue(lines):
    lines[234:234] = ["    PrefetchNativeScales(task, blkBase);\n"]
    lines[199:199] = [
        """\
    // A complete historical window has no local or causal mask. Defer the
    // unchanged per-row FP32 scale and store until the final 8-page pass.
    if (WIDE_FIXED_SCORE && stageOn_ && !scaleBeforeReduce_ && mSub_ == 64U && numQHeads_ == 1U &&
        task.qLen == 128 && task.mActual == 128U && task.kvLen % 128 == 0 &&
        task.initBlocks == 0 && task.localBlocks == 1 && pages == 8U && rows == 16U) {
        const uint32_t end = stageBlkBase_ + 64U;
        if (task.sBlkBegin <= stageBlkBase_ && task.sBlkEnd >= end && end <= task.fullEndBlk &&
            task.startLoc >= static_cast<int32_t>(end) && blkBase >= stageBlkBase_ && blkBase + 8U <= end) {
            // Same order of FP32 Max, eight-lane block max, eight-lane block max.
            AscendC::Max<float>(ubT64_, ubS_, ubS_[64], 64, 128, AscendC::BinaryRepeatParams(1, 1, 1, 8, 16, 16));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BlockReduceMax<float, true>(ubT8_, ubT64_, 128, 64, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            const uint32_t off = (rowOff - mOff_) * 64U + blkBase - stageBlkBase_;
            AscendC::BlockReduceMax<float, true>(ubStage_[off], ubT8_, 16, 64, 8, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            if (rowOff + rows == mOff_ + 64U && blkBase + 8U == end) {
                AscendC::Muls(ubStage_, ubStage_, 1024.0F, 4096);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul<float, true>(ubStage_, ubStage_, fixedQueryBroadcast_, 64, 64,
                                          AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(ubStage_, ubStage_, MSA_FILL_VALUE, 4096);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(ubStage_, ubStage_, 0.0F, 4096);
                AscendC::PipeBarrier<PIPE_V>();
            }
            return;
        }
    }
"""
    ]


def c8_score_pipeline(lines):
    lines[886:886] = [
        """\
                    if (tileSeq % 4U == 0U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY_REVERSE);
                    }
"""
    ]
    lines[876:877] = ["                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY);\n"]
    lines[631:632] = ["        if constexpr (NATIVE_A8C8 && (ENABLE_PAIRED_NATIVE || WIDE_FIXED_SCORE)) {\n"]
    lines[264:264] = [
        """\
        }
        // Drain all reverse events, including at the end of short schedules.
        const uint32_t used = tileSeq > MSA_WORKSPACE_STAGES ?
            (tileSeq - MSA_WORKSPACE_STAGES + 4U - 1U) / 4U : 0U;
        for (uint32_t i = used; i < tileSeq / 4U; ++i) {
            AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
"""
    ]
    lines[261:262] = ["                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(MSA_FLAG_S_READY);\n"]
    lines[250:250] = [
        """\
                static_assert(MSA_WORKSPACE_STAGES == 8U);
                // A new group can reuse the eight-slot ring only when both
                // vectors have completed all its previous MTE2 reads.
                if (tileSeq >= MSA_WORKSPACE_STAGES && tileSeq % 4U == 0U) {
                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
                }
"""
    ]
    del lines[220:221]
    lines[218:218] = ['        static_assert(IS_QUANT_V && NATIVE_A8C8 && WIDE_FIXED_SCORE, "key 33 probe only");\n']


def page_topk(lines):
    lines[894:894] = ["    uint32_t requestCursor_ = 0;\n"]
    lines[244:244] = [
        """\
            }
            if constexpr (NATIVE_A8C8) {
                requestCursor_ = b;
"""
    ]
    lines[232:233] = ["        for (uint32_t b = NATIVE_A8C8 ? requestCursor_ : 0U; b < tiling->batch; ++b) {\n"]
    lines[227:228] = ["                                       int32_t& kvLen, int32_t& tOff)\n"]
    lines[69:69] = [
        """\
#include "page16.inc"

"""
    ]
    lines[64:64] = [
        """\
            if constexpr (NATIVE_A8C8) {
                // Each AIV advances by aivNum tokens. Reset on the first row of a new head.
                if (token < aivNum) {
                    requestCursor_ = 0;
                }
            }
"""
    ]
    lines[55:55] = [
        """\
        if constexpr (NATIVE_A8C8) {
            if (lensReady_ && hasCount_ && !writeValues && tiling->batch == 128U && tiling->totalQ == 16384U &&
                tiling->numQHeads == 1U && tiling->topk == 16U && tiling->strideOutToken == 1040U &&
                tiling->qMaxSeq == 128U && tiling->kMaxSeq == 131072U && tiling->keyLayout == MSA_KEY_LAYOUT_BBND &&
                tiling->tableWidth == 1040U && tiling->maxBlocksPerBatch == 1040U && tiling->sparseMode == 3U) {
                PageTop16(tiling, score, indices, values, qlen, klen, vid, aivNum);
                return;
            }
        }
"""
    ]


def c8_row_max(lines):
    lines[306:307] = ["                static_assert(WIDE_FIXED_SCORE);\n"]
    lines[64:65] = [
        "    static constexpr uint32_t UB_OFF_DEQ = UB_OFF_ROWMAX + UB_SIZE_ROWMAX + (WIDE_FIXED_SCORE ? 128U : 0U);\n"
    ]
    lines[55:56] = [
        """\
    // Skew the native FP32 key scales by 256 B relative to S.
    // The next aligned stage absorbs the padding; the total UB size is unchanged.
    static constexpr uint32_t UB_OFF_T64 = UB_OFF_S + UB_SIZE_S + (WIDE_FIXED_SCORE ? 128U : 0U);
"""
    ]


def bf16_fixpipe(lines):
    lines[333:338] = [
        """\
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementC, half> && std::is_same_v<ElementAccumulator, float> && !FIXED_SCALE_,
                      "only BF16 K/Q, FP32 L0C, F322F16 Fixpipe");
"""
    ]


def bf16_score_pipeline(lines):
    lines[903:904] = [
        "                if constexpr (!IS_QUANT_V || (NATIVE_A8C8 &&"
        " ENABLE_PAIRED_NATIVE) || WIDE_FIXED_SCORE || Epilogue::WIDE_GROUP_SCORE) {\n"
    ]
    lines[898:898] = [
        """\
                    if (tileSeq % 4U == 0U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY_REVERSE);
                    }
"""
    ]
    lines[893:894] = ["                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY);\n"]
    lines[631:632] = ["        if constexpr (!IS_QUANT_V || (NATIVE_A8C8 && ENABLE_PAIRED_NATIVE)) {\n"]
    lines[264:264] = [
        """\
        }
        const uint32_t used = tileSeq > 8U ? (tileSeq - 8U + 3U) / 4U : 0U;
        for (uint32_t i = used; i < tileSeq / 4U; ++i) {
            AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
"""
    ]
    lines[261:262] = ["                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(MSA_FLAG_S_READY);\n"]
    lines[250:250] = [
        """\
                static_assert(!IS_QUANT_V && MSA_WORKSPACE_STAGES == 8U);
                if (tileSeq >= 8U && tileSeq % 4U == 0U) {
                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
                }
"""
    ]


def bf16_row_max(lines):
    lines[745:746] = [
        "        if constexpr (!IS_QUANT || (FIXED_SCALE && PREFILL_OPT) || WIDE_FIXED_SCORE || WIDE_GROUP_SCORE) {\n"
    ]
    lines[683:684] = [
        "        if constexpr (!IS_QUANT || (FIXED_SCALE && PREFILL_OPT) || WIDE_FIXED_SCORE || WIDE_GROUP_SCORE) {\n"
    ]
    lines[392:393] = [
        "        if constexpr (!IS_QUANT || (FIXED_SCALE && PREFILL_OPT) || WIDE_FIXED_SCORE || WIDE_GROUP_SCORE) {\n"
    ]
    lines[224:225] = [
        "            uint32_t firstWindow = (FIXED_SCALE || !IS_QUANT) ? task.sBlkBegin /"
        " MSA_STAGE_BLOCKS * MSA_STAGE_BLOCKS : 0U;\n"
    ]
    lines[196:197] = [
        "            stageOn_ = (mSub_ > 0U) && (mSub_ <= MSA_STAGE_ROWS) && (!IS_QUANT"
        " || strideOutToken_ <= MSA_STAGE_BLOCKS);\n"
    ]


def page_tile(lines):
    lines[603:603] = ["    bool fixedRows_;\n"]
    lines[271:271] = [
        """\
        if constexpr (isPaged && !hasResidualBlock) {
            if (fixedRows_ && nextBlockListIndex + 4U <= selectedBlockEndPos) {
                // Resolve four independent PA lookups without carrying a last-page dependency.
                const auto i = nextBlockListIndex;
                const uint32_t a = indices_.GetValue(i), b = indices_.GetValue(i + 1U);
                const uint32_t c = indices_.GetValue(i + 2U), d = indices_.GetValue(i + 3U);
                const uint32_t fullPages = visibleEnd_ / 128U;
                if (a < b && b < c && c < d && d < maxPages_ &&
                    (d < fullPages || (d == fullPages && visibleEnd_ % 128U != 0U))) {
                    tile.pages[0].sourceToken = static_cast<uint64_t>(table_.GetValue(a)) * 128U;
                    tile.pages[1].sourceToken = static_cast<uint64_t>(table_.GetValue(b)) * 128U;
                    tile.pages[2].sourceToken = static_cast<uint64_t>(table_.GetValue(c)) * 128U;
                    tile.pages[3].sourceToken = static_cast<uint64_t>(table_.GetValue(d)) * 128U;
                    tile.pages[0].validTokens = tile.pages[1].validTokens = tile.pages[2].validTokens = 128U;
                    tile.pages[3].validTokens = d < fullPages ? 128U : visibleEnd_ % 128U;
                    tile.alignedColumns = (384U + tile.pages[3].validTokens + 31U) & ~31U;
                    nextBlockListIndex += 4U;
                    return tile;
                }
            }
        }
"""
    ]
    lines[194:195] = ["          headStride_(headStride == 0U ? headDim : headStride), fixedRows_(fixedRows)\n"]
    lines[185:186] = [
        "                                   uint64_t headStride = 0, bool includeResidual"
        " = true, bool fixedRows = false)\n"
    ]


def attention_pipeline(lines):
    """Pipeline four fixed-row rounds using four GM slots and three L1 slots.

    The last probability tile reuses L1 slot zero after the first PV read.
    Keep the SDK's normal schedule for other shapes and workspace layouts.
    """
    lines[478:479] = [
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_LAST);
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_READY);
                    }
"""
    ]
    lines[474:477] = [
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreWaitFlag(P_LAST);
                    } else {
                        AscendC::CrossCoreWaitFlag(P_READY);
                    }
                    // Fourth P resides in GM; the first PV has released L1 P slot zero.
                    const uint32_t l1Stage = stage == 3U ? 0U : stage;
                    pv.PrefetchP(gP[stage * pBytes], l1Stage, tiles[stage]);
                    pv.Pv(value_, gOTmp[stage * oBytes / sizeof(int32_t)], tiles[stage], tiling.kvHeads, l1Stage,
"""
    ]
    lines[463:464] = [
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreWaitFlag(PV_LAST);
                    } else {
                        AscendC::CrossCoreWaitFlag(PV_READY);
                    }
"""
    ]
    lines[461:462] = [
        "                    const uint32_t stage = fourSlots ? round : round % FullQuantLayout::STAGES;\n"
    ]
    lines[456:457] = [
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_LAST);
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY);
                    }
"""
    ]
    lines[450:451] = [
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_LAST);
                        softmax.FinishFactors();
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_READY);
                    }
"""
    ]
    lines[447:448] = [
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreWaitFlag(QK_LAST);
                    } else {
                        AscendC::CrossCoreWaitFlag(QK_READY);
                    }
"""
    ]
    lines[417:418] = ["                    const uint32_t stage = fourSlots ? step : step % FullQuantLayout::STAGES;\n"]
    lines[413:415] = [
        """\
            const uint32_t lookahead = fourSlots ? 3U : FullQuantLayout::PRE_LAUNCH;
            const uint32_t lead = rounds < lookahead ? rounds : lookahead;
"""
    ]
    lines[405:406] = ["            CubePlan kvPlans[fullPage ? 4U : FullQuantLayout::STAGES];\n"]
    lines[398:399] = ["            Tile tiles[fullPage ? 4U : FullQuantLayout::STAGES];\n"]
    lines[376:377] = [
        "                        tiling.embeddingSize, scaleHeadStride, head, rounds, fourSlots && !outputLse);\n"
    ]
    lines[371:374] = [
        """\
            auto gS = scores_[static_cast<uint64_t>(core) * gmSlots * sBytes / sizeof(int32_t)];
            auto gP = probability_[(fourSlots ? 1048576U : 0U) + static_cast<uint64_t>(core) * gmSlots * pBytes];
            auto gOTmp = temporary_[static_cast<uint64_t>(core) * gmSlots * oBytes / sizeof(int32_t)];
"""
    ]
    lines[367:368] = ["                includeResidualBlock, fixedRows);\n"]
    lines[233:234] = ["            vector.InitPageBufferEvents(fixedRows);\n"]
    lines[227:227] = [
        """\
        // At most four rounds. AIV has eight complete rows and no FD partials.
        const bool fixedRows = fullPage && compactUb && singleRowTile && isPaged && !hasResidualBlock &&
            tiling.fdStaticEnabled == 0U && tiling.blockShapeX == 1U && tiling.blockShapeY == 128U &&
            tiling.blockSize == 128U && tiling.embeddingSize == 128U && tiling.kvHeads == 1U &&
            tiling.groupSize == 16U && tiling.kvLayout == 0U && tiling.qLayout == 0U &&
            tiling.maskType == 1U && tiling.qBlockNum == 16384U && tiling.topK == 16U;
        // In this exact wrapper S writes [0,2.5 MiB), P [3,3.625 MiB), O [4,5.25 MiB).
        const bool fourSlots = fixedRows && tiling.mm1OutSize == 2097152U &&
            tiling.smOnlineOutSize == 2097152U && tiling.mm2OutSize == 2097152U &&
            AscendC::GetBlockNum() == 20U;
        const uint32_t gmSlots = fourSlots ? 4U : FullQuantLayout::STAGES;
"""
    ]
    lines[148:148] = [
        """\
    // Keep no more than three credits pending on any cross-core event.
    static constexpr uint16_t QK_LAST = 5;
    static constexpr uint16_t P_LAST = 6;
    static constexpr uint16_t PV_LAST = 7;
"""
    ]


def epilogue(lines):
    lines[310:310] = [
        """\
    uint32_t normRounds_ = 0U;
    bool finishFactors_ = false;
    bool fixedRows_ = false;
"""
    ]
    lines[231:232] = ["            if (!fixedRows_ && totalRows_ != 0U) {\n"]
    lines[216:216] = [
        """\
        // The first nonempty round writes every lane of acc, sum and maximum.
        if (fixedRows_ && rounds != 0U) {
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
"""
    ]
    lines[173:174] = [
        """\
        if (fixedRows_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
        } else if constexpr (fullPage) {
"""
    ]
    lines[162:162] = [
        """\
        normRounds_ = fixedRows_ ? rounds : 0U;
        finishFactors_ = allBeforePv && normRounds_ == 4U;
"""
    ]
    lines[160:161] = [
        """\
                                uint32_t scaleHeadStride = 1U, uint32_t head = UINT32_MAX, uint32_t rounds = 0U,
                                bool allBeforePv = false)
"""
    ]
    lines[151:151] = [
        """\
        if (fixedRows_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
            return;
        }
"""
    ]
    lines[142:142] = [
        """\
        fixedRows_ = fixedRows;
        if (fixedRows_) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            return;
        }
"""
    ]
    lines[140:141] = [
        """\
    // Non-overlapping 4-round slots for a single query, above the compact UB scratch.
    static constexpr uint32_t FIX_K = 64U * 1024U;
    static constexpr uint32_t FIX_S = FIX_K + 4U * 512U * 4U;
    static constexpr uint32_t FIX_P = FIX_S + 4U * 8U * 512U * 4U;
    static constexpr uint32_t FIX_O = FIX_P + 4U * 8U * 512U;
    static_assert(FIX_O + 4U * 8U * 128U * 4U <= 192U * 1024U);

    __aicore__ inline void InitPageBufferEvents(bool fixedRows = false)
"""
    ]


def online_softmax(lines):
    """Defer row corrections across four rounds without reassociating FP32 sums.

    Preserve the causal tail reduction order and the original fallback blocks.
    Each scale and correction must stay live until the corresponding PV update.
    """
    lines[699:699] = [
        """\
    }

    // Four 8-row running maxima and tile sums, then three 8-row correction factors.
    static constexpr uint32_t MAXIMA = 170U * 1024U;
    static constexpr uint32_t SUMS = MAXIMA + 128U;
    static constexpr uint32_t FACTORS = SUMS + 128U;
    static_assert(FACTORS + 96U < 171U * 1024U);

    __aicore__ inline void FinishFactors()
    {
        if (!state.finishFactors_) {
            return;
        }
        auto mx = state.template Ub<float>(MAXIMA);
        auto sums = state.template Ub<float>(SUMS);
        auto factors = state.template Ub<float>(FACTORS);
        auto sum = state.template Ub<float>(BufferLayout::RUNNING_SUM);
        auto alpha = state.template Ub<uint32_t>(168U * 1024U + 256U);
        state.RowMask(24U);
        AscendC::Sub<float, false>(factors, mx, mx[8U], uint64_t{0}, 1,
                                   AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp<float, false>(factors, factors, uint64_t{0}, 1,
                                   AscendC::UnaryRepeatParams(1, 1, 8, 8));
        AscendC::PipeBarrier<PIPE_V>();
        state.FullMask();
        AscendC::Brcb(alpha, factors.template ReinterpretCast<uint32_t>(), 3U, AscendC::BrcbRepeatParams(1, 8));
        state.RowMask(8U);
        // Keep the exact FP32 recurrence without FMA or reassociation.
        for (uint32_t i = 0U; i < 3U; ++i) {
            auto old = i == 0U ? sums : sum;
            AscendC::Mul<float, false>(sum, old, factors[i * 8U], uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add<float, false>(sum, sum, sums[(i + 1U) * 8U], uint64_t{0}, 1,
                                       AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 8));
            AscendC::PipeBarrier<PIPE_V>();
        }
        state.FullMask();
        AscendC::SetFlag<AscendC::HardEvent::V_S>(6U);
"""
    ]
    lines[686:686] = [
        """\
        if (deferred) {
            return;
        }
"""
    ]
    lines[650:667] = [
        """\
        if (deferred) {
            state.FullMask();
            AscendC::Brcb(broadcast.template ReinterpretCast<uint32_t>(),
                          reduceMax.template ReinterpretCast<uint32_t>(), 1U, AscendC::BrcbRepeatParams(1, 8));
        } else {
""",
        *("    " + line for line in lines[650:667]),
        "        }\n",
    ]
    lines[622:643] = [
        """\
        // A full first three pages leave at most one 32-aligned causal tail.
        if (state.fixedRows_ && tile.pages[0].validTokens == 128U && tile.pages[1].validTokens == 128U &&
            tile.pages[2].validTokens == 128U && tile.pages[3].validTokens != 0U) {
            const uint32_t n = tile.pages[3].validTokens;
            if ((n & 31U) != 0U) {
                const uint32_t base = n & ~63U;
                const uint64_t live = (n & 63U) <= 32U ? 0xffffffffULL : ~uint64_t{0};
                uint64_t mask[2] = {(~uint64_t{0} << (n & 63U)) & live, 0};
                AscendC::Duplicate(scores[384U + base], -3.402823466e38f, mask, 8U, 1,
                                   (full ? FullQuantLayout::KV_TILE : state.columns_) / 8U);
                AscendC::PipeBarrier<PIPE_V>();
            }
        } else {
""",
        *("    " + line for line in lines[622:643]),
        "        }\n",
    ]
    lines[601:602] = ["                state.template Ub<float>((state.fixedRows_ ? FIX_K : BufferLayout::K_SCALE) +\n"]
    lines[588:591] = [
        """\
        if (!state.fixedRows_) {
            AscendC::Duplicate(packedAlpha, 0.0f, BATCH_ROWS * 2U);
            AscendC::Duplicate(reduceMax, 0.0f, BATCH_ROWS);
            AscendC::PipeBarrier<PIPE_V>();
        }
"""
    ]
    lines[582:584] = [
        """\
        // The fourth alpha must outlive Softmax(3), ahead of Update(0).
        const uint32_t alphaBase = state.fixedRows_ ? 168U * 1024U : BufferLayout::ALPHA;
        const uint32_t alphaSlot = state.fixedRows_ ? round : round % FullQuantLayout::STAGES;
        auto alpha = state.template Ub<float>(alphaBase + alphaSlot * BufferLayout::ALPHA_SLOT_BYTES +
"""
    ]
    lines[580:581] = [
        """\
        auto maximum = state.template Ub<float>(deferred && round != 0U ? MAXIMA + (round - 1U) * 32U :
                              BufferLayout::RUNNING_MAX + state.rowOffset_ * sizeof(float));
"""
    ]
    lines[577:579] = [
        """\
        const bool deferred = state.finishFactors_;
        auto reduceMax = state.template Ub<float>(deferred ? MAXIMA + round * 32U : BufferLayout::REDUCE_MAX);
        auto reduceSum = state.template Ub<float>(deferred ? SUMS + round * 32U : BufferLayout::REDUCE_SUM);
"""
    ]
    lines[485:485] = [
        """\
        if (!full && state.fixedRows_ && (state.columns_ == 416U || state.columns_ == 480U)) {
            ReduceCausalTail<IS_MAX>(dst, scores, scratch);
            return;
        }
"""
    ]
    lines[481:481] = [
        """\
    // The 32-lane tail uses a different reduction tree from full 64-lane tiles.
    // Keep each segment's two reductions and the left-to-right accumulation.
    template <bool IS_MAX>
    __aicore__ inline void ReduceCausalTail(AscendC::LocalTensor<float> dst, AscendC::LocalTensor<float> scores,
                                            AscendC::LocalTensor<float> tmp)
    {
        const uint32_t whole = state.columns_ / 64U;
        state.RowMask(64U);
        for (uint32_t i = 0U; i <= whole; ++i) {
            if (i == whole) {
                state.RowMask(32U);
            }
            if constexpr (IS_MAX) {
                AscendC::BlockReduceMax<float, false>(tmp[i * 64U], scores[i * 64U], 8U,
                                                      uint64_t{0}, 1, 1, state.columns_ / 8U);
            } else {
                AscendC::BlockReduceSum<float, false>(tmp[i * 64U], scores[i * 64U], 8U,
                                                      uint64_t{0}, 1, 1, state.columns_ / 8U);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        state.RowMask(64U);
        if constexpr (IS_MAX) {
            AscendC::BlockReduceMax<float, false>(dst, tmp, 1U, uint64_t{0}, 1, 1, 8);
            AscendC::BlockReduceMax<float, false>(tmp[512U], tmp[64U], whole - 1U, uint64_t{0}, 1, 1, 8);
        } else {
            AscendC::BlockReduceSum<float, false>(dst, tmp, 1U, uint64_t{0}, 1, 1, 8);
            AscendC::BlockReduceSum<float, false>(tmp[512U], tmp[64U], whole - 1U, uint64_t{0}, 1, 1, 8);
        }
        AscendC::SetVectorMask<int8_t>(0, 0x0f0f0f0f0f0f0f0fULL);
        auto last = tmp[512U + 8U * (whole - 1U)];
        if constexpr (IS_MAX) {
            AscendC::BlockReduceMax<float, false>(last, tmp[64U * whole], 1U, uint64_t{0}, 1, 1, 8);
        } else {
            AscendC::BlockReduceSum<float, false>(last, tmp[64U * whole], 1U, uint64_t{0}, 1, 1, 8);
        }
        AscendC::PipeBarrier<PIPE_V>();
        state.RowMask(8U);
        for (uint32_t i = 0U; i < whole; ++i) {
            if constexpr (IS_MAX) {
                AscendC::Max(dst, dst, tmp[512U + 8U * i], 8U);
            } else {
                AscendC::Add(dst, dst, tmp[512U + 8U * i], 8U);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }
        state.FullMask();
    }

"""
    ]
    lines[375:375] = [
        """\
        if (state.fixedRows_) {
            return;
        }
"""
    ]
    lines[363:364] = ["            if (fullPage && !state.fixedRows_)\n"]
    lines[360:360] = [
        """\
            // PV updates never touch the finalized sum. The scalar side can
            // read it as soon as this vector command reaches the queue head.
            if (!state.finishFactors_ && round + 1U == state.normRounds_) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(6U);
            }
"""
    ]
    lines[336:337] = [
        """\
        auto p = state.template Ub<int8_t>(state.fixedRows_ ? FIX_P + round * 4096U :
                                              fullPage && scaleSlot ? K_CACHE_BASE :
"""
    ]
    lines[330:331] = [
        """\
        auto input = state.template Ub<int32_t>(state.fixedRows_ ? FIX_S + round * 16384U :
                                                    state.pageScaleEvents_ && scaleSlot ?
"""
    ]
    lines[323:324] = [
        "        const uint32_t scaleSlot = state.fixedRows_ ? round : round % FullQuantLayout::DOUBLE_BUFFER;\n"
    ]
    lines[170:170] = [
        """\
                if (state.fixedRows_ && part.validTokens == 128U) {
                    AscendC::DataCopy(dst[page * 128U], scales[offset], 128U);
                    continue;
                }
"""
    ]
    lines[163:166] = [
        """\
        const uint32_t slot = state.fixedRows_ ? round : round % FullQuantLayout::DOUBLE_BUFFER;
        const uint32_t base = state.fixedRows_ ? FIX_K : BufferLayout::K_SCALE;
        auto dst = state.template Ub<float>(base + slot * FullQuantLayout::KV_TILE * sizeof(float));
        if (!state.fixedRows_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
        }
"""
    ]


def rescale_output(lines):
    lines[251:251] = [
        """\
            if (state.normRounds_ != 0U) {
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(6U);
                auto sums = state.template Ub<float>(BufferLayout::RUNNING_SUM);
#pragma unroll
                for (uint32_t row = 0U; row < 8U; ++row) {
                    const float sum = sums.GetValue(row);
                    AscendC::Muls(acc[row * 128U], acc[row * 128U], sum > 0.0f ? 1.0f / sum : 0.0f, 128U);
                }
                AscendC::PipeBarrier<PIPE_V>();
                return;
            }
"""
    ]
    lines[124:126] = [
        """\
        // The fourth alpha must outlive Softmax(3), ahead of Update(0).
        const uint32_t alphaBase = state.fixedRows_ ? 168U * 1024U : BufferLayout::ALPHA;
        const uint32_t alphaSlot = state.fixedRows_ ? round : round % FullQuantLayout::STAGES;
        auto alpha = state.template Ub<float>(alphaBase + alphaSlot * BufferLayout::ALPHA_SLOT_BYTES +
"""
    ]
    lines[114:115] = [
        "        if (!state.fixedRows_ && (!singleRowTile || state.rowOffset_ != 0U ||"
        " round >= (compactUb ? 1U : 2U))) {\n"
    ]
    lines[110:111] = [
        """\
        auto input = state.template Ub<int32_t>(state.fixedRows_ ? FIX_O + round * 4096U :
                                                                      BufferLayout::O_INPUT + inputOffset);
"""
    ]
    lines[53:53] = [
        """\
            if (state.fixedRows_) {
                // Last update consumed all Kscale/S/O slots. StoreBatch's MTE3_V
                // already protects all preceding writes from P before next query.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            }
"""
    ]


HEADERS = {
    "c8": [
        (
            "arch22/msa_index_score_a8c8_epilogue_arch22.h",
            quantized_epilogue,
            "784fd7b6672ea19ff60d5ece29646d2699c15ba3ae5d6d377a60ea83a09b7a49",
            "b5436b786b16f0d8207a6b57522341b53957350205bcf41daf0997eaf61d39b2",
        ),
        (
            "arch22/msa_index_score_kernel_arch22.h",
            c8_score_pipeline,
            "5804d8a8a4734e6b3d1b9564bf6275e1f4ab05f42de869217a8941eadab39846",
            "bf872fa523e224dc20beadd2414e30bdc6db3bf146d89ad6d4131865f3b29e44",
        ),
        (
            "arch22/msa_index_score_topk_arch22.h",
            page_topk,
            "99b8842a87acb2ff4019ae2b0ac6665cfe51b5813dbfced62bd79cf8816ddc73",
            "834604830b563d45f64c194153063cd11ebf1c298986d4b0c8467076344d83ca",
        ),
        (
            "arch22/msa_seg_row_max_epilogue_arch22.h",
            c8_row_max,
            "49d0ea7c3d26919d0fde6d24898bff3e70216338716ee88405ac233e849e0b2e",
            "6a5d45538ac45435f28b7e65dab9cbad6b3a6ca64f91884f3a101e40a9bd384f",
        ),
    ],
    "bf16": [
        (
            "arch22/msa_block_mmad_arch22.h",
            bf16_fixpipe,
            "ce4eb6fc6274d26007a1052be9c8944e0d3ec8d2ece9b5f752a02753f9559625",
            "39053415b9a13ed5de0a073ba320d636e565c8ec9a0e69df37e48aac96336c06",
        ),
        (
            "arch22/msa_index_score_kernel_arch22.h",
            bf16_score_pipeline,
            "5804d8a8a4734e6b3d1b9564bf6275e1f4ab05f42de869217a8941eadab39846",
            "565361e774ab861cc663ad1b27b0a6f7558644eee3d93bc671ab3ad0afc567a5",
        ),
        (
            "arch22/msa_index_score_topk_arch22.h",
            page_topk,
            "99b8842a87acb2ff4019ae2b0ac6665cfe51b5813dbfced62bd79cf8816ddc73",
            "834604830b563d45f64c194153063cd11ebf1c298986d4b0c8467076344d83ca",
        ),
        (
            "arch22/msa_seg_row_max_epilogue_arch22.h",
            bf16_row_max,
            "49d0ea7c3d26919d0fde6d24898bff3e70216338716ee88405ac233e849e0b2e",
            "1d78e40c10eb06c07f18ce868afdf34448c18895be0489994eee83f1f070fb4a",
        ),
    ],
    "gbsa": [
        (
            "arch22/gbsa_full_quant_utils.hpp",
            page_tile,
            "fb6109923894097b4c942adc94542b2983b99320277496b5ecf1e219982d0f3f",
            "eb9a29d643243343b9307838ab332604ba9f621da21e63c14510ad29f6111c82",
        ),
        (
            "arch22/generic_block_sparse_attention_kernel_arch22_full_quant.h",
            attention_pipeline,
            "8efd8b1f31e010b6a0691437a0eefb18c69721effbdfd86b40c6dbce8974d6b4",
            "59ee47b39734cb8bfb2a01ef98a77bdb80070a92f426b37b218e8f0f9b40d6ca",
        ),
        (
            "attn_infra/epilogue/block/block_epilogue_full_quant.hpp",
            epilogue,
            "7af77138d35c144a9be270c9dcaae0185db6024659a2d8b577e8934b9f66ff15",
            "6cebcf9f4d909860a3688479f622865ab641fb78c63e0fbb74c123ab110bfa19",
        ),
        (
            "attn_infra/epilogue/block/block_epilogue_online_softmax_full_quant.hpp",
            online_softmax,
            "90a2675138da05191a9ad4aa6a6b361748f011e7302c46d5f36e908a0ac0e0b2",
            "171478884113b2f720bca3a012359ccbf371633591842983dfe6ebe105845832",
        ),
        (
            "attn_infra/epilogue/block/block_epilogue_rescale_o_full_quant.hpp",
            rescale_output,
            "007aec011d0b1c129994f7a39f4dea9ca36619c623ce59a1a85e13a06d1c48f3",
            "9a7a72814723c4df77a51ffa667a2073fe27b08e5c5e76245536eaa26572f447",
        ),
    ],
}


def specialize(root, mode):
    for relative, edit, original, expected in HEADERS[mode]:
        path = root / relative
        data = path.read_bytes()
        if sha256(data).hexdigest() != original:
            raise ValueError(f"{relative} differs from CANN 9.3.0.P253")
        lines = data.decode().splitlines(keepends=True)
        edit(lines)
        output = "".join(lines).encode()
        if sha256(output).hexdigest() != expected:
            raise ValueError(f"{mode} generated an unexpected {relative}")
        path.write_bytes(output)


def prepare(ops, output):
    msa = ops / "msa_index_score/op_kernel"
    gbsa = ops / "generic_block_sparse_attention/op_kernel"
    mega = ops / "mega_moe/op_kernel/arch22"
    inputs = {mega / name: digest for name, digest in zip(megamoe.FILES, megamoe.P253)}
    for mode, headers in HEADERS.items():
        root = gbsa if mode == "gbsa" else msa
        inputs.update({root / name: digest for name, _, digest, _ in headers})
    for path, digest in inputs.items():
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(77)
    if output is None:
        return

    for dtype in ("c8", "bf16"):
        shutil.copytree(msa, output / dtype, dirs_exist_ok=True)
        shutil.copyfile(Path(__file__).parent / "msa/page16.inc", output / dtype / "arch22/page16.inc")
        specialize(output / dtype, dtype)
    shutil.copytree(gbsa, output / "gbsa/op_kernel", dirs_exist_ok=True)
    tiling = output / "gbsa/kernel_tiling"
    tiling.mkdir(exist_ok=True)
    (tiling / "kernel_tiling.h").write_text("#pragma once\n")
    specialize(output / "gbsa/op_kernel", "gbsa")
    megamoe.specialize(mega, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ops", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    prepare(args.ops, args.output)
