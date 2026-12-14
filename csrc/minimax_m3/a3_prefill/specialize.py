# SPDX-License-Identifier: Apache-2.0
"""Specialize private copies of the installed MSA, GBSA and MegaMoE headers."""

import argparse
import shutil
from pathlib import Path

from megamoe import specialize as megamoe


class Header:
    """Locate edits in the original C++ statements, independent of SDK line numbers."""

    def __init__(self, path):
        self.path = path
        self.lines = path.read_text().splitlines(keepends=True)
        self.code = []
        for i, line in enumerate(self.lines):
            statement = "".join(line.partition("//")[0].split())
            if statement:
                self.code.append((i, statement))
        self.edits = []

    def locate(self, anchor):
        # Additional lines disambiguate repeated statements, e.g. cross-core waits.
        parts = anchor if isinstance(anchor, tuple) else (anchor,)
        keys = ["".join(part.split()) for part in parts]
        matches = [
            (self.code[i][0], self.code[i + len(keys) - 1][0])
            for i in range(len(self.code) - len(keys) + 1)
            if all(self.code[i + j][1].startswith(key) for j, key in enumerate(keys))
        ]
        if len(matches) != 1:
            raise ValueError(f"{self.path.name}: expected one match for {anchor!r}, found {len(matches)}")
        return matches[0]

    def before(self, anchor, text):
        i, _ = self.locate(anchor)
        self.edits.append((i, i, text))

    def after(self, anchor, text):
        _, i = self.locate(anchor)
        self.edits.append((i + 1, i + 1, text))

    def replace(self, anchor, text, *, through=None):
        i, _ = self.locate(anchor)
        j = self.locate(through)[0] if through else i
        self.edits.append((i, j + 1, text))

    def remove_after(self, context, statement):
        _, i = self.locate((context, statement))
        self.edits.append((i, i + 1, ""))

    def between(self, left, right, text, *, wrap=False):
        _, i = self.locate(left)
        j, _ = self.locate(right)
        if wrap:
            text += "".join("    " + line for line in self.lines[i + 1 : j]) + "        }\n"
        self.edits.append((i + 1, j, text))

    def write(self):
        end = len(self.lines)
        for i, j, text in sorted(self.edits, reverse=True):
            if not i <= j <= end:
                raise ValueError(f"Overlapping or reversed edits in {self.path.name}")
            self.lines[i:j] = [text]
            end = i
        self.path.write_text("".join(self.lines))


def quantized_epilogue(header):
    header.before("while (done < rows)", "    PrefetchNativeScales(task, blkBase);\n")
    header.before(
        "ApplyQueryScaleBeforeReduce(rowOff, rows, columns, columns)",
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
""",
    )


def c8_score_pipeline(header):
    header.after(
        (
            "epilogue.ProcessSTile(gWorkspace_[sBase], task, st * MSA_BLOCKS_PER_STILE, useUnifiedConsumer)",
            "++tileSeq;",
        ),
        """\
                    if (tileSeq % 4U == 0U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY_REVERSE);
                    }
""",
    )
    header.replace(
        ("Catlass::Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE3>", "const uint32_t stPref"),
        "                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY);\n",
    )
    header.replace(
        "if constexpr (NATIVE_A8C8 && ENABLE_PAIRED_NATIVE)",
        "        if constexpr (NATIVE_A8C8 && (ENABLE_PAIRED_NATIVE || WIDE_FIXED_SCORE)) {\n",
    )
    header.after(
        ("Catlass::Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>", "++tileSeq;", "}"),
        """\
        }
        // Drain all reverse events, including at the end of short schedules.
        const uint32_t used = tileSeq > MSA_WORKSPACE_STAGES ?
            (tileSeq - MSA_WORKSPACE_STAGES + 4U - 1U) / 4U : 0U;
        for (uint32_t i = used; i < tileSeq / 4U; ++i) {
            AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
""",
    )
    header.replace(
        "Catlass::Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>",
        "                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(MSA_FLAG_S_READY);\n",
    )
    header.before(
        "const bool needKScratch = StileNeedsKScratch(task, st *",
        """\
                static_assert(MSA_WORKSPACE_STAGES == 8U);
                // A new group can reuse the eight-slot ring only when both
                // vectors have completed all its previous MTE2 reads.
                if (tileSeq >= MSA_WORKSPACE_STAGES && tileSeq % 4U == 0U) {
                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
                }
""",
    )
    header.remove_after(
        "BlockMmad blockMmad(resource);", "Catlass::Arch::CrossCoreFlagWithReverse<REVERSE_DEPTH> flagSReady"
    )
    header.before(
        ("Catlass::Arch::Resource<ArchTag> resource;", "BlockMmad blockMmad(resource);"),
        '        static_assert(IS_QUANT_V && NATIVE_A8C8 && WIDE_FIXED_SCORE, "key 33 probe only");\n',
    )


def page_topk(header):
    header.before("bool rowMetaReady_", "    uint32_t requestCursor_ = 0;\n")
    header.after(
        ("if (static_cast<int32_t>(token) < qStart", "continue;"),
        """\
            }
            if constexpr (NATIVE_A8C8) {
                requestCursor_ = b;
""",
    )
    header.replace(
        "for (uint32_t b = 0; b < tiling->batch;",
        "        for (uint32_t b = NATIVE_A8C8 ? requestCursor_ : 0U; b < tiling->batch; ++b) {\n",
    )
    header.replace(
        "int32_t& kvLen, int32_t& tOff) const",
        "                                       int32_t& kvLen, int32_t& tOff)\n",
    )
    header.before(
        "__aicore__ inline bool Better(",
        """\
#include "page16.inc"

""",
    )
    header.after(
        ("for (uint32_t row = vid;", "const uint32_t head = row /", "const uint32_t token = row -"),
        """\
            if constexpr (NATIVE_A8C8) {
                // Each AIV advances by aivNum tokens. Reset on the first row of a new head.
                if (token < aivNum) {
                    requestCursor_ = 0;
                }
            }
""",
    )
    header.before(
        "BuildRowMeta(tiling, qlen, klen)",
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
""",
    )


def c8_row_max(header):
    header.replace("PrefetchNativeScales(task, blkBase);", "                static_assert(WIDE_FIXED_SCORE);\n")
    header.replace(
        "static constexpr uint32_t UB_OFF_DEQ =",
        "    static constexpr uint32_t UB_OFF_DEQ = UB_OFF_ROWMAX + UB_SIZE_ROWMAX + (WIDE_FIXED_SCORE ? 128U : 0U);\n",
    )
    header.replace(
        "static constexpr uint32_t UB_OFF_T64 =",
        """\
    // Skew the native FP32 key scales by 256 B relative to S.
    // The next aligned stage absorbs the padding; the total UB size is unchanged.
    static constexpr uint32_t UB_OFF_T64 = UB_OFF_S + UB_SIZE_S + (WIDE_FIXED_SCORE ? 128U : 0U);
""",
    )


def bf16_fixpipe(header):
    header.replace(
        "static_assert(std::is_same_v<ElementA, int8_t> &&",
        """\
        static_assert(std::is_same_v<ElementA, bfloat16_t> && std::is_same_v<ElementB, bfloat16_t> &&
                      std::is_same_v<ElementC, half> && std::is_same_v<ElementAccumulator, float> && !FIXED_SCALE_,
                      "only BF16 K/Q, FP32 L0C, F322F16 Fixpipe");
""",
        through='"paired Fixpipe writes raw INT32"',
    )


def bf16_score_pipeline(header):
    header.replace(
        "if constexpr ((NATIVE_A8C8 && ENABLE_PAIRED_NATIVE) || WIDE_FIXED_SCORE",
        "                if constexpr (!IS_QUANT_V || (NATIVE_A8C8"
        " && ENABLE_PAIRED_NATIVE) || WIDE_FIXED_SCORE || Epilogue::WIDE_GROUP_SCORE) {\n",
    )
    header.after(
        ("epilogue.ProcessSTile(gWorkspace_[sBase], task, st * MSA_BLOCKS_PER_STILE);", "++tileSeq;"),
        """\
                    if (tileSeq % 4U == 0U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(MSA_FLAG_S_READY_REVERSE);
                    }
""",
    )
    header.replace(
        ("Catlass::Arch::CrossCoreWaitFlagWithReverse<0x2, PIPE_MTE3>", "const uint64_t sBase"),
        "                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY);\n",
    )
    header.replace(
        "if constexpr (NATIVE_A8C8 && ENABLE_PAIRED_NATIVE)",
        "        if constexpr (!IS_QUANT_V || (NATIVE_A8C8 && ENABLE_PAIRED_NATIVE)) {\n",
    )
    header.after(
        ("Catlass::Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>", "++tileSeq;", "}"),
        """\
        }
        const uint32_t used = tileSeq > 8U ? (tileSeq - 8U + 3U) / 4U : 0U;
        for (uint32_t i = used; i < tileSeq / 4U; ++i) {
            AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
""",
    )
    header.replace(
        "Catlass::Arch::CrossCoreSetFlagWithReverse<0x2, PIPE_FIX>",
        "                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(MSA_FLAG_S_READY);\n",
    )
    header.before(
        "const bool needKScratch = StileNeedsKScratch(task, st *",
        """\
                static_assert(!IS_QUANT_V && MSA_WORKSPACE_STAGES == 8U);
                if (tileSeq >= 8U && tileSeq % 4U == 0U) {
                    AscendC::CrossCoreWaitFlag(MSA_FLAG_S_READY_REVERSE);
                }
""",
    )


def bf16_row_max(header):
    header.replace(
        ("if constexpr ((FIXED_SCALE && PREFILL_OPT)", "if (TryStoreScoreByHead(ubStage_"),
        "        if constexpr (!IS_QUANT || (FIXED_SCALE && PREFILL_OPT) || WIDE_FIXED_SCORE || WIDE_GROUP_SCORE) {\n",
    )
    header.replace(
        ("if constexpr ((FIXED_SCALE && PREFILL_OPT)", "constexpr uint32_t floatsPerBlock"),
        "        if constexpr (!IS_QUANT || (FIXED_SCALE && PREFILL_OPT) || WIDE_FIXED_SCORE || WIDE_GROUP_SCORE) {\n",
    )
    header.replace(
        ("if constexpr ((FIXED_SCALE && PREFILL_OPT)", "const uint32_t tailBegin"),
        "        if constexpr (!IS_QUANT || (FIXED_SCALE && PREFILL_OPT) || WIDE_FIXED_SCORE || WIDE_GROUP_SCORE) {\n",
    )
    header.replace(
        "uint32_t firstWindow = FIXED_SCALE",
        "            uint32_t firstWindow = (FIXED_SCALE || !IS_QUANT)"
        " ? task.sBlkBegin / MSA_STAGE_BLOCKS * MSA_STAGE_BLOCKS : 0U;\n",
    )
    header.replace(
        ("stageOn_ = (mSub_ > 0U)", "}"),
        "            stageOn_ = (mSub_ > 0U) && (mSub_ <= MSA_STAGE_ROWS)"
        " && (!IS_QUANT || strideOutToken_ <= MSA_STAGE_BLOCKS);\n",
    )


def page_tile(header):
    header.before("uint32_t residualBlockId_", "    bool fixedRows_;\n")
    header.before(
        ("for (auto& part : tile.pages)", "if (nextBlockListIndex >= selectedBlockEndPos)"),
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
""",
    )
    header.replace(
        "headStride_(headStride ==",
        "          headStride_(headStride == 0U ? headDim : headStride), fixedRows_(fixedRows)\n",
    )
    header.replace(
        "uint64_t headStride = 0, bool includeResidual",
        "                                   uint64_t headStride ="
        " 0, bool includeResidual = true, bool fixedRows = false)\n",
    )


def attention_pipeline(header):
    """Pipeline four fixed-row rounds using four GM slots and three L1 slots.

    The last probability tile reuses L1 slot zero after the first PV read.
    Keep the SDK's normal schedule for other shapes and workspace layouts.
    """
    header.replace(
        "AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_READY)",
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_LAST);
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(PV_READY);
                    }
""",
    )
    header.replace(
        "AscendC::CrossCoreWaitFlag(P_READY)",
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
""",
        through="pv.Pv(value_, gOTmp[stage",
    )
    header.replace(
        "AscendC::CrossCoreWaitFlag(PV_READY)",
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreWaitFlag(PV_LAST);
                    } else {
                        AscendC::CrossCoreWaitFlag(PV_READY);
                    }
""",
    )
    header.replace(
        "const uint32_t stage = round %",
        "                    const uint32_t stage = fourSlots ? round : round % FullQuantLayout::STAGES;\n",
    )
    header.replace(
        "AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY)",
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_LAST);
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(QK_READY);
                    }
""",
    )
    header.replace(
        "AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_READY)",
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_LAST);
                        softmax.FinishFactors();
                    } else {
                        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(P_READY);
                    }
""",
    )
    header.replace(
        "AscendC::CrossCoreWaitFlag(QK_READY)",
        """\
                    if (stage == 3U) {
                        AscendC::CrossCoreWaitFlag(QK_LAST);
                    } else {
                        AscendC::CrossCoreWaitFlag(QK_READY);
                    }
""",
    )
    header.replace(
        "const uint32_t stage = step %",
        "                    const uint32_t stage = fourSlots ? step : step % FullQuantLayout::STAGES;\n",
    )
    header.between(
        "uint32_t selectionCursor = 0;",
        "for (uint32_t step = 0; step < rounds + lead;",
        """\
            const uint32_t lookahead = fourSlots ? 3U : FullQuantLayout::PRE_LAUNCH;
            const uint32_t lead = rounds < lookahead ? rounds : lookahead;
""",
    )
    header.replace("CubePlan kvPlans[", "            CubePlan kvPlans[fullPage ? 4U : FullQuantLayout::STAGES];\n")
    header.replace("Tile tiles[", "            Tile tiles[fullPage ? 4U : FullQuantLayout::STAGES];\n")
    header.replace(
        "tiling.embeddingSize, scaleHeadStride, head);",
        "                        tiling.embeddingSize, scaleHeadStride, head, rounds, fourSlots && !outputLse);\n",
    )
    header.replace(
        "auto gS = scores_[",
        """\
            auto gS = scores_[static_cast<uint64_t>(core) * gmSlots * sBytes / sizeof(int32_t)];
            auto gP = probability_[(fourSlots ? 1048576U : 0U) + static_cast<uint64_t>(core) * gmSlots * pBytes];
            auto gOTmp = temporary_[static_cast<uint64_t>(core) * gmSlots * oBytes / sizeof(int32_t)];
""",
        through="auto gOTmp = temporary_[",
    )
    header.replace("includeResidualBlock);", "                includeResidualBlock, fixedRows);\n")
    header.replace("vector.InitPageBufferEvents();", "            vector.InitPageBufferEvents(fixedRows);\n")
    header.before(
        "uint32_t core = AscendC::GetBlockIdx();",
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
""",
    )
    header.after(
        "static constexpr uint16_t TASK_DONE =",
        """\
    // Keep no more than three credits pending on any cross-core event.
    static constexpr uint16_t QK_LAST = 5;
    static constexpr uint16_t P_LAST = 6;
    static constexpr uint16_t PV_LAST = 7;
""",
    )


def epilogue(header):
    header.before(
        "bool pageScaleEvents_",
        """\
    uint32_t normRounds_ = 0U;
    bool finishFactors_ = false;
    bool fixedRows_ = false;
""",
    )
    header.replace(
        ("if (totalRows_ != 0U)", "AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0U)"),
        "            if (!fixedRows_ && totalRows_ != 0U) {\n",
    )
    header.before(
        "AscendC::Duplicate(Ub<float>(BufferLayout::O_ACC)",
        """\
        // The first nonempty round writes every lane of acc, sum and maximum.
        if (fixedRows_ && rounds != 0U) {
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
""",
    )
    header.replace(
        ("if constexpr (fullPage)", "AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0U)"),
        """\
        if (fixedRows_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
        } else if constexpr (fullPage) {
""",
    )
    header.before(
        "qScaleReady_ = false;",
        """\
        normRounds_ = fixedRows_ ? rounds : 0U;
        finishFactors_ = allBeforePv && normRounds_ == 4U;
""",
    )
    header.replace(
        "uint32_t scaleHeadStride = 1U, uint32_t head =",
        """\
                                uint32_t scaleHeadStride = 1U, uint32_t head = UINT32_MAX, uint32_t rounds = 0U,
                                bool allBeforePv = false)
""",
    )
    header.before(
        "pageScaleEvents_ = false;",
        """\
        if (fixedRows_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0U);
            return;
        }
""",
    )
    header.before(
        "pageScaleEvents_ = true;",
        """\
        fixedRows_ = fixedRows;
        if (fixedRows_) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            return;
        }
""",
    )
    header.replace(
        "__aicore__ inline void InitPageBufferEvents(",
        """\
    // Non-overlapping 4-round slots for a single query, above the compact UB scratch.
    static constexpr uint32_t FIX_K = 64U * 1024U;
    static constexpr uint32_t FIX_S = FIX_K + 4U * 512U * 4U;
    static constexpr uint32_t FIX_P = FIX_S + 4U * 8U * 512U * 4U;
    static constexpr uint32_t FIX_O = FIX_P + 4U * 8U * 512U;
    static_assert(FIX_O + 4U * 8U * 128U * 4U <= 192U * 1024U);

    __aicore__ inline void InitPageBufferEvents(bool fixedRows = false)
""",
    )


def online_softmax(header):
    """Defer row corrections across four rounds without reassociating FP32 sums.

    Preserve the causal tail reduction order and the original fallback blocks.
    Each scale and correction must stay live until the corresponding PV update.
    """
    header.before(
        ("}", "__aicore__ inline void Quantize("),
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
""",
    )
    header.after(
        "ReduceRows<false, full>(reduceSum, scores);",
        """\
        if (deferred) {
            return;
        }
""",
    )
    header.between(
        (
            "AscendC::Max<float, false>(reduceMax, maximum, reduceMax",
            "AscendC::BinaryRepeatParams",
            "AscendC::PipeBarrier<PIPE_V>();",
            "}",
        ),
        ("AscendC::PipeBarrier<PIPE_V>();", "state.FullMask();", "for (uint32_t column = 0;"),
        """\
        if (deferred) {
            state.FullMask();
            AscendC::Brcb(broadcast.template ReinterpretCast<uint32_t>(),
                          reduceMax.template ReinterpretCast<uint32_t>(), 1U, AscendC::BrcbRepeatParams(1, 8));
        } else {
""",
        wrap=True,
    )
    header.between(
        (
            "scores[column], scores[column], broadcastQ,",
            "AscendC::BinaryRepeatParams",
            "(full ? FullQuantLayout::KV_TILE",
            "}",
            "AscendC::PipeBarrier<PIPE_V>();",
        ),
        "ReduceRows<true, full>(reduceMax, scores);",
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
        wrap=True,
    )
    header.replace(
        ("state.template Ub<float>(BufferLayout::K_SCALE +", "slot * FullQuantLayout::KV_TILE"),
        "                state.template Ub<float>((state.fixedRows_ ? FIX_K : BufferLayout::K_SCALE) +\n",
    )
    header.replace(
        "AscendC::Duplicate(packedAlpha, 0.0f, BATCH_ROWS * 2U)",
        """\
        if (!state.fixedRows_) {
            AscendC::Duplicate(packedAlpha, 0.0f, BATCH_ROWS * 2U);
            AscendC::Duplicate(reduceMax, 0.0f, BATCH_ROWS);
            AscendC::PipeBarrier<PIPE_V>();
        }
""",
        through=("AscendC::PipeBarrier<PIPE_V>();", "auto broadcastQ ="),
    )
    header.replace(
        "auto alpha = state.template Ub<float>(BufferLayout::ALPHA +",
        """\
        // The fourth alpha must outlive Softmax(3), ahead of Update(0).
        const uint32_t alphaBase = state.fixedRows_ ? 168U * 1024U : BufferLayout::ALPHA;
        const uint32_t alphaSlot = state.fixedRows_ ? round : round % FullQuantLayout::STAGES;
        auto alpha = state.template Ub<float>(alphaBase + alphaSlot * BufferLayout::ALPHA_SLOT_BYTES +
""",
        through="(round % FullQuantLayout::STAGES) * BufferLayout::ALPHA_SLOT_BYTES +",
    )
    header.replace(
        "auto maximum = state.template Ub<float>(BufferLayout::RUNNING_MAX",
        """\
        auto maximum = state.template Ub<float>(deferred && round != 0U ? MAXIMA + (round - 1U) * 32U :
                              BufferLayout::RUNNING_MAX + state.rowOffset_ * sizeof(float));
""",
    )
    header.replace(
        "auto reduceMax = state.template Ub<float>(BufferLayout::REDUCE_MAX",
        """\
        const bool deferred = state.finishFactors_;
        auto reduceMax = state.template Ub<float>(deferred ? MAXIMA + round * 32U : BufferLayout::REDUCE_MAX);
        auto reduceSum = state.template Ub<float>(deferred ? SUMS + round * 32U : BufferLayout::REDUCE_SUM);
""",
        through="auto reduceSum = state.template Ub<float>(BufferLayout::REDUCE_SUM",
    )
    header.before(
        "if (((full ? FullQuantLayout::KV_TILE : state.columns_) % 64U)",
        """\
        if (!full && state.fixedRows_ && (state.columns_ == 416U || state.columns_ == 480U)) {
            ReduceCausalTail<IS_MAX>(dst, scores, scratch);
            return;
        }
""",
    )
    header.before(
        "template <bool IS_MAX, bool full>",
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

""",
    )
    header.after(
        ("AscendC::DataCopy(probability[", "state.rows_ * state.columns_);"),
        """\
        if (state.fixedRows_) {
            return;
        }
""",
    )
    header.replace(
        ("if constexpr (fullPage)", "AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scaleSlot)"),
        "            if (fullPage && !state.fixedRows_)\n",
    )
    header.before(
        ("if constexpr (!singleRowTile)", "AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(slot)"),
        """\
            // PV updates never touch the finalized sum. The scalar side can
            // read it as soon as this vector command reaches the queue head.
            if (!state.finishFactors_ && round + 1U == state.normRounds_) {
                AscendC::SetFlag<AscendC::HardEvent::V_S>(6U);
            }
""",
    )
    header.replace(
        "auto p = state.template Ub<int8_t>(fullPage && scaleSlot",
        """\
        auto p = state.template Ub<int8_t>(state.fixedRows_ ? FIX_P + round * 4096U :
                                              fullPage && scaleSlot ? K_CACHE_BASE :
""",
    )
    header.replace(
        "auto input = state.template Ub<int32_t>(state.pageScaleEvents_",
        """\
        auto input = state.template Ub<int32_t>(state.fixedRows_ ? FIX_S + round * 16384U :
                                                    state.pageScaleEvents_ && scaleSlot ?
""",
    )
    header.replace(
        "const uint32_t scaleSlot = round %",
        "        const uint32_t scaleSlot = state.fixedRows_ ? round : round % FullQuantLayout::DOUBLE_BUFFER;\n",
    )
    header.before(
        "CopyScaleSpan(dst[page * FullQuantLayout::PAGE_TOKENS]",
        """\
                if (state.fixedRows_ && part.validTokens == 128U) {
                    AscendC::DataCopy(dst[page * 128U], scales[offset], 128U);
                    continue;
                }
""",
    )
    header.replace(
        (
            "auto dst = state.template Ub<float>(BufferLayout::K_SCALE",
            "FullQuantLayout::KV_TILE * sizeof(float));",
            "AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>",
        ),
        """\
        const uint32_t slot = state.fixedRows_ ? round : round % FullQuantLayout::DOUBLE_BUFFER;
        const uint32_t base = state.fixedRows_ ? FIX_K : BufferLayout::K_SCALE;
        auto dst = state.template Ub<float>(base + slot * FullQuantLayout::KV_TILE * sizeof(float));
        if (!state.fixedRows_) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(slot);
        }
""",
        through="AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(round %",
    )


def rescale_output(header):
    header.before(
        ("state.template Sync<AscendC::HardEvent::V_S>();", "for (uint32_t row = 0U;", "const float sum ="),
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
""",
    )
    header.replace(
        "auto alpha = state.template Ub<float>(BufferLayout::ALPHA +",
        """\
        // The fourth alpha must outlive Softmax(3), ahead of Update(0).
        const uint32_t alphaBase = state.fixedRows_ ? 168U * 1024U : BufferLayout::ALPHA;
        const uint32_t alphaSlot = state.fixedRows_ ? round : round % FullQuantLayout::STAGES;
        auto alpha = state.template Ub<float>(alphaBase + alphaSlot * BufferLayout::ALPHA_SLOT_BYTES +
""",
        through="(round % FullQuantLayout::STAGES) * BufferLayout::ALPHA_SLOT_BYTES +",
    )
    header.replace(
        "if (!singleRowTile || state.rowOffset_",
        "        if (!state.fixedRows_ && (!singleRowTile || state.rowOffset_"
        " != 0U || round >= (compactUb ? 1U : 2U))) {\n",
    )
    header.replace(
        "auto input = state.template Ub<int32_t>(BufferLayout::O_INPUT",
        """\
        auto input = state.template Ub<int32_t>(state.fixedRows_ ? FIX_O + round * 4096U :
                                                                      BufferLayout::O_INPUT + inputOffset);
""",
    )
    header.before(
        ("StoreBatch(output, headStride);", "return;"),
        """\
            if (state.fixedRows_) {
                // Last update consumed all Kscale/S/O slots. StoreBatch's MTE3_V
                // already protects all preceding writes from P before next query.
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0U);
            }
""",
    )


HEADERS = {
    "c8": [
        ("arch22/msa_index_score_a8c8_epilogue_arch22.h", quantized_epilogue),
        ("arch22/msa_index_score_kernel_arch22.h", c8_score_pipeline),
        ("arch22/msa_index_score_topk_arch22.h", page_topk),
        ("arch22/msa_seg_row_max_epilogue_arch22.h", c8_row_max),
    ],
    "bf16": [
        ("arch22/msa_block_mmad_arch22.h", bf16_fixpipe),
        ("arch22/msa_index_score_kernel_arch22.h", bf16_score_pipeline),
        ("arch22/msa_index_score_topk_arch22.h", page_topk),
        ("arch22/msa_seg_row_max_epilogue_arch22.h", bf16_row_max),
    ],
    "gbsa": [
        ("arch22/gbsa_full_quant_utils.hpp", page_tile),
        ("arch22/generic_block_sparse_attention_kernel_arch22_full_quant.h", attention_pipeline),
        ("attn_infra/epilogue/block/block_epilogue_full_quant.hpp", epilogue),
        ("attn_infra/epilogue/block/block_epilogue_online_softmax_full_quant.hpp", online_softmax),
        ("attn_infra/epilogue/block/block_epilogue_rescale_o_full_quant.hpp", rescale_output),
    ],
}


def specialize(root, mode):
    for relative, edit in HEADERS[mode]:
        header = Header(root / relative)
        edit(header)
        header.write()


def prepare(ops, output):
    msa = ops / "msa_index_score/op_kernel"
    gbsa = ops / "generic_block_sparse_attention/op_kernel"
    mega = ops / "mega_moe/op_kernel/arch22"
    for dtype in ("c8", "bf16"):
        shutil.copytree(msa, output / dtype)
        shutil.copyfile(Path(__file__).parent / "msa/page16.inc", output / dtype / "arch22/page16.inc")
        specialize(output / dtype, dtype)
    shutil.copytree(gbsa, output / "gbsa/op_kernel")
    tiling = output / "gbsa/kernel_tiling"
    tiling.mkdir()
    (tiling / "kernel_tiling.h").write_text("#pragma once\n")
    specialize(output / "gbsa/op_kernel", "gbsa")
    megamoe.specialize(mega, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ops", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.ops, args.output)
