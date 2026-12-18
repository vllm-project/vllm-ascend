// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// Pure-AscendC AI_VECTOR_CORE Decode Metadata Collapse (Ascend 910C)
//
// Replaces the eager micro-kernel chains and Triton metadata launches in draft_to_target &
// target_to_draft with 100% lossless bit-exact pure-AIV AscendC kernels (ZERO Triton, ZERO SyncAll,
// ZERO DCache coherency hazards — all GM reads/writes go through MTE2/MTE3 DataCopyPad + UB staging):
//
//   opMode 0: OP_KEYPOOL_META       — build_keypool_metadata
//   opMode 1: OP_KEYPOOL_TAIL       — build_tail_inputs (speculative & non-speculative)
//   opMode 3: OP_GDN_SPEC_META      — 1..4 Mamba/GDN groups spec-decode metadata in 1 launch (3x -> 1)
//   opMode 4: OP_SLOT_MAPPING_GROUPS — multi-group fused slot_mapping (replaces Triton compute_slot_mapping)
//   opMode 5: OP_PREPARE_INPUTS_FUSED — fused async spec update + deferred Mamba align +
//                                       positions + seq_lens + multi-group slot_mapping in 1 launch!
//
// Compiled with ASCENDC_DUMP=0 + --cce-auto-sync=off + 100% explicit hardware pipe synchronization.

#if defined(ASCENDC_DEBUG)
#error "direct_meta_aiv_a3 must be built in Release mode without ASCENDC_DEBUG"
#endif

#include "kernel_operator.h"
#include "direct_meta_slot_mapping_args.h"

using namespace AscendC;

namespace {

constexpr int32_t kOpKeypoolMeta = 0;
constexpr int32_t kOpKeypoolTail = 1;
constexpr int32_t kOpGdnSpecMeta = 3;
constexpr int32_t kOpSlotMappingGroups = 4;
constexpr int32_t kOpPrepareInputsFused = 5;

constexpr int32_t kMaxReqs = 64;
constexpr int32_t kMaxTokens = 512;
constexpr int32_t kMaxPrevCap = 512;
constexpr int32_t kMaxGdnGroups = 4;
constexpr int32_t kMaxStateWidth = 16;
constexpr int32_t kMaxPool = 16;
constexpr int32_t kMaxTailWidth = 32;
constexpr int32_t kTableTileInts = 4096;  // 16 KiB UB tile for block_table / slot_mapping padding

template <HardEvent ev>
__aicore__ inline void sync_ev(event_t id)
{
    SetFlag<ev>(id);
    WaitFlag<ev>(id);
}

__aicore__ inline int64_t floor_div_i64(int64_t a, int64_t b)
{
    const int64_t q = a / b;
    const int64_t r = a % b;
    return (r < 0) ? (q - 1) : q;
}

__aicore__ inline int64_t floor_mod_i64(int64_t a, int64_t b)
{
    const int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

__aicore__ inline void copy_gm_to_ub_bytes(
    const LocalTensor<uint8_t>& ubDst,
    GM_ADDR gmSrc,
    uint64_t gmByteOffset,
    uint32_t byteLen)
{
    if (byteLen == 0U) {
        return;
    }
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gmSrc) + gmByteOffset);
    DataCopyExtParams ext{1, byteLen, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    DataCopyPad(ubDst, gm, ext, pad);
}

__aicore__ inline void copy_ub_to_gm_bytes(
    GM_ADDR gmDst,
    uint64_t gmByteOffset,
    const LocalTensor<uint8_t>& ubSrc,
    uint32_t byteLen)
{
    if (byteLen == 0U) {
        return;
    }
    GlobalTensor<uint8_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(gmDst) + gmByteOffset);
    DataCopyExtParams ext{1, byteLen, 0, 0, 0};
    DataCopyPad(gm, ubSrc, ext);
}

__aicore__ inline int32_t load_scalar_i32(
    const LocalTensor<uint8_t>& scratch32,
    GM_ADDR gmBase,
    int64_t elemIdx)
{
    copy_gm_to_ub_bytes(scratch32, gmBase, static_cast<uint64_t>(elemIdx) * sizeof(int32_t), sizeof(int32_t));
    sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));
    const int32_t val = scratch32.ReinterpretCast<int32_t>().GetValue(0);
    sync_ev<HardEvent::S_MTE2>(static_cast<event_t>(0));
    return val;
}

__aicore__ inline int64_t load_elem_i32_or_i64(
    const LocalTensor<uint8_t>& ubBytes,
    int32_t idx,
    bool isI64)
{
    if (isI64) {
        return ubBytes.ReinterpretCast<int64_t>().GetValue(idx);
    }
    return static_cast<int64_t>(ubBytes.ReinterpretCast<int32_t>().GetValue(idx));
}

// Helper: compute slot_mapping for ONE KV-cache group `g` into smPtr[0..maxTokens-1] using UB pos[] & qsl[]
__aicore__ inline void compute_slot_mapping_one_group(
    const LocalTensor<uint8_t>& scratch32,
    const LocalTensor<uint8_t>& tileUbBytes,
    const LocalTensor<int32_t>& qslUb,
    const LocalTensor<int64_t>& posUb,
    int32_t numReqs,
    int32_t numTokens,
    int32_t maxTokens,
    int32_t padId,
    GM_ADDR btPtr,
    GM_ADDR smPtr,
    int64_t btStride,
    int64_t btCols,
    int32_t blockSize,
    bool isCircular)
{
    LocalTensor<int32_t> smOut = tileUbBytes.ReinterpretCast<int32_t>();
    if (numTokens > 0) {
        // Initialize active range to padId in case query_start_loc doesn't cover a token
        for (int32_t t = 0; t < numTokens; ++t) {
            smOut.SetValue(t, padId);
        }
        for (int32_t r = 0; r < numReqs; ++r) {
            int32_t sIdx = qslUb.GetValue(r);
            int32_t eIdx = qslUb.GetValue(r + 1);
            if (sIdx < 0) sIdx = 0;
            if (eIdx > numTokens) eIdx = numTokens;
            if (sIdx >= eIdx) continue;

            int64_t cachedBlkIdx = -1;
            int32_t cachedBlkNum = 0;
            for (int32_t t = sIdx; t < eIdx; ++t) {
                const int64_t pos = posUb.GetValue(t);
                if (isCircular) {
                    if (pos < 0) {
                        smOut.SetValue(t, padId);
                    } else {
                        if (cachedBlkIdx != 0) {
                            cachedBlkIdx = 0;
                            cachedBlkNum = load_scalar_i32(scratch32, btPtr, static_cast<int64_t>(r) * btStride);
                        }
                        const int64_t sOff = floor_mod_i64(pos, blockSize);
                        smOut.SetValue(t, static_cast<int32_t>(static_cast<int64_t>(cachedBlkNum) * blockSize + sOff));
                    }
                } else {
                    const int64_t bIdx = floor_div_i64(pos, blockSize);
                    const int64_t sOff = floor_mod_i64(pos, blockSize);
                    int32_t blkNum = 0;
                    if (bIdx >= 0 && bIdx < btCols) {
                        if (bIdx == cachedBlkIdx) {
                            blkNum = cachedBlkNum;
                        } else {
                            blkNum = load_scalar_i32(scratch32, btPtr, static_cast<int64_t>(r) * btStride + bIdx);
                            cachedBlkIdx = bIdx;
                            cachedBlkNum = blkNum;
                        }
                    }
                    smOut.SetValue(t, static_cast<int32_t>(static_cast<int64_t>(blkNum) * blockSize + sOff));
                }
            }
        }
        sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
        copy_ub_to_gm_bytes(smPtr, 0U, tileUbBytes, static_cast<uint32_t>(numTokens) * sizeof(int32_t));
        if (numTokens == maxTokens) {
            sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
        }
    }

    if (numTokens < maxTokens) {
        const int64_t maxTok64 = static_cast<int64_t>(maxTokens);
        const int64_t remTotal = maxTok64 - static_cast<int64_t>(numTokens);
        const int64_t fillInit = (remTotal < kTableTileInts) ? remTotal : kTableTileInts;
        sync_ev<HardEvent::MTE3_V>(static_cast<event_t>(0));
        Duplicate(smOut, padId, static_cast<int32_t>(fillInit));
        sync_ev<HardEvent::V_MTE3>(static_cast<event_t>(0));
        for (int64_t off = static_cast<int64_t>(numTokens); off < maxTok64; off += kTableTileInts) {
            const int64_t chunk = (maxTok64 - off < kTableTileInts) ? (maxTok64 - off) : kTableTileInts;
            copy_ub_to_gm_bytes(
                smPtr,
                static_cast<uint64_t>(off) * sizeof(int32_t),
                tileUbBytes,
                static_cast<uint32_t>(chunk) * sizeof(int32_t));
        }
        sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
    }
}

// ============================================================================
// OP 0: OP_KEYPOOL_META (build_keypool_metadata, blockDim = 1)
//   p0=raw_query, p1=raw_lengths, p2=raw_positions, p3=raw_slots,
//   p4=positions_out, p5=slots_out, p6=seq_out, p7=raw_out, p8=query_out,
//   p9=ends_out, p10=starts_out, p11=tails_out, p12=offsets_out, p13=compact_out
//   a0=n, a1=tokens, a2=source, a3=actual, a4=pooled_rows, a5=logical, a6=ratio,
//   a7=flags (bit0:pos_is_i64, bit1:slot_is_i64)
// ============================================================================
__aicore__ inline void RunKeypoolMeta(
    TPipe* pipe,
    GM_ADDR rawQuery, GM_ADDR rawLengths, GM_ADDR rawPositions, GM_ADDR rawSlots,
    GM_ADDR posOut, GM_ADDR slotOut, GM_ADDR seqOut, GM_ADDR rawOut, GM_ADDR queryOut,
    GM_ADDR endsOut, GM_ADDR startsOut, GM_ADDR tailsOut, GM_ADDR offsetsOut, GM_ADDR compactOut,
    int64_t n, int64_t tokens, int64_t source, int64_t actual, int64_t pooledRows,
    int64_t logical, int64_t ratio, int64_t flags)
{
    if (GetBlockIdx() != 0) {
        return;
    }
    const bool posIsI64 = (flags & 1LL) != 0LL;
    const bool slotIsI64 = (flags & 2LL) != 0LL;

    TBuf<TPosition::VECCALC> bufQ, bufLen;
    pipe->InitBuffer(bufQ, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufLen, kMaxReqs * sizeof(int32_t));

    LocalTensor<uint8_t> qBytes = bufQ.Get<uint8_t>();
    LocalTensor<uint8_t> lenBytes = bufLen.Get<uint8_t>();

    copy_gm_to_ub_bytes(qBytes, rawQuery, 0U, static_cast<uint32_t>(n + 1) * sizeof(int32_t));
    copy_gm_to_ub_bytes(lenBytes, rawLengths, 0U, static_cast<uint32_t>(n) * sizeof(int32_t));
    sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));

    LocalTensor<int32_t> qUb = qBytes.ReinterpretCast<int32_t>();
    LocalTensor<int32_t> lenUb = lenBytes.ReinterpretCast<int32_t>();
    for (int64_t r = 0; r <= n; ++r) {
        int64_t qv = static_cast<int64_t>(qUb.GetValue(static_cast<int32_t>(r)));
        if (qv < 0 || qv > actual) {
            qv = actual;
        }
        qUb.SetValue(static_cast<int32_t>(r), static_cast<int32_t>(qv));
    }

    TBuf<TPosition::VECCALC> bufInPos, bufInSlot;
    TBuf<TPosition::VECCALC> bufOutPos, bufOutSlot, bufCompact;
    TBuf<TPosition::VECCALC> bufSeq, bufEnds, bufStarts, bufTails, bufOffs;

    pipe->InitBuffer(bufInPos, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufInSlot, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufOutPos, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufOutSlot, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufCompact, (kMaxTokens + 4) * sizeof(int64_t));
    pipe->InitBuffer(bufSeq, kMaxReqs * sizeof(int64_t));
    pipe->InitBuffer(bufEnds, kMaxReqs * sizeof(int64_t));
    pipe->InitBuffer(bufStarts, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufTails, kMaxReqs * sizeof(int64_t));
    pipe->InitBuffer(bufOffs, kMaxReqs * sizeof(int32_t));

    LocalTensor<uint8_t> inPosB = bufInPos.Get<uint8_t>();
    LocalTensor<uint8_t> inSlotB = bufInSlot.Get<uint8_t>();
    if (source > 0) {
        copy_gm_to_ub_bytes(inPosB, rawPositions, 0U, static_cast<uint32_t>(source * (posIsI64 ? 8 : 4)));
        copy_gm_to_ub_bytes(inSlotB, rawSlots, 0U, static_cast<uint32_t>(source * (slotIsI64 ? 8 : 4)));
        sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));
    }

    LocalTensor<int64_t> outPos = bufOutPos.Get<int64_t>();
    LocalTensor<int64_t> outSlot = bufOutSlot.Get<int64_t>();
    LocalTensor<int64_t> outCompact = bufCompact.Get<int64_t>();
    LocalTensor<int64_t> outSeq = bufSeq.Get<int64_t>();
    LocalTensor<int64_t> outEnds = bufEnds.Get<int64_t>();
    LocalTensor<int32_t> outStarts = bufStarts.Get<int32_t>();
    LocalTensor<int64_t> outTails = bufTails.Get<int64_t>();
    LocalTensor<int32_t> outOffs = bufOffs.Get<int32_t>();

    const int64_t blocksPerLogical = logical / ratio;

    // Per-token positions & compressed slot_mapping
    for (int64_t t = 0; t < tokens; ++t) {
        const int64_t pos = (t < source) ? load_elem_i32_or_i64(inPosB, static_cast<int32_t>(t), posIsI64) : 0LL;
        const int64_t slot = (t < source) ? load_elem_i32_or_i64(inSlotB, static_cast<int32_t>(t), slotIsI64) : -1LL;
        outPos.SetValue(static_cast<int32_t>(t), pos);
        int64_t cSlot = -1LL;
        if (slot >= 0LL && floor_mod_i64(pos + 1LL, ratio) == 0LL) {
            cSlot = floor_div_i64(slot, logical) * blocksPerLogical +
                    floor_div_i64(floor_mod_i64(slot, logical), ratio);
        }
        outSlot.SetValue(static_cast<int32_t>(t), cSlot);
    }

    // Per-request metadata + compact pooled_slot_mapping (direct O(R + P) prefix scan!)
    for (int64_t c = 0; c <= pooledRows; ++c) {
        outCompact.SetValue(static_cast<int32_t>(c), -1LL);
    }
    int64_t prefix = 0LL;
    for (int64_t r = 0; r < n; ++r) {
        const int32_t ri = static_cast<int32_t>(r);
        const int64_t q0 = static_cast<int64_t>(qUb.GetValue(ri));
        const int64_t q1 = static_cast<int64_t>(qUb.GetValue(ri + 1));
        const int64_t rawLen = static_cast<int64_t>(lenUb.GetValue(ri));
        const int64_t length = q1 - q0;
        const int64_t start = rawLen - length;
        const int64_t seqPool = floor_div_i64(rawLen, ratio);
        const int64_t tailPool = floor_mod_i64(rawLen, ratio);
        const int64_t startOff = floor_mod_i64(start, ratio);

        outSeq.SetValue(ri, seqPool);
        outEnds.SetValue(ri, q1);
        outStarts.SetValue(ri, static_cast<int32_t>(start));
        outTails.SetValue(ri, tailPool);
        outOffs.SetValue(ri, static_cast<int32_t>(startOff));

        const int64_t count = seqPool - floor_div_i64(start, ratio);
        const int64_t prior = prefix;
        const int64_t inclusive = prefix + count;
        if (count > 0LL) {
            const int64_t rowBegin = (prior > 0LL) ? prior : 0LL;
            const int64_t rowEnd = (inclusive < pooledRows) ? inclusive : pooledRows;
            for (int64_t row = rowBegin; row < rowEnd; ++row) {
                const int64_t token = q0 + ratio - startOff - 1LL + (row - prior) * ratio;
                int64_t pSlot = -1LL;
                if (token >= 0LL && token < source) {
                    pSlot = load_elem_i32_or_i64(inSlotB, static_cast<int32_t>(token), slotIsI64);
                }
                if (pSlot >= 0LL) {
                    const int64_t addr = floor_div_i64(pSlot, logical) * blocksPerLogical +
                                         floor_div_i64(floor_mod_i64(pSlot, logical), ratio);
                    outCompact.SetValue(static_cast<int32_t>(row + 1LL), addr);
                }
            }
        }
        prefix = inclusive;
    }

    // Flush ALL outputs via MTE3 DataCopyPad in a single batched sequence
    sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
    if (tokens > 0) {
        copy_ub_to_gm_bytes(posOut, 0U, bufOutPos.Get<uint8_t>(), static_cast<uint32_t>(tokens) * sizeof(int64_t));
        copy_ub_to_gm_bytes(slotOut, 0U, bufOutSlot.Get<uint8_t>(), static_cast<uint32_t>(tokens) * sizeof(int64_t));
    }
    copy_ub_to_gm_bytes(queryOut, 0U, qBytes, static_cast<uint32_t>(n + 1) * sizeof(int32_t));
    copy_ub_to_gm_bytes(rawOut, 0U, lenBytes, static_cast<uint32_t>(n) * sizeof(int32_t));
    copy_ub_to_gm_bytes(seqOut, 0U, bufSeq.Get<uint8_t>(), static_cast<uint32_t>(n) * sizeof(int64_t));
    copy_ub_to_gm_bytes(endsOut, 0U, bufEnds.Get<uint8_t>(), static_cast<uint32_t>(n) * sizeof(int64_t));
    copy_ub_to_gm_bytes(startsOut, 0U, bufStarts.Get<uint8_t>(), static_cast<uint32_t>(n) * sizeof(int32_t));
    copy_ub_to_gm_bytes(tailsOut, 0U, bufTails.Get<uint8_t>(), static_cast<uint32_t>(n) * sizeof(int64_t));
    copy_ub_to_gm_bytes(offsetsOut, 0U, bufOffs.Get<uint8_t>(), static_cast<uint32_t>(n) * sizeof(int32_t));
    copy_ub_to_gm_bytes(compactOut, 0U, bufCompact.Get<uint8_t>(), static_cast<uint32_t>(pooledRows + 1) * sizeof(int64_t));
    sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
}

// ============================================================================
// OP 1: OP_KEYPOOL_TAIL (build_tail_inputs, blockDim = 1)
//   p0=raw_query, p1=raw_lengths, p2=raw_positions, p3=raw_slots, p4=pages(block_table),
//   p5=history_out, p6=writes_out, p7=state_out, p8=retained_out
//   a0=n, a1=actual, a2=pool, a3=capacity, a4=page_rows, a5=width,
//   a6=page_stride, a7=flags (bit0:pos_is_i64, bit1:slot_is_i64, bit2:speculative, bit3:pages_is_i64)
// ============================================================================
__aicore__ inline void RunKeypoolTail(
    TPipe* pipe,
    GM_ADDR rawQuery, GM_ADDR rawLengths, GM_ADDR rawPositions, GM_ADDR rawSlots, GM_ADDR pages,
    GM_ADDR histOut, GM_ADDR writesOut, GM_ADDR stateOut, GM_ADDR retainedOut,
    int64_t n, int64_t actual, int64_t pool, int64_t capacity, int64_t pageRows, int64_t width,
    int64_t pageStride, int64_t flags)
{
    if (GetBlockIdx() != 0) {
        return;
    }
    const bool posIsI64 = (flags & 1LL) != 0LL;
    const bool slotIsI64 = (flags & 2LL) != 0LL;
    const bool speculative = (flags & 4LL) != 0LL;
    const bool pagesIsI64 = (flags & 8LL) != 0LL;

    TBuf<TPosition::VECCALC> bufQ, bufLen, bufPos, bufSlot, bufScratch;
    TBuf<TPosition::VECCALC> bufHist, bufWrites, bufAux;
    pipe->InitBuffer(bufQ, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufLen, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufPos, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufSlot, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufScratch, 32);
    pipe->InitBuffer(bufHist, kMaxReqs * kMaxPool * sizeof(int64_t));        // 8 KiB
    pipe->InitBuffer(bufWrites, kMaxReqs * kMaxTailWidth * sizeof(int64_t)); // 16 KiB
    pipe->InitBuffer(bufAux, kMaxReqs * kMaxTailWidth * sizeof(int64_t));    // 16 KiB (retained or state)

    LocalTensor<uint8_t> qB = bufQ.Get<uint8_t>();
    LocalTensor<uint8_t> lenB = bufLen.Get<uint8_t>();
    LocalTensor<uint8_t> posB = bufPos.Get<uint8_t>();
    LocalTensor<uint8_t> slotB = bufSlot.Get<uint8_t>();
    LocalTensor<uint8_t> scr32 = bufScratch.Get<uint8_t>();

    copy_gm_to_ub_bytes(qB, rawQuery, 0U, static_cast<uint32_t>(n + 1) * sizeof(int32_t));
    copy_gm_to_ub_bytes(lenB, rawLengths, 0U, static_cast<uint32_t>(n) * sizeof(int32_t));
    if (speculative && actual > 0) {
        copy_gm_to_ub_bytes(posB, rawPositions, 0U, static_cast<uint32_t>(actual * (posIsI64 ? 8 : 4)));
        copy_gm_to_ub_bytes(slotB, rawSlots, 0U, static_cast<uint32_t>(actual * (slotIsI64 ? 8 : 4)));
    }
    sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));

    LocalTensor<int32_t> qUb = qB.ReinterpretCast<int32_t>();
    LocalTensor<int32_t> lenUb = lenB.ReinterpretCast<int32_t>();
    LocalTensor<int64_t> histUb = bufHist.Get<int64_t>();
    LocalTensor<int64_t> writesUb = bufWrites.Get<int64_t>();
    LocalTensor<int64_t> auxUb = bufAux.Get<int64_t>();

    for (int64_t r = 0; r < n; ++r) {
        const int32_t ri = static_cast<int32_t>(r);
        int64_t q0 = static_cast<int64_t>(qUb.GetValue(ri));
        int64_t q1 = static_cast<int64_t>(qUb.GetValue(ri + 1));
        if (q0 < 0 || q0 > actual) q0 = actual;
        if (q1 < 0 || q1 > actual) q1 = actual;
        const int64_t length = q1 - q0;
        const int64_t rawLen = static_cast<int64_t>(lenUb.GetValue(ri));
        const int64_t start = rawLen - length;

        int64_t page = 0LL;
        if (pagesIsI64) {
            copy_gm_to_ub_bytes(scr32, pages, static_cast<uint64_t>(r * pageStride) * sizeof(int64_t), sizeof(int64_t));
            sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));
            page = scr32.ReinterpretCast<int64_t>().GetValue(0);
            sync_ev<HardEvent::S_MTE2>(static_cast<event_t>(0));
        } else {
            page = static_cast<int64_t>(load_scalar_i32(scr32, pages, r * pageStride));
        }
        const int64_t safePage = (page > 0LL) ? page : 0LL;
        const int64_t startAligned = start - floor_mod_i64(start, pool);

        for (int64_t c = 0; c < pool; ++c) {
            const int64_t hVal = safePage * pageRows + floor_mod_i64(startAligned + c, capacity);
            histUb.SetValue(static_cast<int32_t>(r * pool + c), hVal);
        }

        if (speculative) {
            for (int64_t c = 0; c < width; ++c) {
                const int64_t sourceRow = q1 - width + c;
                const int64_t safeRow = (sourceRow > 0LL) ? sourceRow : 0LL;
                auxUb.SetValue(static_cast<int32_t>(r * width + c), safeRow);
                int64_t slot = -1LL;
                int64_t pos = 0LL;
                if (safeRow < actual) {
                    slot = load_elem_i32_or_i64(slotB, static_cast<int32_t>(safeRow), slotIsI64);
                    pos = load_elem_i32_or_i64(posB, static_cast<int32_t>(safeRow), posIsI64);
                }
                const int64_t addr = (sourceRow >= q0 && slot >= 0LL && page >= 0LL)
                    ? (page * pageRows + floor_mod_i64(pos, capacity))
                    : -1LL;
                writesUb.SetValue(static_cast<int32_t>(r * width + c), addr);
            }
        } else {
            const int64_t end = floor_mod_i64(start, pool) + length;
            const int64_t endMod = floor_mod_i64(end, pool);
            const int64_t stateBase = (r + 1LL + ((end >= pool) ? n : 0LL)) * pool;
            const int64_t posBase = start + length - endMod;
            for (int64_t c = 0; c < width; ++c) {
                auxUb.SetValue(static_cast<int32_t>(r * width + c), stateBase + c);
                const int64_t pos = posBase + c;
                const int64_t addr = (length > 0LL && c < endMod && page >= 0LL)
                    ? (page * pageRows + floor_mod_i64(pos, capacity))
                    : -1LL;
                writesUb.SetValue(static_cast<int32_t>(r * width + c), addr);
            }
        }
    }

    sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
    copy_ub_to_gm_bytes(histOut, 0U, bufHist.Get<uint8_t>(), static_cast<uint32_t>(n * pool) * sizeof(int64_t));
    copy_ub_to_gm_bytes(writesOut, 0U, bufWrites.Get<uint8_t>(), static_cast<uint32_t>(n * width) * sizeof(int64_t));
    if (speculative) {
        copy_ub_to_gm_bytes(retainedOut, 0U, bufAux.Get<uint8_t>(), static_cast<uint32_t>(n * width) * sizeof(int64_t));
    } else {
        copy_ub_to_gm_bytes(stateOut, 0U, bufAux.Get<uint8_t>(), static_cast<uint32_t>(n * width) * sizeof(int64_t));
    }
    sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
}

// ============================================================================
// OP 3: OP_GDN_SPEC_META (1..4 Mamba/GDN groups in 1 Pure-AIV launch, blockDim = 1)
//   p0=qsl_in, p1=seq_lens, p2=nat_in,
//   p3=bt0, p4=bt1, p5=bt2, p6=bt3,
//   p7=out_qsl, p8=out_asl, p9=out_nat, p10=out_mask(bool/u8), p11=out_tok_idx,
//   p12=out_st0, p13=out_st1, p14=out_st2, p15=out_st3
//   a0=packed_dims (actual_reqs:16 | graph_reqs:16 | spec_token_size:16 | num_groups:4 | state_width:8 | bcast:1),
//   a1=block_size, a2=pad_slot_id, a3=dummy_accepted,
//   a4=(bt_cols0 << 32) | bt_cols1, a5=(bt_cols2 << 32) | bt_cols3,
//   a6=(s_bt0 << 32) | s_bt1, a7=(s_bt2 << 32) | s_bt3,
//   a8=(s_out0 << 48) | (s_out1 << 32) | (s_out2 << 16) | s_out3  (row strides <= 65535)
// ============================================================================
__aicore__ inline void RunGdnSpecMeta(
    TPipe* pipe,
    GM_ADDR qslIn, GM_ADDR seqLensIn, GM_ADDR natIn,
    GM_ADDR bt0, GM_ADDR bt1, GM_ADDR bt2, GM_ADDR bt3,
    GM_ADDR outQsl, GM_ADDR outAsl, GM_ADDR outNat, GM_ADDR outMask, GM_ADDR outTokIdx,
    GM_ADDR outSt0, GM_ADDR outSt1, GM_ADDR outSt2, GM_ADDR outSt3,
    int64_t packedDims, int64_t blockSize, int64_t padSlotId, int64_t dummyAccepted,
    int64_t packedBtCols01, int64_t packedBtCols23,
    int64_t packedBt01, int64_t packedBt23, int64_t packedOutStrides)
{
    if (GetBlockIdx() != 0) {
        return;
    }
    const uint64_t pd = static_cast<uint64_t>(packedDims);
    const int64_t actualReqs = static_cast<int64_t>(pd & 0xFFFFULL);
    const int64_t graphReqs = static_cast<int64_t>((pd >> 16) & 0xFFFFULL);
    const int64_t specTokenSize = static_cast<int64_t>((pd >> 32) & 0xFFFFULL);
    const int64_t numGroups = static_cast<int64_t>((pd >> 48) & 0xFULL);
    const int64_t stateWidth = static_cast<int64_t>((pd >> 52) & 0xFFULL);
    const int64_t broadcastSingle = static_cast<int64_t>((pd >> 60) & 0x1ULL);
    GM_ADDR bts[kMaxGdnGroups] = {bt0, bt1, bt2, bt3};
    GM_ADDR outs[kMaxGdnGroups] = {outSt0, outSt1, outSt2, outSt3};
    const int64_t colsBt[kMaxGdnGroups] = {
        static_cast<int64_t>(static_cast<uint64_t>(packedBtCols01) >> 32),
        static_cast<int64_t>(static_cast<uint32_t>(packedBtCols01 & 0xFFFFFFFFLL)),
        static_cast<int64_t>(static_cast<uint64_t>(packedBtCols23) >> 32),
        static_cast<int64_t>(static_cast<uint32_t>(packedBtCols23 & 0xFFFFFFFFLL)),
    };
    const int64_t sBt[kMaxGdnGroups] = {
        static_cast<int64_t>(static_cast<uint64_t>(packedBt01) >> 32),
        static_cast<int64_t>(static_cast<uint32_t>(packedBt01 & 0xFFFFFFFFLL)),
        static_cast<int64_t>(static_cast<uint64_t>(packedBt23) >> 32),
        static_cast<int64_t>(static_cast<uint32_t>(packedBt23 & 0xFFFFFFFFLL)),
    };
    const int64_t sOut[kMaxGdnGroups] = {
        static_cast<int64_t>((static_cast<uint64_t>(packedOutStrides) >> 48) & 0xFFFFULL),
        static_cast<int64_t>((static_cast<uint64_t>(packedOutStrides) >> 32) & 0xFFFFULL),
        static_cast<int64_t>((static_cast<uint64_t>(packedOutStrides) >> 16) & 0xFFFFULL),
        static_cast<int64_t>(static_cast<uint64_t>(packedOutStrides) & 0xFFFFULL),
    };

    TBuf<TPosition::VECCALC> bufQIn, bufSlIn, bufNatIn;
    TBuf<TPosition::VECCALC> bufQOut, bufAslOut, bufNatOut, bufMaskOut, bufTokOut;
    TBuf<TPosition::VECCALC> bufStRow, bufStOut;

    pipe->InitBuffer(bufQIn, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufSlIn, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufNatIn, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufQOut, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufAslOut, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufNatOut, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufMaskOut, kMaxReqs * sizeof(uint8_t) + 32);
    pipe->InitBuffer(bufTokOut, kMaxTokens * sizeof(int32_t));
    pipe->InitBuffer(bufStRow, kMaxStateWidth * sizeof(int32_t) + 32);
    pipe->InitBuffer(bufStOut, kMaxReqs * kMaxStateWidth * sizeof(int32_t));

    copy_gm_to_ub_bytes(bufQIn.Get<uint8_t>(), qslIn, 0U, static_cast<uint32_t>(actualReqs + 1) * sizeof(int32_t));
    copy_gm_to_ub_bytes(bufSlIn.Get<uint8_t>(), seqLensIn, 0U, static_cast<uint32_t>(actualReqs) * sizeof(int32_t));
    copy_gm_to_ub_bytes(bufNatIn.Get<uint8_t>(), natIn, 0U, static_cast<uint32_t>(actualReqs) * sizeof(int32_t));
    sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));

    LocalTensor<int32_t> qIn = bufQIn.Get<int32_t>();
    LocalTensor<int32_t> slIn = bufSlIn.Get<int32_t>();
    LocalTensor<int32_t> nIn = bufNatIn.Get<int32_t>();
    LocalTensor<int32_t> qOut = bufQOut.Get<int32_t>();
    LocalTensor<int32_t> aslOut = bufAslOut.Get<int32_t>();
    LocalTensor<int32_t> nOut = bufNatOut.Get<int32_t>();
    LocalTensor<uint8_t> mOut = bufMaskOut.Get<uint8_t>();
    LocalTensor<int32_t> tokOut = bufTokOut.Get<int32_t>();

    const int32_t qsl0 = qIn.GetValue(0);
    const int32_t lastQsl = qIn.GetValue(static_cast<int32_t>(actualReqs));

    for (int32_t i = 0; i <= static_cast<int32_t>(graphReqs); ++i) {
        const int32_t qv = (i <= actualReqs) ? qIn.GetValue(i) : lastQsl;
        qOut.SetValue(i, qv);
        int32_t asl = 0;
        if (i == 0) {
            asl = qsl0;
        } else if (i <= actualReqs) {
            asl = qv - qIn.GetValue(i - 1);
        }
        aslOut.SetValue(i, asl);
    }
    for (int32_t i = 0; i < static_cast<int32_t>(graphReqs); ++i) {
        const bool active = (i < actualReqs);
        nOut.SetValue(i, active ? nIn.GetValue(i) : static_cast<int32_t>(dummyAccepted));
        mOut.SetValue(i, active ? static_cast<uint8_t>(1U) : static_cast<uint8_t>(0U));
    }
    for (int32_t t = 0; t < static_cast<int32_t>(specTokenSize); ++t) {
        tokOut.SetValue(t, t);
    }

    sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
    copy_ub_to_gm_bytes(outQsl, 0U, bufQOut.Get<uint8_t>(), static_cast<uint32_t>(graphReqs + 1) * sizeof(int32_t));
    copy_ub_to_gm_bytes(outAsl, 0U, bufAslOut.Get<uint8_t>(), static_cast<uint32_t>(graphReqs + 1) * sizeof(int32_t));
    copy_ub_to_gm_bytes(outNat, 0U, bufNatOut.Get<uint8_t>(), static_cast<uint32_t>(graphReqs) * sizeof(int32_t));
    copy_ub_to_gm_bytes(outMask, 0U, mOut, static_cast<uint32_t>(graphReqs) * sizeof(uint8_t));
    if (specTokenSize > 0) {
        copy_ub_to_gm_bytes(outTokIdx, 0U, bufTokOut.Get<uint8_t>(), static_cast<uint32_t>(specTokenSize) * sizeof(int32_t));
    }

    // Per-group state indices gather (1..4 Mamba groups)
    LocalTensor<uint8_t> rowBytes = bufStRow.Get<uint8_t>();
    LocalTensor<int32_t> rowI32 = rowBytes.ReinterpretCast<int32_t>();
    LocalTensor<uint8_t> stOutBytes = bufStOut.Get<uint8_t>();
    LocalTensor<int32_t> stOutI32 = stOutBytes.ReinterpretCast<int32_t>();
    const int32_t sw = static_cast<int32_t>(stateWidth);
    const int32_t padVal = static_cast<int32_t>(padSlotId);
    const int64_t loadCols = (broadcastSingle != 0LL) ? 1LL : stateWidth;
    const uint32_t loadBytes = static_cast<uint32_t>(loadCols) * sizeof(int32_t);

    for (int32_t g = 0; g < static_cast<int32_t>(numGroups); ++g) {
        const int64_t maxStartCol = colsBt[g] - loadCols;
        for (int32_t r = 0; r < static_cast<int32_t>(actualReqs); ++r) {
            const int64_t sl = static_cast<int64_t>(slIn.GetValue(r));
            const int64_t startCol = ((sl > 1LL) ? (sl - 1LL) : 0LL) / blockSize;
            if (startCol < 0LL || startCol > maxStartCol) {
                for (int32_t c = 0; c < sw; ++c) {
                    stOutI32.SetValue(r * sw + c, padVal);
                }
                continue;
            }
            const uint64_t gmOff = static_cast<uint64_t>(static_cast<int64_t>(r) * sBt[g] + startCol) * sizeof(int32_t);
            copy_gm_to_ub_bytes(rowBytes, bts[g], gmOff, loadBytes);
            sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));
            if (broadcastSingle != 0LL) {
                const int32_t v0 = rowI32.GetValue(0);
                for (int32_t c = 0; c < sw; ++c) {
                    stOutI32.SetValue(r * sw + c, v0);
                }
            } else {
                for (int32_t c = 0; c < sw; ++c) {
                    stOutI32.SetValue(r * sw + c, rowI32.GetValue(c));
                }
            }
            sync_ev<HardEvent::S_MTE2>(static_cast<event_t>(0));
        }
        for (int32_t r = static_cast<int32_t>(actualReqs); r < static_cast<int32_t>(graphReqs); ++r) {
            for (int32_t c = 0; c < sw; ++c) {
                stOutI32.SetValue(r * sw + c, padVal);
            }
        }
        if (sOut[g] == stateWidth) {
            sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
            copy_ub_to_gm_bytes(
                outs[g], 0U, stOutBytes, static_cast<uint32_t>(graphReqs * stateWidth) * sizeof(int32_t));
            sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
        } else {
            // Stage each row at UB offset 0 (rowBytes, guaranteed 32B-aligned for DataCopyPad!)
            for (int32_t r = 0; r < static_cast<int32_t>(graphReqs); ++r) {
                for (int32_t c = 0; c < sw; ++c) {
                    rowI32.SetValue(c, stOutI32.GetValue(r * sw + c));
                }
                sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
                copy_ub_to_gm_bytes(
                    outs[g],
                    static_cast<uint64_t>(static_cast<int64_t>(r) * sOut[g]) * sizeof(int32_t),
                    rowBytes,
                    static_cast<uint32_t>(sw) * sizeof(int32_t));
                sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
            }
            sync_ev<HardEvent::S_MTE2>(static_cast<event_t>(0));
        }
    }
}

// ============================================================================
// OP 4: OP_SLOT_MAPPING_GROUPS (blockDim = groupCount, 1 AIV core per KV group!)
//   p0=query_start_loc, p1=positions, followed by scalar group descriptors.
//   a0=group_count, a1=num_reqs, a2=num_tokens, a3=max_num_tokens, a4=pad_id,
//   a5=pos_is_i64
// ============================================================================
using glm5next_meta::SlotMappingGroup;
__aicore__ inline void RunSlotMappingGroups(
    TPipe* pipe,
    GM_ADDR qslIn, GM_ADDR posIn, const SlotMappingGroup* groups,
    int64_t groupCount, int64_t numReqs, int64_t numTokens, int64_t maxNumTokens,
    int64_t padId, int64_t flags)
{
    const int32_t g = static_cast<int32_t>(GetBlockIdx());
    if (g < 0 || g >= groupCount) {
        return;
    }
    const bool posIsI64 = (flags & 1LL) != 0LL;

    TBuf<TPosition::VECCALC> bufQsl, bufPosIn, bufPosI64, bufScratch, bufTile;
    pipe->InitBuffer(bufQsl, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufPosIn, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufPosI64, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufScratch, 32);
    pipe->InitBuffer(bufTile, kTableTileInts * sizeof(int32_t));

    copy_gm_to_ub_bytes(bufQsl.Get<uint8_t>(), qslIn, 0U, static_cast<uint32_t>(numReqs + 1) * sizeof(int32_t));
    if (numTokens > 0) {
        copy_gm_to_ub_bytes(bufPosIn.Get<uint8_t>(), posIn, 0U, static_cast<uint32_t>(numTokens * (posIsI64 ? 8 : 4)));
    }
    sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));

    LocalTensor<int64_t> posI64 = bufPosI64.Get<int64_t>();
    LocalTensor<uint8_t> posInB = bufPosIn.Get<uint8_t>();
    for (int32_t t = 0; t < static_cast<int32_t>(numTokens); ++t) {
        posI64.SetValue(t, load_elem_i32_or_i64(posInB, t, posIsI64));
    }

    compute_slot_mapping_one_group(
        bufScratch.Get<uint8_t>(),
        bufTile.Get<uint8_t>(),
        bufQsl.Get<int32_t>(),
        posI64,
        static_cast<int32_t>(numReqs),
        static_cast<int32_t>(numTokens),
        static_cast<int32_t>(maxNumTokens),
        static_cast<int32_t>(padId),
        reinterpret_cast<GM_ADDR>(groups[g].block_table),
        reinterpret_cast<GM_ADDR>(groups[g].slot_mapping),
        static_cast<uint32_t>(groups[g].table_shape),
        groups[g].table_shape >> 32,
        static_cast<uint32_t>(groups[g].block_config),
        (groups[g].block_config >> 32) != 0);
}

// ============================================================================
// OP 5: OP_PREPARE_INPUTS_FUSED (blockDim = 1, ZERO SyncAll, ZERO in-place alias race!)
//   Collapses: update_num_computed_tokens_for_batch_change + deferred Mamba align +
//              positions + seq_lens (with zero tail) + multi-group slot_mapping in 1 launch!
//   p0=num_computed_tokens (in/out i32), p1=num_accepted_tokens (in/out i32),
//   p2=prev_positions (i32[num_reqs]), p3=valid_sampled_token_count (i32/i64[prev_cap]),
//   p4=prev_num_draft_tokens (i32[prev_cap]), p5=cpu_num_computed_tokens (i32[num_reqs]),
//   p6=mamba_post_out (i32[prev_cap], if deferMamba),
//   p7=req_indices (i32/i64[num_tokens]), p8=query_pos (i32/i64[num_tokens]),
//   p9=num_scheduled_tokens (i32[num_reqs]), p10=positions_out (i64[num_tokens]),
//   p11=seq_lens_out (i32[seq_lens_len]), p12=query_start_loc (i32[num_reqs+1]),
//   Slot mapping tables, outputs and geometry come from the scalar group descriptors.
//   a0=num_reqs, a1=num_tokens, a2=max_num_tokens, a3=prev_cap,
//   a4=acc_total_len, a5=seq_lens_len, a6=group_count, a7=pad_id,
//   a8=flags (bit0:valid_cnt_i64, bit1:qpos_i64, bit2:defer_mamba_align,
//             bit4:prev_pos_i64, bit5:req_idx_i64)
// ============================================================================
__aicore__ inline void RunPrepareInputsFused(
    TPipe* pipe,
    GM_ADDR numComputed, GM_ADDR numAccepted, GM_ADDR prevPositions, GM_ADDR validCount,
    GM_ADDR prevDrafts, GM_ADDR cpuComputed, GM_ADDR mambaPostOut,
    GM_ADDR reqIndices, GM_ADDR queryPos, GM_ADDR numScheduled,
    GM_ADDR posOut, GM_ADDR seqLensOut, GM_ADDR qslIn,
    const SlotMappingGroup* groups,
    int64_t numReqs, int64_t numTokens, int64_t maxNumTokens, int64_t prevCap,
    int64_t accTotalLen, int64_t seqLensLen, int64_t groupCount, int64_t padId, int64_t flags)
{
    if (GetBlockIdx() != 0) {
        return;
    }
    const bool validIsI64 = (flags & 1LL) != 0LL;
    const bool qposIsI64 = (flags & 2LL) != 0LL;
    const bool deferMamba = (flags & 4LL) != 0LL;
    const bool prevPosIsI64 = (flags & 16LL) != 0LL;
    const bool reqIdxIsI64 = (flags & 32LL) != 0LL;

    TBuf<TPosition::VECCALC> bufOldComp, bufPrevPos, bufValid, bufPrevDraft, bufCpuComp;
    TBuf<TPosition::VECCALC> bufOldAcc, bufMambaPost, bufReqIdx, bufQPos, bufNumSched, bufQsl;
    TBuf<TPosition::VECCALC> bufNewComp, bufNewPos, bufScratch, bufTile;

    pipe->InitBuffer(bufOldComp, kMaxPrevCap * sizeof(int32_t));
    pipe->InitBuffer(bufPrevPos, kMaxReqs * sizeof(int64_t));
    pipe->InitBuffer(bufValid, kMaxPrevCap * sizeof(int64_t));
    pipe->InitBuffer(bufPrevDraft, kMaxPrevCap * sizeof(int32_t));
    pipe->InitBuffer(bufCpuComp, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufOldAcc, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufMambaPost, kMaxPrevCap * sizeof(int32_t));
    pipe->InitBuffer(bufReqIdx, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufQPos, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufNumSched, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufQsl, (kMaxReqs + 4) * sizeof(int32_t));
    pipe->InitBuffer(bufNewComp, kMaxReqs * sizeof(int32_t));
    pipe->InitBuffer(bufNewPos, kMaxTokens * sizeof(int64_t));
    pipe->InitBuffer(bufScratch, 32);
    pipe->InitBuffer(bufTile, kTableTileInts * sizeof(int32_t));

    // Step 1: Load ALL inputs BEFORE any writes (100% permutation/alias-safe for in-place num_computed_tokens!)
    copy_gm_to_ub_bytes(bufOldComp.Get<uint8_t>(), numComputed, 0U, static_cast<uint32_t>(prevCap) * sizeof(int32_t));
    copy_gm_to_ub_bytes(
        bufPrevPos.Get<uint8_t>(), prevPositions, 0U, static_cast<uint32_t>(numReqs * (prevPosIsI64 ? 8 : 4)));
    copy_gm_to_ub_bytes(bufValid.Get<uint8_t>(), validCount, 0U, static_cast<uint32_t>(prevCap * (validIsI64 ? 8 : 4)));
    copy_gm_to_ub_bytes(bufPrevDraft.Get<uint8_t>(), prevDrafts, 0U, static_cast<uint32_t>(prevCap) * sizeof(int32_t));
    copy_gm_to_ub_bytes(bufCpuComp.Get<uint8_t>(), cpuComputed, 0U, static_cast<uint32_t>(numReqs) * sizeof(int32_t));
    if (deferMamba) {
        copy_gm_to_ub_bytes(bufMambaPost.Get<uint8_t>(), mambaPostOut, 0U, static_cast<uint32_t>(prevCap) * sizeof(int32_t));
    } else {
        copy_gm_to_ub_bytes(bufOldAcc.Get<uint8_t>(), numAccepted, 0U, static_cast<uint32_t>(numReqs) * sizeof(int32_t));
    }
    copy_gm_to_ub_bytes(bufNumSched.Get<uint8_t>(), numScheduled, 0U, static_cast<uint32_t>(numReqs) * sizeof(int32_t));
    if (numTokens > 0) {
        copy_gm_to_ub_bytes(
            bufReqIdx.Get<uint8_t>(), reqIndices, 0U, static_cast<uint32_t>(numTokens * (reqIdxIsI64 ? 8 : 4)));
        copy_gm_to_ub_bytes(bufQPos.Get<uint8_t>(), queryPos, 0U, static_cast<uint32_t>(numTokens * (qposIsI64 ? 8 : 4)));
    }
    if (groupCount > 0LL) {
        copy_gm_to_ub_bytes(bufQsl.Get<uint8_t>(), qslIn, 0U, static_cast<uint32_t>(numReqs + 1) * sizeof(int32_t));
    }
    sync_ev<HardEvent::MTE2_S>(static_cast<event_t>(0));

    LocalTensor<int32_t> oldComp = bufOldComp.Get<int32_t>();
    LocalTensor<uint8_t> prevPosB = bufPrevPos.Get<uint8_t>();
    LocalTensor<uint8_t> validB = bufValid.Get<uint8_t>();
    LocalTensor<int32_t> prevDr = bufPrevDraft.Get<int32_t>();
    LocalTensor<int32_t> cpuComp = bufCpuComp.Get<int32_t>();
    LocalTensor<int32_t> newComp = bufNewComp.Get<int32_t>();
    LocalTensor<uint8_t> reqIdxB = bufReqIdx.Get<uint8_t>();
    LocalTensor<uint8_t> qposB = bufQPos.Get<uint8_t>();
    LocalTensor<int64_t> newPos = bufNewPos.Get<int64_t>();
    const int64_t maxPrevIdx = prevCap - 1LL;

    // Step 2: Compute new_computed_tokens[0..num_reqs-1] & new_positions[0..num_tokens-1]
    for (int32_t r = 0; r < static_cast<int32_t>(numReqs); ++r) {
        const int64_t pp = load_elem_i32_or_i64(prevPosB, r, prevPosIsI64);
        int64_t gi64 = (pp > 0LL) ? pp : 0LL;
        if (gi64 > maxPrevIdx) gi64 = maxPrevIdx;
        const int32_t gi = static_cast<int32_t>(gi64);
        const bool participating = (pp >= 0LL) && (prevDr.GetValue(gi) > 0);
        const int32_t vc = static_cast<int32_t>(load_elem_i32_or_i64(validB, gi, validIsI64));
        const int32_t nc = participating ? (oldComp.GetValue(gi) + vc) : cpuComp.GetValue(r);
        newComp.SetValue(r, nc);
    }
    for (int32_t t = 0; t < static_cast<int32_t>(numTokens); ++t) {
        int64_t ri64 = load_elem_i32_or_i64(reqIdxB, t, reqIdxIsI64);
        if (ri64 < 0LL) ri64 = 0LL;
        if (ri64 >= numReqs) ri64 = numReqs - 1LL;
        const int32_t ri = static_cast<int32_t>(ri64);
        const int64_t qp = load_elem_i32_or_i64(qposB, t, qposIsI64);
        newPos.SetValue(t, static_cast<int64_t>(newComp.GetValue(ri)) + qp);
    }

    // Step 3: Write num_computed_tokens, positions, num_accepted_tokens, seq_lens (with zero tail)
    LocalTensor<int32_t> tileI32 = bufTile.Get<int32_t>();
    LocalTensor<int32_t> oldAcc = bufOldAcc.Get<int32_t>();
    LocalTensor<int32_t> mPost = bufMambaPost.Get<int32_t>();
    LocalTensor<int32_t> nSched = bufNumSched.Get<int32_t>();

    sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
    copy_ub_to_gm_bytes(numComputed, 0U, bufNewComp.Get<uint8_t>(), static_cast<uint32_t>(numReqs) * sizeof(int32_t));
    if (numTokens > 0) {
        copy_ub_to_gm_bytes(posOut, 0U, bufNewPos.Get<uint8_t>(), static_cast<uint32_t>(numTokens) * sizeof(int64_t));
    }
    sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));

    // Write num_accepted_tokens (full [0..accTotalLen) when deferMamba, else [0..numReqs))
    const int64_t accLen = deferMamba ? accTotalLen : numReqs;
    for (int64_t off = 0; off < accLen; off += kTableTileInts) {
        const int64_t chunk = (accLen - off < kTableTileInts) ? (accLen - off) : kTableTileInts;
        for (int32_t i = 0; i < static_cast<int32_t>(chunk); ++i) {
            const int32_t r = static_cast<int32_t>(off + i);
            if (r < numReqs) {
                const int64_t pp = load_elem_i32_or_i64(prevPosB, r, prevPosIsI64);
                int64_t gi64 = (pp > 0LL) ? pp : 0LL;
                if (gi64 > maxPrevIdx) gi64 = maxPrevIdx;
                const int32_t gi = static_cast<int32_t>(gi64);
                if (deferMamba) {
                    tileI32.SetValue(i, mPost.GetValue(gi));
                } else {
                    const bool participating = (pp >= 0LL) && (prevDr.GetValue(gi) > 0);
                    const int32_t vc = static_cast<int32_t>(load_elem_i32_or_i64(validB, gi, validIsI64));
                    tileI32.SetValue(i, participating ? vc : oldAcc.GetValue(r));
                }
            } else {
                tileI32.SetValue(i, 1);
            }
        }
        sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
        copy_ub_to_gm_bytes(
            numAccepted,
            static_cast<uint64_t>(off) * sizeof(int32_t),
            bufTile.Get<uint8_t>(),
            static_cast<uint32_t>(chunk) * sizeof(int32_t));
        sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
    }

    // Write seq_lens[:num_reqs] = newComp + numScheduled, seq_lens[num_reqs:seq_lens_len] = 0
    for (int64_t off = 0; off < seqLensLen; off += kTableTileInts) {
        const int64_t chunk = (seqLensLen - off < kTableTileInts) ? (seqLensLen - off) : kTableTileInts;
        for (int32_t i = 0; i < static_cast<int32_t>(chunk); ++i) {
            const int32_t r = static_cast<int32_t>(off + i);
            tileI32.SetValue(i, (r < numReqs) ? (newComp.GetValue(r) + nSched.GetValue(r)) : 0);
        }
        sync_ev<HardEvent::S_MTE3>(static_cast<event_t>(0));
        copy_ub_to_gm_bytes(
            seqLensOut,
            static_cast<uint64_t>(off) * sizeof(int32_t),
            bufTile.Get<uint8_t>(),
            static_cast<uint32_t>(chunk) * sizeof(int32_t));
        sync_ev<HardEvent::MTE3_S>(static_cast<event_t>(0));
    }

    // Step 4: Compute & write slot_mapping for ALL KV groups sequentially on core 0 directly from UB newPos[] (ZERO SyncAll!)
    for (int32_t g = 0; g < static_cast<int32_t>(groupCount); ++g) {
        compute_slot_mapping_one_group(
            bufScratch.Get<uint8_t>(),
            bufTile.Get<uint8_t>(),
            bufQsl.Get<int32_t>(),
            newPos,
            static_cast<int32_t>(numReqs),
            static_cast<int32_t>(numTokens),
            static_cast<int32_t>(maxNumTokens),
            static_cast<int32_t>(padId),
            reinterpret_cast<GM_ADDR>(groups[g].block_table),
            reinterpret_cast<GM_ADDR>(groups[g].slot_mapping),
            static_cast<uint32_t>(groups[g].table_shape),
            groups[g].table_shape >> 32,
            static_cast<uint32_t>(groups[g].block_config),
            (groups[g].block_config >> 32) != 0);
    }
}

}  // namespace

#define SLOT_GROUP_PARAMS(i) , uint64_t bt##i, uint64_t sm##i, uint64_t shape##i, uint64_t config##i
#define SLOT_GROUP_INIT(i) {bt##i, sm##i, shape##i, config##i},

extern "C" __global__ __aicore__ void glm5next_direct_meta_aiv_kernel(
    GM_ADDR p0, GM_ADDR p1, GM_ADDR p2, GM_ADDR p3,
    GM_ADDR p4, GM_ADDR p5, GM_ADDR p6, GM_ADDR p7,
    GM_ADDR p8, GM_ADDR p9, GM_ADDR p10, GM_ADDR p11,
    GM_ADDR p12, GM_ADDR p13, GM_ADDR p14, GM_ADDR p15,
    int64_t a0, int64_t a1, int64_t a2, int64_t a3,
    int64_t a4, int64_t a5, int64_t a6, int64_t a7,
    int64_t a8,
    int32_t opMode GLM5NEXT_SLOT_MAPPING_GROUPS(SLOT_GROUP_PARAMS))
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    TPipe pipe;
    if (opMode == kOpKeypoolMeta) {
        RunKeypoolMeta(
            &pipe,
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13,
            a0, a1, a2, a3, a4, a5, a6, a7);
    } else if (opMode == kOpKeypoolTail) {
        RunKeypoolTail(
            &pipe,
            p0, p1, p2, p3, p4, p5, p6, p7, p8,
            a0, a1, a2, a3, a4, a5, a6, a7);
    } else if (opMode == kOpGdnSpecMeta) {
        RunGdnSpecMeta(
            &pipe,
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15,
            a0, a1, a2, a3, a4, a5, a6, a7, a8);
    } else if (opMode == kOpSlotMappingGroups) {
        const SlotMappingGroup groups[] = {GLM5NEXT_SLOT_MAPPING_GROUPS(SLOT_GROUP_INIT)};
        RunSlotMappingGroups(
            &pipe,
            p0, p1, groups,
            a0, a1, a2, a3, a4, a5);
    } else if (opMode == kOpPrepareInputsFused) {
        const SlotMappingGroup groups[] = {GLM5NEXT_SLOT_MAPPING_GROUPS(SLOT_GROUP_INIT)};
        RunPrepareInputsFused(
            &pipe,
            p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12,
            groups,
            a0, a1, a2, a3, a4, a5, a6, a7, a8);
    }
}
