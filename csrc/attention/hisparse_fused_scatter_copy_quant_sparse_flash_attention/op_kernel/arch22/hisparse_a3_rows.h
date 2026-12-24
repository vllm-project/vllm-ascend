/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HISPARSE_QUANT_SFA_ARCH22_A3_ROWS_H
#define HISPARSE_QUANT_SFA_ARCH22_A3_ROWS_H

// Included only by Arch22Gather for the 910_93 build.
namespace hisparse_detail {

// Cache each AIV's 4 x 256 physical Hit row IDs. Slots of Resident tokens
// are arbitrary. Miss entries may be present but never use this cache.
class A3CachedRows {
public:
    __aicore__ inline void Prepare(bool full, const HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData &td,
        uint32_t batch, uint64_t base, uint32_t first, GlobalTensor<int32_t> &sources, GlobalTensor<int32_t> &slots,
        GlobalTensor<int32_t> &resident, GlobalTensor<int32_t> &hot, LocalTensor<int32_t> work,
        LocalTensor<int32_t> tables, LocalTensor<int32_t> out)
    {
        active_ = false;
        constexpr uint32_t TABLE_SIZE = 4096;
        constexpr uint32_t N = 4 * 256;
        if (!full || (first != 0 && first != 256) || td.baseParams.blockSize != 128 ||
            td.residentNullValue != 0 || !td.residentWidth || td.residentWidth > TABLE_SIZE - 8 ||
            !td.hotWidth || td.hotWidth > TABLE_SIZE || !td.hbmPhysicalBlocks ||
            td.hbmPhysicalBlocks > (INT32_MAX >> 7) || sources.GetValue(base + TOPK_CAPACITY - 1) < 0) {
            return;
        }
        const int32_t blocks = static_cast<int32_t>(td.hbmPhysicalBlocks);
        pageExtra_ = td.hbmPageStride - 128U * PACKED_KV_ROW_BYTES;
        // Borrow inputBuff1 (36 KiB) and inputBuff2 (32 KiB) once,
        // before the first raw MTE2. The result has a private 4 KiB buffer.
        auto src = work;
        auto slot = work[N];
        auto rp = work[2 * N];
        auto hp = work[3 * N];
        auto ri = work[4 * N];
        auto hi = work[5 * N];
        auto rb = work[6 * N];
        auto hb = work[7 * N];
        auto mask = work[8 * N];
        auto tr = tables;
        auto th = tables[TABLE_SIZE];
        constexpr event_t fence = static_cast<event_t>(6);
        PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::S_V>(fence);
        WaitFlag<HardEvent::S_V>(fence);

        const DataCopyExtParams halves{4, 256 * 4, 256 * 4, 0, 0};
        const DataCopyPadExtParams<int32_t> noPad{false, 0, 0, 0};
        DataCopyPad(src, sources[base + first], halves, noPad);
        DataCopyPad(slot, slots[base + first], halves, noPad);
        const uint8_t tail = static_cast<uint8_t>((8U - td.residentWidth % 8U) % 8U);
        DataCopyPad(tr, resident[uint64_t(batch) * td.residentTableStride],
            DataCopyExtParams{1, td.residentWidth * 4U, 0, 0, 0}, DataCopyPadExtParams<int32_t>{true, 0, tail, 0});
        DataCopyPad(th, hot[uint64_t(batch) * td.hotTableStride],
            DataCopyExtParams{1, td.hotWidth * 4U, 0, 0, 0}, noPad);
        SetFlag<HardEvent::MTE2_V>(fence);
        WaitFlag<HardEvent::MTE2_V>(fence);

        // Pages outside the Resident table map to a sentinel zero immediately
        // after it. A partial final DMA block already zero-padded this word.
        if (!tail) Duplicate(tr[td.residentWidth], int32_t{0}, 8);
        Maxs(src, src, int32_t{0}, N);
        Maxs(slot, slot, int32_t{0}, N);
        PipeBarrier<PIPE_V>();
        Mins(src, src, static_cast<int32_t>(td.residentWidth * 128U), N);
        Mins(slot, slot, static_cast<int32_t>(td.hotWidth * 128U - 1), N);
        PipeBarrier<PIPE_V>();
        ShiftRight(rp, src, int32_t{7}, N);
        ShiftRight(hp, slot, int32_t{7}, N);
        PipeBarrier<PIPE_V>();
        ShiftLeft(ri, rp, int32_t{2}, N);
        ShiftLeft(hi, hp, int32_t{2}, N);
        PipeBarrier<PIPE_V>();
        Gather(rb, tr, ri.ReinterpretCast<uint32_t>(), 0, N);
        Gather(hb, th, hi.ReinterpretCast<uint32_t>(), 0, N);
        PipeBarrier<PIPE_V>();
        Maxs(rb, rb, int32_t{0}, N);
        Maxs(hb, hb, int32_t{0}, N);
        PipeBarrier<PIPE_V>();
        Mins(rb, rb, blocks, N);
        Mins(hb, hb, blocks - 1, N);
        PipeBarrier<PIPE_V>();
        Sub(ri, rb, rp, N);
        Sub(hi, hb, hp, N);
        Mins(mask, rb, blocks - 1, N);
        PipeBarrier<PIPE_V>();
        Muls(ri, ri, int32_t{128}, N);
        Muls(hi, hi, int32_t{128}, N);
        Sub(mask, rb, mask, N);
        PipeBarrier<PIPE_V>();
        Add(src, src, ri, N);
        Add(slot, slot, hi, N);
        Mins(rb, rb, int32_t{1}, N);
        PipeBarrier<PIPE_V>();
        // mask = [rb >= blocks] - [rb > 0] -> -1 exactly for Resident.
        Sub(mask, mask, rb, N);
        Sub(ri, src, slot, N);
        PipeBarrier<PIPE_V>();
        And(ri.ReinterpretCast<uint16_t>(), ri.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), 2 * N);
        PipeBarrier<PIPE_V>();
        Add(out, slot, ri, N);
        SetFlag<HardEvent::V_S>(fence);
        WaitFlag<HardEvent::V_S>(fence);
        SetFlag<HardEvent::V_MTE2>(fence);
        WaitFlag<HardEvent::V_MTE2>(fence);
        rows_ = out;
        active_ = true;
    }

    __aicore__ inline bool Active() const { return active_; }

    __aicore__ inline void Load(LocalTensor<int8_t> raw, GlobalTensor<int8_t> &hbm, uint32_t first)
    {
        const DataCopyExtParams copy{1, PACKED_KV_ROW_BYTES, 0, 0, 0};
        const DataCopyPadExtParams<int8_t> pad{true, 0, KV_ROW_PADDING_BYTES, 0};
        // first is a source index, including any rotation applied to full tiles.
        auto phys = rows_[(first / 512) * 256 + first % 256];
        for (uint32_t j = 0; j < 32; j += 2) {
            const int64_t a = phys.GetValue(j);
            const int64_t b = phys.GetValue(j + 1);
            const int64_t offA = a * PACKED_KV_ROW_BYTES + (a >> 7) * pageExtra_;
            const int64_t offB = b * PACKED_KV_ROW_BYTES + (b >> 7) * pageExtra_;
            DataCopyPad(raw[j * ALIGNED_KV_ROW_BYTES], hbm[offA], copy, pad);
            DataCopyPad(raw[(j + 1) * ALIGNED_KV_ROW_BYTES], hbm[offB], copy, pad);
        }
    }

private:
    LocalTensor<int32_t> rows_;
    uint64_t pageExtra_ = 0;
    bool active_ = false;
};
} // namespace hisparse_detail
#endif
