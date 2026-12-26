/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef HISPARSE_C8_PLAN_ARCH35_H
#define HISPARSE_C8_PLAN_ARCH35_H

#include "kernel_operator.h"

namespace BaseApi {

class HiSparseC8Plan {
    static constexpr int32_t GROUP_ROWS = 32;
    static constexpr int32_t BITMAP_WORD_BITS = 32;
    static constexpr uint32_t PACKED_BYTES = 656;
    static constexpr uint32_t LOCAL_ROW_BYTES = 672;

public:
    static constexpr int32_t DEVICE_HIT = -1;

    struct Pair {
        int64_t row0;
        int64_t row1;
        int32_t source0 = DEVICE_HIT;
        int32_t source1 = DEVICE_HIT;
    };

    struct HotWrite {
        uint32_t localRow;
        uint32_t deviceRow;
    };

    __aicore__ inline void Init(__gm__ uint8_t *host, __gm__ uint8_t *plan, uint32_t hostRows, uint32_t deviceRows, uint32_t stride)
    {
        if (hostRows != 0 && deviceRows != 0 && host != nullptr && plan != nullptr) {
            hostRows_ = hostRows;
            deviceRows_ = deviceRows;
            stride_ = stride;
            host_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(host));
            plan_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(plan));
        }
    }

    __aicore__ inline bool Enabled() const { return stride_ != 0; }

    __aicore__ inline bool LoadTile(int64_t query, int32_t topK, int32_t start, uint32_t count,
        AscendC::GlobalTensor<int32_t> indices, AscendC::LocalTensor<int32_t> indicesUb,
        AscendC::LocalTensor<int32_t> planUb)
    {
        const int64_t planOffset = query * stride_;
        const int32_t firstGroup = start / GROUP_ROWS;
        const int32_t lastGroup = (start + count - 1) / GROUP_ROWS;
        // A 128-position tile never crosses a 1024-position bitmap word.
        const uint32_t word = plan_.GetValue(planOffset + topK + firstGroup / BITMAP_WORD_BITS);
        // Both shifts stay in [0, 31], including when every bit in a word is set.
        const uint32_t mask = (UINT32_MAX << (firstGroup % BITMAP_WORD_BITS)) &
            (UINT32_MAX >> (BITMAP_WORD_BITS - 1 - lastGroup % BITMAP_WORD_BITS));
        if ((word & mask) == 0) {
            return false;
        }
        const AscendC::DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int32_t> padding{};
        AscendC::DataCopyPad(indicesUb, indices[query * topK + start], params, padding);
        AscendC::DataCopyPad(planUb, plan_[planOffset + start], params, padding);
        Sync<AscendC::HardEvent::MTE2_S>();
        return true;
    }

    __aicore__ inline void LookupPair(Pair &pair, bool next, bool tileReadsHost,
        AscendC::GlobalTensor<int32_t> indices, int64_t position, AscendC::LocalTensor<int32_t> indicesUb,
        AscendC::LocalTensor<int32_t> planUb, int64_t localPosition) const
    {
        if (tileReadsHost) {
            pair.row0 = indicesUb.GetValue(localPosition);
            pair.row1 = next ? indicesUb.GetValue(localPosition + 1) : -1;
            pair.source0 = planUb.GetValue(localPosition);
            pair.source1 = next ? planUb.GetValue(localPosition + 1) : DEVICE_HIT;
        } else {
            pair.row0 = indices.GetValue(position);
            pair.row1 = next ? indices.GetValue(position + 1) : -1;
        }
        // Cube and Vector already agreed on the valid prefix. Silently dropping
        // a bad row here would change the softmax denominator on only one side.
        if (static_cast<uint64_t>(pair.row0) >= deviceRows_ ||
            (next && static_cast<uint64_t>(pair.row1) >= deviceRows_)) {
            pair.row0 = pair.row1 = -1;
            AscendC::Trap();
        }
    }

    __aicore__ inline bool ValidSource(int32_t source) const
    {
        // Hits (-1), writers [0,H) and duplicates (-2-h) form one inclusive range.
        return source >= -1 - static_cast<int64_t>(hostRows_) && source < static_cast<int64_t>(hostRows_);
    }

    __aicore__ inline uint32_t CopyPair(AscendC::LocalTensor<int8_t> packed, uint32_t localRow,
        AscendC::GlobalTensor<int8_t> key, const Pair &pair, HotWrite *writes, uint32_t &writeCount)
    {
        // Device-only pairs bypass CopyPair. Check both sources before issuing either copy.
        if (!ValidSource(pair.source0) || !ValidSource(pair.source1)) {
            AscendC::Trap();
            return 0;
        }
        uint32_t rows = 0;
        if (pair.row0 >= 0) {
            CopyRow(packed, localRow, key, pair.row0, pair.source0, writes, writeCount);
            ++rows;
        }
        if (pair.row1 >= 0) {
            CopyRow(packed, localRow + rows, key, pair.row1, pair.source1, writes, writeCount);
            ++rows;
        }
        return rows;
    }

    // Negative entries below -1 are duplicate readers of the same Host row.
    // Only the resolver-designated writer modifies the shared device cache.
    // The packed row also contains BF16 and FP32 fields, so move it as bytes.
    __aicore__ inline void CopyRow(AscendC::LocalTensor<int8_t> packed, uint32_t localRow,
        AscendC::GlobalTensor<int8_t> key, int64_t deviceRow, int32_t source,
        HotWrite *writes, uint32_t &writeCount)
    {
        const int64_t hostRow = source >= 0 ? source : -2 - static_cast<int64_t>(source);
        const bool readHost = source != DEVICE_HIT;
        const auto input = readHost ? host_[hostRow * PACKED_BYTES] : key[deviceRow * PACKED_BYTES];
        const AscendC::DataCopyExtParams params{1, PACKED_BYTES, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int8_t> padding{true, 0, LOCAL_ROW_BYTES - PACKED_BYTES, 0};
        AscendC::DataCopyPad(packed[localRow * LOCAL_ROW_BYTES], input, params, padding);
        if (readHost && source >= 0) {
            writes[writeCount++] = {localRow, static_cast<uint32_t>(deviceRow)};
        }
    }

    __aicore__ inline void WriteBack(AscendC::GlobalTensor<int8_t> key, AscendC::LocalTensor<int8_t> packed,
        const HotWrite *writes, uint32_t writeCount)
    {
        Sync<AscendC::HardEvent::MTE2_MTE3>();
        const AscendC::DataCopyExtParams params{1, PACKED_BYTES, 0, 0, 0};
        for (uint32_t i = 0; i < writeCount; ++i) {
            const auto &write = writes[i];
            AscendC::DataCopyPad(key[static_cast<uint64_t>(write.deviceRow) * PACKED_BYTES],
                packed[write.localRow * LOCAL_ROW_BYTES], params);
        }
    }

    template <AscendC::HardEvent Event>
    __aicore__ inline static void Sync()
    {
        const auto id = GetTPipePtr()->FetchEventID(Event);
        AscendC::SetFlag<Event>(id);
        AscendC::WaitFlag<Event>(id);
    }

private:
    AscendC::GlobalTensor<int8_t> host_;
    AscendC::GlobalTensor<int32_t> plan_;
    uint32_t hostRows_ = 0;
    uint32_t deviceRows_ = 0;
    uint32_t stride_ = 0;
};

} // namespace BaseApi
#endif
