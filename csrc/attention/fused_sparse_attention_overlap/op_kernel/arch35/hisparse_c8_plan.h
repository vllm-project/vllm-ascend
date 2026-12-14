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
    static constexpr int32_t DEVICE_HIT = -1;

public:
    struct HotWrite {
        uint32_t localRow;
        uint32_t deviceRow;
    };

    __aicore__ inline void Init(GM_ADDR host, GM_ADDR plan, uint32_t hostRows, uint32_t deviceRows, uint32_t stride)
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

    // Arch22 can use its normal device gather for an entire all-hit row.
    __aicore__ inline bool NeedsHost(int64_t query, int64_t topK, int64_t &planBase, int64_t first, int64_t last)
    {
        if (!Enabled()) return false;
        planBase = query * stride_;
        if (stride_ == topK) return true;
        const uint32_t lo = plan_.GetValue(planBase + topK);
        const uint32_t hi = plan_.GetValue(planBase + topK + 1);
        if ((lo | hi) == 0) return false;
        // Each bitmap byte covers eight 32-row groups. Fall back to the full query across byte boundaries.
        if (static_cast<uint64_t>(first) >= 2048 || ((first ^ last) >> 8) != 0) return true;
        const uint64_t groups = (static_cast<uint64_t>(hi) << 32) | lo;
        return ((groups >> ((first >> 5) & 56)) & 255u) != 0;
    }

    __aicore__ inline int32_t Source(int64_t offset) { return plan_.GetValue(offset); }

    __aicore__ inline bool LoadTile(int64_t query, int32_t topK, int32_t start, uint32_t count,
        AscendC::GlobalTensor<int32_t> indices, AscendC::LocalTensor<int32_t> indicesUb,
        AscendC::LocalTensor<int32_t> planUb)
    {
        const int64_t planOffset = query * stride_;
        if (stride_ != topK) {
            const int32_t firstGroup = start / GROUP_ROWS;
            const int32_t lastGroup = (start + count - 1) / GROUP_ROWS;
            // A 128-position tile never crosses a 1024-position bitmap word.
            const uint32_t word = plan_.GetValue(planOffset + topK + firstGroup / BITMAP_WORD_BITS);
            const uint32_t mask = ((1U << (lastGroup - firstGroup + 1)) - 1) << (firstGroup % BITMAP_WORD_BITS);
            if ((word & mask) == 0) {
                return false;
            }
        }
        const AscendC::DataCopyExtParams params{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int32_t> padding{};
        AscendC::DataCopyPad(indicesUb, indices[query * topK + start], params, padding);
        AscendC::DataCopyPad(planUb, plan_[planOffset + start], params, padding);
        Sync<AscendC::HardEvent::MTE2_S>();
        return true;
    }

    __aicore__ inline void CheckDeviceRow(int64_t &row, int32_t &source) const
    {
        if (row < 0) {
            row = -1;
            source = DEVICE_HIT;
        } else if (row >= deviceRows_) {
            // Keep the Cube tile length intact while preventing an out-of-range access or writeback.
            row = 0;
            source = DEVICE_HIT;
        }
    }

    // Negative entries below -1 are duplicate readers of the same Host row.
    // Only the resolver-designated writer modifies the shared device cache.
    // The packed row also contains BF16 and FP32 fields, so move it as bytes.
    __aicore__ inline void CopyRow(AscendC::LocalTensor<int8_t> packed, uint32_t localRow,
        AscendC::GlobalTensor<int8_t> key, int64_t deviceRow, int32_t source,
        HotWrite *writes, uint32_t &writeCount, bool &writesDeviceZero)
    {
        const int64_t hostRow = source >= 0 ? source : -2 - static_cast<int64_t>(source);
        const bool readHost = source != DEVICE_HIT && hostRow >= 0 && hostRow < hostRows_;
        const auto input = readHost ? host_[hostRow * PACKED_BYTES] : key[deviceRow * PACKED_BYTES];
        const AscendC::DataCopyExtParams params{1, PACKED_BYTES, 0, 0, 0};
        const AscendC::DataCopyPadExtParams<int8_t> padding{true, 0, LOCAL_ROW_BYTES - PACKED_BYTES, 0};
        AscendC::DataCopyPad(packed[localRow * LOCAL_ROW_BYTES], input, params, padding);
        if (readHost && source >= 0) {
            writes[writeCount++] = {localRow, static_cast<uint32_t>(deviceRow)};
            writesDeviceZero |= deviceRow == 0;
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
