// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace ascend_moonep::mxfp8 {

constexpr uint32_t kGroup = 32;
constexpr uint32_t kMaxHidden = 16384;
constexpr uint32_t kRowSlack = 128;
constexpr uint32_t kMaxPacketBytes = kMaxHidden + kMaxHidden / kGroup;

__aicore__ inline uint32_t LogicalHidden(uint32_t packet_bytes) {
    return packet_bytes / (kGroup + 1) * kGroup;
}

__aicore__ inline void LoadPacket(
    AscendC::LocalTensor<uint8_t> staging,
    AscendC::GlobalTensor<uint8_t> activation,
    AscendC::GlobalTensor<uint8_t> scales,
    uint32_t hidden) {
    AscendC::DataCopy(staging, activation, hidden);
    AscendC::DataCopy(staging[hidden], scales, hidden / kGroup);
}

// Symmetric receive storage is [capacity,H] activation bytes followed by
// [capacity,H/32] scale bytes. Both planes use the same planned row index.
__aicore__ inline GM_ADDR ScalePlane(GM_ADDR receive, uint64_t capacity, uint32_t hidden) {
    return receive + capacity * hidden;
}

// The grouped-matmul tile may read one M block past the valid prefix.
__aicore__ inline uint32_t BoundedRows(uint32_t capacity, GM_ADDR rows_gm) {
    if (rows_gm == nullptr) {
        return capacity;
    }
    AscendC::GlobalTensor<int32_t> row_bound;
    row_bound.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rows_gm), 1);
    const int32_t bound = row_bound.GetValue(0);
    const uint32_t valid = bound > 0 ? static_cast<uint32_t>(bound) : 0U;
    return valid >= capacity || capacity - valid < kRowSlack ? capacity : valid + kRowSlack;
}

// Copy a dense byte plane through UB, partitioned across AIVs.
__aicore__ inline void CopyPlane(AscendC::LocalTensor<uint8_t> staging, GM_ADDR dest,
                                 GM_ADDR source, uint64_t bytes, uint32_t blocks) {
    using namespace AscendC;
    if (dest == source) return;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(source);
    dst.SetGlobalBuffer(dest);
    constexpr uint32_t chunk = kMaxHidden;
    for (uint64_t offset = static_cast<uint64_t>(GetBlockIdx()) * chunk; offset < bytes;
         offset += static_cast<uint64_t>(blocks) * chunk) {
        const uint32_t count = bytes - offset < chunk ? static_cast<uint32_t>(bytes - offset) : chunk;
        DataCopy(staging, src[offset], count);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(dst[offset], staging, count);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// Buffer uses aliases; low-level callers can supply independent output storage.
__aicore__ inline void CopySeparateOutputs(AscendC::LocalTensor<uint8_t> staging, GM_ADDR x,
    GM_ADDR scales, GM_ADDR receive, GM_ADDR scale_plane, GM_ADDR bound, uint32_t capacity,
    uint32_t hidden, uint32_t blocks) {
    if (x == receive && scales == scale_plane) return;
    const uint64_t rows = BoundedRows(capacity, bound);
    CopyPlane(staging, x, receive, rows * hidden, blocks);
    CopyPlane(staging, scales, scale_plane, rows * (hidden / kGroup), blocks);
}

}  // namespace ascend_moonep::mxfp8
