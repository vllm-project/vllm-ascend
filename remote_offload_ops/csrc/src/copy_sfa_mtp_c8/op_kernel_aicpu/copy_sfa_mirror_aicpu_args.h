// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace copy_sfa_aicpu {
constexpr uint64_t kAbi=0x4d49525243505532ULL; // MIRRCPU2 使用本地 CopySFA 回包视图。
constexpr uint32_t kStatusWords=8,kRecordBatch=128;
struct alignas(64) Status {
    uint64_t generation,error,records,layer;
    uint64_t waitNs,updateNs,cacheNs,totalNs;
};
struct Args {
    uint64_t abi,context,rows,generations,ticket,mirror,status,copyStatus;
    uint32_t batch,mirrorRows,mirrorStride,timeoutMs,profile,reserved;
};
static_assert(sizeof(Status)==64 && sizeof(Args)==88);
static_assert(offsetof(Args,batch)==64 && std::is_trivially_copyable<Args>::value);
} // namespace copy_sfa_aicpu

extern "C" uint32_t CopySfaMirrorAicpu(void* args);
