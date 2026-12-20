#pragma once
#include <cstdint>

namespace copy_sfa_hisparse {
#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__)
#define HISPARSE_CONTRACT __aicore__ inline
#else
#define HISPARSE_CONTRACT constexpr
#endif
constexpr int TopKCapacity = 2048, CopyCapacity = 32768;
// Maximum per-request union for interleaved refill. A larger union serializes the active batch.
constexpr int FusedCapacity = 1024;
constexpr int MaxRoutes = 16;
HISPARSE_CONTRACT bool IsPadding(int previous, int end) { return end == 0 || end == previous; }
HISPARSE_CONTRACT bool IsPageSize(int64_t page) {
    return page > 0 && page <= 4096 && (page & (page - 1)) == 0;
}
HISPARSE_CONTRACT bool IsResidentPage(int32_t page, int32_t nullValue, int64_t blocks) {
    return page >= 0 && page != nullValue && page < blocks;
}
HISPARSE_CONTRACT int64_t PackedOffset(int32_t page, int row, int64_t stride) {
    return int64_t(page) * stride + int64_t(row) * 656;
}
#undef HISPARSE_CONTRACT
}
