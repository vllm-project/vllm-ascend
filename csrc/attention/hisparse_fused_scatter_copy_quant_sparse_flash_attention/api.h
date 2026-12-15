#pragma once
#include <cstdint>

// Host-only, stable plain-data boundary. No generated DSL call frame or runtime.
struct CopySfaPipelineTensor {
    void* data;
    int64_t shape[4];
    int64_t stride[4];
};
constexpr int64_t CopySfaPipelineWorkspaceBytes(int64_t queries) {
    // One private mapping row per query plus one gap per AIC. No dequant GM scratch.
    return (queries + 32) * 2048 * sizeof(int32_t);
}

// Host ABI. Resident null is a scalar attribute; all tensor metadata stays on NPU.
constexpr int64_t CopySfaHisparseWorkspaceBytes(int64_t /*batch*/, int64_t queries) {
    return CopySfaPipelineWorkspaceBytes(queries);
}
extern "C" int32_t HisparseFusedScatterCopyQuantSparseFlashAttentionLaunch(void* stream,
    const CopySfaPipelineTensor* tensors, int32_t residentNull, float scale);
