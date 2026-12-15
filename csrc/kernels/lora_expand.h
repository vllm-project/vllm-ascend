// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"
#include "types.h"

// Keep the generated entry points and launch dispatch in sync for both Expand kernels.
// Each pair specifies the weight and output types, respectively.
#if defined(ASCEND_PLATFORM_310P) || (defined(__CCE_AICORE__) && __CCE_AICORE__ < 220)
#define VLLM_LORA_EXPAND_TYPES(M) M(FP16, half, FP16, half) M(FP16, half, FP32, float)
#else
#define VLLM_LORA_EXPAND_TYPES(M)          \
    M(FP16, half, FP16, half)              \
    M(FP16, half, BF16, bfloat16_t)        \
    M(FP16, half, FP32, float)             \
    M(BF16, bfloat16_t, FP16, half)        \
    M(BF16, bfloat16_t, BF16, bfloat16_t)  \
    M(BF16, bfloat16_t, FP32, float)
#endif

namespace vllm_ascend {
template <typename T>
__aicore__ inline void LoraExpandAdd(AscendC::LocalTensor<T> out, AscendC::LocalTensor<T> base,
                                     AscendC::LocalTensor<float> delta,
                                     AscendC::TBuf<AscendC::QuePosition::VECCALC>& scratch, int32_t count)
{
    // Round only the final sum. A low-precision delta can change the winning class.
    if constexpr (std::is_same_v<T, float>) {
        Add(out, delta, base, count);
    } else {
        auto baseFP32 = scratch.Get<float>();
        Cast(baseFP32, base, AscendC::RoundMode::CAST_NONE, count);
        AscendC::PipeBarrier<PIPE_V>();
        Add(delta, delta, baseFP32, count);
        AscendC::PipeBarrier<PIPE_V>();
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 200)
        // 310P mis-computes CAST_RINT for float to half. CAST_NONE rounds to nearest even.
        Cast(out, delta, AscendC::RoundMode::CAST_NONE, count);
#else
        Cast(out, delta, AscendC::RoundMode::CAST_RINT, count);
#endif
    }
    AscendC::PipeBarrier<PIPE_V>();
}
} // namespace vllm_ascend
