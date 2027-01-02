// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace copy_sfa {
// 本地 fixture 持有的只读回包视图。初始化后地址固定，直到所有消费完成。
struct alignas(64) ReplyView {
    uint64_t replies;
    uint64_t completions;
    uint64_t period;
    uint32_t batch;
    uint32_t layers;
    uint32_t slots;
    uint32_t sourceCapacity;
};
static_assert(sizeof(ReplyView) == 64);
constexpr uint32_t kProfileWords = 32;
} // namespace copy_sfa
