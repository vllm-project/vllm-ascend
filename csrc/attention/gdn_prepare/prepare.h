// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <stdint.h>

namespace GdnPrepare {
constexpr uint32_t DIM = 128;
constexpr uint32_t BLOCK = 32;
// BF16, TP-local QKVZ and BA projections. All offsets are bytes.
struct Prepare {
    uintptr_t qkvz, ba, qkv, z, b, a, out;
    int64_t qkvzStride, baStride;
    uint32_t rows, qkvBytes, zBytes, gateBytes;
};
void LaunchPrepare(void *stream, Prepare t);
} // namespace GdnPrepare
