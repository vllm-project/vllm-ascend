// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int launch_mega_post_sfa_gate(void* stream, void* attnOut, void* gateRaw, void* sendBuf, uint32_t tLocal,
                                         uint32_t tpSize, uint32_t chunkSize, uint32_t gateCap, uint32_t oCap);
