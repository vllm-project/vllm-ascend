// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>

namespace gdn_recoverssm {
// Aligned Commit uses 180.25 KiB plus six int32_t arrays of kMaxRows entries.
// 256 rows fit in the A3 192 KiB UB, while 512 rows exceed it by 256 bytes.
constexpr int32_t kMaxRows = 256;
constexpr int32_t kMaxValueHeads = 32;
constexpr int32_t kCubeCores = 24;
constexpr int32_t kVectorCores = 2 * kCubeCores;  // A3 MIX_AIC_1_2

constexpr int32_t kCachedLayers = 64;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kMaxWindow = 4;  // One input token plus up to three draft tokens.
constexpr int32_t kMetaWidth = 4;  // page, state offset, begin, end
constexpr int32_t kPackedRows = 2 * kMaxWindow;  // K followed by Q
constexpr int32_t kPackedElems = kPackedRows * kHeadDim;
constexpr int32_t kPaddedGateLanes = 4;  // Value heads per key head, padded for the gate layout.
constexpr int32_t kGateGroup = kMaxWindow * kPaddedGateLanes;
constexpr int32_t kBetaOffset = kGateGroup;
constexpr int32_t kKeyNormOffset = kBetaOffset + kGateGroup;
constexpr int32_t kQueryNormOffset = kKeyNormOffset + kMaxWindow;
constexpr int32_t kGateElems = kQueryNormOffset + kMaxWindow;
constexpr int32_t kBlockBytes = 32;
constexpr int32_t kFloatsPerBlock = kBlockBytes / sizeof(float);
constexpr int32_t kBlocksPerRepeat = 8;  // 256 bytes per vector instruction repeat
constexpr int32_t kVectorWidth = kBlocksPerRepeat * kFloatsPerBlock;
constexpr int32_t kDecayOffset = 2 * kHeadDim;
constexpr int32_t kRecordGmPitch = kDecayOffset + 1;
constexpr int32_t kRecordUbPitch =
    (kRecordGmPitch + kFloatsPerBlock - 1) / kFloatsPerBlock * kFloatsPerBlock;
constexpr int32_t kHeadUbPitch = kMaxWindow * kRecordUbPitch;

}  // namespace gdn_recoverssm
