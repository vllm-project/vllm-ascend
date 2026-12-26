// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstdint>
#include <cstring>
#ifdef _OPENMP
  #include <omp.h>
#endif

namespace engram_pair79 {
constexpr int kWidth = 256;
constexpr int kGroups = 8;
constexpr int kRowBytes = 224;
constexpr int kInvalidCode = 1;
constexpr int kInvalidScale = 2;

// Adjacent values share a group scale. Their two base-79 ranks fit in 13 bits.
// Arrange 128 pairs as two vector lanes of 64 pairs each:
//   [0, 128)   64 words: low 12 bits of pair j and low nibble of pair j+64
//   [128, 192) bits 4..11 of pair j+64
//   [192, 208) bit 12 of each pair, in VSEL mask order
//   [208, 224) eight exact FP16 scales
inline int PackRows(const int8_t* codes, const uint8_t* exponents, uint8_t* out, int64_t rows) {
  uint8_t rank[256];
  std::memset(rank, 0xff, sizeof(rank));
  // Magnitudes 0..15, then 16..30 by 2, 32..60 by 4, 64..120 by 8.
  for (int i = 0; i < 40; ++i) {
    const int value = i < 16 ? i : (8 + i % 8) << (i / 8 - 1);
    rank[value] = 39 + i;
    rank[static_cast<uint8_t>(-value)] = 39 - i;
  }
  int invalid = 0;
#ifdef _OPENMP
  // Multiple TP ranks may be streaming shards simultaneously.
  const int threads = omp_get_max_threads() < 6 ? omp_get_max_threads() : 6;
  #pragma omp parallel for num_threads(threads) schedule(static) reduction(| : invalid)
#endif
  for (int64_t i = 0; i < rows; ++i) {
    const auto* src = reinterpret_cast<const uint8_t*>(codes + i * kWidth);
    auto* row = out + i * kRowBytes;
    uint16_t pairs[128];
    uint8_t seen = 0;
    for (int j = 0; j < 128; ++j) {
      const uint8_t a = rank[src[2 * j]];
      const uint8_t b = rank[src[2 * j + 1]];
      seen |= a | b;
      pairs[j] = a * 79 + b;
    }
    if (seen & 128) {
      invalid |= kInvalidCode;
      continue;
    }
    for (int j = 0; j < 64; ++j) {
      const uint16_t word = (pairs[j] & 4095) | ((pairs[j + 64] & 15) << 12);
      std::memcpy(row + 2 * j, &word, sizeof(word));
      row[128 + j] = static_cast<uint8_t>(pairs[j + 64] >> 4);
    }
    for (int j = 0; j < 16; ++j) {
      unsigned mask = 0;
      for (int k = 0; k < 8; ++k) {
        mask |= (pairs[8 * j + k] >> 12) << k;
      }
      row[192 + j] = static_cast<uint8_t>(mask);
    }
    for (int g = 0; g < kGroups; ++g) {
      // e - 127 in [-14, 9] keeps nonzero products normal and finite
      // even for magnitude 1 or 120. The FP16 exponent bias is 15.
      const unsigned e = exponents[i * kGroups + g];
      if (e < 113 || e > 136) {
        invalid |= kInvalidScale;
        continue;
      }
      const uint16_t scale = static_cast<uint16_t>((e - 112) << 10);
      std::memcpy(row + 208 + 2 * g, &scale, sizeof(scale));
    }
  }
  return invalid;
}
}  // namespace engram_pair79
