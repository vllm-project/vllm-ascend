// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#if defined(__CCE_AICORE__)
#define GDN_INLINE __aicore__ inline
#else
#define GDN_INLINE inline
#endif

namespace chunk_gdn {
constexpr int CHUNK = 64, DIM = 128, KH = 8, VH = 24, CORES = 24, MAX_SEQS = 128;
struct Params {
    int tokens, chunks, sequences, norm;
    int stride[12];
    int ends[MAX_SEQS + 1], offsets[MAX_SEQS + 1];
};
// All offsets are bytes, shared by host budgeting and device views.
struct Workspace {
    int64_t qp, kp, u, w, gc, gram, lower, inv, coef, cross, uraw, wraw;
    int64_t shalf, proj, nv, decay, delta, inter, qk, attention, intra, bytes;
    GDN_INLINE int64_t take(int64_t n) { auto p = bytes; bytes += n; return p; }
    GDN_INLINE explicit Workspace(int nc) : bytes(0) {
        qp = take(KH * int64_t(nc) * CHUNK * DIM * 2); kp = take(KH * int64_t(nc) * CHUNK * DIM * 2);
        u = take(VH * int64_t(nc) * CHUNK * DIM * 2); w = take(VH * int64_t(nc) * CHUNK * DIM * 2);
        gc = take(VH * int64_t(nc) * CHUNK * 4); gram = take(CORES * 2 * CHUNK * CHUNK * 4);
        lower = take(CORES * 6 * CHUNK * CHUNK * 4); inv = take(CORES * 6 * CHUNK * CHUNK * 4);
        coef = take(CORES * 6 * CHUNK * CHUNK * 2); cross = take(CORES * 6 * 32 * 32 * 4);
        uraw = take(CORES * 6 * CHUNK * DIM * 2); wraw = take(CORES * 6 * CHUNK * DIM * 2);
        shalf = take(CORES * DIM * DIM * 2); proj = take(CORES * CHUNK * DIM * 4);
        nv = take(CORES * CHUNK * DIM * 2); decay = take(CORES * CHUNK * DIM * 2);
        delta = take(CORES * DIM * DIM * 4); inter = take(CORES * 2 * CHUNK * DIM * 4);
        qk = take(CORES * CHUNK * CHUNK * 4); attention = take(CORES * CHUNK * CHUNK * 2);
        intra = take(CORES * CHUNK * DIM * 4);
    }
};
}  // namespace chunk_gdn
