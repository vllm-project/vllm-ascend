// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Copyright (c) 2026 ChunkGDN TileLang experiment contributors.
// The batched 16x16 inverse and fixed reduction tree follow the BSD-3-Clause
// arch22 Prepare vector implementation in flashserve/flash-linear-attention-npu
// at 7b0b1b7. This is a local TileLang vector primitive, not an installed ACLNN op.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its contributors
//    may be used to endorse or promote products derived from this software
//    without specific prior written permission.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

// Batch independent strict-lower 16x16 matrices; Batch is 12.
// The result contains (I+L)^-1 and retains FP32 precision.
template <int Batch>
__aicore__ inline void tl_gdn_solve16_batch(AscendC::LocalTensor<float> leaf, AscendC::LocalTensor<float> selected,
                                              AscendC::LocalTensor<float> product) {
  static_assert(Batch == 12);
  AscendC::Muls(leaf, leaf, -1.0f, Batch * 256);
  AscendC::PipeBarrier<PIPE_V>();
  for (int row = 2; row < 16; ++row) {
    AscendC::DataCopy(selected, leaf[row * 16], {Batch, 2, 30, 0});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Brcb(product, selected, Batch * 2, {2, 16});
    AscendC::Brcb(product[8], selected, Batch * 2, {2, 16});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(product, leaf, product, Batch * 256);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[128], 64, Batch, {1, 1, 1, 32, 32, 32});
    AscendC::Add(product[64], product[64], product[192], 64, Batch, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[64], 64, Batch, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[32], 32, Batch, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(product, product, product[16], 16, Batch, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(leaf[row * 16], leaf[row * 16], product, 16, Batch, {1, 1, 1, 32, 32, 32});
    AscendC::PipeBarrier<PIPE_V>();
  }
  for (int group = 0; group < 4; ++group) {
    uint64_t mask[2] = {0x0008000400020001ULL << (4 * group), 0};
    AscendC::Duplicate(leaf[group * 64], 1.0f, mask, Batch, 1, 32);
  }
  AscendC::PipeBarrier<PIPE_V>();
}

// SPDX-License-Identifier: Apache-2.0
// Three head columns share one 32-byte-padded token row. Padded columns are zero.
// Sequential FP32 addition follows the native recurrence's inclusive gate sum.
__aicore__ inline void tl_gdn_prefix_row8(AscendC::LocalTensor<float> rows) {
  AscendC::PipeBarrier<PIPE_V>();
  for (int row = 1; row < 64; ++row) {
    AscendC::Add(rows[row * 8], rows[row * 8], rows[(row - 1) * 8], 8);
    AscendC::PipeBarrier<PIPE_V>();
  }
}

// SPDX-License-Identifier: Apache-2.0
// A3-only TileLang local lowering primitive. Preserves the validated FP32 arithmetic and rounding boundaries.
// This scope owns Cube event IDs 4/5 (banks/outputs) and 6 (L0/compute).
// No generated Cube instructions are interleaved within the owned scope.

namespace gdn_prefetch {
using namespace AscendC;
constexpr int kRatio = 3;
constexpr int kKeyHeads = 8;
constexpr int kKeyHeadsPerTask = 2;
constexpr int kTasksPerChunk = kKeyHeads / kKeyHeadsPerTask;
constexpr int kSiblings = kKeyHeadsPerTask * kRatio;
constexpr int kFirst = kRatio - 1;
constexpr FixpipeConfig kND = {CO2Layout::ROW_MAJOR, false};
constexpr FixpipeConfig kNZ = {CO2Layout::NZ, false};

template <HardEvent E>
__aicore__ inline void fence(event_t e = static_cast<event_t>(6)) {
  SetFlag<E>(e);
  WaitFlag<E>(e);
}
__aicore__ inline int head(int p) {
  // Ratio3 retains the measured 2+1 publication order.
  return p < 2 * kFirst ? (p / kFirst) * kRatio + p % kFirst
                         : (p - 2 * kFirst) * kRatio + kFirst;
}
__aicore__ inline void initialize() {
  SetFlag<HardEvent::M_MTE1>(6);
  for (int b = 0; b < 2; ++b) {
    SetFlag<HardEvent::MTE1_MTE2>(4 + b);
    SetFlag<HardEvent::FIX_M>(4 + b);
  }
}
__aicore__ inline void drain() {
  WaitFlag<HardEvent::M_MTE1>(6);
  for (int b = 0; b < 2; ++b) {
    WaitFlag<HardEvent::MTE1_MTE2>(4 + b);
    WaitFlag<HardEvent::FIX_M>(4 + b);
  }
}

template <typename T, int M, int N, int K>
__aicore__ inline void multiply(LocalTensor<T> a, LocalTensor<T> b, LocalTensor<float> c, TBuf<TPosition::A2>& la,
                                TBuf<TPosition::B2>& lb, int releaseBank = -1) {
  WaitFlag<HardEvent::M_MTE1>(6);
  auto a0 = la.Get<T>();
  auto b0 = lb.Get<T>();
  tl::ascend::copy_l1_to_l0a<T, M, K>(a0, a, M, K);
  tl::ascend::copy_l1_to_l0b<T, K, N>(b0, b, K, N);
  // The last MTE1 read releases L1, independently of MMAD/FIX completion.
  if (releaseBank >= 0) SetFlag<HardEvent::MTE1_MTE2>(4 + releaseBank);
  fence<HardEvent::MTE1_M>();
  tl::ascend::mma<T, float, M, N>(a0, b0, c, true, K);
  SetFlag<HardEvent::M_MTE1>(6);
  fence<HardEvent::M_FIX>();
}

template <int Pass>
__aicore__ inline void prefetch_small(int position, int block, GlobalTensor<float> inv, GlobalTensor<float> lower,
                                      GlobalTensor<float> cross, TBuf<TPosition::A1>& l1) {
  int bank = position & 1;
  int h = head(position);
  WaitFlag<HardEvent::MTE1_MTE2>(4 + bank);
  auto a = l1.GetWithOffset<float>(1024, 65536 + bank * 8192);
  auto b = l1.GetWithOffset<float>(1024, 69632 + bank * 8192);
  int off = block * (kSiblings * 4096) + h * 4096;
  if constexpr (Pass < 2) {
    for (int half = 0; half < 2; ++half) {
      if constexpr (Pass == 0) {
        tl::ascend::copy_gm_to_l1<float, 32, 16>(a[half * 128], inv[off + half * 2080 + 1040], 64, 16, 16, false);
        tl::ascend::copy_gm_to_l1<float, 16, 32>(b[half * 256], lower[off + half * 2080 + 1024], 64, 16, 16, false);
      } else {
        tl::ascend::copy_gm_to_l1<float, 32, 16>(a[half * 128], cross[block * (kSiblings * 1024) + h * 1024 + half * 528], 32, 16, 16,
                                                 false);
        tl::ascend::copy_gm_to_l1<float, 16, 32>(b[half * 256], inv[off + half * 2080], 64, 16, 16, false);
      }
    }
  } else {
    tl::ascend::copy_gm_to_l1<float, 32, 32>(a, inv[off + 2080], 64, 32, 32, true);
    tl::ascend::copy_gm_to_l1<float, 32, 32>(b, lower[off + 2048], 64, 32, 32, true);
  }
  // Publish BEFORE issuing the next bank's DMA; wait only for this version.
  SetFlag<HardEvent::MTE2_MTE1>(4 + bank);
}

__aicore__ inline void store_inverse(GlobalTensor<float> inv, GlobalTensor<bfloat16_t> coef, LocalTensor<float> c) {
  FixpipeParamsV220 p;
  p.nSize = 16;
  p.mSize = 16;
  p.srcStride = 32;
  p.dstStride = 64;
  p.ndNum = 2;
  p.srcNdStride = 3;
  p.dstNdStride = 2080;
  p.quantPre = QuantMode_t::NoQuant;
  Fixpipe<float, float, kND>(inv[1024], c, p);
  p.quantPre = QuantMode_t::F322BF16;
  Fixpipe<bfloat16_t, float, kND>(coef[1024], c, p);
}

template <int Pass>
__aicore__ inline void small_pass(int block, GlobalTensor<float> inv, GlobalTensor<float> lower,
                                  GlobalTensor<float> cross, GlobalTensor<bfloat16_t> coef, TBuf<TPosition::A1>& l1,
                                  TBuf<TPosition::CO1>& lc, TBuf<TPosition::A2>& la, TBuf<TPosition::B2>& lb) {
  initialize();
  prefetch_small<Pass>(0, block, inv, lower, cross, l1);
  for (int p = 0; p < kSiblings; ++p) {
    if (p + 1 < kSiblings) {
      if constexpr (Pass == 0) {
        if (p + 1 == 4) CrossCoreWaitFlag(4);
      }
      prefetch_small<Pass>(p + 1, block, inv, lower, cross, l1);
    }
    int bank = p & 1;
    int h = head(p);
    WaitFlag<HardEvent::MTE2_MTE1>(4 + bank);
    WaitFlag<HardEvent::FIX_M>(4 + bank);
    auto a = l1.GetWithOffset<float>(1024, 65536 + bank * 8192);
    auto b = l1.GetWithOffset<float>(1024, 69632 + bank * 8192);
    auto c = lc.GetWithOffset<float>(1024, bank ? 57344 : 0);
    if constexpr (Pass < 2)
      multiply<float, 32, 32, 16>(a, b, c, la, lb, bank);
    else
      multiply<float, 32, 32, 32>(a, b, c, la, lb, bank);
    if constexpr (Pass == 1)
      store_inverse(inv[block * (kSiblings * 4096) + h * 4096], coef[block * (kSiblings * 4096) + h * 4096], c);
    else
      tl::ascend::copy_l0c_to_gm<float, float, Catlass::layout::RowMajor, 32, 32, 0>(cross[block * (kSiblings * 1024) + h * 1024], c,
                                                                                     32, 32, 32, 0);
    SetFlag<HardEvent::FIX_M>(4 + bank);
  }
  drain();
  fence<HardEvent::FIX_MTE2>();  // GM dependencies between solve passes.
}

__aicore__ inline void prefetch_rhs(int position, int block, int hb, int c, int64_t nc, GlobalTensor<float> inv,
                                    GlobalTensor<float> cross, GlobalTensor<bfloat16_t> coef,
                                    GlobalTensor<bfloat16_t> u, GlobalTensor<bfloat16_t> w, TBuf<TPosition::A1>& l1) {
  int bank = position & 1;
  int h = head(position);
  int base = 81920 + bank * 49152;
  WaitFlag<HardEvent::MTE1_MTE2>(4 + bank);
  auto al = l1.GetWithOffset<bfloat16_t>(4096, base);
  auto mid = l1.GetWithOffset<float>(1024, base + 8192);
  auto d0 = l1.GetWithOffset<float>(1024, base + 12288);
  auto ul = l1.GetWithOffset<bfloat16_t>(8192, base + 16384);
  auto wl = l1.GetWithOffset<bfloat16_t>(8192, base + 32768);
  int off = block * (kSiblings * 4096) + h * 4096;
  int64_t rhs = (int64_t(block) * kSiblings + h) * 8192;
  tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 64>(al, coef[off], 64, 64, 64, true);
  tl::ascend::copy_gm_to_l1<float, 32, 32>(mid, cross[block * (kSiblings * 1024) + h * 1024], 32, 32, 32, true);
  tl::ascend::copy_gm_to_l1<float, 32, 32>(d0, inv[off], 64, 32, 32, true);
  // Compact per-core RHS slots remain live until this task is drained.
  tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 128>(ul, u[rhs], 128, 64, 128, true);
  tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 128>(wl, w[rhs], 128, 64, 128, true);
  SetFlag<HardEvent::MTE2_MTE1>(4 + bank);
  SetFlag<HardEvent::MTE2_FIX>(4 + bank);
}

__aicore__ inline void rhs_pass(int block, int hb, int c, int64_t nc, GlobalTensor<float> inv,
                                GlobalTensor<float> cross, GlobalTensor<bfloat16_t> coef, GlobalTensor<bfloat16_t> u,
                                GlobalTensor<bfloat16_t> w, GlobalTensor<bfloat16_t> u_raw,
                                GlobalTensor<bfloat16_t> w_raw, TBuf<TPosition::A1>& l1, TBuf<TPosition::CO1>& lc,
                                TBuf<TPosition::A2>& la, TBuf<TPosition::B2>& lb) {
  CrossCoreWaitFlag(3);
  initialize();
  prefetch_rhs(0, block, hb, c, nc, inv, cross, coef, u_raw, w_raw, l1);
  for (int p = 0; p < kSiblings; ++p) {
    if (p + 1 < kSiblings) {
      if (p + 1 == 4) CrossCoreWaitFlag(5);
      prefetch_rhs(p + 1, block, hb, c, nc, inv, cross, coef, u_raw, w_raw, l1);
    }
    int bank = p & 1;
    int h = head(p);
    int base = 81920 + bank * 49152;
    WaitFlag<HardEvent::MTE2_MTE1>(4 + bank);
    auto al = l1.GetWithOffset<bfloat16_t>(4096, base);
    auto mid = l1.GetWithOffset<float>(1024, base + 8192);
    auto d0 = l1.GetWithOffset<float>(1024, base + 12288);
    auto ul = l1.GetWithOffset<bfloat16_t>(8192, base + 16384);
    auto wl = l1.GetWithOffset<bfloat16_t>(8192, base + 32768);
    auto sc = lc.GetWithOffset<float>(1024, 0);
    multiply<float, 32, 32, 32>(mid, d0, sc, la, lb);
    WaitFlag<HardEvent::MTE2_FIX>(4 + bank);
    FixpipeParamsV220 par;
    par.nSize = 32;
    par.mSize = 32;
    par.srcStride = 32;
    par.dstStride = 64;
    par.ndNum = 1;
    par.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, kNZ>(al[512], sc, par);
    fence<HardEvent::FIX_MTE1>();
    fence<HardEvent::FIX_M>();  // exact lifetime of reused small accumulator.
    int64_t off = (int64_t(hb + h) * nc + c) * 8192;
    auto cu = lc.GetWithOffset<float>(8192, 20480);
    auto cw = lc.GetWithOffset<float>(8192, 65536);
    WaitFlag<HardEvent::FIX_M>(4);
    multiply<bfloat16_t, 64, 128, 64>(al, ul, cu, la, lb);
    tl::ascend::copy_l0c_to_gm<float, bfloat16_t, Catlass::layout::RowMajor, 64, 128, 0>(u[off], cu, 128, 64, 128, 0);
    SetFlag<HardEvent::FIX_M>(4);
    WaitFlag<HardEvent::FIX_M>(5);
    multiply<bfloat16_t, 64, 128, 64>(al, wl, cw, la, lb, bank);
    tl::ascend::copy_l0c_to_gm<float, bfloat16_t, Catlass::layout::RowMajor, 64, 128, 0>(w[off], cw, 128, 64, 128, 0);
    SetFlag<HardEvent::FIX_M>(5);
  }
  drain();
}

__aicore__ inline void cube(int block, int work, int64_t nc, GlobalTensor<bfloat16_t> kp, GlobalTensor<float> gram,
                            GlobalTensor<float> inv, GlobalTensor<float> lower, GlobalTensor<float> cross,
                            GlobalTensor<bfloat16_t> coef, GlobalTensor<bfloat16_t> u, GlobalTensor<bfloat16_t> w,
                            GlobalTensor<bfloat16_t> u_raw, GlobalTensor<bfloat16_t> w_raw,
                            TBuf<TPosition::A1>& l1, TBuf<TPosition::CO1>& lc, TBuf<TPosition::A2>& la,
                            TBuf<TPosition::B2>& lb) {
  int cohort = block + work * 24;
  int c = cohort / kTasksPerChunk;
  int kh = (cohort % kTasksPerChunk) * kKeyHeadsPerTask;
  int hb = kh * kRatio;
  CrossCoreWaitFlag(0);
  auto kl = l1.GetWithOffset<bfloat16_t>(8192, 0);
  auto gc = lc.GetWithOffset<float>(4096, 4096);
  for (int pair = 0; pair < kKeyHeadsPerTask; ++pair) {
    tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 128>(kl, kp[(int64_t(kh + pair) * nc + c) * 8192], 128, 64, 128, true);
    tl::ascend::gemm_v0<bfloat16_t, float, 64, 64, 128, false, true, 128>(kl, kl, gc, la, lb, true, 64);
    fence<HardEvent::M_FIX>();
    tl::ascend::copy_l0c_to_gm<float, float, Catlass::layout::RowMajor, 64, 64, 0>(gram[block * (kKeyHeadsPerTask * 4096) + pair * 4096],
                                                                                   gc, 64, 64, 64, 0);
    fence<HardEvent::FIX_M>();
  }
  CrossCoreSetFlag<0x2, PIPE_FIX>(1);
  CrossCoreWaitFlag(2);
  small_pass<0>(block, inv, lower, cross, coef, l1, lc, la, lb);
  small_pass<1>(block, inv, lower, cross, coef, l1, lc, la, lb);
  small_pass<2>(block, inv, lower, cross, coef, l1, lc, la, lb);
  rhs_pass(block, hb, c, nc, inv, cross, coef, u, w, u_raw, w_raw, l1, lc, la, lb);
  PipeBarrier<PIPE_ALL>();
}
}  // namespace gdn_prefetch
