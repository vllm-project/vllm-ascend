// SPDX-License-Identifier: Apache-2.0
// Test-only Ascend 910B probe, contiguous finite FP32 logits, V=248320.
#include "kernel_operator.h"
using namespace AscendC;

namespace eclipse {
constexpr int N = 512;
// Cap-and-refund: word 0 is an unpacked Q53 sum, words 1..7 stay zero.
// Head weights prepay 2^30 ticks each; refund them in uint64.
// Each 15-bit digit sum is <= 512 * 32768 = 2^24, exact in FP32.
__aicore__ inline void refund(LocalTensor<float> x, LocalTensor<uint64_t> h, LocalTensor<uint32_t> tmp) {
  static_assert(N == 512);
  constexpr float cap = 0x1p-23f;
  auto digits = tmp;
  auto floats = tmp[N].ReinterpretCast<float>();
  auto ticks = tmp[2 * N];
  auto head = tmp[3 * N];
  auto mask = tmp[4 * N];
  auto sums = tmp[5 * N].ReinterpretCast<float>();
  uint64_t count = 0;
  CompareScalar(mask.ReinterpretCast<uint8_t>(), x, cap, CMPMODE::GE, N);
  Mins(floats, x, cap, N);
  PipeBarrier<PIPE_V>();
  GatherMask(head, x.ReinterpretCast<uint32_t>(), mask, true, N, {1, 1, 8, 1}, count);
  Muls(floats, floats, 0x1p53f, N);
  PipeBarrier<PIPE_V>();
  Cast(ticks.ReinterpretCast<int32_t>(), floats, RoundMode::CAST_TRUNC, N);
  PipeBarrier<PIPE_V>();
  for (int j = 0; j < 2; ++j) {
    if (j == 0) {
      ShiftLeft(digits, ticks, 17u, N);
      PipeBarrier<PIPE_V>();
      ShiftRight(digits, digits, 17u, N);
    } else {
      // Includes 32768 for capped items; never mask the high digit.
      ShiftRight(digits, ticks, 15u, N);
    }
    PipeBarrier<PIPE_V>();
    Cast(floats, digits.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, N);
    PipeBarrier<PIPE_V>();
    ReduceSum(sums[j * 64], floats, sums[128], N);
    PipeBarrier<PIPE_V>();
  }
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  uint64_t high = int(sums.GetValue(64));
  uint64_t total = (high << 15) + int(sums.GetValue(0));
  h.SetValue(0, h.GetValue(0) + total - (count << 30));
  for (int i = 0; i < int(count); ++i) {
    uint32_t word = head.GetValue(i);
    uint32_t bin = (word >> 23) - 96;
    uint32_t significand = (word & 0x7fffff) | 0x800000;
    h.SetValue(bin, h.GetValue(bin) + significand);
  }
}
// Fixed p=.95f. q=fl(1-p)=838861/2^24. Store ticks in radix 2^24:
// total < 2^72, so neither the upper limb nor its split products overflow.
constexpr uint64_t radix = 1ULL << 24, mask24 = radix - 1;
struct Mass {
  uint64_t hi, lo;
  __aicore__ inline void add(uint64_t s, int shift) {
    uint64_t low = lo + ((s << shift) & mask24);
    hi += (shift >= 24 ? s << (shift - 24) : s >> (24 - shift)) + (low >> 24);
    lo = low & mask24;
  }
  __aicore__ inline Mass budget() const {
    constexpr uint64_t a = 838861;
    uint64_t low = (hi & mask24) * a + ((lo * a) >> 24);
    return {(hi >> 24) * a + (low >> 24), low & mask24};
  }
  __aicore__ inline bool remove(Mass m) {
    if (hi < m.hi || (hi == m.hi && lo < m.lo)) return false;
    hi -= m.hi + (lo < m.lo);
    lo = (lo + radix - m.lo) & mask24;
    return true;
  }
};
struct Cut {
  int bin;
  uint64_t remaining;
};
template <class Bins>
__aicore__ inline Cut locate(Bins bins, uint64_t tail) {
  Mass total{0, 0}, part{0, 0};
  total.add(tail, 0);
  for (int j = 8; j < 32; ++j) total.add(bins.GetValue(j), j - 1);
  Mass q = total.budget();
  part.add(tail, 0);
  if (!q.remove(part)) return {0, 0};
  for (int j = 8; j < 32; ++j) {
    part = {0, 0};
    part.add(bins.GetValue(j), j - 1);
    if (!q.remove(part)) {
      int s = j - 1;
      // Residual in this band's significand units is < 2^42.
      uint64_t remaining = s >= 24 ? q.hi >> (s - 24) : (q.hi << (24 - s)) + (q.lo >> s);
      return {j, remaining};
    }
  }
  return {0, 0};
}
// Tiles and GatherMask preserve increasing global IDs. Stable insertion
// keeps that order even when different scores round to the same weight.
template <class Scores, class Words>
__aicore__ inline void insert(Scores scores, Words sig, Words ids, int n, float x, uint32_t m, uint32_t id) {
  while (n && scores.GetValue(n - 1) > x) {
    scores.SetValue(n, scores.GetValue(n - 1));
    sig.SetValue(n, sig.GetValue(n - 1));
    ids.SetValue(n, ids.GetValue(n - 1));
    --n;
  }
  scores.SetValue(n, x);
  sig.SetValue(n, m);
  ids.SetValue(n, id);
}
template <class Words>
__aicore__ inline int crossing(Words sig, int n, uint64_t low, uint64_t high) {
  for (int i = 0; i < n; ++i) {
    uint32_t m = sig.GetValue(i);
    if (high < m) return i;
    if (low < m) return -1;
    low -= m;
    high -= m;
  }
  return -1;
}
// Only retry an overflowing band once. Both budgets must cross the
// same high fraction nibble; otherwise decline before writing a cut.
template <class Bins>
__aicore__ inline int refine(Bins sub, uint64_t& low, uint64_t& high) {
  for (int j = 0; j < 16; ++j) {
    uint64_t s = sub.GetValue(j);
    if (high < s) return j;
    if (low < s) return -1;
    low -= s;
    high -= s;
  }
  return -1;
}
}  // namespace eclipse
namespace eclipse {
constexpr int V = 248320, lanes = 32, limit = 1024;
__aicore__ inline void scan(GM_ADDR input, GM_ADDR workspace, float peak, int lane) {
  TPipe pipe;
  TBuf<QuePosition::VECCALC> buf;
  pipe.InitBuffer(buf, 8 * N * 4);
  auto x = buf.Get<float>();
  auto bins = x[N].ReinterpretCast<uint64_t>();
  GlobalTensor<float> src;
  GlobalTensor<uint64_t> dst;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), V);
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(workspace), 32);
  Duplicate(x[N], 0.f, 64);
  for (int i = lane * N; i < V; i += lanes * N) {
    PipeBarrier<PIPE_ALL>();
    DataCopy(x, src[i], N);
    PipeBarrier<PIPE_ALL>();
    Adds(x, x, -peak, N);
    PipeBarrier<PIPE_V>();
    Exp(x, x, N);
    PipeBarrier<PIPE_ALL>();
    refund(x, bins, x[2 * N].ReinterpretCast<uint32_t>());
  }
  PipeBarrier<PIPE_ALL>();
  DataCopy(dst, bins, 32);
  PipeBarrier<PIPE_ALL>();
}
__aicore__ inline int resolve(GlobalTensor<float> src, float peak, LocalTensor<float> t) {
  auto bins = t.ReinterpretCast<uint64_t>();
  for (int j = 0; j < 32; ++j) {
    uint64_t s = 0;
    for (int i = 0; i < lanes; ++i) s += bins.GetValue(i * 32 + j);
    bins.SetValue(j, s);
  }
  uint64_t tail = bins.GetValue(0);
  // Flooring loses less than one tick per weight. Only accept the
  // same stable crossing at both endpoints. This bounds compression
  // error, not differences from CANN's floating-point scan.
  Cut low = locate(bins, tail + V), high = locate(bins, tail);
  if (!low.bin || low.bin != high.bin) return -1;
  auto x = t[4 * N], w = t[5 * N], ex = t[6 * N], packed = t[7 * N];
  auto bits = t[8 * N].ReinterpretCast<uint32_t>();
  auto mask = t[9 * N].ReinterpretCast<uint32_t>();
  auto offsets = t[10 * N].ReinterpretCast<uint32_t>();
  auto order = t[11 * N].ReinterpretCast<uint32_t>();
  auto scores = t[12 * N];
  auto sig = t[14 * N].ReinterpretCast<uint32_t>();
  auto ids = t[16 * N].ReinterpretCast<uint32_t>();
  for (int i = 0; i < N; ++i) offsets.SetValue(i, i);
  auto sub = bins[32];
  for (int j = 0; j < 16; ++j) sub.SetValue(j, 0);
  int n = 0, nibble = -1;
  uint64_t expected = bins.GetValue(low.bin);
  do {
    n = 0;
    uint64_t check = 0;
    for (int base = 0; base < V; base += N) {
      PipeBarrier<PIPE_ALL>();
      DataCopy(x, src[base], N);
      PipeBarrier<PIPE_ALL>();
      Adds(w, x, -peak, N);
      PipeBarrier<PIPE_V>();
      Exp(w, w, N);
      PipeBarrier<PIPE_V>();
      ShiftRight(bits, w.ReinterpretCast<uint32_t>(), 23u, N);
      PipeBarrier<PIPE_V>();
      Cast(ex, bits.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, N);
      PipeBarrier<PIPE_V>();
      CompareScalar(mask.ReinterpretCast<uint8_t>(), ex, float(low.bin + 96), CMPMODE::EQ, N);
      PipeBarrier<PIPE_V>();
      uint64_t count = 0, nw = 0, ni = 0;
      GatherMask(packed.ReinterpretCast<uint32_t>(), x.ReinterpretCast<uint32_t>(), mask, true, N, {1, 1, 8, 1}, count);
      GatherMask(bits, w.ReinterpretCast<uint32_t>(), mask, true, N, {1, 1, 8, 1}, nw);
      GatherMask(order, offsets, mask, true, N, {1, 1, 8, 1}, ni);
      PipeBarrier<PIPE_ALL>();
      if (count != nw || count != ni || count > N) return -1;
      for (int j = 0; j < int(count); ++j) {
        uint32_t m = (bits.GetValue(j) & 0x7fffff) | 0x800000;
        int key = (m >> 19) & 15;
        if (nibble < 0)
          sub.SetValue(key, sub.GetValue(key) + m);
        else if (key != nibble)
          continue;
        check += m;
        if (n < limit) insert(scores, sig, ids, n, packed.GetValue(j), m, base + order.GetValue(j));
        ++n;
      }
    }
    if (check != expected) return -1;
    if (n <= limit) break;
    if (nibble >= 0) return -1;
    nibble = refine(sub, low.remaining, high.remaining);
    if (nibble < 0) return -1;
    expected = sub.GetValue(nibble);
  } while (true);
  int k = crossing(sig, n, low.remaining, high.remaining);
  if (k < 0) return -1;
  t.SetValue(1, scores.GetValue(k));
  return int(ids.GetValue(k));
}
}  // namespace eclipse
extern "C" __global__ __aicore__ void eclipse_scan(GM_ADDR input, GM_ADDR maxima, GM_ADDR workspace, int rows) {
  using namespace eclipse;
  GlobalTensor<float> peaks;
  peaks.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maxima), rows);
  for (int i = GetBlockIdx(); i < rows * lanes; i += GetBlockNum())
    scan(input + (i / lanes) * V * 4, workspace + i * 256, peaks.GetValue(i / lanes), i % lanes);
}
extern "C" __global__ __aicore__ void eclipse_finish(GM_ADDR input, GM_ADDR maxima, GM_ADDR workspace, GM_ADDR result,
                                                     int rows) {
  using namespace eclipse;
  TPipe pipe;
  TBuf<QuePosition::VECCALC> buf;
  pipe.InitBuffer(buf, 18 * N * 4);
  auto t = buf.Get<float>();
  GlobalTensor<float> peaks, src, dst;
  GlobalTensor<uint64_t> bins;
  peaks.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(maxima), rows);
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), rows * V);
  bins.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(workspace), rows * 1024);
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result), rows * 8);
  for (int r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
    DataCopy(t.ReinterpretCast<uint64_t>(), bins[r * 1024], 1024);
    PipeBarrier<PIPE_ALL>();
    int id = resolve(src[r * V], peaks.GetValue(r), t);
    t.SetValue(0, float(id));
    if (id < 0) t.SetValue(1, 0.f);
    for (int j = 2; j < 8; ++j) t.SetValue(j, 0.f);
    PipeBarrier<PIPE_ALL>();
    DataCopy(dst[r * 8], t, 8);
    PipeBarrier<PIPE_ALL>();
  }
}
extern "C" void launch_eclipse(uint8_t* input, uint8_t* maxima, uint8_t* workspace, uint8_t* result, int rows,
                               void* stream) {
  eclipse_scan<<<32, nullptr, stream>>>(input, maxima, workspace, rows);
  int blocks = rows < 32 ? rows : 32;
  eclipse_finish<<<blocks, nullptr, stream>>>(input, maxima, workspace, result, rows);
}
