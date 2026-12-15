// SPDX-License-Identifier: Apache-2.0
// Test-only Ascend 910B probe, contiguous finite FP32 logits, V=248320.
#include "kernel_operator.h"
using namespace AscendC;

namespace {
template <int len, int times>
__aicore__ inline void four(LocalTensor<float> dst, LocalTensor<float> src) {
  const uint16_t lens[4] = {len, len, len, len};
  MrgSort(dst, MrgSortSrcList<float>(src, src[2 * len], src[4 * len], src[6 * len]),
          MrgSort4Info(lens, false, 15, times));
  PipeBarrier<PIPE_V>();
}
constexpr int pageSize = 262144;
constexpr int chunkSize = 16384;
constexpr int pairs = 32;
constexpr int stripeSize = 256;
constexpr int stepSize = 32 * stripeSize;
constexpr int groupsPerStripe = stripeSize / 64;
constexpr int pairWords = 32 * pairs * 2;
constexpr int scratchWords = pairWords + 256;
constexpr uint32_t scratchBytes = scratchWords * sizeof(float);
__aicore__ inline float scanPage(GlobalTensor<float> src, int base, int size, int l, TQue<QuePosition::VECIN, 1>& in,
                                 LocalTensor<float> a) {
  auto b = a[1024];
  auto x = a[2048];
  auto ids = a[2560].ReinterpretCast<int32_t>();
  auto peaks = a[3072];
  auto ix = a[3200].ReinterpretCast<int32_t>();
  auto top = a[3328];
  // DataCopyPad takes GM lengths and strides in bytes. Pad a clipped
  // stripe to eight floats, then fill the rest of the lane with -inf.
  int full = size / stepSize + (l < size % stepSize / stripeSize);
  int tail = l == size % stepSize / stripeSize ? size % stripeSize : 0;
  int start = base + l * stripeSize;
  auto load = in.AllocTensor<float>();
  if (full)
    DataCopyPad(load, src[start], DataCopyExtParams(full, stripeSize * 4, (stepSize - stripeSize) * 4, 0, 0),
                DataCopyPadExtParams<float>(false, 0, 0, 0.f));
  if (tail)
    DataCopyPad(load[full * stripeSize], src[start + full * stepSize], DataCopyExtParams(1, tail * 4, 0, 0, 0),
                DataCopyPadExtParams<float>(true, 0, (8 - tail % 8) % 8, -__builtin_inff()));
  in.EnQue(load);
  CreateVecIndex(ix, int32_t(0), 128);
  PipeBarrier<PIPE_V>();
  auto scores = in.DeQue<float>();
  int padded = full * stripeSize + (tail + 7) / 8 * 8;
  if (padded < 8192) Duplicate(scores[padded], -__builtin_inff(), 8192 - padded);
  PipeBarrier<PIPE_V>();
  WholeReduceMax(peaks, scores, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
  PipeBarrier<PIPE_V>();
  Sort32(a, peaks, ix.ReinterpretCast<uint32_t>(), 4);
  PipeBarrier<PIPE_V>();
  four<32, 1>(top, a);
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  for (int j = 0; j < 8; j++) {
    int g = top.ReinterpretCast<uint32_t>().GetValue(2 * j + 1);
    DataCopy(x[j * 64], scores[g * 64], 64);
    int group = (g / groupsPerStripe * 32 + l) * groupsPerStripe + g % groupsPerStripe;
    Adds(ids[j * 64], ix, int32_t(base + group * 64), 64);
  }
  PipeBarrier<PIPE_V>();
  Sort32(a, x, ids.ReinterpretCast<uint32_t>(), 16);
  PipeBarrier<PIPE_V>();
  four<32, 4>(b, a);
  const uint16_t lens[4] = {32, 32, 32, 32};
  MrgSort(a, MrgSortSrcList<float>(b, b[256], b[512], b[768]), MrgSort4Info(lens, false, 15, 1));
  PipeBarrier<PIPE_V>();
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  in.FreeTensor(scores);
  return top.GetValue(16);
}
__aicore__ inline void scanLane(GM_ADDR input, GM_ADDR scratch, int l, int width) {
  GlobalTensor<float> src, ws;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), width);
  ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch), scratchWords);
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> in;
  TBuf<QuePosition::VECCALC> tmp;
  pipe.InitBuffer(in, 1, 8192 * 4);
  pipe.InitBuffer(tmp, 4096 * 4);
  auto a = tmp.Get<float>();
  auto bound = a[3584];
  auto best = a[3648];
  // Carry only the maximum omitted group peak and the ranked lane prefix.
  float r = -__builtin_inff();
  for (int base = 0; base < width; base += pageSize) {
    int size = width - base < pageSize ? width - base : pageSize;
    float ninth = scanPage(src, base, size, l, in, a);
    if (ninth > r) r = ninth;
    if (base) {
      const uint16_t lens[4] = {pairs, pairs, 0, 0};
      MrgSort(a[1024], MrgSortSrcList<float>(a, best, a, a), MrgSort4Info(lens, false, 3, 1));
      PipeBarrier<PIPE_V>();
    }
    DataCopy(best, a[base ? 1024 : 0], 2 * pairs);
    PipeBarrier<PIPE_V>();
  }
  Duplicate(bound, r, 8);
  SetFlag<HardEvent::V_MTE3>(0);
  WaitFlag<HardEvent::V_MTE3>(0);
  DataCopy(ws[l * 2 * pairs], best, 2 * pairs);
  DataCopy(ws[pairWords + l * 8], bound, 8);
}
// Match the short combined path of ops-nn 57a2c53e, including explicit p=1.
__aicore__ inline uint32_t shortCount(LocalTensor<float> ranked, LocalTensor<float> x, LocalTensor<float> w, int k,
                                      float p) {
  auto sum = x[128];
  float shift = -ranked.GetValue(0);
  for (int i = 0; i < k; ++i) x.SetValue(i, ranked.GetValue(2 * (k - 1 - i)));
  SetFlag<HardEvent::S_V>(0);
  WaitFlag<HardEvent::S_V>(0);
  Adds(w, x, shift, k);
  PipeBarrier<PIPE_V>();
  Exp(w, w, k);
  PipeBarrier<PIPE_V>();
  ReduceSum(sum, w, sum, k);
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  float total = sum.GetValue(0);
  if (!(total > 0.f)) return 0;
  float inv = 1.f / total;
  SetFlag<HardEvent::S_V>(0);
  WaitFlag<HardEvent::S_V>(0);
  Muls(w, w, inv, k);
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  float prefix = 0.f;
  for (int i = 0; i < k - 1; ++i) {
    prefix += w.GetValue(i);
    if (prefix > 1.f - p) return k - i;
  }
  return 1;
}
__aicore__ inline void finishLane(GM_ADDR scratch, GM_ADDR output, GM_ADDR status, int lane, int writers, int k,
                                  float p, int width) {
  GlobalTensor<float> ws, dst;
  ws.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch), scratchWords);
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), width);
  TPipe pipe;
  TQue<QuePosition::VECIN, 1> in;
  TBuf<QuePosition::VECCALC> tmp;
  pipe.InitBuffer(in, 1, scratchWords * 4);
  pipe.InitBuffer(tmp, 20000 * 4);
  auto a = tmp.Get<float>();
  auto b = a[pairWords];
  auto t = a[pairWords + 512];
  auto limits = a[pairWords + 768];
  auto flag = a[pairWords + 832];
  auto fill = a[pairWords + 896];
  auto load = in.AllocTensor<float>();
  DataCopy(load, ws, scratchWords);
  in.EnQue(load);
  int span = (width + 15) / 16;
  int capacity = span < chunkSize ? span : chunkSize;
  Duplicate(fill, -__builtin_inff(), capacity);
  auto data = in.DeQue<float>();
  WholeReduceMax(limits, data[pairWords], 64, 4, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
  four<pairs, 8>(a, data);
  constexpr int run = pairs * 8;
  const uint16_t full[4] = {32, 32, 32, 32};
  MrgSort(b, MrgSortSrcList<float>(a, a[run], a[2 * run], a[3 * run]), MrgSort4Info(full, false, 15, 1));
  MrgSort(b[256], MrgSortSrcList<float>(a[4 * run], a[5 * run], a[6 * run], a[7 * run]),
          MrgSort4Info(full, false, 15, 1));
  PipeBarrier<PIPE_V>();
  const uint16_t lens[4] = {32, 32, 0, 0};
  MrgSort(t, MrgSortSrcList<float>(b, b[256], a, a), MrgSort4Info(lens, false, 3, 1));
  PipeBarrier<PIPE_V>();
  SetFlag<HardEvent::V_S>(0);
  WaitFlag<HardEvent::V_S>(0);
  // The global merge preserves 32 ranks of the retained union.
  bool ok = k >= 1 && k < 32 && p > 0.f && p <= 1.f;
  if (!ok) k = 1;
  float cutoff = t.GetValue(2 * (k - 1));
  for (int i = 0; i < 4; i++) ok &= cutoff > limits.GetValue(i);
  while (ok && k < 32 && t.GetValue(2 * k) == cutoff) ++k;
  if (k == 32) ok = false;
  uint32_t count = ok ? shortCount(t, a, b, k, p) : 0;
  if (count && count < k && t.GetValue(2 * count - 2) == t.GetValue(2 * count)) {
    // Never select an arbitrary subset of equal scores.
    count = 0;
  }
  if (!lane) {
    GlobalTensor<uint32_t> code;
    code.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(status), 8);
    Duplicate(flag.ReinterpretCast<uint32_t>(), count, 8);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(code, flag.ReinterpretCast<uint32_t>(), 8);
  }
  for (int tileId = lane; count && tileId < 16; tileId += writers) {
    int end = (tileId + 1) * span;
    if (end > width) end = width;
    for (int start = tileId * span; start < end; start += chunkSize) {
      int size = end - start < chunkSize ? end - start : chunkSize;
      if (start != lane * span) {
        // Finish reading the previous DMA source before reusing it.
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        Duplicate(fill, -__builtin_inff(), size);
        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
      }
      for (int i = 0; i < count; i++) {
        uint32_t off = t.ReinterpretCast<uint32_t>().GetValue(2 * i + 1) - start;
        if (off < size) fill.SetValue(off, t.GetValue(i * 2));
      }
      SetFlag<HardEvent::S_MTE3>(0);
      WaitFlag<HardEvent::S_MTE3>(0);
      DataCopyPad(dst[start], fill, DataCopyExtParams(1, size * 4, 0, 0, 0));
    }
  }
  in.FreeTensor(data);
}
}  // namespace
extern "C" __global__ __aicore__ void moon_scan(GM_ADDR input, GM_ADDR scratch, uint32_t rows, uint32_t width) {
  uint32_t rowBytes = width * sizeof(float);
  for (uint32_t j = GetBlockIdx(); j < 32 * rows; j += GetBlockNum()) {
    uint32_t r = j / 32;
    scanLane(input + r * rowBytes, scratch + r * scratchBytes, j % 32, width);
  }
}
extern "C" __global__ __aicore__ void moon_finish(GM_ADDR input, GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
                                                  GM_ADDR ks, GM_ADDR ps, uint32_t rows, uint32_t writers,
                                                  uint32_t width) {
  uint32_t rowBytes = width * sizeof(float);
  GlobalTensor<int32_t> k;
  GlobalTensor<float> p;
  k.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ks), rows);
  p.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ps), rows);
  for (uint32_t j = GetBlockIdx(); j < writers * rows; j += GetBlockNum()) {
    uint32_t r = j / writers;
    int limit = k.GetValue(r);
    float prob = p.GetValue(r);
    finishLane(scratch + r * scratchBytes, output + r * rowBytes, status + r * 32, j % writers, writers, limit, prob,
               width);
  }
}
extern "C" void launch_moon32(uint8_t* input, uint8_t* output, uint8_t* status, uint8_t* ks, uint8_t* ps, uint32_t rows,
                              uint32_t blocks, void* stream, uint32_t width) {
  auto scratch = status + 32 * rows;
  // One writer per row beyond one wave.
  uint32_t capacity = blocks < rows ? 1 : blocks / rows;
  if (capacity > 16) capacity = 16;
  uint32_t tiles = (16 + capacity - 1) / capacity;
  uint32_t writers = (16 + tiles - 1) / tiles;
  uint32_t finishBlocks = blocks < writers * rows ? blocks : writers * rows;
  moon_scan<<<blocks, nullptr, stream>>>(input, scratch, rows, width);
  moon_finish<<<finishBlocks, nullptr, stream>>>(input, scratch, output, status, ks, ps, rows, writers, width);
}
