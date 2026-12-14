// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr int n = 248320;
constexpr int tile = 4096;
constexpr int depth = 2;
__aicore__ inline int length(int base, int size) { return n - base < size ? n - base : size; }
// One 32-byte status block: number of survivors, zero requests a fallback.
// On fallback emit an all-masked row; the caller must use the original logits.
__aicore__ inline void emitLogits(TPipe& pipe, TQue<QuePosition::VECOUT, 1>& out, LocalTensor<float> pairs,
                                  uint32_t count, GM_ADDR output, GM_ADDR status) {
  GlobalTensor<uint32_t> result;
  result.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(status), 8);
  auto flag = out.AllocTensor<uint32_t>();
  Duplicate(flag, count, 8);
  out.EnQue(flag);
  auto code = out.DeQue<uint32_t>();
  DataCopy(result, code, 8);
  out.FreeTensor(code);
  GlobalTensor<float> dst;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), n);
  auto ids = pairs.ReinterpretCast<uint32_t>();
  static_assert((n + tile - 1) / tile <= 64);
  uint64_t occupied = 0;
  for (uint32_t j = 0; j < count; ++j) occupied |= uint64_t(1) << (ids.GetValue(2 * j + 1) / tile);
  auto ready = pipe.FetchEventID<HardEvent::V_S>();
  auto patched = pipe.FetchEventID<HardEvent::S_MTE3>();
  // Keep one immutable -inf tile live across every empty destination DMA.
  // FreeTensor orders the last read before the next vector fill.
  auto blank = out.AllocTensor<float>();
  Duplicate(blank, -__builtin_inff(), tile);
  out.EnQue(blank);
  auto fill = out.DeQue<float>();
  for (int base = 0; base < n; base += tile) {
    if (!(occupied & (uint64_t(1) << (base / tile)))) DataCopy(dst[base], fill, length(base, tile));
  }
  out.FreeTensor(fill);
  for (int base = 0; base < n; base += tile) {
    if (!(occupied & (uint64_t(1) << (base / tile)))) continue;
    int size = length(base, tile);
    auto values = out.AllocTensor<float>();
    Duplicate(values, -__builtin_inff(), size);
    SetFlag<HardEvent::V_S>(ready);
    WaitFlag<HardEvent::V_S>(ready);
    for (uint32_t j = 0; j < count; ++j) {
      uint32_t offset = ids.GetValue(2 * j + 1) - uint32_t(base);
      if (offset < uint32_t(size)) values.SetValue(offset, pairs.GetValue(2 * j));
    }
    SetFlag<HardEvent::S_MTE3>(patched);
    WaitFlag<HardEvent::S_MTE3>(patched);
    out.EnQue(values);
    auto block = out.DeQue<float>();
    DataCopy(dst[base], block, size);
    out.FreeTensor(block);
  }
}
// Accumulate from the smallest weight. The radius is
// experimental, not a vendor guarantee. Reuse Exp's dead input buffer.
__aicore__ inline uint32_t guardedCount(LocalTensor<float> weights, LocalTensor<float> bounds, uint32_t k, float p) {
  constexpr uint32_t radius = 4;
  auto bits = weights.ReinterpretCast<uint32_t>();
  auto edges = bounds.ReinterpretCast<uint32_t>();
  float lowTotal = 0.f, highTotal = 0.f;
  for (int j = int(k) - 1; j >= 0; --j) {
    uint32_t w = bits.GetValue(j);
    if (w > 0x3f800000u) return 0;
    edges.SetValue(2 * j, w > radius ? w - radius : 0u);
    edges.SetValue(2 * j + 1, w + radius);
    lowTotal += bounds.GetValue(2 * j);
    highTotal += bounds.GetValue(2 * j + 1);
  }
  if (!(lowTotal > 0.f)) return 0;
  float low = 0.f, high = 0.f;
  for (uint32_t j = k - 1; j > 0; --j) {
    low += bounds.GetValue(2 * j) / highTotal;
    high += bounds.GetValue(2 * j + 1) / lowTotal;
    if (low > 1.f - p) return j + 1;
    if (high > 1.f - p) return 0;
  }
  return 1;
}
template <int keep>
__aicore__ inline void runRow(GM_ADDR input, GM_ADDR output, uint32_t k, float p, GM_ADDR status) {
  GlobalTensor<float> src;
  src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), n);
  TPipe pipe;
  TQue<QuePosition::VECIN, depth> in;
  TQue<QuePosition::VECOUT, 1> out;
  TBuf<QuePosition::VECCALC> ping, pong, running;
  static_assert(depth == 2 && (n - 1) / tile % 2 == 0);
  pipe.InitBuffer(in, depth, 2 * tile * sizeof(float));
  TBuf<QuePosition::VECCALC> maxima;
  pipe.InitBuffer(maxima, 144 * sizeof(float));
  auto peaks = maxima.Get<float>();
  LocalTensor<float> pair;
  pipe.InitBuffer(out, 1, tile * sizeof(float));
  pipe.InitBuffer(ping, tile * 2 * sizeof(float));
  pipe.InitBuffer(pong, tile * 2 * sizeof(float));
  // Four lists of (score, id) pairs in each ping-pong destination.
  constexpr int stride = 8 * keep;
  static_assert(tile == 4096 && n % tile == 2560);
  pipe.InitBuffer(running, 2 * stride * sizeof(float));
  auto a = ping.Get<float>();
  auto b = pong.Get<float>();
  auto best = running.Get<float>();
  TBuf<QuePosition::VECCALC> offsets;
  pipe.InitBuffer(offsets, tile * sizeof(int32_t));
  auto localIds = offsets.Get<int32_t>();
  CreateVecIndex(localIds, int32_t(0), tile);
  Duplicate(best, -__builtin_inff(), 2 * keep);
  int current = 0;
  const uint16_t small[4] = {32, 32, 32, 32};
  const uint16_t four[4] = {keep, keep, keep, keep};
  const uint16_t three[4] = {keep, keep, keep, 0};
  const uint16_t two[4] = {keep, keep, 0, 0};
  auto ready = pipe.FetchEventID<HardEvent::V_S>();
  // A skipped equal peak can add a tie until the running cutoff rises.
  bool debt = false;
  float previous = -__builtin_inff();
  if constexpr (depth == 2) {
    auto first = in.AllocTensor<float>();
    DataCopy(first, src, tile);
    in.EnQue(first);
  }
  for (int base = 0; base < n; base += tile) {
    int size = length(base, tile);
    // Seed alone, then load two contiguous tiles in a single queue slot.
    bool second = base != 0 && base % (2 * tile) == 0;
    bool release = base == 0 || second;
    if (!second) {
      int fetch = base == 0 ? tile : base + 2 * tile;
      if (fetch < n) {
        auto loaded = in.AllocTensor<float>();
        DataCopy(loaded, src[fetch], length(fetch, 2 * tile));
        in.EnQue(loaded);
      }
      pair = in.DeQue<float>();
      if (base != 0) {
        int tail = length(base + tile, tile);
        WholeReduceMax(peaks, pair, 64, (tile + tail) / 64, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        WholeReduceMax(peaks[128], peaks, 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        WholeReduceMax(peaks[136], peaks[64], tail / 64, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        SetFlag<HardEvent::V_S>(ready);
        WaitFlag<HardEvent::V_S>(ready);
        float snapshot = best.GetValue(current + 2 * (k - 1));
        debt = debt && previous == snapshot;
        previous = snapshot;
      }
    }
    auto scores = pair[second ? tile : 0];
    float threshold = previous;
    if (base != 0) {
      float peak = peaks.GetValue(second ? 136 : 128);
      if (peak <= threshold) {
        debt = debt || peak == threshold;
        if (release) in.FreeTensor(pair);
        continue;
      }
    }
    // The first reduction already left one maximum per 64 scores.
    // Two adjacent compare bits per 128-run. Never shift by 64.
    constexpr int unit = 128;
    int groupCount = size / unit;
    uint64_t mask = ~uint64_t(0);
    if (base != 0) {
      // CompareScalar needs 64 lanes. Clear stale bits before searching
      // the final partial tile (40 valid lanes, two per group).
      CompareScalar(b.ReinterpretCast<uint8_t>(), peaks[second ? 64 : 0], threshold, CMPMODE::GE, 64);
      SetFlag<HardEvent::V_S>(ready);
      WaitFlag<HardEvent::V_S>(ready);
      mask = b.ReinterpretCast<uint64_t>().GetValue(0);
      if (size < tile) mask &= (uint64_t(1) << (2 * groupCount)) - 1;
    }
    // Pack sorted runs, not input scores. Source indices stay global.
    auto ids = b.ReinterpretCast<int32_t>();
    Adds(ids, localIds, int32_t(base), size);
    PipeBarrier<PIPE_V>();
    int packed = 0;
    // BitWalk: the least set bit identifies the first active 128-score
    // group. Coalesce consecutive groups and discard the consumed prefix.
    while (mask) {
      int start = GetSFFValue<1>(mask) >> 1;
      int j = start + 1;
      while (j < groupCount && (mask & (uint64_t(3) << (2 * j)))) ++j;
      int offset = start * unit;
      int count = (j - start) * unit;
      Sort32(a[2 * packed], scores[offset], ids.ReinterpretCast<uint32_t>()[offset], count / 32);
      packed += count;
      if (j == groupCount) break;  // Avoid shifting by 64 on a full tile.
      mask &= ~uint64_t(0) << (2 * j);
    }
    size = packed;
    if (release) in.FreeTensor(pair);
    PipeBarrier<PIPE_V>();
    MrgSort(b, MrgSortSrcList<float>(a, a[64], a[128], a[192]), MrgSort4Info(small, false, 15, size / 128));
    PipeBarrier<PIPE_V>();
    // Each first-stage output already holds 128 ordered (score, ID) pairs.
    // Only the first keep participate in subsequent folds.
    const int groups = size / 128;
    constexpr int step = 256;
    auto lists = b;
    for (int j = 0; j < groups - 2; j += 3) {
      int next = stride - current;
      MrgSort(best[next],
              MrgSortSrcList<float>(best[current], lists[j * step], lists[(j + 1) * step], lists[(j + 2) * step]),
              MrgSort4Info(four, false, 15, 1));
      PipeBarrier<PIPE_V>();
      current = next;
    }
    if (groups % 3 == 0) continue;
    if (groups % 3 == 1) {
      int next = stride - current;
      MrgSort(best[next], MrgSortSrcList<float>(best[current], lists[(groups - 1) * step], a, a),
              MrgSort4Info(two, false, 3, 1));
      PipeBarrier<PIPE_V>();
      current = next;
      continue;
    }
    int next = stride - current;
    MrgSort(best[next], MrgSortSrcList<float>(best[current], lists[(groups - 2) * step], lists[(groups - 1) * step], a),
            MrgSort4Info(three, false, 7, 1));
    PipeBarrier<PIPE_V>();
    current = next;
  }
  SetFlag<HardEvent::V_S>(ready);
  WaitFlag<HardEvent::V_S>(ready);
  float cutoff = best.GetValue(current + 2 * (k - 1));
  bool complete = k < keep && cutoff > best.GetValue(current + 2 * k);
  // The last tile may have raised the cutoff without another loop iteration.
  complete = complete && !(debt && previous == cutoff);
  uint32_t survivors = k;
  // Empty mask is a fallback request, never a valid Top-P result.
  for (uint32_t j = 1; complete && j < k; ++j) {
    if (best.GetValue(current + 2 * j) == best.GetValue(current + 2 * j - 2)) complete = false;
  }
  if (complete) {
    float peak = best.GetValue(current);
    for (uint32_t j = 0; j < k; ++j) a.SetValue(j, best.GetValue(current + 2 * j) - peak);
    auto written = pipe.FetchEventID<HardEvent::S_V>();
    SetFlag<HardEvent::S_V>(written);
    WaitFlag<HardEvent::S_V>(written);
    Exp(b, a, k);
    SetFlag<HardEvent::V_S>(ready);
    WaitFlag<HardEvent::V_S>(ready);
    survivors = guardedCount(b, a, k, p);
  } else {
    survivors = 0;
  }
  emitLogits(pipe, out, best[current], survivors, output, status);
}
}  // namespace

extern "C" __global__ __aicore__ void small_k_filter(GM_ADDR input, GM_ADDR output, GM_ADDR status, uint32_t rows,
                                                     uint32_t k, float p) {
  for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
    uint32_t offset = row * n * sizeof(float);
    runRow<32>(input + offset, output + offset, k, p, status + 32 * row);
  }
}

void launch_small_k(uint8_t* input, uint8_t* output, uint8_t* status, uint32_t rows, uint32_t k, float p,
                    uint32_t blocks, void* stream) {
  small_k_filter<<<blocks, nullptr, stream>>>(input, output, status, rows, k, p);
}
