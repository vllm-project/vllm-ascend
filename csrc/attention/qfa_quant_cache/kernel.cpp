// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

// A3 PA_NZ packet layout. One K/V head per rank, one specialization per local Q head count.
constexpr int KV_ROWS = 32, HEAD_DIM = 256, BLOCK_SIZE = 128;
constexpr int QUERY_ROWS = 48;
constexpr int CORES = 40;
constexpr int DMA_BYTES = 32;
constexpr int BF16_BLOCKS = HEAD_DIM * sizeof(bfloat16_t) / DMA_BYTES;
constexpr int INT8_BLOCKS = HEAD_DIM / DMA_BYTES;
constexpr float QUANT_MAX = 127.0f;
constexpr float MIN_DENOMINATOR = 1.0e-30f;
// Fixed byte offsets in one UB allocation. Scratch is shared by sequential vector tasks.
// MTE2 inputs and MTE3 outputs are independently double buffered.
constexpr int UB_BYTES = 188 * 1024;
constexpr int TILE_BYTES = QUERY_ROWS * HEAD_DIM * sizeof(float);
constexpr int REDUCE_BASE = 2 * TILE_BYTES;
constexpr int PEAK_BASE = REDUCE_BASE + QUERY_ROWS * 32 * sizeof(float);
constexpr int GAIN_BASE = PEAK_BASE + 256, BROADCAST_BASE = GAIN_BASE + 512;
constexpr int INDEX_BYTES = KV_ROWS * sizeof(int64_t);
constexpr int PAGE_BASE = 108544, POSITION_BASE = PAGE_BASE + 2 * INDEX_BYTES;
constexpr int V_SCALE_BASE = POSITION_BASE + 2 * INDEX_BYTES;
constexpr int Q_SCALE_BASE = V_SCALE_BASE + 512, K_SCALE_BASE = Q_SCALE_BASE + 512;
constexpr int K_SCALE_BYTES = KV_ROWS * DMA_BYTES;
static_assert(BROADCAST_BASE + QUERY_ROWS * DMA_BYTES <= PAGE_BASE);
constexpr int INPUT_BASE = 114688, OUTPUT_BASE = 163840;
constexpr int INPUT_BYTES = QUERY_ROWS * HEAD_DIM * sizeof(bfloat16_t), OUTPUT_BYTES = QUERY_ROWS * HEAD_DIM;
static_assert(K_SCALE_BASE + 2 * K_SCALE_BYTES <= INPUT_BASE);
static_assert(INPUT_BASE + 2 * INPUT_BYTES <= OUTPUT_BASE);
static_assert(OUTPUT_BASE + 2 * OUTPUT_BYTES <= UB_BYTES);
static_assert(QUERY_ROWS == 48 && KV_ROWS == 32 && HEAD_DIM == 256 && BLOCK_SIZE == 128);
template <class T>
__aicore__ inline GlobalTensor<T> gm(GM_ADDR p) {
  GlobalTensor<T> t;
  t.SetGlobalBuffer((__gm__ T*)p);
  return t;
}
template <int QUERY_HEADS>
__aicore__ inline void qfa_quant_cache_impl(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vs, GM_ADDR page,
                                                  GM_ADDR pos, GM_ADDR qo, GM_ADDR qs, GM_ADDR kc, GM_ADDR kd,
                                                  GM_ADDR vc, uint32_t tokens, uint32_t pitch, uint32_t numPages) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, UB_BYTES);
  auto mem = buf.Get<uint8_t>();
  auto x = mem[0].ReinterpretCast<float>();
  auto tmp = mem[TILE_BYTES].ReinterpretCast<float>();
  auto red = mem[REDUCE_BASE].ReinterpretCast<float>();
  auto peak = mem[PEAK_BASE].ReinterpretCast<float>();
  auto gain = mem[GAIN_BASE].ReinterpretCast<float>();
  auto dup = mem[BROADCAST_BASE].ReinterpretCast<float>();
  auto sv = mem[V_SCALE_BASE].ReinterpretCast<float>();
  auto Q = gm<bfloat16_t>(q), K = gm<bfloat16_t>(k), V = gm<bfloat16_t>(v);
  auto QO = gm<int8_t>(qo), KC = gm<int8_t>(kc), VC = gm<int8_t>(vc);
  auto QS = gm<float>(qs), KD = gm<float>(kd), VS = gm<float>(vs);
  auto P = gm<int64_t>(page), S = gm<int64_t>(pos);
  uint32_t nk = (tokens + KV_ROWS - 1) / KV_ROWS, nq = QUERY_HEADS * ((tokens + QUERY_ROWS - 1) / QUERY_ROWS);
  DataCopyPad(sv, VS, DataCopyExtParams{1, 4, 0, 0, 0}, DataCopyPadExtParams<float>{false, 0, 0, 0});
  PipeBarrier<PIPE_ALL>();
  float divisor = sv.GetValue(0);
  // Separate vector-to-DMA dependencies for each input/output buffer.
  for (int i = 0; i < 2; i++) {
    SetFlag<HardEvent::V_MTE2>(i);
    SetFlag<HardEvent::MTE3_V>(i);
  }
  // Q tiles cover one head over QUERY_ROWS tokens; K/V tiles cover KV_ROWS sequential input rows.
  // The queue crosses all three phases without a global pipeline barrier.
  uint32_t round = 0;
  for (uint32_t task = GetBlockIdx(); task < nq + nk * 2; task += GetBlockNum(), round++) {
    bool query = task < nq, value = task >= nq + nk;
    uint32_t head = task % QUERY_HEADS;
    uint32_t start = query ? (task / QUERY_HEADS) * QUERY_ROWS : (value ? task - nq - nk : task - nq) * KV_ROWS;
    uint32_t tile = query ? QUERY_ROWS : KV_ROWS;
    uint32_t rows = tokens - start < tile ? tokens - start : tile, size = rows * HEAD_DIM;
    int slot = round & 1;
    auto src = mem[INPUT_BASE + slot * INPUT_BYTES].ReinterpretCast<bfloat16_t>();
    auto dst = mem[OUTPUT_BASE + slot * OUTPUT_BYTES].ReinterpretCast<int8_t>();
    auto qscale = mem[Q_SCALE_BASE + slot * QUERY_ROWS * sizeof(float)].ReinterpretCast<float>();
    auto pages = mem[PAGE_BASE + slot * INDEX_BYTES].ReinterpretCast<int64_t>();
    auto positions = mem[POSITION_BASE + slot * INDEX_BYTES].ReinterpretCast<int64_t>();
    auto kdup = mem[K_SCALE_BASE + slot * K_SCALE_BYTES].ReinterpretCast<float>();
    WaitFlag<HardEvent::V_MTE2>(slot);
    if (query)
      DataCopy(src, Q[(start * QUERY_HEADS + head) * HEAD_DIM],
               DataCopyParams{static_cast<uint16_t>(rows), BF16_BLOCKS, (QUERY_HEADS - 1) * BF16_BLOCKS, 0});
    else {
      if (value)
        DataCopy(src, V[start * HEAD_DIM], size);
      else
        DataCopy(src, K[start * HEAD_DIM], size);
      DataCopyExtParams cp{1, rows * 8, 0, 0, 0};
      DataCopyPad(pages, P[start], cp, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
      DataCopyPad(positions, S[start], cp, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
      SetFlag<HardEvent::MTE2_S>(slot);
    }
    SetFlag<HardEvent::MTE2_V>(slot);
    WaitFlag<HardEvent::MTE2_V>(slot);
    Cast(x, src, RoundMode::CAST_NONE, size);
    // The cast consumes the last input byte. MTE2 can now reuse this slot.
    SetFlag<HardEvent::V_MTE2>(slot);
    PipeBarrier<PIPE_V>();
    WaitFlag<HardEvent::MTE3_V>(slot);

    if (!value) {
      Abs(tmp, x, size);
      PipeBarrier<PIPE_V>();
      BlockReduceMax(red, tmp, rows * 4, 64, 1, 1, 8);
      PipeBarrier<PIPE_V>();
      WholeReduceMax(peak, red, 32, rows, 1, 1, 4, ReduceOrder::ORDER_ONLY_VALUE);
      PipeBarrier<PIPE_V>();
      // Preserve native rounding: descale uses multiplication, gain uses division.
      Muls(qscale, peak, 1.0f / QUANT_MAX, rows);
      Duplicate(gain, QUANT_MAX, rows);
      PipeBarrier<PIPE_V>();
      Maxs(peak, peak, MIN_DENOMINATOR, rows);
      PipeBarrier<PIPE_V>();
      Div(gain, gain, peak, rows);
      PipeBarrier<PIPE_V>();
      Brcb(dup, gain, (rows + 7) / 8, {1, 8});
      PipeBarrier<PIPE_V>();
      for (int i = 0; i < 4; i++) Mul(x[i * 64], x[i * 64], dup, 64, rows, {1, 1, 0, 32, 32, 1});
      PipeBarrier<PIPE_V>();
      if (!query) {
        Brcb(kdup, qscale, (rows + 7) / 8, {1, 8});
        PipeBarrier<PIPE_V>();
      }
    } else {
      Duplicate(tmp, divisor, size);
      PipeBarrier<PIPE_V>();
      Div(x, x, tmp, size);
      PipeBarrier<PIPE_V>();
      Maxs(x, x, -128.0f, size);
      PipeBarrier<PIPE_V>();
      Mins(x, x, QUANT_MAX, size);
      PipeBarrier<PIPE_V>();
    }
    auto ints = tmp.ReinterpretCast<int32_t>();
    auto halves = x.ReinterpretCast<half>();
    Cast(ints, x, RoundMode::CAST_RINT, size);
    PipeBarrier<PIPE_V>();
    SetDeqScale((half)1.0f);
    PipeBarrier<PIPE_V>();
    Cast(halves, ints, RoundMode::CAST_ROUND, size);
    PipeBarrier<PIPE_V>();
    Cast(dst, halves, RoundMode::CAST_TRUNC, size);

    SetFlag<HardEvent::V_MTE3>(slot);
    WaitFlag<HardEvent::V_MTE3>(slot);
    if (query) {
      // Write [head, token] scales directly; Q stays in [token, head, dim].
      DataCopy(QO[(start * QUERY_HEADS + head) * HEAD_DIM], dst,
               DataCopyParams{static_cast<uint16_t>(rows), INT8_BLOCKS, 0, (QUERY_HEADS - 1) * INT8_BLOCKS});
      DataCopyPad(QS[head * tokens + start], qscale, DataCopyExtParams{1, rows * 4, 0, 0, 0});
    } else {
      WaitFlag<HardEvent::MTE2_S>(slot);
      for (uint32_t j = 0; j < rows; j++) {
        int64_t block = pages.GetValue(j), offset = positions.GetValue(j);
        if (block < 0 || block >= numPages || offset < 0 || offset >= BLOCK_SIZE) continue;
        int64_t addr = block * pitch + offset * 32;
        DataCopyParams nz{8, 1, 0, BLOCK_SIZE - 1};
        if (value)
          DataCopy(VC[addr], dst[j * HEAD_DIM], nz);
        else {
          DataCopy(KC[addr], dst[j * HEAD_DIM], nz);
          DataCopyPad(KD[block * (pitch / 4) + offset], kdup[j * 8], DataCopyExtParams{1, 4, 0, 0, 0});
        }
      }
    }
    SetFlag<HardEvent::MTE3_V>(slot);
  }
  for (int i = 0; i < 2; i++) {
    WaitFlag<HardEvent::V_MTE2>(i);
    WaitFlag<HardEvent::MTE3_V>(i);
  }
}
// CANN 9.3 generates launch stubs for named kernels. Keep the device
// implementation templated and expose one entry point per Q head count.
#define DEFINE_QFA_QUANT_CACHE(HEADS) \
  extern "C" __global__ __aicore__ void qfa_quant_cache_kernel_##HEADS( \
      GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vs, GM_ADDR page, GM_ADDR pos, GM_ADDR qo, GM_ADDR qs, \
      GM_ADDR kc, GM_ADDR kd, GM_ADDR vc, uint32_t tokens, uint32_t pitch, uint32_t numPages) { \
    qfa_quant_cache_impl<HEADS>(q, k, v, vs, page, pos, qo, qs, kc, kd, vc, tokens, pitch, numPages); \
  }

DEFINE_QFA_QUANT_CACHE(2)
DEFINE_QFA_QUANT_CACHE(4)
DEFINE_QFA_QUANT_CACHE(8)
DEFINE_QFA_QUANT_CACHE(16)
#undef DEFINE_QFA_QUANT_CACHE

extern "C" void launch_qfa_quant_cache(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* vs, uint8_t* page,
                                       uint8_t* pos, uint8_t* qo, uint8_t* qs, uint8_t* kc, uint8_t* kd, uint8_t* vc,
                                       uint32_t tokens, uint32_t pitch, uint32_t numPages, uint32_t heads) {
  if (heads == 2) {
    qfa_quant_cache_kernel_2<<<CORES, nullptr, stream>>>(q, k, v, vs, page, pos, qo, qs, kc, kd, vc, tokens,
                                                         pitch, numPages);
    return;
  }
  if (heads == 4) {
    qfa_quant_cache_kernel_4<<<CORES, nullptr, stream>>>(q, k, v, vs, page, pos, qo, qs, kc, kd, vc, tokens,
                                                         pitch, numPages);
    return;
  }
  if (heads == 8) {
    qfa_quant_cache_kernel_8<<<CORES, nullptr, stream>>>(q, k, v, vs, page, pos, qo, qs, kc, kd, vc, tokens,
                                                         pitch, numPages);
    return;
  }
  if (heads == 16) {
    qfa_quant_cache_kernel_16<<<CORES, nullptr, stream>>>(q, k, v, vs, page, pos, qo, qs, kc, kd, vc, tokens,
                                                         pitch, numPages);
    return;
  }
}
