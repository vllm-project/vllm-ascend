// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include <cstdint>

// Invalid device metadata or union status triggers AscendC::Trap() and returns immediately
// without draining faulted UB queues, preventing downstream sparse attention from reading stale slot KV.
#ifndef SELECTED_KV_CHECK
  #define SELECTED_KV_CHECK(c, m) \
    do {                          \
      (void)(m);                  \
      if (!(c)) AscendC::Trap();  \
    } while (0)
#endif
#ifndef SELECTED_KV_LAUNCH
  #define SELECTED_KV_LAUNCH(b, s, f, ...) f<<<(b), nullptr, (s)>>>(__VA_ARGS__)
#endif

namespace {
using namespace AscendC;
constexpr uint32_t CORES = 32U, CHUNK = 2048U, STRIDE = 8U;
constexpr uint32_t MAX_HISTORY = 1048576U;
constexpr uint32_t MASK_STRIDE = 256U, MAX_LOCAL_IDS = 4096U, MAX_BASE_WINDOW = 4096U, MAX_COLUMNS = 16384U;
constexpr uint32_t MAX_COPY_BYTES = 32768U, REDUCE_ROWS = 4096U, GROUP_SCALE_IDS = 16384U;
constexpr uint32_t MAX_WAVE_RUNS = 48U, MAX_IDX_WINDOW = 2048U;
constexpr int32_t MAX_BATCHED_TOKENS = 65536;

#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
using CopyQueue = TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2>;
enum class RowState : uint8_t { Invalid, Full, Selected };
struct RowAddress {
  uint64_t source = 0, destination = 0;
};
struct PageAddress {
  uint32_t column = UINT32_MAX;
  uint64_t dstBase = 0, srcBase = 0;
};

template <HardEvent E>
__aicore__ inline void Fence() {
  event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(E));
  SetFlag<E>(id);
  WaitFlag<E>(id);
}
template <typename T>
__aicore__ inline GlobalTensor<T> BindGm(GM_ADDR a) {
  GlobalTensor<T> t;
  t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
  return t;
}
template <typename T>
__aicore__ inline GlobalTensor<T> BindGmAddr(uint64_t addr) {
  GlobalTensor<T> t;
  t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(static_cast<uintptr_t>(addr)));
  return t;
}
__aicore__ inline uint32_t AlignUp32(uint32_t b) { return (b + 31U) & ~31U; }
template <typename T>
__aicore__ inline LocalTensor<T> AllocUb(TPipe& p, TBuf<TPosition::VECCALC>& b, uint32_t n) {
  p.InitBuffer(b, n * sizeof(T));
  return b.Get<T>();
}
template <typename U, typename T>
__aicore__ inline LocalTensor<U> As(LocalTensor<T> t) {
  return t.template ReinterpretCast<U>();
}
__aicore__ inline bool Ok(bool c, const __gm__ char* m) {
  SELECTED_KV_CHECK(c, m);
  return c;
}
__aicore__ inline GatherMaskParams CompactParams() { return {1U, 1U, 8U, 8U}; }
__aicore__ inline uint32_t HistoryPages(uint32_t h, uint32_t pageRows) { return (h + pageRows - 1U) / pageRows; }

__aicore__ inline void CopyGmToUb(LocalTensor<uint8_t> ub, uint64_t srcAddr, uint32_t bytes) {
  auto src = BindGmAddr<uint8_t>(srcAddr);
  if (((srcAddr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
    DataCopy(ub, src, bytes);
  } else {
    DataCopyPad(ub, src, {1, bytes, 0, 0, 0}, DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
  }
}

__aicore__ inline void CopyUbToGm(uint64_t dstAddr, LocalTensor<uint8_t> ub, uint32_t bytes) {
  auto dst = BindGmAddr<uint8_t>(dstAddr);
  if (((dstAddr | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
    DataCopy(dst, ub, bytes);
  } else {
    DataCopyPad(dst, ub, {1, bytes, 0, 0, 0});
  }
}

__aicore__ inline void DrainWave(CopyQueue& copyQ, const uint64_t* dsts, const uint32_t* bytes, const uint32_t* ubOffs,
                                 uint32_t count) {
  auto loc = copyQ.DeQue<uint8_t>();
  for (uint32_t k = 0U; k < count; ++k) {
    CopyUbToGm(dsts[k], loc[ubOffs[k]], bytes[k]);
  }
  copyQ.FreeTensor(loc);
}

template <typename... W>
__aicore__ inline void WriteWords(LocalTensor<int32_t>& ub, GlobalTensor<int32_t> gm, W... words) {
  Duplicate(ub, 0, STRIDE);
  Fence<HardEvent::V_S>();
  const int32_t vals[] = {words...};
  for (uint32_t i = 0U; i < static_cast<uint32_t>(sizeof...(W)); ++i) {
    ub.SetValue(i, vals[i]);
  }
  Fence<HardEvent::S_MTE3>();
  DataCopy(gm, ub, STRIDE);
}

__aicore__ inline RowState ResolveRow(int32_t id, int32_t h, uint32_t pageRows, uint32_t scale,
                                      LocalTensor<int32_t>& tbl, GlobalTensor<uint64_t>& basesGm,
                                      LocalTensor<uint64_t>& localBases, uint32_t& baseWinStart,
                                      uint32_t& baseWinLen, uint64_t dstCacheBase, uint64_t srcOff,
                                      uint32_t rowBytes, uint64_t dstStride, uint32_t srcPgs, uint32_t dstPgs,
                                      PageAddress& cached, RowAddress& addr) {
  if (!Ok(id >= 0 && id < h, "Selected copy token outside history")) {
    return RowState::Invalid;
  }
  const uint32_t uid = static_cast<uint32_t>(id), col = uid / pageRows;
  if (col != cached.column) {
    const int32_t pg = tbl.GetValue(col);
    const auto upg = static_cast<uint32_t>(pg);
    if (!Ok(pg >= 0 && upg < dstPgs, "Selected copy page outside destination domain")) {
      return RowState::Invalid;
    }
    const uint32_t schedPg = upg / scale, subPg = upg % scale;
    if (!Ok(schedPg < srcPgs, "Selected copy page outside source domain")) {
      return RowState::Invalid;
    }
    if (schedPg < baseWinStart || schedPg >= baseWinStart + baseWinLen) {
      if (baseWinLen != 0U) {
        Fence<HardEvent::S_MTE2>();
      }
      baseWinStart = (schedPg / MAX_BASE_WINDOW) * MAX_BASE_WINDOW;
      baseWinLen = srcPgs - baseWinStart < MAX_BASE_WINDOW ? srcPgs - baseWinStart : MAX_BASE_WINDOW;
      DataCopyPadExtParams<uint64_t> pad64{false, 0, 0, 0};
      DataCopyPad(localBases, basesGm[baseWinStart], {1, baseWinLen * 8U, 0, 0, 0}, pad64);
      Fence<HardEvent::MTE2_S>();
    }
    const uint64_t subBytes = static_cast<uint64_t>(subPg) * pageRows * rowBytes;
    const uint64_t subSrcOff = srcOff + subBytes;
    const uint64_t blob = localBases.GetValue(schedPg - baseWinStart);
    if (!Ok(subSrcOff >= srcOff && ((blob == 0U) || (blob <= UINT64_MAX - subSrcOff)),
            "Selected copy main offset overflows")) {
      return RowState::Invalid;
    }
    cached = {col, dstCacheBase + static_cast<uint64_t>(upg) * dstStride, (blob == 0U) ? 0U : (blob + subSrcOff)};
  }
  const uint64_t rOff = static_cast<uint64_t>(uid % pageRows) * rowBytes;
  addr.destination = cached.dstBase + rOff;
  if (cached.srcBase == 0U) {
    return RowState::Full;
  }
  if (!Ok(cached.srcBase <= UINT64_MAX - rOff - (rowBytes - 1U), "Invalid selected row address")) {
    return RowState::Invalid;
  }
  addr.source = cached.srcBase + rOff;
  return RowState::Selected;
}

__aicore__ inline bool Adjacent(const RowAddress& cur, const RowAddress& nxt, uint32_t run, uint32_t rowBytes) {
  const uint64_t b = static_cast<uint64_t>(run) * rowBytes;
  return nxt.source >= cur.source && nxt.source - cur.source == b && nxt.destination >= cur.destination &&
         nxt.destination - cur.destination == b;
}

__aicore__ inline void MapQueryChunk(GlobalTensor<int32_t>& topkGm, uint64_t topkBaseAddr, LocalTensor<uint32_t>& bits,
                                     LocalTensor<int32_t>& raw, LocalTensor<float>& flt, LocalTensor<uint32_t>& valid,
                                     LocalTensor<uint8_t>& live, LocalTensor<uint8_t>& hi, LocalTensor<uint8_t>& bad,
                                     LocalTensor<uint8_t>& extra, float hF, float limF, uint64_t gmOff, uint32_t n,
                                     bool& firstIter, uint32_t& error) {
  if (!firstIter) {
    Fence<HardEvent::V_MTE2>();
    Fence<HardEvent::S_V>();
  }
  firstIter = false;
  const uint32_t aligned = ((n + 63U) / 64U) * 64U;
  if (n == aligned && (((topkBaseAddr + gmOff * sizeof(int32_t)) & 31ULL) == 0ULL)) {
    DataCopy(raw, topkGm[gmOff], n);
  } else {
    Duplicate(raw, -1, aligned);
    Fence<HardEvent::V_MTE2>();
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(raw, topkGm[gmOff], {1, n * 4U, 0, 0, 0}, pad);
  }
  Fence<HardEvent::MTE2_V>();
  Cast(flt, raw, RoundMode::CAST_NONE, aligned);
  PipeBarrier<PIPE_V>();
  CompareScalar(live, flt, 0.0F, CMPMODE::GE, aligned);
  CompareScalar(hi, flt, hF, CMPMODE::LT, aligned);
  CompareScalar(bad, flt, -1.0F, CMPMODE::LT, aligned);
  CompareScalar(extra, flt, limF, CMPMODE::GE, aligned);
  PipeBarrier<PIPE_V>();
  And(As<uint16_t>(live), As<uint16_t>(live), As<uint16_t>(hi), aligned / 16U);
  Or(As<uint16_t>(bad), As<uint16_t>(bad), As<uint16_t>(extra), aligned / 16U);
  PipeBarrier<PIPE_V>();
  uint64_t vc = 0U;
  GatherMask(valid, As<uint32_t>(raw), As<uint32_t>(live), true, aligned, CompactParams(), vc);
  Fence<HardEvent::V_S>();
  auto badW = As<uint32_t>(bad);
  for (uint32_t w = 0U; w < aligned / 32U; ++w) {
    error |= badW.GetValue(w);
  }
  uint32_t curW = UINT32_MAX, curM = 0U;
  for (uint32_t i = 0U; i < static_cast<uint32_t>(vc); ++i) {
    const uint32_t id = valid.GetValue(i);
    if ((id >> 5U) != curW) {
      if (curM != 0U) {
        bits.SetValue(curW, bits.GetValue(curW) | curM);
      }
      curW = id >> 5U;
      curM = 0U;
    }
    curM |= (1U << (id & 31U));
  }
  if (curM != 0U) {
    bits.SetValue(curW, bits.GetValue(curW) | curM);
  }
}
#endif
}  // namespace

// Three-stage 32-core UB bitset union (map -> reduce -> finish) separated by GM launch barriers.
extern "C" __global__ __aicore__ void selected_kv_map_queries_kernel(GM_ADDR topk, GM_ADDR partBits, GM_ADDR partErr,
                                                                     uint32_t history, uint32_t query,
                                                                     uint32_t validLimit, uint32_t topkWidth,
                                                                     uint32_t rowStride, uint32_t wordsPerCore) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  auto topkGm = BindGm<int32_t>(topk), errGm = BindGm<int32_t>(partErr);
  auto partBitsGm = BindGm<uint32_t>(partBits);
  const uint32_t totalWords = CORES * wordsPerCore;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b0, b1, b2, b3, b4, b5;
  auto bits = AllocUb<uint32_t>(pipe, b0, totalWords), valid = AllocUb<uint32_t>(pipe, b3, CHUNK);
  auto raw = AllocUb<int32_t>(pipe, b1, CHUNK), errOut = AllocUb<int32_t>(pipe, b5, STRIDE);
  auto flt = AllocUb<float>(pipe, b2, CHUNK);
  auto live = AllocUb<uint8_t>(pipe, b4, MASK_STRIDE * 4U);
  auto hi = live[MASK_STRIDE], bad = live[MASK_STRIDE * 2U], extra = live[MASK_STRIDE * 3U];
  for (uint32_t off = 0U; off < totalWords; off += 8192U) {
    Duplicate(As<int32_t>(bits[off]), 0, totalWords - off < 8192U ? totalWords - off : 8192U);
  }
  Duplicate(As<uint16_t>(live), static_cast<uint16_t>(0U), MASK_STRIDE * 2U);
  Fence<HardEvent::V_S>();
  uint32_t error = 0U;
  const float hF = static_cast<float>(static_cast<int32_t>(history));
  const float limF = static_cast<float>(static_cast<int32_t>(validLimit));
  bool firstIter = true;

  const uint64_t topkBaseAddr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk));
  if (rowStride == topkWidth) {
    const uint64_t totalElems = static_cast<uint64_t>(query) * topkWidth;
    const uint64_t perCore = (((totalElems + CORES - 1U) / CORES + 7U) / 8U) * 8U;
    const uint64_t coreBegin = static_cast<uint64_t>(GetBlockIdx()) * perCore;
    const uint64_t coreEnd =
        coreBegin < totalElems ? (coreBegin + perCore < totalElems ? coreBegin + perCore : totalElems) : coreBegin;
    for (uint64_t pos = coreBegin; pos < coreEnd; pos += CHUNK) {
      const uint32_t n = static_cast<uint32_t>(coreEnd - pos < CHUNK ? coreEnd - pos : CHUNK);
      MapQueryChunk(topkGm, topkBaseAddr, bits, raw, flt, valid, live, hi, bad, extra, hF, limF, pos, n, firstIter,
                    error);
    }
  } else {
    const uint32_t tilesPerRow = (topkWidth + CHUNK - 1U) / CHUNK;
    const uint64_t totalTiles = static_cast<uint64_t>(query) * tilesPerRow;
    for (uint64_t tile = GetBlockIdx(); tile < totalTiles; tile += CORES) {
      const uint64_t qIdx = tile / tilesPerRow;
      const uint32_t colOff = static_cast<uint32_t>(tile % tilesPerRow) * CHUNK;
      const uint32_t n = topkWidth - colOff < CHUNK ? topkWidth - colOff : CHUNK;
      MapQueryChunk(topkGm, topkBaseAddr, bits, raw, flt, valid, live, hi, bad, extra, hF, limF,
                    qIdx * rowStride + colOff, n, firstIter, error);
    }
  }

  Fence<HardEvent::S_MTE3>();
  DataCopy(partBitsGm[static_cast<uint64_t>(GetBlockIdx()) * totalWords], bits, totalWords);
  Fence<HardEvent::MTE3_S>();
  WriteWords(errOut, errGm[GetBlockIdx() * STRIDE], error != 0U ? 1 : 0);
#endif
}

extern "C" __global__ __aicore__ void selected_kv_reduce_bitmap_kernel(
    GM_ADDR partBits, GM_ADDR partErr, GM_ADDR groups, GM_ADDR bitmap, uint32_t wordsPerCore) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  auto partBitsGm = BindGm<uint32_t>(partBits), bitmapGm = BindGm<uint32_t>(bitmap);
  auto errGm = BindGm<int32_t>(partErr), groupsGm = BindGm<int32_t>(groups);
  const uint32_t totalWords = CORES * wordsPerCore, firstWord = GetBlockIdx() * wordsPerCore;
  TPipe pipe;
  TBuf<TPosition::VECCALC> b0, b1, b2, b3, b4;
  auto mat = AllocUb<uint32_t>(pipe, b0, totalWords), dSrc = AllocUb<uint32_t>(pipe, b1, REDUCE_ROWS);
  auto dDst = AllocUb<uint32_t>(pipe, b2, REDUCE_ROWS);
  auto allErr = AllocUb<int32_t>(pipe, b3, CORES * STRIDE), stats = AllocUb<int32_t>(pipe, b4, STRIDE);
  for (uint32_t p = 0U; p < CORES; ++p) {
    DataCopy(mat[p * wordsPerCore], partBitsGm[static_cast<uint64_t>(p) * totalWords + firstWord], wordsPerCore);
  }
  DataCopy(allErr, errGm, CORES * STRIDE);
  Fence<HardEvent::MTE2_V>();
  Fence<HardEvent::MTE2_S>();
  for (uint32_t half = CORES / 2U; half > 0U; half >>= 1U) {
    const uint32_t words = half * wordsPerCore;
    for (uint32_t off = 0U; off < words; off += 8192U) {
      const uint32_t w = words - off < 8192U ? words - off : 8192U;
      Or(As<uint16_t>(mat[off]), As<uint16_t>(mat[off]), As<uint16_t>(mat[words + off]), w * 2U);
    }
    PipeBarrier<PIPE_V>();
  }
  Duplicate(As<int32_t>(dSrc), 0, REDUCE_ROWS);
  PipeBarrier<PIPE_V>();
  uint32_t count = 0U, error = 0U;
  for (uint32_t off = 0U; off < wordsPerCore * 32U; off += REDUCE_ROWS) {
    if (off != 0U) {
      PipeBarrier<PIPE_V>();
    }
    const uint32_t rows = wordsPerCore * 32U - off < REDUCE_ROWS ? wordsPerCore * 32U - off : REDUCE_ROWS;
    uint64_t sub = 0U;
    GatherMask(dDst, dSrc, mat[off / 32U], true, rows, CompactParams(), sub);
    Fence<HardEvent::V_S>();
    count += static_cast<uint32_t>(sub);
  }
  for (uint32_t p = 0U; p < CORES; ++p) {
    error |= static_cast<uint32_t>(allErr.GetValue(p * STRIDE));
  }
  Fence<HardEvent::V_MTE3>();
  DataCopy(bitmapGm[firstWord], mat, wordsPerCore);
  Fence<HardEvent::MTE3_S>();
  WriteWords(stats, groupsGm[GetBlockIdx() * STRIDE], static_cast<int32_t>(count), static_cast<int32_t>(error));
#endif
}

extern "C" __global__ __aicore__ void selected_kv_finish_bitmap_kernel(
    GM_ADDR groups, GM_ADDR bitmap, GM_ADDR sources, GM_ADDR lengths, uint32_t query, uint32_t capacity,
    uint32_t wordsPerCore) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  auto groupsGm = BindGm<int32_t>(groups), sourcesGm = BindGm<int32_t>(sources), lengthsGm = BindGm<int32_t>(lengths);
  auto bitmapGm = BindGm<uint32_t>(bitmap);
  TPipe pipe;
  TBuf<TPosition::VECCALC> b0, b1, b2, b3, b4;
  auto bits = AllocUb<uint32_t>(pipe, b0, wordsPerCore);
  auto in = AllocUb<int32_t>(pipe, b1, 8192U);
  auto out = AllocUb<int32_t>(pipe, b2, 8192U), outLen = AllocUb<int32_t>(pipe, b3, STRIDE);
  auto allGroups = AllocUb<int32_t>(pipe, b4, CORES * STRIDE);
  DataCopy(allGroups, groupsGm, CORES * STRIDE);
  Fence<HardEvent::MTE2_S>();
  uint32_t before = 0U, total = 0U, error = 0U;
  for (uint32_t g = 0U; g < CORES; ++g) {
    const uint32_t c = static_cast<uint32_t>(allGroups.GetValue(g * STRIDE));
    if (g < GetBlockIdx()) {
      before += c;
    }
    total += c;
    error |= static_cast<uint32_t>(allGroups.GetValue(g * STRIDE + 1U));
  }
  if (GetBlockIdx() == 0U) {
    WriteWords(outLen, lengthsGm, static_cast<int32_t>(total), static_cast<int32_t>(query),
               static_cast<int32_t>(total + query), static_cast<int32_t>(error), total > capacity ? 1 : 0);
  }
  if ((total > capacity) || (error != 0U)) {
    return;
  }
  const uint32_t firstWord = GetBlockIdx() * wordsPerCore;
  uint32_t packed = 0U;
  DataCopy(bits, bitmapGm[firstWord], wordsPerCore);
  Fence<HardEvent::MTE2_V>();
  Fence<HardEvent::S_V>();
  for (uint32_t off = 0U; off < wordsPerCore * 32U; off += 8192U) {
    const uint32_t rows = wordsPerCore * 32U - off < 8192U ? wordsPerCore * 32U - off : 8192U;
    uint64_t cnt = 0U;
    ArithProgression(in, static_cast<int32_t>(firstWord * 32U + off), 1, rows);
    PipeBarrier<PIPE_V>();
    GatherMask(As<uint32_t>(out), As<uint32_t>(in), bits[off / 32U], true, rows, CompactParams(), cnt);
    Fence<HardEvent::V_S>();
    const uint32_t sel = static_cast<uint32_t>(cnt);
    if (sel != 0U) {
      Fence<HardEvent::V_MTE3>();
      DataCopyPad(sourcesGm[before + packed], out, {1, sel * 4U, 0, 0, 0});
      Fence<HardEvent::MTE3_S>();
    }
    packed += sel;
    Fence<HardEvent::S_V>();
  }
#endif
}

// Partitions 32 AIV cores into groups of `groupCores` lanes; each group streams contiguous Main-KV row runs
// across 1 or 2 cache components (e.g., packed C8 / C4 compressed KV, or separate BF16/FP16 k_nope + k_pe).
extern "C" __global__ __aicore__ void selected_kv_inplace_copy_kernel(
    GM_ADDR ids, GM_ADDR status, GM_ADDR objectBases, GM_ADDR metadata, GM_ADDR table, GM_ADDR cache0, GM_ADDR cache1,
    uint64_t srcOff0, uint64_t srcOff1, uint32_t rowBytes0, uint32_t rowBytes1, uint64_t dstStride0,
    uint64_t dstStride1, uint32_t numComps, uint32_t pageRows, uint32_t blockScale, uint32_t requests,
    uint32_t capacity, uint32_t sourcePages, uint32_t tableRows, uint32_t tableColumns, uint32_t tableStride,
    uint32_t destinationPages, uint32_t groupCores) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  const uint32_t rowBytesArr[2] = {rowBytes0, rowBytes1};
  const uint64_t srcOffArr[2] = {srcOff0, srcOff1};
  const uint64_t dstStrideArr[2] = {dstStride0, dstStride1};
  const uint32_t scale = blockScale;
  auto sel = BindGm<int32_t>(ids), state = BindGm<int32_t>(status), meta = BindGm<int32_t>(metadata);
  auto blockTable = BindGm<int32_t>(table);
  auto pages = BindGm<uint64_t>(objectBases);
  const uint64_t dstBaseArr[2] = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache0)),
                                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(numComps == 2U ? cache1 : cache0))};
  TPipe pipe;
  CopyQueue copyQ;
  TBuf<TPosition::VECCALC> idsBuf, tblBuf, basesBuf;
  pipe.InitBuffer(copyQ, 2, MAX_COPY_BYTES);
  auto localIds = AllocUb<int32_t>(pipe, idsBuf, MAX_LOCAL_IDS);
  auto localTbl = AllocUb<int32_t>(pipe, tblBuf, MAX_COLUMNS);
  auto localBases = AllocUb<uint64_t>(pipe, basesBuf, MAX_BASE_WINDOW);
  uint32_t baseWinStart = 0U, baseWinLen = 0U;
  uint64_t prevDst[MAX_WAVE_RUNS], curSrc[MAX_WAVE_RUNS], curDst[MAX_WAVE_RUNS];
  uint32_t prevBytes[MAX_WAVE_RUNS], prevUbOff[MAX_WAVE_RUNS], curBytes[MAX_WAVE_RUNS], curUbOff[MAX_WAVE_RUNS];
  const uint32_t group = GetBlockIdx() / groupCores, lane = GetBlockIdx() % groupCores;
  const uint32_t groups = GetBlockNum() / groupCores;
  bool usedUb = false;
  for (uint32_t r = group; r < requests; r += groups) {
    const int32_t row = meta.GetValue(r * 4U), h = meta.GetValue(r * 4U + 1U);
    const int32_t q = meta.GetValue(r * 4U + 3U), cv = state.GetValue(r * 8U);
    const uint32_t histPages = h > 0 ? HistoryPages(static_cast<uint32_t>(h), pageRows) : 0U;
    const bool valid = row >= 0 && static_cast<uint32_t>(row) < tableRows && h > 0 &&
                       h <= static_cast<int32_t>(MAX_HISTORY) && histPages <= tableColumns &&
                       histPages <= MAX_COLUMNS && q > 0 && q <= MAX_BATCHED_TOKENS && cv >= 0 &&
                       static_cast<uint32_t>(cv) <= capacity && cv <= h && state.GetValue(r * 8U + 1U) == q &&
                       state.GetValue(r * 8U + 3U) == 0 && state.GetValue(r * 8U + 4U) == 0;
    if (!Ok(valid, "Invalid original-page copy metadata or union status")) {
      return;
    }
    const uint32_t cnt = static_cast<uint32_t>(cv), perLane = (cnt + groupCores - 1U) / groupCores;
    const uint32_t begin = lane * perLane, end = begin + perLane < cnt ? begin + perLane : cnt;
    if (begin >= end) {
      continue;
    }
    if (usedUb) {
      Fence<HardEvent::S_MTE2>();
    }
    usedUb = true;
    DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    DataCopyPad(localTbl, blockTable[static_cast<uint64_t>(row) * tableStride], {1, histPages * 4U, 0, 0, 0}, pad);
    for (uint32_t span = begin; span < end; span += MAX_LOCAL_IDS) {
      if (span != begin) {
        Fence<HardEvent::S_MTE2>();
      }
      const uint32_t spanEnd = span + MAX_LOCAL_IDS < end ? span + MAX_LOCAL_IDS : end;
      DataCopyPad(localIds, sel[static_cast<uint64_t>(r) * capacity + span], {1, (spanEnd - span) * 4U, 0, 0, 0}, pad);
      Fence<HardEvent::MTE2_S>();
      for (uint32_t comp = 0U; comp < numComps; ++comp) {
        const uint32_t rowBytes = rowBytesArr[comp], maxRun = MAX_COPY_BYTES / rowBytes;
        const uint64_t srcOff = srcOffArr[comp], dstStride = dstStrideArr[comp], dstCacheBase = dstBaseArr[comp];
        PageAddress cached;
        RowAddress savedAddr;
        RowState savedSt = RowState::Full;
        bool hasSaved = false;
        uint32_t prevCount = 0U, curIdx = span;
        while (curIdx < spanEnd) {
          uint32_t wCount = 0U, ubCursor = 0U;
          while (wCount < MAX_WAVE_RUNS && curIdx < spanEnd) {
            RowAddress cur, nxt;
            RowState st;
            if (hasSaved) {
              st = savedSt;
              cur = savedAddr;
              hasSaved = false;
            } else {
              st = ResolveRow(localIds.GetValue(curIdx - span), h, pageRows, scale, localTbl, pages, localBases,
                              baseWinStart, baseWinLen, dstCacheBase, srcOff, rowBytes, dstStride, sourcePages,
                              destinationPages, cached, cur);
            }
            if (st == RowState::Invalid) {
              return;
            }
            if (st == RowState::Full) {
              ++curIdx;
              continue;
            }
            const uint32_t availBytes = MAX_COPY_BYTES - ubCursor;
            const uint32_t waveMaxRun = availBytes / rowBytes < maxRun ? availBytes / rowBytes : maxRun;
            if (waveMaxRun == 0U) {
              savedSt = st;
              savedAddr = cur;
              hasSaved = true;
              break;
            }
            uint32_t run = 1U;
            while (run < waveMaxRun && curIdx + run < spanEnd) {
              const auto nxtSt = ResolveRow(localIds.GetValue(curIdx + run - span), h, pageRows, scale, localTbl, pages,
                                            localBases, baseWinStart, baseWinLen, dstCacheBase, srcOff, rowBytes,
                                            dstStride, sourcePages, destinationPages, cached, nxt);
              if (nxtSt == RowState::Invalid) {
                return;
              }
              if (nxtSt == RowState::Full) {
                savedSt = RowState::Full;
                hasSaved = true;
                break;
              }
              if (!Adjacent(cur, nxt, run, rowBytes)) {
                savedSt = RowState::Selected;
                savedAddr = nxt;
                hasSaved = true;
                break;
              }
              ++run;
            }
            const uint32_t runBytes = run * rowBytes;
            const uint32_t slotStride = AlignUp32(runBytes);
            if (slotStride > availBytes) {
              if (run <= 1U) {
                savedSt = RowState::Selected;
                savedAddr = cur;
                hasSaved = true;
                break;
              }
              --run;
              hasSaved = false;
            }
            const uint32_t finalBytes = run * rowBytes;
            curSrc[wCount] = cur.source;
            curDst[wCount] = cur.destination;
            curBytes[wCount] = finalBytes;
            curUbOff[wCount] = ubCursor;
            ubCursor += AlignUp32(finalBytes);
            ++wCount;
            curIdx += run;
          }
          if (wCount != 0U) {
            auto loc = copyQ.AllocTensor<uint8_t>();
            for (uint32_t k = 0U; k < wCount; ++k) {
              CopyGmToUb(loc[curUbOff[k]], curSrc[k], curBytes[k]);
            }
            copyQ.EnQue(loc);
            if (prevCount != 0U) {
              DrainWave(copyQ, prevDst, prevBytes, prevUbOff, prevCount);
            }
            for (uint32_t k = 0U; k < wCount; ++k) {
              prevDst[k] = curDst[k];
              prevBytes[k] = curBytes[k];
              prevUbOff[k] = curUbOff[k];
            }
            prevCount = wCount;
          }
        }
        if (prevCount != 0U) {
          DrainWave(copyQ, prevDst, prevBytes, prevUbOff, prevCount);
        }
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
#endif
}

// Lossless full-page Host-DDR UVA -> Paged HBM Indexer loader across 1 or 2 cache components (0 HCCS).
extern "C" __global__ __aicore__ void ddr_indexer_load_kernel(
    GM_ADDR blockIds, GM_ADDR srcBases, GM_ADDR cache0, GM_ADDR cache1, uint64_t srcOff0, uint64_t srcOff1,
    uint32_t pageBytes0, uint32_t pageBytes1, uint64_t dstStride0, uint64_t dstStride1, uint32_t numComps,
    uint32_t blockScale, uint32_t numBlocks, uint32_t dstPages) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  const uint32_t pageBytesArr[2] = {pageBytes0, pageBytes1};
  const uint64_t srcOffArr[2] = {srcOff0, srcOff1};
  const uint64_t dstStrideArr[2] = {dstStride0, dstStride1};
  const uint32_t maxSchedBlock = dstPages / blockScale;
  const uint32_t coreIdx = GetBlockIdx(), perCore = (numBlocks + CORES - 1U) / CORES;
  const uint32_t coreBegin = coreIdx * perCore;
  const uint32_t coreEnd = coreBegin < numBlocks ? (coreBegin + perCore < numBlocks ? coreBegin + perCore : numBlocks)
                                                 : coreBegin;
  if (coreBegin >= coreEnd) {
    return;
  }

  auto idsGm = BindGm<int32_t>(blockIds);
  auto basesGm = BindGm<uint64_t>(srcBases);
  const uint64_t dstBaseArr[2] = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache0)),
                                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(numComps == 2U ? cache1 : cache0))};

  TPipe pipe;
  CopyQueue copyQ;
  TBuf<TPosition::VECCALC> idsBuf, basesBuf;
  pipe.InitBuffer(copyQ, 2, MAX_COPY_BYTES);
  auto localIds = AllocUb<int32_t>(pipe, idsBuf, MAX_IDX_WINDOW);
  auto localBases = AllocUb<uint64_t>(pipe, basesBuf, MAX_IDX_WINDOW);

  bool hasPrev = false;
  uint64_t prevDst = 0ULL;
  uint32_t prevBytes = 0U;

  for (uint32_t win = coreBegin; win < coreEnd; win += MAX_IDX_WINDOW) {
    if (win != coreBegin) {
      Fence<HardEvent::S_MTE2>();
    }
    const uint32_t winLen = coreEnd - win < MAX_IDX_WINDOW ? coreEnd - win : MAX_IDX_WINDOW;
    DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    DataCopyPadExtParams<uint64_t> pad64{false, 0, 0, 0};
    DataCopyPad(localIds, idsGm[win], {1, winLen * 4U, 0, 0, 0}, pad32);
    DataCopyPad(localBases, basesGm[win], {1, winLen * 8U, 0, 0, 0}, pad64);
    Fence<HardEvent::MTE2_S>();

    for (uint32_t i = 0U; i < winLen; ++i) {
      const int32_t blk = localIds.GetValue(i);
      const uint64_t base = localBases.GetValue(i);
      if (!Ok(blk >= 0 && static_cast<uint32_t>(blk) < maxSchedBlock && base != 0ULL,
              "Invalid DDR indexer block ID or unmapped UVA base")) {
        return;
      }
      const uint32_t ublk = static_cast<uint32_t>(blk);
      for (uint32_t sub = 0U; sub < blockScale; ++sub) {
        const uint32_t upg = ublk * blockScale + sub;
        for (uint32_t c = 0U; c < numComps; ++c) {
          const uint32_t pBytes = pageBytesArr[c];
          const uint64_t subSrcOff = srcOffArr[c] + static_cast<uint64_t>(sub) * pBytes;
          if (!Ok(subSrcOff >= srcOffArr[c] && base <= UINT64_MAX - subSrcOff - (pBytes - 1U),
                  "DDR indexer source address overflow")) {
            return;
          }
          const uint64_t srcPage = base + subSrcOff;
          const uint64_t dstPage = dstBaseArr[c] + static_cast<uint64_t>(upg) * dstStrideArr[c];
          for (uint32_t off = 0U; off < pBytes; off += MAX_COPY_BYTES) {
            const uint32_t chunk = pBytes - off < MAX_COPY_BYTES ? pBytes - off : MAX_COPY_BYTES;
            auto loc = copyQ.AllocTensor<uint8_t>();
            CopyGmToUb(loc, srcPage + off, chunk);
            copyQ.EnQue(loc);
            if (hasPrev) {
              auto prevLoc = copyQ.DeQue<uint8_t>();
              CopyUbToGm(prevDst, prevLoc, prevBytes);
              copyQ.FreeTensor(prevLoc);
            }
            prevDst = dstPage + off;
            prevBytes = chunk;
            hasPrev = true;
          }
        }
      }
    }
  }
  if (hasPrev) {
    auto prevLoc = copyQ.DeQue<uint8_t>();
    CopyUbToGm(prevDst, prevLoc, prevBytes);
    copyQ.FreeTensor(prevLoc);
  }
  PipeBarrier<PIPE_ALL>();
#endif
}

namespace vllm_ascend {
void launch_selected_kv_union_plan(void* s, void* topk, void* pBits, void* bmap, void* stWords, void* srcs, void* lens,
                                   uint32_t h, uint32_t q, uint32_t validLimit, uint32_t topkWidth, uint32_t rowStride,
                                   uint32_t cap) {
  const uint32_t g = (h + CORES * 2048U - 1U) / (CORES * 2048U), wpc = (g == 0U ? 1U : g) * 64U;
  auto* pErr = static_cast<uint8_t*>(stWords);
  auto* gStats = pErr + CORES * STRIDE * sizeof(int32_t);
  SELECTED_KV_LAUNCH(CORES, s, selected_kv_map_queries_kernel, static_cast<uint8_t*>(topk),
                     static_cast<uint8_t*>(pBits), pErr, h, q, validLimit, topkWidth, rowStride, wpc);
  SELECTED_KV_LAUNCH(CORES, s, selected_kv_reduce_bitmap_kernel, static_cast<uint8_t*>(pBits), pErr, gStats,
                     static_cast<uint8_t*>(bmap), wpc);
  SELECTED_KV_LAUNCH(CORES, s, selected_kv_finish_bitmap_kernel, gStats, static_cast<uint8_t*>(bmap),
                     static_cast<uint8_t*>(srcs), static_cast<uint8_t*>(lens), q, cap, wpc);
}

void launch_selected_kv_inplace_copy(void* s, void* ids, void* st, void* bases, void* meta, void* tbl, void* cache0,
                                     void* cache1, uint64_t srcOff0, uint64_t srcOff1, uint32_t rowBytes0,
                                     uint32_t rowBytes1, uint64_t dstStride0, uint64_t dstStride1, uint32_t numComps,
                                     uint32_t pageRows, uint32_t blockScale, uint32_t reqs, uint32_t cap,
                                     uint32_t sPgs, uint32_t tRows, uint32_t tCols, uint32_t tStride, uint32_t dPgs) {
  uint32_t gCores = 8U;
  while (gCores < CORES && gCores * GROUP_SCALE_IDS < cap) {
    gCores *= 2U;
  }
  SELECTED_KV_LAUNCH(CORES, s, selected_kv_inplace_copy_kernel, static_cast<uint8_t*>(ids), static_cast<uint8_t*>(st),
                     static_cast<uint8_t*>(bases), static_cast<uint8_t*>(meta), static_cast<uint8_t*>(tbl),
                     static_cast<uint8_t*>(cache0), static_cast<uint8_t*>(cache1), srcOff0, srcOff1, rowBytes0,
                     rowBytes1, dstStride0, dstStride1, numComps, pageRows, blockScale, reqs, cap, sPgs, tRows, tCols,
                     tStride, dPgs, gCores);
}

void launch_ddr_indexer_load(void* s, void* blockIds, void* srcBases, void* cache0, void* cache1, uint64_t srcOff0,
                             uint64_t srcOff1, uint32_t pageBytes0, uint32_t pageBytes1, uint64_t dstStride0,
                             uint64_t dstStride1, uint32_t numComps, uint32_t blockScale, uint32_t numBlocks,
                             uint32_t dstPages) {
  SELECTED_KV_LAUNCH(CORES, s, ddr_indexer_load_kernel, static_cast<uint8_t*>(blockIds),
                     static_cast<uint8_t*>(srcBases), static_cast<uint8_t*>(cache0), static_cast<uint8_t*>(cache1),
                     srcOff0, srcOff1, pageBytes0, pageBytes1, dstStride0, dstStride1, numComps, blockScale, numBlocks,
                     dstPages);
}
}  // namespace vllm_ascend
