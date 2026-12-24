// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "selected_kv_layout.h"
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
#ifndef SELECTED_KV_UNION_LAUNCH
  #define SELECTED_KV_UNION_LAUNCH SELECTED_KV_LAUNCH
#endif

namespace {
using namespace AscendC;
namespace skv = vllm_ascend::selected_kv;
constexpr uint32_t COPY_CORES = 32U, CHUNK = skv::kHistoryIdsPerCoreTile, STRIDE = skv::kCounterStride;
constexpr uint32_t WORD_BITS = skv::kBitmapWordBits, WORD_SHIFT = skv::kBitmapWordShift;
constexpr uint32_t MAX_HISTORY = skv::kMaxHistoryTokens;
constexpr uint32_t MASK_STRIDE = 256U, MAX_LOCAL_IDS = 4096U, MAX_BASE_WINDOW = 4096U;
constexpr uint32_t MAX_COLUMNS = skv::kMaxTableColumns, MAX_COPY_BYTES = skv::kMaxCopyBytes;
constexpr uint32_t REDUCE_ROWS = 4096U, GROUP_SCALE_IDS = 16384U, MAX_WAVE_RUNS = 48U;
constexpr int32_t MAX_BATCHED_TOKENS = static_cast<int32_t>(skv::kMaxBatchedTokens);
constexpr uint32_t AIV_UB_BYTES = 192U * 1024U, COPY_QUEUE_DEPTH = 2U;

// Per AIV: 132 KiB bitmap / reduction matrix, 32 KiB map / compaction,
// up to 4 KiB metadata and one buffer for the counts and output record.
static_assert((skv::kMaxUnionBitmapWords + 2U * REDUCE_ROWS + 4U * skv::kMaxRequests +
               skv::kUnionScratchStatusWords + STRIDE) * sizeof(uint32_t) <= AIV_UB_BYTES,
              "Union buffers must fit in the AIV unified buffer");

// TPipe aligns each queue slot and each explicit local buffer separately.
template <typename T>
constexpr uint64_t AlignedUbBytes(uint64_t count) {
  return (count * sizeof(T) + 31ULL) & ~31ULL;
}
static_assert(MAX_COPY_BYTES % 32U == 0U, "Copy waves must have a 32-byte aligned capacity");
static_assert(COPY_QUEUE_DEPTH * AlignedUbBytes<uint8_t>(MAX_COPY_BYTES) + AlignedUbBytes<int32_t>(MAX_LOCAL_IDS) +
                  AlignedUbBytes<int32_t>(MAX_COLUMNS) + AlignedUbBytes<uint64_t>(MAX_BASE_WINDOW) <= AIV_UB_BYTES,
              "Copy buffers must fit in the AIV unified buffer");

#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
using CopyQueue = TQueBind<QuePosition::VECIN, QuePosition::VECOUT, COPY_QUEUE_DEPTH>;
enum class RowState : uint8_t { Invalid, Full, Selected };
struct RowAddress {
  uint64_t source = 0, destination = 0;
};
struct Wave {
  uint64_t dst[MAX_WAVE_RUNS];
  uint32_t bytes[MAX_WAVE_RUNS], ubOff[MAX_WAVE_RUNS], count = 0U;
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

__aicore__ inline void DrainWave(CopyQueue& copyQ, const Wave& w) {
  auto loc = copyQ.DeQue<uint8_t>();
  for (uint32_t k = 0U; k < w.count; ++k) {
    CopyUbToGm(w.dst[k], loc[w.ubOff[k]], w.bytes[k]);
  }
  copyQ.FreeTensor(loc);
}

template <typename... W>
__aicore__ inline void WriteWords(LocalTensor<int32_t>& ub, GlobalTensor<int32_t> gm, W... words) {
  Fence<HardEvent::S_V>();
  Duplicate(ub, 0, STRIDE);
  Fence<HardEvent::V_S>();
  const int32_t vals[] = {words...};
  for (uint32_t i = 0U; i < static_cast<uint32_t>(sizeof...(W)); ++i) {
    ub.SetValue(i, vals[i]);
  }
  Fence<HardEvent::S_MTE3>();
  DataCopy(gm, ub, STRIDE);
  Fence<HardEvent::MTE3_S>();
}

struct BaseWindow {
  GlobalTensor<uint64_t> gm;
  LocalTensor<uint64_t> ub;
  uint32_t start = 0U, len = 0U;

  __aicore__ inline uint64_t Load(uint32_t page, uint32_t totalPages) {
    if (page < start || page >= start + len) {
      if (len != 0U) {
        Fence<HardEvent::S_MTE2>();
      }
      start = (page / MAX_BASE_WINDOW) * MAX_BASE_WINDOW;
      len = totalPages - start < MAX_BASE_WINDOW ? totalPages - start : MAX_BASE_WINDOW;
      DataCopyPad(ub, gm[start], {1, len * 8U, 0, 0, 0}, DataCopyPadExtParams<uint64_t>{false, 0, 0, 0});
      Fence<HardEvent::MTE2_S>();
    }
    return ub.GetValue(page - start);
  }
};

struct RowResolver {
  LocalTensor<int32_t>& tbl;
  BaseWindow& bases;
  int32_t h;
  uint32_t pageRows, scale, rowBytes, srcPgs, dstPgs;
  uint64_t dstCacheBase, srcOff, dstStride;
  uint32_t column = UINT32_MAX;
  uint64_t dstBase = 0U, srcBase = 0U;

  __aicore__ inline RowState Resolve(int32_t id, RowAddress& addr) {
    if (!Ok(id >= 0 && id < h, "Selected copy token outside history")) {
      return RowState::Invalid;
    }
    const uint32_t uid = static_cast<uint32_t>(id), col = uid / pageRows;
    if (col != column) {
      const int32_t pg = tbl.GetValue(col);
      const auto upg = static_cast<uint32_t>(pg);
      if (!Ok(pg >= 0 && upg < dstPgs, "Selected copy page outside destination domain")) {
        return RowState::Invalid;
      }
      const uint32_t schedPg = upg / scale, subPg = upg % scale;
      if (!Ok(schedPg < srcPgs, "Selected copy page outside source domain")) {
        return RowState::Invalid;
      }
      const uint64_t subSrcOff = srcOff + static_cast<uint64_t>(subPg) * pageRows * rowBytes;
      const uint64_t blob = bases.Load(schedPg, srcPgs);
      if (!Ok(subSrcOff >= srcOff && (blob == 0U || blob <= UINT64_MAX - subSrcOff),
              "Selected copy main offset overflows")) {
        return RowState::Invalid;
      }
      column = col;
      dstBase = dstCacheBase + static_cast<uint64_t>(upg) * dstStride;
      srcBase = blob == 0U ? 0U : blob + subSrcOff;
    }
    const uint64_t rOff = static_cast<uint64_t>(uid % pageRows) * rowBytes;
    addr.destination = dstBase + rOff;
    if (srcBase == 0U) {
      return RowState::Full;
    }
    if (!Ok(srcBase <= UINT64_MAX - rOff - (rowBytes - 1U), "Invalid selected row address")) {
      return RowState::Invalid;
    }
    addr.source = srcBase + rOff;
    return RowState::Selected;
  }
};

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
    if ((id >> WORD_SHIFT) != curW) {
      if (curM != 0U) {
        bits.SetValue(curW, bits.GetValue(curW) | curM);
      }
      curW = id >> WORD_SHIFT;
      curM = 0U;
    }
    curM |= (1U << (id & (WORD_BITS - 1U)));
  }
  if (curM != 0U) {
    bits.SetValue(curW, bits.GetValue(curW) | curM);
  }
}

class BatchUnion {
 public:
  __aicore__ inline void Run(GM_ADDR topk, GM_ADDR partBits, GM_ADDR stats, GM_ADDR sources, GM_ADDR lengths,
                             GM_ADDR metadata, uint32_t requests, uint32_t totalTokens, uint32_t topkWidth,
                             uint32_t rowStride, uint32_t capacity) {
    topkGm = BindGm<int32_t>(topk);
    topkBase = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(topk));
    partialGm = BindGm<uint32_t>(partBits);
    statsGm = BindGm<int32_t>(stats);
    idsGm = BindGm<int32_t>(sources);
    statusGm = BindGm<int32_t>(lengths);
    width = topkWidth;
    stride = rowStride;
    cap = capacity;
    core = GetBlockIdx();
    cores = GetBlockNum();

    TPipe pipe;
    TBuf<TPosition::VECCALC> bitmapBuf, workBuf, metaBuf, statsBuf;
    bits = AllocUb<uint32_t>(pipe, bitmapBuf, skv::kMaxUnionBitmapWords);
    work = AllocUb<uint32_t>(pipe, workBuf, 2U * REDUCE_ROWS);
    auto meta = AllocUb<int32_t>(pipe, metaBuf, AlignUp32(requests * 16U) / 4U);
    counts = AllocUb<int32_t>(pipe, statsBuf, skv::kUnionScratchStatusWords + STRIDE);
    record = counts[skv::kUnionScratchStatusWords];
    DataCopyPad(meta, BindGm<int32_t>(metadata), {1, requests * 16U, 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    Fence<HardEvent::MTE2_S>();

    // Every AIV sees the same immutable metadata and enters the same barriers in request order.
    uint32_t previousEnd = 0U;
    for (uint32_t r = 0U; r < requests; ++r) {
      const uint32_t i = 4U * r;
      const uint32_t h = meta.GetValue(i + 1U), start = meta.GetValue(i + 2U), q = meta.GetValue(i + 3U);
      // Negative H/start/Q become out-of-range unsigned values. Check the span before adding or indexing TopK.
      if (meta.GetValue(i) < 0 || h > MAX_HISTORY || start < previousEnd || start >= totalTokens ||
          q == 0U || q > totalTokens - start) {
        if (core == 0U) {
          WriteWords(record, statusGm[r * STRIDE], 0, 0, 0, 1);
        }
        continue;
      }
      previousEnd = start + q;
      Process(r, h, start, q);
    }
  }

 private:
  GlobalTensor<int32_t> topkGm, statsGm, idsGm, statusGm;
  GlobalTensor<uint32_t> partialGm;
  LocalTensor<uint32_t> bits, work;
  LocalTensor<int32_t> counts, record;
  uint64_t topkBase;
  uint32_t width, stride, cap, core, cores;

  // Split the flattened query into contiguous ranges differing by at most one 32-byte block.
  __aicore__ inline uint32_t MapBoundary(uint32_t elements, uint32_t index) {
    constexpr uint32_t block = 32U / sizeof(int32_t);
    const uint64_t blocks = (elements + block - 1U) / block;
    const uint64_t offset = (blocks * index / cores) * block;
    return offset < elements ? static_cast<uint32_t>(offset) : elements;
  }

  __aicore__ inline uint32_t Map(uint32_t start, uint32_t history, uint32_t query, uint32_t words) {
    auto raw = As<int32_t>(work);
    auto flt = As<float>(work[CHUNK]);
    auto valid = work[2U * CHUNK];
    auto live = As<uint8_t>(work[3U * CHUNK]);
    auto hi = live[MASK_STRIDE], bad = live[MASK_STRIDE * 2U], extra = live[MASK_STRIDE * 3U];
    for (uint32_t off = 0U; off < words; off += 8192U) {
      Duplicate(As<int32_t>(bits[off]), 0, words - off < 8192U ? words - off : 8192U);
    }
    Duplicate(As<uint16_t>(live), static_cast<uint16_t>(0U), MASK_STRIDE * 2U);
    Fence<HardEvent::V_S>();

    const uint64_t base = static_cast<uint64_t>(start) * stride;
    const uint32_t limit = history + query;
    const uint32_t elements = query * width;  // Bounded by the host batch and TopK limits.
    const uint32_t begin = MapBoundary(elements, core), end = MapBoundary(elements, core + 1U);
    bool firstIter = true;
    uint32_t error = 0U;
    for (uint32_t pos = begin; pos < end;) {
      uint32_t n = end - pos < CHUNK ? end - pos : CHUNK;
      uint64_t offset = base + pos;
      if (stride != width) {
        const uint32_t row = pos / width, col = pos % width;
        offset = base + static_cast<uint64_t>(row) * stride + col;
        n = n < width - col ? n : width - col;
      }
      MapQueryChunk(topkGm, topkBase, bits, raw, flt, valid, live, hi, bad, extra, static_cast<float>(history),
                    static_cast<float>(limit), offset, n, firstIter, error);
      pos += n;
    }
    return error != 0U ? 1U : 0U;
  }

  __aicore__ inline void Reduce(uint32_t words) {
    Fence<HardEvent::S_MTE2>();
    for (uint32_t p = 0U; p < cores; ++p) {
      const uint32_t part = p * skv::kMaxUnionBitmapWords + core * words;
      DataCopy(bits[p * words], partialGm[part], words);
    }
    Fence<HardEvent::MTE2_V>();
    for (uint32_t m = cores; m > 1U;) {
      // Leave the unpaired middle row in place when the number of rows is odd.
      const uint32_t keep = (m + 1U) / 2U;
      const uint32_t length = (m - keep) * words, src = keep * words;
      for (uint32_t off = 0U; off < length; off += 8192U) {
        const uint32_t w = length - off < 8192U ? length - off : 8192U;
        Or(As<uint16_t>(bits[off]), As<uint16_t>(bits[off]), As<uint16_t>(bits[src + off]), w * 2U);
      }
      PipeBarrier<PIPE_V>();
      m = keep;
    }
  }

  __aicore__ inline uint32_t Count(uint32_t rows) {
    auto dst = work[REDUCE_ROWS];
    Duplicate(As<int32_t>(work), 0, REDUCE_ROWS);
    uint32_t count = 0U;
    for (uint32_t off = 0U; off < rows; off += REDUCE_ROWS) {
      const uint32_t n = rows - off < REDUCE_ROWS ? rows - off : REDUCE_ROWS;
      uint64_t sub = 0U;
      PipeBarrier<PIPE_V>();
      GatherMask(dst, work, bits[off / WORD_BITS], true, n, CompactParams(), sub);
      Fence<HardEvent::V_S>();
      count += static_cast<uint32_t>(sub);
    }
    return count;
  }

  __aicore__ inline void Emit(uint32_t firstId, uint32_t rows, uint32_t dst) {
    auto out = work[REDUCE_ROWS];
    for (uint32_t off = 0U; off < rows; off += REDUCE_ROWS) {
      const uint32_t n = rows - off < REDUCE_ROWS ? rows - off : REDUCE_ROWS;
      uint64_t selected = 0U;
      Fence<HardEvent::S_V>();
      ArithProgression(As<int32_t>(work), static_cast<int32_t>(firstId + off), 1, n);
      PipeBarrier<PIPE_V>();
      GatherMask(out, work, bits[off / WORD_BITS], true, n, CompactParams(), selected);
      Fence<HardEvent::V_S>();
      const uint32_t count = static_cast<uint32_t>(selected);
      if (count != 0U) {
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(idsGm[dst], As<int32_t>(out), {1, count * 4U, 0, 0, 0});
        Fence<HardEvent::MTE3_S>();
        dst += count;
      }
    }
  }

  // Per-request TopK union across `cores` resident AIVs (kUnionCores = 48, or a power-of-two
  // fallback matching the stream's AIV limit), executed entirely on-chip with zero host readback:
  //   1. Map: shard `query * width` TopK IDs across AIVs into per-core UB bitmaps (flagging IDs
  //      outside [-1, h + query)) and spill partial bitmaps to `partialGm`.
  //   2. SyncAll #1 -> Reduce & Count: each AIV gathers its history slice across all `cores`
  //      partial bitmaps, tree-ORs them in UB, popcounts via GatherMask, and writes `statsGm`.
  //   3. SyncAll #2 -> Prefix-Sum: all AIVs read `statsGm` to compute exclusive output offsets
  //      (`before`), `total`, and aggregated `error` (core 0 writes `statusGm`).
  //   4. Emit: when valid and within `cap`, each AIV compacts its bitmap slice into sorted token
  //      IDs directly at `idsGm[r * cap + before]`.
  __aicore__ inline void Process(uint32_t r, uint32_t h, uint32_t start, uint32_t query) {
    const uint32_t tile = cores * CHUNK;
    const uint32_t words = (h == 0U ? 1U : (h + tile - 1U) / tile) * skv::kBitmapWordsPerCoreTile;
    uint32_t error = Map(start, h, query, cores * words);
    Fence<HardEvent::S_MTE3>();
    DataCopy(partialGm[core * skv::kMaxUnionBitmapWords], bits, cores * words);
    Fence<HardEvent::MTE3_S>();
    // All partial bitmaps are ready, and every AIV has read the previous request's counts.
    SyncAll<true>();
    Reduce(words);
    const uint32_t rows = words * WORD_BITS;
    Fence<HardEvent::S_V>();
    const uint32_t count = Count(rows);
    WriteWords(record, statsGm[core * STRIDE], static_cast<int32_t>(count), static_cast<int32_t>(error));
    // Counts and errors are ready. All bitmap reads have finished, so the next Map may overlap Emit.
    SyncAll<true>();
    DataCopy(counts, statsGm, cores * STRIDE);
    Fence<HardEvent::MTE2_S>();
    uint32_t before = 0U, total = 0U;
    for (uint32_t p = 0U; p < cores; ++p) {
      if (p == core) {
        before = total;
      }
      total += static_cast<uint32_t>(counts.GetValue(p * STRIDE));
      error |= static_cast<uint32_t>(counts.GetValue(p * STRIDE + 1U));
    }
    if (core == 0U) {
      WriteWords(record, statusGm[r * STRIDE], static_cast<int32_t>(total), static_cast<int32_t>(query),
                 static_cast<int32_t>(total + query), static_cast<int32_t>(error), total > cap ? 1 : 0);
    }
    if (count != 0U && total <= cap && error == 0U) {
      Emit(core * rows, rows, r * cap + before);
    }
    PipeBarrier<PIPE_ALL>();
  }
};
#endif
}  // namespace

// Batch scheduling keeps all AIV blocks resident for SyncAll.
extern "C" __schedmode__(1) __global__ __mix__(0, 1) void selected_kv_union_plan_kernel(
    GM_ADDR topk, GM_ADDR partBits, GM_ADDR stats, GM_ADDR sources, GM_ADDR lengths, GM_ADDR metadata,
    uint32_t requests, uint32_t totalTokens, uint32_t topkWidth, uint32_t rowStride, uint32_t capacity) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  BatchUnion batch;
  batch.Run(topk, partBits, stats, sources, lengths, metadata, requests, totalTokens, topkWidth, rowStride, capacity);
#endif
}

// Partitions 32 AIV cores into groups of `groupCores` lanes; each group streams contiguous Main-KV row runs
// across one packed SFA cache or separate BF16/FP16 k_nope and k_pe components.
extern "C" __global__ __vector__ void selected_kv_inplace_copy_kernel(
    GM_ADDR ids, GM_ADDR status, GM_ADDR objectBases, GM_ADDR metadata, GM_ADDR table, GM_ADDR cache0, GM_ADDR cache1,
    uint64_t srcOff0, uint64_t srcOff1, uint32_t rowBytes0, uint32_t rowBytes1, uint64_t dstStride0,
    uint64_t dstStride1, uint32_t numComps, uint32_t pageRows, uint32_t blockScale, uint32_t requests,
    uint32_t capacity, uint32_t sourcePages, uint32_t tableRows, uint32_t tableColumns, uint32_t tableStride,
    uint32_t destinationPages, uint32_t groupCores) {
#if !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)
  const uint32_t rowBytesArr[2] = {rowBytes0, rowBytes1};
  const uint64_t srcOffArr[2] = {srcOff0, srcOff1}, dstStrideArr[2] = {dstStride0, dstStride1};
  auto sel = BindGm<int32_t>(ids), state = BindGm<int32_t>(status), meta = BindGm<int32_t>(metadata);
  auto blockTable = BindGm<int32_t>(table);
  const uint64_t dstBaseArr[2] = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cache0)),
                                  static_cast<uint64_t>(reinterpret_cast<uintptr_t>(numComps == 2U ? cache1 : cache0))};
  TPipe pipe;
  CopyQueue copyQ;
  TBuf<TPosition::VECCALC> idsBuf, tblBuf, basesBuf;
  pipe.InitBuffer(copyQ, COPY_QUEUE_DEPTH, MAX_COPY_BYTES);
  auto localIds = AllocUb<int32_t>(pipe, idsBuf, MAX_LOCAL_IDS);
  auto localTbl = AllocUb<int32_t>(pipe, tblBuf, MAX_COLUMNS);
  BaseWindow baseWin{BindGm<uint64_t>(objectBases), AllocUb<uint64_t>(pipe, basesBuf, MAX_BASE_WINDOW)};
  uint64_t curSrc[MAX_WAVE_RUNS];
  const uint32_t group = GetBlockIdx() / groupCores, lane = GetBlockIdx() % groupCores;
  const uint32_t groups = GetBlockNum() / groupCores;
  bool usedUb = false;
  for (uint32_t r = group; r < requests; r += groups) {
    const int32_t row = meta.GetValue(r * 4U), h = meta.GetValue(r * 4U + 1U);
    const int32_t q = meta.GetValue(r * 4U + 3U), cv = state.GetValue(r * STRIDE);
    const uint32_t histPages = h > 0 ? HistoryPages(static_cast<uint32_t>(h), pageRows) : 0U;
    const bool valid = row >= 0 && static_cast<uint32_t>(row) < tableRows && h > 0 &&
                       h <= static_cast<int32_t>(MAX_HISTORY) && histPages <= tableColumns &&
                       histPages <= MAX_COLUMNS && q > 0 && q <= MAX_BATCHED_TOKENS && cv >= 0 &&
                       static_cast<uint32_t>(cv) <= capacity && cv <= h && state.GetValue(r * STRIDE + 1U) == q &&
                       state.GetValue(r * STRIDE + 3U) == 0 && state.GetValue(r * STRIDE + 4U) == 0;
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
        const uint32_t rowBytes = rowBytesArr[comp];
        RowResolver resolver{localTbl, baseWin, h, pageRows, blockScale, rowBytes, sourcePages, destinationPages,
                             dstBaseArr[comp], srcOffArr[comp], dstStrideArr[comp]};
        RowAddress savedAddr;
        RowState savedSt = RowState::Full;
        bool hasSaved = false;
        Wave waves[2];
        uint32_t wi = 0U, curIdx = span;
        while (curIdx < spanEnd) {
          Wave& curW = waves[wi];
          curW.count = 0U;
          uint32_t ubCursor = 0U;
          while (curW.count < MAX_WAVE_RUNS && curIdx < spanEnd) {
            RowAddress cur, nxt;
            RowState st = hasSaved ? savedSt : resolver.Resolve(localIds.GetValue(curIdx - span), cur);
            if (hasSaved) {
              cur = savedAddr;
              hasSaved = false;
            }
            if (st == RowState::Invalid) {
              return;
            }
            if (st == RowState::Full) {
              // objectBases[schedPg] == 0 marks protected blocks already loaded by native SDMA.
              ++curIdx;
              continue;
            }
            // Capacity and cursor are 32-byte aligned, so padding a fitting run still fits.
            const uint32_t waveMaxRun = (MAX_COPY_BYTES - ubCursor) / rowBytes;
            if (waveMaxRun == 0U) {
              savedSt = st;
              savedAddr = cur;
              hasSaved = true;
              break;
            }
            // Coalesce sorted IDs that are contiguous in both Host-DDR UVA and destination HBM
            // into single DMA runs, packing up to MAX_WAVE_RUNS (48) runs / MAX_COPY_BYTES (32 KiB) per Wave.
            uint32_t run = 1U;
            while (run < waveMaxRun && curIdx + run < spanEnd) {
              const auto nxtSt = resolver.Resolve(localIds.GetValue(curIdx + run - span), nxt);
              if (nxtSt == RowState::Invalid) {
                return;
              }
              if (nxtSt == RowState::Full || !Adjacent(cur, nxt, run, rowBytes)) {
                savedSt = nxtSt;
                savedAddr = nxt;
                hasSaved = true;
                break;
              }
              ++run;
            }
            const uint32_t runBytes = run * rowBytes;
            curSrc[curW.count] = cur.source;
            curW.dst[curW.count] = cur.destination;
            curW.bytes[curW.count] = runBytes;
            curW.ubOff[curW.count] = ubCursor;
            ubCursor += AlignUp32(runBytes);
            ++curW.count;
            curIdx += run;
          }
          if (curW.count != 0U) {
            // 2-slot CopyQueue (waves[2], wi ^= 1U) double-buffers MTE2 loads (Host-DDR UVA -> UB)
            // for wave N against MTE3 stores (UB -> HBM) draining wave N-1.
            auto loc = copyQ.AllocTensor<uint8_t>();
            for (uint32_t k = 0U; k < curW.count; ++k) {
              CopyGmToUb(loc[curW.ubOff[k]], curSrc[k], curW.bytes[k]);
            }
            copyQ.EnQue(loc);
            if (waves[wi ^ 1U].count != 0U) {
              DrainWave(copyQ, waves[wi ^ 1U]);
            }
            wi ^= 1U;
          }
        }
        if (waves[wi ^ 1U].count != 0U) {
          DrainWave(copyQ, waves[wi ^ 1U]);
        }
      }
    }
  }
  PipeBarrier<PIPE_ALL>();
#endif
}

namespace vllm_ascend {
void launch_selected_kv_union_plan(void* s, void* topk, void* pBits, void* stWords, void* srcs, void* lens, void* meta,
                                   uint32_t reqs, uint32_t totalTokens, uint32_t topkWidth, uint32_t rowStride,
                                   uint32_t cap, uint32_t cores) {
  SELECTED_KV_UNION_LAUNCH(cores, s, selected_kv_union_plan_kernel, static_cast<uint8_t*>(topk),
                           static_cast<uint8_t*>(pBits), static_cast<uint8_t*>(stWords), static_cast<uint8_t*>(srcs),
                           static_cast<uint8_t*>(lens), static_cast<uint8_t*>(meta), reqs, totalTokens, topkWidth,
                           rowStride, cap);
}

void launch_selected_kv_inplace_copy(void* s, void* ids, void* st, void* bases, void* meta, void* tbl, void* cache0,
                                     void* cache1, uint64_t srcOff0, uint64_t srcOff1, uint32_t rowBytes0,
                                     uint32_t rowBytes1, uint64_t dstStride0, uint64_t dstStride1, uint32_t numComps,
                                     uint32_t pageRows, uint32_t blockScale, uint32_t reqs, uint32_t cap,
                                     uint32_t sPgs, uint32_t tRows, uint32_t tCols, uint32_t tStride, uint32_t dPgs) {
  uint32_t gCores = 8U;
  while (gCores < COPY_CORES && gCores * GROUP_SCALE_IDS < cap) {
    gCores *= 2U;
  }
  SELECTED_KV_LAUNCH(COPY_CORES, s, selected_kv_inplace_copy_kernel, static_cast<uint8_t*>(ids),
                     static_cast<uint8_t*>(st), static_cast<uint8_t*>(bases), static_cast<uint8_t*>(meta),
                     static_cast<uint8_t*>(tbl),
                     static_cast<uint8_t*>(cache0), static_cast<uint8_t*>(cache1), srcOff0, srcOff1, rowBytes0,
                     rowBytes1, dstStride0, dstStride1, numComps, pageRows, blockScale, reqs, cap, sPgs, tRows, tCols,
                     tStride, dPgs, gCores);
}
}  // namespace vllm_ascend
