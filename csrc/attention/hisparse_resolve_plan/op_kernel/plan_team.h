// SPDX-License-Identifier: Apache-2.0
#pragma once

// One token interval per AIV. Peer summaries are the only inter-AIV
// intermediate: no [rows, K] route or [requests, capacity] state copy in GM.
namespace plan_team {
using LocalU32 = __ubuf__ unsigned*;
using LocalU16 = __ubuf__ uint16_t*;
using GlobalI64 = __gm__ int64_t*;
enum Extra : int {
  Capacity = StateIndex + 1,
  CoresPerRequest,
  CoreRank,
  Exchange,
  FirstToken,
  TokenLimit,
  CandidateCount,
  UseSortedMerge,
  ActiveRows,
  UniqueCount,
  TokenOwnerOff,
  ExchangeTokens,
  ExchangeOrigCols
};
static_assert(ExchangeOrigCols < kDescriptorWords);
// UB offsets are in 32-bit words relative to storage, after Params.
// [0, MergeScratch)       input selections, then column routes
// [MergeScratch, AboveCutoff)  page tables and merge lists, then rank index,
//                  classification, LRU snapshot, peer masks and victims
// [AboveCutoff, ...)    score masks, packed prefixes, exchange and scan scratch
constexpr int PartitionAlignment = 256;
constexpr int CompactTokenLimit = 1 << 18;
constexpr int MaxHotSlots = 16384;
constexpr int MaxWords = MaxHotSlots / 32;
constexpr int MergeCapacity = 8704;
constexpr int MergeScratch = MaxHotSlots, MergedPairs = MergeScratch + 2 * MergeCapacity;
constexpr int Snapshot = 2 * MaxHotSlots;
// The unused tail of the route buffer can hold an early LRU snapshot
// after four rows and a Host page table after six. Check each fit separately.
constexpr int MaxRowsWithEarlyLru = 4;
constexpr int PrefetchSlots = MaxRowsWithEarlyLru * kTopK;
constexpr int EarlySnapshot = MaxRowsWithEarlyLru * kTopK;
constexpr int RetainedPages = EarlySnapshot + PrefetchSlots / 2;
constexpr int MaxRetainedPages = 4096;
constexpr int MaxRowsWithHostPages = RetainedPages / kTopK;
static_assert(RetainedPages + MaxRetainedPages <= MergeScratch);
constexpr int Peers = Snapshot + MaxHotSlots / 2;
constexpr int MissMask = Peers + 4 * (2 * MaxWords + 16);
constexpr int MissBase = MissMask + MaxWords;
constexpr int Victims = Peers;
constexpr int HitBase = Victims + MaxHotSlots / 2;
constexpr int PeerHit = HitBase + MaxWords;
constexpr int PeerDup = PeerHit + MaxWords;
constexpr int PeerScratchEnd = PeerDup + MaxWords;
constexpr int AboveCutoff = MergedPairs + 2 * MergeCapacity;
constexpr int SlotMatches = AboveCutoff - MaxHotSlots / 2;
constexpr int CutoffTies = AboveCutoff + MaxWords;
constexpr int Prefix = CutoffTies + MaxWords;
constexpr int Summary = Prefix + MaxWords;
// Each core publishes eight packed per-row counts, followed by refill statistics and validity flags.
enum SummaryField { References = 8, Misses, InvalidSlot, RepeatedSlot, MissingPage, SummaryWords = 16 };
constexpr int Bounds = Summary + SummaryWords + 2 * MaxWords;
constexpr int BeginCol = Bounds, EndCol = BeginCol + 8, ValidColumns = EndCol + 8, RowOffset = ValidColumns + 8;
constexpr int RowValid = RowOffset + 8, Written = RowValid + 8, RowCount = Written + 8;
constexpr int HotPages = RowCount + 8;
constexpr int PageCache = MergedPairs;
constexpr int SlotFlag = 1 << 14, SlotMask = SlotFlag - 1;
constexpr int ScanTmp = HotPages + 128;
// A compact shard can keep its union in the 16 KiB gap between
// the bitmap directory and the cached Host page table.
constexpr int UniqueTokens = MergeScratch + 12288;
constexpr int MaxCachedTokens = Snapshot - UniqueTokens;
constexpr int CachedHostPages = MergeScratch + 8192;
static_assert(CachedHostPages + MaxRetainedPages == UniqueTokens);
static_assert((ScanTmp + 128 + 2 * kDescriptorWords) * 4 <= 216 * 1024);
static_assert(PeerScratchEnd + 512 <= AboveCutoff && PageCache + 16384 <= AboveCutoff);
static_assert(MergedPairs + 8192 <= SlotMatches && Snapshot + MaxHotSlots / 2 <= SlotMatches);
static_assert(MissBase + MaxWords <= HitBase);

__simt_callee__ inline int warp_inclusive_sum(int value, int lane) {
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    int prior = asc_shfl_up(value, delta, 32);
    if (lane >= delta) value += prior;
  }
  return value;
}

// Each lane scans two adjacent words. Only lane zero consumes the warp total.
__simt_callee__ inline int scan_word_pairs(int a, int b, int lane, int& total) {
  int n = warp_inclusive_sum(a + b, lane);
  total = asc_shfl_down(n, 31, 32);
  return n - a - b;
}

__simt_callee__ inline int exclusive_scan(LocalWords scratch, int value, int tid, int& total) {
  int lane = tid & 31, warp = tid >> 5;
  int n = warp_inclusive_sum(value, lane);
  if (lane == 31) scratch[warp] = n;
  asc_syncthreads();
  if (warp == 0) {
    int w = lane < 16 ? scratch[lane] : 0;
#pragma unroll
    for (int delta = 1; delta < 16; delta *= 2) {
      int v = asc_shfl_up(w, delta, 32);
      if (lane >= delta) w += v;
    }
    if (lane < 16) scratch[lane + 1] = w;
    if (!lane) scratch[0] = 0;
  }
  asc_syncthreads();
  int prior = scratch[warp];
  total = scratch[16];
  asc_syncthreads();
  return n - value + prior;
}

__simt_callee__ inline int lower_bound(LocalWords row, int key, int lane) {
  int probe = row[lane * 64 + 63];
  int n = __popc(asc_ballot((probe >= 0) && (probe & (kCutoffBit - 1)) < key));
  if (n == 32) return kTopK;
  int i = 64 * n;
  int a = row[i + lane], b = row[i + lane + 32];
  return i + __popc(asc_ballot(a >= 0 && (a & (kCutoffBit - 1)) < key)) +
         __popc(asc_ballot(b >= 0 && (b & (kCutoffBit - 1)) < key));
}


constexpr int32_t kNegFloatBase = int32_t(0xbf800000);
constexpr int32_t kNegFloatInv = int32_t(0x40800000);
constexpr int kTailStageBase = MergeScratch + 16384;  // 32B-aligned staging for up to 3 leading segment-2 proposals per row.
static_assert(kTailStageBase + 4 * 256 == MergedPairs);

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void scan_prefix_fallback(Params params, LocalWords scratch,
                                                                               int batchStart, int batchRows) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int warps = kThreads / 32;
  const int localRow = warp * batchRows / warps;
  const unsigned rowWarpMask = asc_ballot(lane * batchRows / warps == localRow);
  const int warpRankInRow = count_prior_bits(rowWarpMask, warp);
  const int lanesPerRow = 32 * __popc(rowWarpMask);
  const int colOffset = 32 * warpRankInRow + lane;
  const int globalRow = batchStart + localRow;
  LocalWords rowPtr = scratch + globalRow * kTopK;

  const int vl = scratch[ScanTmp + 4 * localRow + 2];
  const int sp0 = scratch[ScanTmp + 4 * localRow + 1];
  int s2 = sp0;
  if (sp0 == vl && vl > 64) {
    const int limit = vl - 64;
    const int limitPadded = (limit + 31) & ~31;
    for (int c = colOffset; c < limitPadded; c += lanesPerRow) {
      int curr = c < limit ? (rowPtr[c] & (kCutoffBit - 1)) : 0;
      int prev = asc_shfl_up(curr, 1, 32);
      if (!lane) prev = (c > 0 && c < limit) ? (rowPtr[c - 1] & (kCutoffBit - 1)) : -1;
      unsigned brk = asc_ballot(c > 0 && c < limit && curr <= prev);
      if (brk && s2 == vl) s2 = (c - lane) + __builtin_ctz(brk);
    }
  }
  if (!lane) scratch[ScanTmp + 16 + warp] = s2;
  asc_syncthreads();
  if (tid < batchRows) {
    int rvl = scratch[ScanTmp + 4 * tid + 2];
    int rsp = rvl;
    for (int w = 0; w < warps; ++w) {
      if (w * batchRows / warps != tid) continue;
      int s = scratch[ScanTmp + 16 + w];
      if (s < rsp) rsp = s;
    }
    scratch[ScanTmp + 4 * tid + 1] = rsp;
    scratch[ScanTmp + 4 * tid + 0] = (rsp < rvl) ? 1 : 0;
  }
}

// Guard against external Indexer outputs that violate the two-ascending-segment
// or trailing -1 contract BEFORE calling hardware MrgSort (which raises vector
// core exception 343 on unsorted segments). Valid two-segment rows finish in
// one coalesced UB pass; non-conforming rows are bitonic-sorted in UB while
// persisting each item's original column and post-mapping compacted rank.
__simt_callee__ inline int encode_merge_sort_key(int raw) {
  if (raw < 0) return -1;
  const unsigned u = unsigned(raw);
  const unsigned token = u & unsigned(kCutoffBit - 1);
  if ((u & ~unsigned(kCutoffBit | (kCutoffBit - 1))) != 0 || token >= (1U << 20)) return -1;
  return int((token << 1) | ((u & unsigned(kCutoffBit)) != 0));
}

__simt_callee__ inline bool is_unsorted_token_present(Params params, int request, int globalRow, int token) {
  if (token < 0) return false;
  const int first = int(params[FirstRow]);
  const int rows = int(params[RowLimit]) - first;
  if (((GlobalRows)params[RequestIds])[first + globalRow] != request) return false;
  const bool writes = params[HasWrites] != 0;
  const int64_t nullBlock = int64_t(params[ResidentNullBlock]);
  const int nHot = int(params[HotRows]);
  if (writes) {
    const int base = ((GlobalRows)params[Lengths])[request] - rows;
    if (token >= base) {
      const int delta = token - base;
      if (delta > globalRow) return false;
      const int r = first + delta;
      const int64_t p =
          params[Slots64] ? ((GlobalI64)params[WriteSlots])[r] : ((GlobalRows)params[WriteSlots])[r];
      return p >= 0 && p < 0x7fffffff && (p >> 7) != nullBlock && unsigned(p) < unsigned(nHot);
    }
  }
  const bool hasOverlap = params[RefillPlan] != 0;
  const int state = int(params[StateIndex]);
  const int devCols = int(params[ResidentCols]);
  const int srcCols = int(params[SourceCols]);
  const int nHost = int(params[HostRows]);
  const unsigned pg = unsigned(token) >> 7;
  if (pg < unsigned(devCols)) {
    const int blk = ((GlobalRows)params[ResidentTable])[state * params[ResidentStride] + pg];
    if (blk >= 0 && int64_t(blk) != nullBlock) {
      const int phys = blk <= 0xffffff ? ((blk << 7) + (token & 127)) : -1;
      if (hasOverlap && (blk > 0xffffff || unsigned(phys) >= unsigned(nHot))) __trap();
      if (phys >= 0 && unsigned(phys) < unsigned(nHot)) return true;
    }
  }
  if (pg < unsigned(srcCols)) {
    const int blk = ((GlobalRows)params[HostTable])[request * params[SourceStride] + pg];
    if (blk >= 1) {
      const int host = blk <= 0xffffff ? ((blk << 7) + (token & 127)) : -1;
      if (hasOverlap && (blk > 0xffffff || unsigned(host) >= unsigned(nHost))) __trap();
      return host >= 0 && unsigned(host) < unsigned(nHost);
    }
  }
  return false;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void verify_or_sort_batch(Params params, LocalWords scratch,
                                                                               int request, int batchStart,
                                                                               int batchRows) {
  constexpr int kMaxMrgSortToken = 1 << 21;
  const int tid = threadIdx.x;
  if (batchStart == 0 && tid < 8) scratch[RowCount + tid] = 0;
  if (tid < 8) scratch[ScanTmp + 24 + tid] = 0;
  asc_syncthreads();
  for (int r = 0; r < batchRows; ++r) {
    const int sp = scratch[ScanTmp + 4 * r + 1];
    const int vl = scratch[ScanTmp + 4 * r + 2];
    LocalWords rowPtr = scratch + (batchStart + r) * kTopK;
    bool bad = false;
    for (int c = tid; c < kTopK; c += kThreads) {
      const int v = rowPtr[c];
      const int key = encode_merge_sort_key(v);
      if (c < vl) {
        if (key < 0 || key >= kMaxMrgSortToken) {
          bad = true;
        } else if (c > 0 && c != sp) {
          const int prev = encode_merge_sort_key(rowPtr[c - 1]);
          if (prev < 0 || prev >= kMaxMrgSortToken || key < prev) bad = true;
        }
      } else if (v >= 0) {
        bad = true;
      }
    }
    if (asc_ballot(bad) && !(tid & 31)) scratch[ScanTmp + 24 + r] = 1;
  }
  asc_syncthreads();
  int anyBad = 0;
  for (int r = 0; r < batchRows; ++r) anyBad |= scratch[ScanTmp + 24 + r];
  if (!anyBad) return;

  auto buf64 = (__ubuf__ uint64_t*)(scratch + MergedPairs);
  LocalWords meta = scratch + MergedPairs + 2 * kTopK;
  GlobalRows origColsBase = (GlobalRows)params[ExchangeOrigCols];
  for (int r = 0; r < batchRows; ++r) {
    if (!scratch[ScanTmp + 24 + r]) continue;
    const int globalRow = batchStart + r;
    LocalWords rowPtr = scratch + globalRow * kTopK;
    for (int step = 0; step < kTopK / kThreads; ++step) {
      const int c = step * kThreads + tid;
      const int raw = rowPtr[c];
      const int key = encode_merge_sort_key(raw);
      const bool present = key >= 0 && key < kMaxMrgSortToken &&
                           is_unsorted_token_present(params, request, globalRow, key >> 1);
      const unsigned validMask = asc_ballot(present);
      if (!(tid & 31)) meta[step * (kThreads / 32) + (tid >> 5)] = int(validMask);
    }
    asc_syncthreads();
    if (tid < 32) {
      const int w = 2 * tid;
      const int a = __popc(unsigned(meta[w]));
      const int b = __popc(unsigned(meta[w + 1]));
      int validTotal = 0;
      const int prior = scan_word_pairs(a, b, tid, validTotal);
      meta[64 + w] = prior;
      meta[64 + w + 1] = prior + a;
      if (tid == 0) meta[128] = validTotal;
    }
    asc_syncthreads();
    const int validTotal = meta[128];
    for (int c = tid; c < kTopK; c += kThreads) {
      const int raw = rowPtr[c];
      const unsigned validMask = unsigned(meta[c >> 5]);
      const int validPrior = meta[64 + (c >> 5)] + count_prior_bits(validMask, c);
      const bool isValid = ((validMask >> (c & 31)) & 1U) != 0;
      const int rank = isValid ? validPrior : (validTotal + c - validPrior);
      const uint32_t sortTok = isValid ? uint32_t(encode_merge_sort_key(raw)) : 0xffffffffU;
      buf64[c] = (uint64_t(sortTok) << 32) | (uint64_t(uint32_t(c)) << 16) | uint64_t(uint32_t(rank));
    }
    asc_syncthreads();
    for (int k = 2; k <= kTopK; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int idx = tid; idx < kTopK / 2; idx += kThreads) {
          const int l = ((idx / j) * (2 * j)) + (idx % j);
          const int rr = l + j;
          const bool asc = ((l & k) == 0);
          const uint64_t a = buf64[l], b = buf64[rr];
          if ((a > b) == asc) {
            buf64[l] = b;
            buf64[rr] = a;
          }
        }
        asc_syncthreads();
      }
    }
    GlobalRows rowOrigCols = origColsBase + globalRow * kTopK;
    for (int c = tid; c < kTopK; c += kThreads) {
      const uint64_t entry = buf64[c];
      const uint32_t sortTok = uint32_t(entry >> 32);
      rowPtr[c] = sortTok == 0xffffffffU ? -1 : (int(sortTok >> 1) | ((sortTok & 1U) ? kCutoffBit : 0));
      asc_stcg(rowOrigCols + c, int32_t(uint32_t(entry)));
    }
    if (tid == 0) {
      scratch[ValidColumns + globalRow] = validTotal;
      scratch[ScanTmp + 4 * r + 1] = validTotal;
      scratch[ScanTmp + 4 * r + 2] = validTotal;
      scratch[RowCount + globalRow] = 1;
    }
    asc_syncthreads();
  }
  asc_threadfence();
  asc_syncthreads();
}

__aicore__ inline void merge_two_segment_rows(AscendC::TPipe& pipe, Params params,
                                         AscendC::LocalTensor<float> storage, LocalWords scratch, int request,
                                         int rows) {
  auto memI32 = storage.ReinterpretCast<int32_t>();
  auto memU32 = storage.ReinterpretCast<uint32_t>();
  auto memI64 = storage.ReinterpretCast<int64_t>();
  for (int batchStart = 0; batchStart < rows; batchStart += 4) {
    const int batchRows = (rows - batchStart) > 4 ? 4 : (rows - batchStart);
    const int totalElems = batchRows * kTopK;
    auto rawIn = memI32[batchStart * kTopK];
    auto rawInU32 = memU32[batchStart * kTopK];
    auto keysTmp = memI32[MergedPairs];
    auto keysTmpU32 = memU32[MergedPairs];
    // Speculatively encode (2 * token + kNegFloatBase) and Cast to 8B MrgSort proposals
    // IMMEDIATELY so Vector runs 100% in parallel with Scalar tail scan + MTE2!
    // Bit 0 carries GT(0)/EQ(1) through hardware MrgSort without breaking ascending order.
    AscendC::Add(keysTmp, rawIn, rawIn, totalElems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(keysTmp, keysTmp, kNegFloatBase, totalElems);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast<int64_t, int32_t>(memI64[MergeScratch / 2], keysTmp, AscendC::RoundMode::CAST_NONE, totalElems);

    int spArr[4]{};
    int vlArr[4]{};
    bool anyMiss = false;
    bool anyMerge = false;

    for (int r = 0; r < batchRows; ++r) {
      LocalWords rowPtr = scratch + (batchStart + r) * kTopK;
      int vl = kTopK;
      if (rowPtr[kTopK - 1] < 0) {
        int lo = 0, hi = kTopK;
        while (lo < hi) {
          int mid = (lo + hi) >> 1;
          if (rowPtr[mid] >= 0) lo = mid + 1;
          else hi = mid;
        }
        vl = lo;
      }
      vlArr[r] = vl;
      scratch[ValidColumns + batchStart + r] = vl;
      int sp = vl;
      if (vl == kTopK) {
        auto row64 = (__ubuf__ uint64_t*)rowPtr;
        int nextRight = int(rowPtr[kTopK - 1] & (kCutoffBit - 1));
        for (int base = kTopK - 8; base >= kTopK - 64; base -= 8) {
          int b64 = base >> 1;
          uint64_t p3 = row64[b64 + 3];
          uint64_t p2 = row64[b64 + 2];
          uint64_t p1 = row64[b64 + 1];
          uint64_t p0 = row64[b64 + 0];
          int v7 = int(p3 >> 32) & (kCutoffBit - 1);
          int v6 = int(p3) & (kCutoffBit - 1);
          int v5 = int(p2 >> 32) & (kCutoffBit - 1);
          int v4 = int(p2) & (kCutoffBit - 1);
          int v3 = int(p1 >> 32) & (kCutoffBit - 1);
          int v2 = int(p1) & (kCutoffBit - 1);
          int v1 = int(p0 >> 32) & (kCutoffBit - 1);
          int v0 = int(p0) & (kCutoffBit - 1);
          if (base + 8 < kTopK && nextRight <= v7) { sp = base + 8; break; }
          if (v7 <= v6) { sp = base + 7; break; }
          if (v6 <= v5) { sp = base + 6; break; }
          if (v5 <= v4) { sp = base + 5; break; }
          if (v4 <= v3) { sp = base + 4; break; }
          if (v3 <= v2) { sp = base + 3; break; }
          if (v2 <= v1) { sp = base + 2; break; }
          if (v1 <= v0) { sp = base + 1; break; }
          nextRight = v0;
        }
        if (sp == kTopK && nextRight <= (rowPtr[kTopK - 65] & (kCutoffBit - 1))) sp = kTopK - 64;
      } else if (vl > 1) {
        int stop = vl > 64 ? (vl - 64) : 1;
        int prev = rowPtr[vl - 1] & (kCutoffBit - 1);
        for (int c = vl - 1; c >= stop; --c) {
          int left = rowPtr[c - 1] & (kCutoffBit - 1);
          if (prev <= left) { sp = c; break; }
          prev = left;
        }
      }
      spArr[r] = sp;
      if (sp < vl) {
        anyMerge = true;
      } else if (vl > 64) {
        anyMiss = true;
      }
    }

    if (anyMiss) {
      for (int r = 0; r < batchRows; ++r) {
        scratch[ScanTmp + 4 * r + 0] = (spArr[r] < vlArr[r]) ? 1 : 0;
        scratch[ScanTmp + 4 * r + 1] = spArr[r];
        scratch[ScanTmp + 4 * r + 2] = vlArr[r];
      }
      fence<AscendC::HardEvent::S_V>(pipe);
      asc_vf_call<scan_prefix_fallback>(dim3(kThreads), params, scratch, batchStart, batchRows);
      fence<AscendC::HardEvent::V_S>(pipe);
      anyMerge = false;
      for (int r = 0; r < batchRows; ++r) {
        spArr[r] = scratch[ScanTmp + 4 * r + 1];
        if (spArr[r] < vlArr[r]) anyMerge = true;
      }
    }

    // Wait for speculative Add + Adds + Cast<i64, i32> before verify_or_sort_batch
    // inspects the segments (and reuses MergedPairs only if a row violates contract).
    AscendC::PipeBarrier<PIPE_V>();
    for (int r = 0; r < batchRows; ++r) {
      scratch[ScanTmp + 4 * r + 1] = spArr[r];
      scratch[ScanTmp + 4 * r + 2] = vlArr[r];
    }
    fence<AscendC::HardEvent::S_V>(pipe);
    asc_vf_call<verify_or_sort_batch>(dim3(kThreads), params, scratch, request, batchStart, batchRows);
    fence<AscendC::HardEvent::V_S>(pipe);
    anyMerge = false;
    for (int r = 0; r < batchRows; ++r) {
      spArr[r] = scratch[ScanTmp + 4 * r + 1];
      vlArr[r] = scratch[ScanTmp + 4 * r + 2];
      if (spArr[r] < vlArr[r]) anyMerge = true;
    }

    // For any unaligned split point ((sp & 3) != 0), stage ONLY the 1..3 leading
    // elements of segment 2 (with is_eq=1 in LSB) into 32B-aligned kTailStageBase + r * 8.
    // The 32B-aligned tail [spAlign..vl) gets +1 on even int32 words via masked Vector Adds
    // and merges in one 3-way hardware MrgSort. Zero overflow, zero V_S stall, zero unpack VF.
    if (anyMerge) {
      for (int r = 0; r < batchRows; ++r) {
        const int sp = spArr[r], vl = vlArr[r];
        if (sp < vl && (sp & 3) != 0) {
          const int spAlign = (sp + 3) & ~3;
          const int headEnd = spAlign < vl ? spAlign : vl;
          const int headLen = headEnd - sp;
          LocalWords rowPtr = scratch + (batchStart + r) * kTopK;
          auto tailDst64 = (__ubuf__ int64_t*)(scratch + kTailStageBase + r * 8);
          for (int j = 0; j < headLen; ++j) {
            const int32_t tok = rowPtr[sp + j] & (kCutoffBit - 1);
            tailDst64[j] = int64_t(int32_t((tok << 1) + 1 + kNegFloatBase));
          }
        }
      }
    }
    fence<AscendC::HardEvent::S_V>(pipe);
    if (!anyMerge) continue;

    // Tag even int32 keys of aligned segment-2 tails [spAlign..vl) with +1 (is_eq=1)
    // using masked Vector Adds (bitmask 0x5555... hits ONLY even int32 lanes, leaving
    // high-32 payload words and neighboring rows untouched).
    bool anyAlignedSeg2 = false;
    AscendC::UnaryRepeatParams uParams{1, 1, 8, 8};
    uint64_t evenMaskFull[2]{0x5555555555555555ULL, 0ULL};
    for (int r = 0; r < batchRows; ++r) {
      const int sp = spArr[r], vl = vlArr[r];
      if (sp >= vl) continue;
      const int spAlign = (sp + 3) & ~3;
      const int tailLen = vl - spAlign;
      if (tailLen <= 0) continue;
      anyAlignedSeg2 = true;
      const int baseOff = MergeScratch + r * (2 * kTopK) + 2 * spAlign;
      const int fullRepeats = tailLen >> 5;
      const int rem = tailLen & 31;
      if (fullRepeats > 0) {
        auto seg = memI32[baseOff];
        AscendC::Adds(seg, seg, int32_t(1), evenMaskFull, uint8_t(fullRepeats), uParams);
      }
      if (rem > 0) {
        auto segRem = memI32[baseOff + (fullRepeats << 6)];
        uint64_t remMask[2]{((1ULL << (2 * rem)) - 1ULL) & 0x5555555555555555ULL, 0ULL};
        AscendC::Adds(segRem, segRem, int32_t(1), remMask, uint8_t(1), uParams);
      }
    }
    if (anyAlignedSeg2) AscendC::PipeBarrier<PIPE_V>();

    bool allFullMerged = true;
    for (int r = 0; r < batchRows; ++r) {
      int sp = spArr[r], vl = vlArr[r];
      if (sp >= vl) {
        allFullMerged = false;
        continue;
      }
      if (vl != kTopK) allFullMerged = false;
      int srcBase = MergeScratch + r * (2 * kTopK);
      int dstBase = MergedPairs + r * (2 * kTopK);
      uint32_t consumed[4]{};
      if ((sp & 3) == 0) {
        uint16_t M = uint16_t(vl - sp);
        AscendC::MrgSortSrcList<float> src{storage[srcBase], storage[srcBase + 2 * sp], storage[srcBase],
                                           storage[srcBase]};
        uint16_t lens[4]{uint16_t(sp), M, 0, 0};
        AscendC::MrgSort<float, false>(storage[dstBase], src, lens, consumed, 0b0011, 1);
      } else {
        const int spAlign = (sp + 3) & ~3;
        const int headEnd = spAlign < vl ? spAlign : vl;
        const uint16_t headLen = uint16_t(headEnd - sp);
        const uint16_t tailLen = uint16_t(vl - headEnd);
        const int headBase = kTailStageBase + r * 8;
        if (tailLen == 0) {
          AscendC::MrgSortSrcList<float> src{storage[srcBase], storage[headBase], storage[srcBase], storage[srcBase]};
          uint16_t lens[4]{uint16_t(sp), headLen, 0, 0};
          AscendC::MrgSort<float, false>(storage[dstBase], src, lens, consumed, 0b0011, 1);
        } else {
          AscendC::MrgSortSrcList<float> src{storage[srcBase], storage[headBase], storage[srcBase + 2 * spAlign],
                                             storage[srcBase]};
          uint16_t lens[4]{uint16_t(sp), headLen, tailLen, 0};
          AscendC::MrgSort<float, false>(storage[dstBase], src, lens, consumed, 0b0111, 1);
        }
      }
    }
    AscendC::PipeBarrier<PIPE_V>();

    // Pure native Vector unpack: restore ascending token IDs with kCutoffBit on EQ tokens!
    // u = (token << 1) | is_eq  =>  (u >> 1) + ((u << 31) >> 1) = token | (is_eq << 30).
    if (allFullMerged) {
      AscendC::Cast<int32_t, int64_t>(rawIn, memI64[MergedPairs / 2], AscendC::RoundMode::CAST_NONE, totalElems);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(rawIn, rawIn, kNegFloatInv, totalElems);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::ShiftLeft(keysTmpU32, rawInU32, uint32_t(31), totalElems);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::ShiftRight(keysTmpU32, keysTmpU32, uint32_t(1), totalElems);
      AscendC::ShiftRight(rawInU32, rawInU32, uint32_t(1), totalElems);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(rawIn, rawIn, keysTmp, totalElems);
      AscendC::PipeBarrier<PIPE_V>();
    } else {
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRow = memI32[(batchStart + r) * kTopK];
        AscendC::Cast<int32_t, int64_t>(dstRow, memI64[MergedPairs / 2 + r * kTopK], AscendC::RoundMode::CAST_NONE, vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRow = memI32[(batchStart + r) * kTopK];
        AscendC::Adds(dstRow, dstRow, kNegFloatInv, vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRowU = memU32[(batchStart + r) * kTopK];
        auto tmpRowU = memU32[MergedPairs + r * kTopK];
        AscendC::ShiftLeft(tmpRowU, dstRowU, uint32_t(31), vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRowU = memU32[(batchStart + r) * kTopK];
        auto tmpRowU = memU32[MergedPairs + r * kTopK];
        AscendC::ShiftRight(tmpRowU, tmpRowU, uint32_t(1), vl);
        AscendC::ShiftRight(dstRowU, dstRowU, uint32_t(1), vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRow = memI32[(batchStart + r) * kTopK];
        auto tmpRow = memI32[MergedPairs + r * kTopK];
        AscendC::Add(dstRow, dstRow, tmpRow, vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
    }
  }
}

// Keep the uniform partition if the quartiles do not form four distinct ranges.
__simt_callee__ inline void adjust_mtp_partition(LocalWords scratch, int rows, int teamSize, int rank, int lower,
                                                 int upper, int& low, int& high) {
  // Probe just before each quartile to balance tail-heavy selections. All
  // rows share the same boundaries so repeated tokens stay on one core.
  constexpr int probeOffset = 96;
  // A fixed sample count keeps the loop unrolled. Short requests reuse rows.
  constexpr int sampleRows = 4;
  constexpr int quartileAlignment = sampleRows * PartitionAlignment;
  const int lane = threadIdx.x & 31;
  if (teamSize == 4 && upper - lower >= quartileAlignment && upper - lower <= CompactTokenLimit &&
      !asc_ballot(lane < rows && scratch[ValidColumns + (lane & 7)] != kTopK)) {
    int boundary[5] = {lower, 0, 0, 0, upper};
#pragma unroll
    for (int part = 1; part < 4; ++part) {
      int sum = 0;
#pragma unroll
      for (int r = 0; r < sampleRows; ++r)
        sum += scratch[((r * rows) / sampleRows) * kTopK + part * (kTopK / 4) - probeOffset] & (kCutoffBit - 1);
      boundary[part] = ((sum + quartileAlignment / 2) / quartileAlignment) * PartitionAlignment;
    }
    if (lower < boundary[1] && boundary[1] < boundary[2] && boundary[2] < boundary[3] && boundary[3] < upper) {
      low = boundary[rank];
      high = boundary[rank + 1];
    }
  }
}

// One row is already sorted. Pack it directly in the final bank,
// opposite the page tables, so indexing can skip the full bitmap scan.
// Every warp covers 32 original columns. Row prefix counts also cover
// Resident and speculative selections, neither of which enters the LRU.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void map_selected_rows(Params params, LocalWords scratch,
                                                                            int request) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rows = int(params[RowLimit]) - int(params[FirstRow]), first = params[FirstRow], state = params[StateIndex];
  const int rank = params[CoreRank], teamSize = params[CoresPerRequest];
  const int boundsRow = tid / 64;
  const bool writes = params[HasWrites];
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  GlobalRows resident = (GlobalRows)params[ResidentTable] + state * params[ResidentStride];
  if (tid == 0) {
    scratch[ScanTmp + 2] = writes ? ((GlobalRows)params[Lengths])[request] - rows : 0;
  }
  if (tid < rows) {
    int r = first + tid;
    scratch[RowValid + tid] = ((GlobalRows)params[RequestIds])[r] == request;
    const int64_t nullBlk = int64_t(params[ResidentNullBlock]);
    int64_t p =
        !writes ? -1 : (params[Slots64] ? ((GlobalI64)params[WriteSlots])[r] : ((GlobalRows)params[WriteSlots])[r]);
    scratch[Written + tid] = (p >= 0 && p < 0x7fffffff && (p >> 7) != nullBlk) ? int(p) : -1;
  }
  if (tid < int(params[Capacity]) / 128) {
    int page = ((GlobalRows)params[HotTable])[request * params[HotStride] + tid];
    scratch[HotPages + tid] = page;
  }
  if (warp == 2) {
    int lower = 1 << 20, upper = 0;
    for (int i = 0; i < rows; ++i) {
      int n = scratch[ValidColumns + i];
      if (n > 0) {
        lower = min_int(lower, scratch[i * kTopK] & (kCutoffBit - 1));
        int end = (scratch[i * kTopK + n - 1] & (kCutoffBit - 1)) + 1;
        upper = upper > end ? upper : end;
      }
    }
    lower = lower < upper ? (lower & ~(PartitionAlignment - 1)) : 0;
    const int teamAlignment = teamSize * PartitionAlignment;
    int chunk = ((upper - lower + teamAlignment - 1) / teamAlignment) * PartitionAlignment;
    int low0 = min_int(upper, lower + rank * chunk), high0 = min_int(upper, low0 + chunk);
    adjust_mtp_partition(scratch, rows, teamSize, rank, lower, upper, low0, high0);
    if (!lane) {
      scratch[ScanTmp + 0] = low0;
      scratch[ScanTmp + 1] = high0;
    }
  }
  const int pages = (rows == 1 || rows > 4) ? MergeScratch : MergedPairs;
  asc_syncthreads();
  const int low = scratch[ScanTmp + 0], high = scratch[ScanTmp + 1], base = scratch[ScanTmp + 2];
  if (boundsRow < rows) {
    int col = lower_bound(scratch + boundsRow * kTopK, (warp & 1) ? high : low, lane);
    if (!lane) scratch[((warp & 1) ? EndCol : BeginCol) + boundsRow] = col;
  } else if (!(tid & 63)) {
    scratch[BeginCol + boundsRow] = scratch[EndCol + boundsRow] = scratch[ValidColumns + boundsRow] = 0;
  }
  asc_syncthreads();
  int count = 0, padded = 0, paddedOffset = 0, nonemptyRows = 0;
  for (int r = 0; r < rows; ++r) {
    int len = scratch[EndCol + r] - scratch[BeginCol + r];
    if (boundsRow == r) paddedOffset = padded;
    padded += (len + 3) & ~3;
    count += len;
    nonemptyRows += len > 0;
  }
  // Merge a single sorted row directly. Multiple rows use hardware merge only
  // if the aligned inputs fit and each merge pass has at least two sources.
  const bool useSortedMerge = rows == 1 || (nonemptyRows > (rows > 4 ? 4 : 1) && padded <= MergeCapacity);
  if (!tid) {
    params[CandidateCount] = count;
    params[UseSortedMerge] = useSortedMerge;
    params[FirstToken] = low;
    params[TokenLimit] = high;
  }
  if (!(tid & 63)) scratch[RowOffset + boundsRow] = paddedOffset;
  // Nonnegative routes go straight to SFA. -1 denotes a hole.
  // Host routes start at -2-token and become -2-encodedUID after indexing.
  int hostReferences = 0;
  const int nHost = params[HostRows], nHot = params[HotRows], srcCols = params[SourceCols],
            devCols = params[ResidentCols];
  const int hostPages = rows <= MaxRowsWithHostPages && srcCols <= MaxRetainedPages ? RetainedPages : pages;
  scratch[AboveCutoff + tid] = scratch[CutoffTies + tid] = 0;
  asc_syncthreads();
  // Divide all 16 warps between the active rows. Lane i represents warp i
  // in the ballot. Each warp owns complete 32-column bitmap words.
  constexpr int warps = kThreads / 32;
  static_assert(warps <= 32);
  const int row = warp * rows / warps;
  const unsigned rowWarpMask = asc_ballot(lane * rows / warps == row);
  const int lanesPerRow = 32 * __popc(rowWarpMask);
  const int colOffset = 32 * count_prior_bits(rowWarpMask, warp) + lane;
  const int begin = scratch[BeginCol + row], end = scratch[EndCol + row];
  const int stop = rank == teamSize - 1 && row < rows ? kTopK : end;
  const int offset = scratch[RowOffset + row];
  const bool retainBoth = rows <= MaxRowsWithHostPages && srcCols <= 2048 && devCols <= 2048;
  const int resOff = retainBoth ? (RetainedPages + 2048) : (pages + 8192);
  const int resCap = retainBoth ? 2048 : 8192;
  const bool ubTablesOnly = (devCols <= resCap && srcCols <= 8192);
  const int rowValidFlag = scratch[RowValid + row];
  const int64_t nullBlock = int64_t(params[ResidentNullBlock]);
  const bool hasOverlap = params[RefillPlan] != 0;
  const int mergeDstBase = (rows == 1 || rows > 4 ? MergedPairs : MergeScratch) + 2 * (offset - begin);
  if (ubTablesOnly) {
    LocalWords resTbl = scratch + resOff;
    LocalWords hstTbl = scratch + hostPages;
    for (int c = (begin & ~31) + colOffset; c - lane < stop; c += lanesPerRow) {
      const int pos = row * kTopK + c;
      const bool live = c >= begin && c < end && rowValidFlag;
      const int raw = live ? scratch[pos] : -1;
      const int token = raw < 0 ? -1 : raw & (kCutoffBit - 1);
      int physical = -1;
      bool current = false;
      bool needsHost = false;
      if (token >= 0) {
        current = writes && token >= base;
        if (current) {
          const int delta = token - base;
          physical = delta <= row ? scratch[Written + delta] : -1;
        } else {
          const unsigned pg = unsigned(token) >> 7;
          if (pg < unsigned(devCols)) {
            const int blk = resTbl[pg];
            if (blk >= 0 && int64_t(blk) != nullBlock) {
              if (blk <= 0xffffff) physical = (blk << 7) + (token & 127);
              if (hasOverlap && (blk > 0xffffff || unsigned(physical) >= unsigned(nHot))) __trap();
              if (unsigned(physical) >= unsigned(nHot)) physical = -1;
            }
          }
          if (physical < 0 && pg < unsigned(srcCols)) {
            const int blk = hstTbl[pg];
            if (blk >= 1) {
              const int host = blk <= 0xffffff ? (blk << 7) + (token & 127) : -1;
              if (hasOverlap && (blk > 0xffffff || unsigned(host) >= unsigned(nHost))) __trap();
              needsHost = host >= 0 && unsigned(host) < unsigned(nHost);
            }
          }
        }
      }
      const bool present = needsHost || unsigned(physical) < unsigned(nHot);
      const unsigned strong = asc_ballot(present && raw < kCutoffBit);
      const unsigned tie = asc_ballot(present && raw >= kCutoffBit);
      if (!lane) {
        scratch[AboveCutoff + (pos >> 5)] = strong;
        scratch[CutoffTies + (pos >> 5)] = tie;
      }
      if (c >= begin && c < stop) scratch[pos] = needsHost ? -2 - token : (present ? physical : -1);
      hostReferences += int(needsHost);
      if (useSortedMerge && c >= begin && c < end) {
        const int dst = mergeDstBase + 2 * c;
        scratch[dst] = raw >= 0 ? kDescendingKeyBase - token : 0;
        scratch[dst + 1] = needsHost ? pos : -1;
      }
    }
  } else {
    for (int c = (begin & ~31) + colOffset; c - lane < stop; c += lanesPerRow) {
      const int pos = row * kTopK + c;
      const bool live = c >= begin && c < end && rowValidFlag;
      int raw = live ? scratch[pos] : -1;
      int token = raw < 0 ? -1 : raw & (kCutoffBit - 1);
      bool current = writes && token >= base && token >= 0;
      bool badResident = false;
      int physical = current ? -1
                             : resident_physical_row(scratch + resOff, resident, devCols, token, resCap, nullBlock,
                                                     badResident, nHot);
      if (current) {
        int delta = token - base;
        physical = delta <= row ? scratch[Written + delta] : -1;
      } else if (hasOverlap && badResident) {
        __trap();
      }
      int host = -1;
      if (!current && physical < 0 && token >= 0 && unsigned(token) >> 7 < unsigned(srcCols)) {
        const int blk = srcCols <= 8192 ? (scratch + hostPages)[token >> 7] : source[token >> 7];
        if (blk >= 1) {
          host = blk <= 0xffffff ? (blk << 7) + (token & 127) : -1;
          if (hasOverlap && (blk > 0xffffff || unsigned(host) >= unsigned(nHost))) __trap();
        }
      }
      bool needsHost = !current && physical < 0 && host >= 0 && unsigned(host) < unsigned(nHost);
      bool present = needsHost || unsigned(physical) < unsigned(nHot);
      unsigned strong = asc_ballot(present && raw < kCutoffBit), tie = asc_ballot(present && raw >= kCutoffBit);
      if (!lane) {
        scratch[AboveCutoff + (pos >> 5)] = strong;
        scratch[CutoffTies + (pos >> 5)] = tie;
      }
      if (c >= begin && c < stop) scratch[pos] = needsHost ? -2 - token : (present ? physical : -1);
      hostReferences += int(needsHost);
      if (useSortedMerge && c >= begin && c < end) {
        int dst = mergeDstBase + 2 * c;
        scratch[dst] = raw >= 0 ? kDescendingKeyBase - token : 0;
        scratch[dst + 1] = needsHost ? pos : -1;
      }
    }
  }
  asc_syncthreads();
  // Prefix consumers use row-relative ranks. Inactive rows publish zero counts.
  if (warp < 8) {
    int i = warp * 64 + 2 * lane;
    int a = (__popc(unsigned(scratch[AboveCutoff + i])) << 16) + __popc(unsigned(scratch[CutoffTies + i]));
    int b = (__popc(unsigned(scratch[AboveCutoff + i + 1])) << 16) + __popc(unsigned(scratch[CutoffTies + i + 1]));
    int total;
    int prior = scan_word_pairs(a, b, lane, total);
    scratch[Prefix + i] = prior;
    scratch[Prefix + i + 1] = prior + a;
    if (!lane) scratch[Summary + warp] = total;
  }
  for (int step = 16; step; step >>= 1) hostReferences += asc_shfl_down(hostReferences, step, 32);
  if (!lane) scratch[ScanTmp + warp] = hostReferences;
  asc_syncthreads();
  if (!warp) {
    int sum = lane < 16 ? scratch[ScanTmp + lane] : 0;
    for (int step = 8; step; step >>= 1) sum += asc_shfl_down(sum, step, 32);
    if (!lane) scratch[Summary + References] = sum;
  }
}

__aicore__ inline void merge(AscendC::LocalTensor<float> data, int dst, int* offsets, uint16_t* lengths, int count) {
  AscendC::MrgSortSrcList<float> nonemptyRows{data[offsets[0]], data[offsets[1]], data[offsets[2]], data[offsets[3]]};
  uint32_t consumed[4]{};
  AscendC::MrgSort<float, false>(data[dst], nonemptyRows, lengths, consumed, (1U << count) - 1U, 1);
  AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void merge_sorted_rows(AscendC::LocalTensor<float> data, LocalWords scratch, int rows) {
  int offsets[References]{}, n = 0;
  uint16_t sizes[References]{};
  for (int row = 0; row < rows; ++row) {
    int m = scratch[EndCol + row] - scratch[BeginCol + row];
    if (!m) continue;
    offsets[n] = (rows > 4 ? MergedPairs : MergeScratch) + 2 * scratch[RowOffset + row];
    sizes[n++] = m;
  }
  if (n <= 4) {
    merge(data, MergedPairs, offsets, sizes, n);
    return;
  }
  // Avoid a singleton second run when only five inputs have live entries.
  int midpoint = (n + 1) / 2;
  int finalOffsets[4]{}, pieces = 0, packed = 0;
  uint16_t finalLengths[4]{};
  for (int part = 0; part < 2; ++part) {
    int source[4]{}, count = 0;
    uint16_t lengths[4]{};
    int first = part ? midpoint : 0, stop = part ? n : midpoint;
    for (int i = first; i < stop; ++i) {
      source[i - first] = offsets[i];
      lengths[i - first] = sizes[i];
      count += sizes[i];
    }
    int dst = MergeScratch + 2 * packed;
    merge(data, dst, source, lengths, stop - first);
    packed += (count + 3) & ~3;
    // Each hardware input has a 12-bit length. Keep new sources aligned.
    while (count > 0) {
      int runLength = count > 4095 ? 4092 : count;
      finalOffsets[pieces] = dst;
      finalLengths[pieces++] = runLength;
      count -= runLength;
      dst += 2 * runLength;
    }
  }
  merge(data, MergedPairs, finalOffsets, finalLengths, pieces);
}

__simt_callee__ inline void mark_selected_word(LocalU32 bits, int bitmapWord, unsigned bitsToSet, int lane) {
  // Sorted tokens put equal words in adjacent lanes. Only the first lane
  // updates each word. The OR stays atomic because a word can span warps.
  int prevWord = asc_shfl_up(bitmapWord, 1, 32);
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    int otherWord = asc_shfl_down(bitmapWord, delta, 32);
    unsigned otherBits = asc_shfl_down(bitsToSet, delta, 32);
    if (lane + delta < 32 && bitmapWord == otherWord) bitsToSet |= otherBits;
  }
  if (bitsToSet && (!lane || prevWord != bitmapWord)) asc_atomic_or(bits + bitmapWord, bitsToSet);
}

// Map Host positions to their union ID while marking exactly one producer
// per token. Unmapped, current and Resident positions retain their route.
__simt_callee__ inline int index_sorted_tokens(Params params, LocalWords scratch, int tid) {
  const int low = params[FirstToken], size = params[CandidateCount];
  auto bits = (LocalU32)(scratch + MergeScratch);
  bool compact = int(params[TokenLimit]) - low <= CompactTokenLimit;
  const int group = compact ? 5 : 8;
  auto base = (LocalU16)(scratch + MergeScratch + (compact ? 8192 : MaxHotSlots));
  for (int i = tid; i < (int(params[TokenLimit]) - low + 31) / 32; i += kThreads) bits[i] = 0;
  // Adjacent lanes read adjacent records. Warp leaders publish the
  // deduplication masks outside both banks, including for a full packet.
  LocalWords q = scratch + MergedPairs;
  constexpr int HeadMask = ScanTmp + 32;
  constexpr int HeadRank = HeadMask + 288;
  static_assert((HeadRank + 288 + 2 * kDescriptorWords) * 4 <= 216 * 1024);
  int rounds = (size + kThreads - 1) / kThreads;
  for (int i = tid; i < rounds * kThreads; i += kThreads) {
    bool head = i < size && q[2 * i + 1] >= 0 && (!i || q[2 * i] != q[2 * i - 2]);
    unsigned mask = asc_ballot(head);
    if (!(tid & 31)) scratch[HeadMask + (i >> 5)] = mask;
  }
  asc_syncthreads();
  int total;
  // One warp can rank four 32-bit words per lane without a block-wide scan.
  constexpr int wordsPerLane = 4;
  if (size <= 32 * wordsPerLane * 32) {
    if (tid < 32) {
      int sum = 0;
      int localPrefix[wordsPerLane];
#pragma unroll
      for (int j = 0; j < wordsPerLane; ++j) {
        int w = wordsPerLane * tid + j;
        localPrefix[j] = sum;
        if (w * 32 < size) sum += __popc(unsigned(scratch[HeadMask + w]));
      }
      int run = warp_inclusive_sum(sum, tid);
#pragma unroll
      for (int j = 0; j < wordsPerLane; ++j) scratch[HeadRank + wordsPerLane * tid + j] = run - sum + localPrefix[j];
      if (tid == 31) scratch[ScanTmp] = run;
    }
    asc_syncthreads();
    total = scratch[ScanTmp];
  } else {
    int count = tid * 32 < size ? __popc(unsigned(scratch[HeadMask + tid])) : 0;
    int prefix = exclusive_scan(scratch + ScanTmp, count, tid, total);
    if (tid * 32 < size) scratch[HeadRank + tid] = prefix;
    asc_syncthreads();
  }
  for (int i = tid; i < rounds * kThreads; i += kThreads) {
    int pos = i < size ? q[2 * i + 1] : -1;
    int key = i < size ? kDescendingKeyBase - q[2 * i] - low : -1;
    int bitmapWord = key < 0 ? -1 : key >> 5;
    unsigned bitsToSet = pos >= 0 && ((unsigned(scratch[HeadMask + (i >> 5)]) >> (i & 31)) & 1U) ? 1U << (key & 31) : 0;
    // All lanes must participate in the shuffle, including padding in the final warp.
    mark_selected_word(bits, bitmapWord, bitsToSet, i & 31);
    if (pos < 0) continue;
    unsigned mask = scratch[HeadMask + (i >> 5)];
    bool head = (mask >> (i & 31)) & 1;
    int id = scratch[HeadRank + (i >> 5)] + count_prior_bits(mask, i) + head - 1;
    if (head) {
      if (compact && total <= MaxCachedTokens) {
        scratch[UniqueTokens + id] = key + low;
      } else {
        asc_stcg((GlobalRows)params[ExchangeTokens] + id, key + low);
      }
      // The large index holds one base per 256-token group. A group
      // covers at most two pages and any live writes form a suffix.
      if (!i || q[2 * i - 1] < 0 || ((kDescendingKeyBase - q[2 * i - 2] - low) >> group) != (key >> group)) {
        base[key >> group] = uint16_t(id);
      }
    }
    scratch[pos] = -2 - (id | (head ? SlotFlag : 0));
  }
  if (!(compact && total <= MaxCachedTokens)) asc_threadfence();
  asc_syncthreads();
  return total;
}

// Large or skewed intervals may exceed one hardware packet. A 512K-bit
// bank and exact word ranks cover half of the full 1M token space.
__simt_callee__ inline int index_token_bitmap(Params params, LocalWords scratch, int tid) {
  auto bits = (LocalU32)(scratch + MergeScratch);
  auto base = (LocalU16)(scratch + MergeScratch +
                         (params[TokenLimit] - params[FirstToken] <= CompactTokenLimit ? 8192 : MaxHotSlots));
  int low = params[FirstToken], words = (int(params[TokenLimit]) - low + 31) / 32;
  for (int i = tid; i < words; i += kThreads) bits[i] = 0;
  asc_syncthreads();
  int row = tid / 64;
  for (int col = scratch[BeginCol + row] + (tid & 63); col < scratch[EndCol + row]; col += 64) {
    int pos = row * kTopK + col;
    if (scratch[pos] >= -1) continue;
    int token = -2 - scratch[pos];
    int key = token - low;
    unsigned bit = 1U << (key & 31);
    if (!(asc_atomic_or(bits + (key >> 5), bit) & bit)) scratch[pos] -= 1 << 21;
  }
  asc_syncthreads();
  int n = (words + kThreads - 1) / kThreads;
  int start = tid * n, stop = min_int(start + n, words), pop = 0;
  for (int i = start; i < stop; ++i) pop += __popc(bits[i]);
  int total;
  int prefix = exclusive_scan(scratch + ScanTmp, pop, tid, total);
  for (int i = start; i < stop; ++i) {
    base[i] = uint16_t(prefix);
    prefix += __popc(bits[i]);
  }
  asc_syncthreads();
  const bool compactBitmap = int(params[TokenLimit]) - low <= CompactTokenLimit;
  for (int col = scratch[BeginCol + row] + (tid & 63); col < scratch[EndCol + row]; col += 64) {
    int pos = row * kTopK + col;
    if (scratch[pos] >= -1) continue;
    int token = -2 - scratch[pos];
    int key = (token & ((1 << 21) - 1)) - low;
    int id = base[key >> 5] + count_prior_bits(bits[key >> 5], key);
    const bool isHead = token >= (1 << 21);
    if (isHead) {
      if (compactBitmap && total <= MaxCachedTokens) {
        scratch[UniqueTokens + id] = key + low;
      } else {
        asc_stcg((GlobalRows)params[ExchangeTokens] + id, key + low);
      }
    }
    scratch[pos] = -2 - (id | (isHead ? SlotFlag : 0));
  }
  if (!(compactBitmap && total <= MaxCachedTokens)) asc_threadfence();
  asc_syncthreads();
  return total;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void match_cached_tokens(Params params, LocalWords scratch,
                                                                              int request) {
  int tid = threadIdx.x;
  bool useSortedMerge = params[UseSortedMerge];
  int uniqueTokens =
      useSortedMerge ? index_sorted_tokens(params, scratch, tid) : index_token_bitmap(params, scratch, tid);
  int capacity = params[Capacity], state = params[StateIndex], low = params[FirstToken], high = params[TokenLimit];
  auto flags = (__ubuf__ int16_t*)(scratch + SlotMatches);
  auto bits = (LocalU32)(scratch + MergeScratch);
  bool compact = high - low <= CompactTokenLimit;
  auto base = (LocalU16)(scratch + MergeScratch + (compact ? 8192 : MaxHotSlots));
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  GlobalRows cachedTokens = (GlobalRows)params[CachedTokens] + state * capacity,
             hostRows = (GlobalRows)params[HostRowTags] + state * capacity;
  // A reused Host page may have changed even with an identical logical ID.
  const bool retained =
      params[RowLimit] - params[FirstRow] <= MaxRowsWithHostPages && params[SourceCols] <= MaxRetainedPages;
  LocalWords cached = scratch + (retained ? RetainedPages : (compact ? Snapshot : MergedPairs));
  const int cacheLimit = compact ? 8192 : (useSortedMerge ? 8192 : 0);
  if (!retained && cacheLimit && params[SourceCols] <= cacheLimit) {
    for (int i = tid; i < params[SourceCols]; i += kThreads) cached[i] = source[i];
  }
  asc_syncthreads();
  const int cols = params[SourceCols];
  // Process four coalesced tiles at a time. Keep all eight GM loads
  // independent of both page translation and UID selection.
  if (compact && cols <= 8192) {
    for (int start = tid; start < capacity; start += 4 * kThreads) {
      int keys[4], host[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        keys[j] = asc_ldcg(cachedTokens + start + j * kThreads);
        host[j] = asc_ldcg(hostRows + start + j * kThreads);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int token = keys[j], tag = host[j];
        unsigned page = unsigned(token) >> 7;
        int block = page < unsigned(cols) ? cached[page] : 0;
        bool live = tag >= 128 && (tag >> 7) == block && ((tag ^ token) & 127) == 0;
        bool current = live && token >= low && token < high;
        int k = current ? token - low : 0;
        unsigned word = bits[k >> 5];
        bool hit = current && (word & (1U << (k & 31)));
        int match = live || (tag == -1 && token == -1) ? -1 : -2;
        if (hit) match = base[k >> 5] + count_prior_bits(word, k);
        flags[start + j * kThreads] = int16_t(match);
      }
    }
  } else {
#pragma unroll 4
    for (int s = tid; s < capacity; s += kThreads) {
      int token = asc_ldcg(cachedTokens + s), tag = asc_ldcg(hostRows + s);
      int check = physical_row(cached, source, cols, token, cacheLimit);
      int match = tag >= 0 && tag == check ? -1 : -2;
      if (match == -1 && token >= low && token < high) {
        int k = token - low;
        unsigned b = bits[k >> 5];
        if (b & (1U << (k & 31))) {
          if (!compact && useSortedMerge) {
            match = base[k >> 8] + count_prior_bits(b, k);
            for (int i = (k >> 8) << 3; i < (k >> 5); ++i) match += __popc(bits[i]);
          } else {
            match = base[k >> 5] + count_prior_bits(b, k);
          }
        }
      }
      flags[s] = int16_t(match);
    }
  }
  asc_syncthreads();
  auto tokenOwner = scratch + MergeScratch;
  for (int i = tid; i < uniqueTokens; i += kThreads) tokenOwner[i] = -1;
  if (!tid) {
    params[UniqueCount] = uniqueTokens;
    scratch[Summary + InvalidSlot] = scratch[Summary + RepeatedSlot] = scratch[Summary + MissingPage] = 0;
  }
}

constexpr int FastTokenOwnerOff = MergeScratch + 4096;
constexpr int UbCachedTokensOff = Snapshot;          // 32768..40960 (32 KB)
constexpr int UbHostRowsOff = Snapshot + 8192;       // 40960..49152 (32 KB)
static_assert(UbHostRowsOff + 8192 <= AboveCutoff);

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void index_sorted_fast(Params params, LocalWords scratch) {
  int tid = threadIdx.x;
  int uniqueTokens = index_sorted_tokens(params, scratch, tid);
  auto tokenOwner = scratch + FastTokenOwnerOff;
  for (int i = tid; i < uniqueTokens; i += kThreads) tokenOwner[i] = -1;
  if (!tid) {
    params[UniqueCount] = uniqueTokens;
    scratch[Summary + InvalidSlot] = scratch[Summary + RepeatedSlot] = scratch[Summary + MissingPage] = 0;
  }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void plan_evictions_ub(Params params, LocalWords scratch) {
  const int tid = threadIdx.x, uniqueTokens = params[UniqueCount], capacity = params[Capacity];
  const int low = params[FirstToken], high = params[TokenLimit], cols = params[SourceCols];
  auto bits = (LocalU32)(scratch + MergeScratch);
  auto base = (LocalU16)(scratch + MergeScratch + 8192);
  auto cachedPages = scratch + RetainedPages;
  auto ubCachedTokens = scratch + UbCachedTokensOff;
  auto ubHostRows = scratch + UbHostRowsOff;
  auto snapshot = (LocalU16)(scratch + EarlySnapshot);
  auto tokenOwner = scratch + FastTokenOwnerOff;
  auto hits = (LocalU32)(scratch + Summary + SummaryWords), duplicateMask = hits + capacity / 32;

  if (tid < capacity / 128 && unsigned(scratch[HotPages + tid]) >= (params[HotRows] >> 7))
    asc_atomic_max(scratch + Summary + MissingPage, 1);

  bool invalid = false, repeated = false;
  for (int r = tid; r < capacity; r += kThreads) {
    int slot = int(snapshot[r]);
    const bool inBounds = unsigned(slot) < unsigned(capacity);
    invalid |= !inBounds;
    slot = inBounds ? slot : 0;
    int token = ubCachedTokens[slot];
    int tag = ubHostRows[slot];
    unsigned page = unsigned(token) >> 7;
    int block = page < unsigned(cols) ? cachedPages[page] : 0;
    bool live = tag >= 128 && (tag >> 7) == block && ((tag ^ token) & 127) == 0;
    bool current = live && token >= low && token < high;
    int k = current ? token - low : 0;
    unsigned word = bits[k >> 5];
    bool hit = current && (word & (1U << (k & 31)));
    int id = live || (tag == -1 && token == -1) ? -1 : -2;
    if (hit) id = base[k >> 5] + count_prior_bits(word, k);
    if (id >= 0) {
      int prev = asc_atomic_max(tokenOwner + id, r);
      repeated |= prev >= 0;
    }
    snapshot[r] = uint16_t(slot | (id == -2 ? SlotFlag : 0));
    unsigned mask = asc_ballot(id >= 0);
    if (!(tid & 31)) hits[r >> 5] = mask;
  }
  if (invalid) asc_atomic_max(scratch + Summary + InvalidSlot, 1);
  if (repeated) asc_atomic_max(scratch + Summary + RepeatedSlot, 1);
  asc_syncthreads();
  if (scratch[Summary + RepeatedSlot]) {
    for (int r = tid; r < capacity; r += kThreads) {
      int slot = int(snapshot[r] & SlotMask);
      int token = ubCachedTokens[slot];
      int tag = ubHostRows[slot];
      unsigned page = unsigned(token) >> 7;
      int block = page < unsigned(cols) ? cachedPages[page] : 0;
      bool live = tag >= 128 && (tag >> 7) == block && ((tag ^ token) & 127) == 0;
      bool current = live && token >= low && token < high;
      int k = current ? token - low : 0;
      unsigned word = bits[k >> 5];
      bool hit = current && (word & (1U << (k & 31)));
      int id = hit ? int(base[k >> 5] + count_prior_bits(word, k)) : -1;
      unsigned mask = asc_ballot(id >= 0 && tokenOwner[id] != r);
      if (!(tid & 31)) duplicateMask[r >> 5] = mask;
    }
  } else if (tid < capacity / 32) {
    duplicateMask[tid] = 0;
  }
  asc_syncthreads();
  auto miss = (LocalU32)(scratch + MissMask);
  for (int i = tid; i < ((uniqueTokens + 511) & ~511); i += kThreads) {
    unsigned mask = asc_ballot(i < uniqueTokens && tokenOwner[i] < 0);
    if (!(tid & 31)) miss[i >> 5] = mask;
  }
  asc_syncthreads();
  int count = 0;
  if (uniqueTokens <= kTopK) {
    if (tid < 32) {
      int w = 2 * tid;
      int a = w * 32 < uniqueTokens ? __popc(miss[w]) : 0;
      int b = (w + 1) * 32 < uniqueTokens ? __popc(miss[w + 1]) : 0;
      int prior = scan_word_pairs(a, b, tid, count);
      scratch[MissBase + w] = prior;
      scratch[MissBase + w + 1] = prior + a;
    }
  } else {
    scratch[MissBase + tid] =
        exclusive_scan(scratch + ScanTmp, tid * 32 < uniqueTokens ? __popc(miss[tid]) : 0, tid, count);
  }
  asc_syncthreads();
  for (int i = tid; i < uniqueTokens; i += kThreads) {
    if (tokenOwner[i] < 0) tokenOwner[i] = -1 - scratch[MissBase + (i >> 5)] - count_prior_bits(miss[i >> 5], i);
  }
  if (!tid) {
    scratch[Summary + Misses] = count;
  }
}


__simt_callee__ inline LocalU16 lru_snapshot(Params params, LocalWords scratch) {
  const bool staged = params[RowLimit] - params[FirstRow] <= MaxRowsWithEarlyLru && params[Capacity] <= PrefetchSlots;
  return (LocalU16)(scratch + (staged ? EarlySnapshot : Snapshot));
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void plan_evictions(Params params, LocalWords scratch) {
  int tid = threadIdx.x, uniqueTokens = params[UniqueCount], capacity = params[Capacity];
  auto flags = (__ubuf__ int16_t*)(scratch + SlotMatches);
  auto snapshot = lru_snapshot(params, scratch);
  auto tokenOwner = scratch + MergeScratch;
  auto hits = (LocalU32)(scratch + Summary + SummaryWords), duplicateMask = hits + capacity / 32;
  bool invalid = false;
  if (tid < capacity / 128 && unsigned(scratch[HotPages + tid]) >= (params[HotRows] >> 7))
    asc_atomic_max(scratch + Summary + MissingPage, 1);
  bool repeated = false;
  for (int r = tid; r < capacity; r += kThreads) {
    int slot = int(snapshot[r]);
    // Core may reserve one extra TopK of slack, e.g. 10240 slots for
    // MTP3. Masking by cap-1 would alias valid non-power-of-two slots.
    const bool inBounds = unsigned(slot) < unsigned(capacity);
    invalid |= !inBounds;
    slot = inBounds ? slot : 0;
    int id = flags[slot];
    if (id >= 0) {
      int prev = asc_atomic_max(tokenOwner + id, r);
      repeated |= prev >= 0;
    }
    snapshot[r] = uint16_t(slot | (id == -2 ? SlotFlag : 0));
    unsigned mask = asc_ballot(id >= 0);
    if (!(tid & 31)) hits[r / 32] = mask;
  }
  if (invalid) asc_atomic_max(scratch + Summary + InvalidSlot, 1);
  if (repeated) asc_atomic_max(scratch + Summary + RepeatedSlot, 1);
  asc_syncthreads();
  if (scratch[Summary + RepeatedSlot]) {
    for (int r = tid; r < capacity; r += kThreads) {
      int id = flags[snapshot[r] & SlotMask];
      unsigned mask = asc_ballot(id >= 0 && tokenOwner[id] != r);
      if (!(tid & 31)) duplicateMask[r / 32] = mask;
    }
  } else if (tid < capacity / 32) {
    duplicateMask[tid] = 0;
  }
  asc_syncthreads();
  auto miss = (LocalU32)(scratch + MissMask);
  for (int i = tid; i < ((uniqueTokens + 511) & ~511); i += kThreads) {
    unsigned mask = asc_ballot(i < uniqueTokens && tokenOwner[i] < 0);
    if (!(tid & 31)) miss[i / 32] = mask;
  }
  asc_syncthreads();
  int count = 0;
  if (uniqueTokens <= kTopK) {
    if (tid < 32) {
      int w = 2 * tid;
      int a = w * 32 < uniqueTokens ? __popc(miss[w]) : 0;
      int b = (w + 1) * 32 < uniqueTokens ? __popc(miss[w + 1]) : 0;
      int prior = scan_word_pairs(a, b, tid, count);
      scratch[MissBase + w] = prior;
      scratch[MissBase + w + 1] = prior + a;
    }
  } else {
    scratch[MissBase + tid] =
        exclusive_scan(scratch + ScanTmp, tid * 32 < uniqueTokens ? __popc(miss[tid]) : 0, tid, count);
  }
  asc_syncthreads();
  for (int i = tid; i < uniqueTokens; i += kThreads) {
    if (tokenOwner[i] < 0) tokenOwner[i] = -1 - scratch[MissBase + (i >> 5)] - count_prior_bits(miss[i >> 5], i);
  }
  if (!tid) {
    scratch[Summary + Misses] = count;
  }
}

// Assemble a request-wide LRU without moving token lists between cores.
// A duplicate is eligible only when ordinary victims cannot cover all misses.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void commit_refills(Params params, LocalWords scratch,
                                                                         int request) {
  const int tid = threadIdx.x, teamSize = params[CoresPerRequest], rank = params[CoreRank];
  const int first = params[FirstRow], rows = int(params[RowLimit]) - first, state = params[StateIndex],
            capacity = params[Capacity];
  const int words = capacity / 32, stride = SummaryWords + 2 * words;
  const int shift = rows == 1 ? 9 : rows == 2 ? 8 : rows <= 4 ? 7 : 6;
  const int row = tid >> shift;
  const int localMisses = scratch[Summary + Misses];
  int totalMisses = 0, missOffset = 0, hostReferences = 0;
  int prior = 0, aboveCount = 0, invalid = 0, anyRepeated = 0;
  unsigned hits = 0, duplicates = 0;
  for (int p = 0; p < teamSize; ++p) {
    auto s = scratch + Peers + p * stride;
    if (p < rank) {
      missOffset += s[Misses];
      prior += s[row];
    }
    aboveCount += s[row] >> 16;
    totalMisses += s[Misses];
    invalid |= s[InvalidSlot];
    anyRepeated |= s[RepeatedSlot];
    hostReferences += s[References];
    if (tid < words) {
      hits |= unsigned(s[SummaryWords + tid]);
    }
  }
  if (anyRepeated && tid < words) {
    for (int p = 0; p < teamSize; ++p) {
      auto s = scratch + Peers + p * stride;
      duplicates |= unsigned(s[SummaryWords + words + tid]);
    }
  }
  if (!rank && tid < rows * 8 && params[Errors]) {
    ((GlobalRows)params[Errors])[first * 8 + tid] = 0;
  }
  // Fail closed for an invalid LRU slot. All peers have joined by
  // this point and the previous Hot state has not yet been modified.
  if (invalid) {
    if (params[RefillPlan]) __trap();
    if (!rank && !tid && params[Errors]) ((GlobalRows)params[Errors])[first * 8] = -1;
    if (!tid) params[StateIndex] = uint64_t(-2);
    return;
  }
  auto snapshot = lru_snapshot(params, scratch), victims = (LocalU16)(scratch + Victims);
  GlobalRows hostRows = (GlobalRows)params[HostRowTags] + state * capacity;
  GlobalRows cachedTokens = (GlobalRows)params[CachedTokens] + state * capacity;
  auto order = (__gm__ int16_t*)params[Lru] + state * capacity;
  const bool hasSwaps = params[SwapHost] != 0;
  GlobalRows src = hasSwaps ? (GlobalRows)params[SwapHost] + first * kTopK : nullptr;
  GlobalRows dst = hasSwaps ? (GlobalRows)params[SwapDevice] + first * kTopK : nullptr;
  int total;
  int prefix = exclusive_scan(scratch + ScanTmp, (__popc(hits) << 16) | __popc(duplicates), tid, total);
  scratch[PeerHit + tid] = hits;
  scratch[PeerDup + tid] = duplicates;
  scratch[HitBase + tid] = prefix;
  // The one word covering our first victim already knows its exact interval.
  const int victimBegin = 32 * tid - (prefix >> 16);
  if (tid < words && victimBegin <= missOffset && missOffset < victimBegin + 32 - __popc(hits)) {
    scratch[ScanTmp] = tid;
  }
  asc_syncthreads();
  const int totalHits = total >> 16;
  const int totalDuplicates = total & 65535;
  const int unmatched = capacity - totalHits;
  const int reclaims = totalMisses > unmatched ? min_int(totalMisses - unmatched, totalDuplicates) : 0;
  const int available = unmatched + reclaims;
  const int usedSlots = (totalHits - totalDuplicates) + totalMisses;
  if (totalMisses > available || usedSlots > int(params[MaxUnionRows])) {
    if (params[RefillPlan]) __trap();
    if (!rank && !tid && params[Errors]) ((GlobalRows)params[Errors])[first * 8] = usedSlots;
    if (!tid) params[StateIndex] = uint64_t(-2);
    return;
  }
  // A short request may have unbacked trailing Hot pages. Require
  // backing only for selected hits and the actual victim prefix.
  if (scratch[Summary + MissingPage]) {
    int bad = 0;
    for (int r = tid; r < capacity; r += kThreads) {
      unsigned mask = scratch[PeerHit + (r >> 5)];
      int evict = r - (scratch[HitBase + (r >> 5)] >> 16) - count_prior_bits(mask, r);
      int slot = snapshot[r] & SlotMask;
      if (((mask >> (r & 31)) & 1U) || evict < totalMisses)
        bad |= unsigned(scratch[HotPages + (slot >> 7)]) >= (params[HotRows] >> 7);
    }
    if (bad) asc_atomic_max(scratch + Summary + InvalidSlot, 1);
    asc_syncthreads();
    if (scratch[Summary + InvalidSlot]) {
      if (params[RefillPlan]) __trap();
      if (!rank && !tid && params[Errors]) ((GlobalRows)params[Errors])[first * 8] = -1;
      if (!tid) params[StateIndex] = uint64_t(-2);
      return;
    }
  }
  const int segment = capacity / teamSize;
  // Limit reads to this shard's interval of the old LRU and the
  // words containing its victims. An exceptional reclaim may span both.
  if (!reclaims && localMisses) {
    const int lo = scratch[ScanTmp];
    for (int r = 32 * lo + tid; r < capacity; r += kThreads) {
      int w = r >> 5;
      unsigned mask = scratch[PeerHit + w];
      int index = r - (scratch[HitBase + w] >> 16) - count_prior_bits(mask, r);
      if (index >= missOffset + localMisses) break;
      if (index >= missOffset && !(mask & (1U << (r & 31)))) victims[index] = snapshot[r] & SlotMask;
    }
  }
  const int from = reclaims ? 0 : rank * segment;
  const int until = reclaims ? capacity : from + segment;
  for (int r = from + tid; r < until; r += kThreads) {
    int w = r >> 5;
    unsigned flag = 1U << (r & 31);
    unsigned mask = scratch[PeerHit + w];
    int h = (scratch[HitBase + w] >> 16) + count_prior_bits(mask, r);
    int reclaimed = 0;
    bool recycle = false;
    if (reclaims) {
      unsigned duplicateMask = scratch[PeerDup + w];
      int priorDuplicates = (scratch[HitBase + w] & 65535) + count_prior_bits(duplicateMask, r);
      recycle = (duplicateMask & flag) && priorDuplicates < reclaims;
      reclaimed = min_int(priorDuplicates, reclaims);
    }
    int entry = snapshot[r];
    int slot = entry & SlotMask;
    bool victim = !(mask & flag) || recycle;
    int index = recycle ? unmatched + reclaimed : r - h;
    if (reclaims && victim && index >= missOffset && index < missOffset + localMisses) victims[index] = uint16_t(slot);
    if (!reclaims || (r >= rank * segment && r < (rank + 1) * segment)) {
      int out = available + h - reclaimed;
      if (victim) {
        out = index < totalMisses ? available - totalMisses + index : index - totalMisses;
        if (index >= totalMisses && (entry & SlotFlag)) {
          asc_stcg(cachedTokens + slot, int32_t{-1});
          asc_stcg(hostRows + slot, int32_t{-1});
        }
      }
      asc_stcg(order + out, int16_t(slot));
    }
  }
  if (!rank && !tid && params[Stats]) {
    auto stats = (GlobalI64)params[Stats];
    asc_atomic_add(stats, int64_t(hostReferences) - totalMisses);
    asc_atomic_add(stats + 1, int64_t(totalMisses));
  }
  // The scan is complete. Reuse its scratch for each query's local refill mask.
  unsigned lowMask = 0, highMask = 0;
  auto refillMask = (LocalU32)(scratch + ScanTmp);
  if (hasSwaps) {
    if (rank == 0 && tid < rows && params[SwapCounts]) {
      int left = totalMisses - tid * kTopK;
      int n = left > 0 ? min_int(kTopK, left) : 0;
      ((GlobalRows)params[SwapCounts])[first + tid] = n;
    }
    const int totalSlots = rows * kTopK;
    const int alignStart = (totalMisses + 3) & ~3;
    if (rank == 0 && totalMisses + tid < alignStart && totalMisses + tid < totalSlots) {
      asc_stcg(src + totalMisses + tid, int32_t{-1});
      asc_stcg(dst + totalMisses + tid, int32_t{-1});
    }
    if (alignStart < totalSlots) {
      auto src4 = (__gm__ int4*)src;
      auto dst4 = (__gm__ int4*)dst;
      const int4 neg1{-1, -1, -1, -1};
      const int i4Start = alignStart >> 2;
      const int i4End = totalSlots >> 2;
      for (int i4 = i4Start + rank * kThreads + tid; i4 < i4End; i4 += teamSize * kThreads) {
        asc_stcg(src4 + i4, neg1);
        asc_stcg(dst4 + i4, neg1);
      }
    }
  }
  asc_syncthreads();
  int uniqueTokens = params[UniqueCount];
  bool useCachedTokens = params[TokenLimit] - params[FirstToken] <= CompactTokenLimit &&
                         uniqueTokens <= MaxCachedTokens;
  auto tokenOwner = scratch + int(params[TokenOwnerOff]);
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  const int columns = params[SourceCols];
  if (useCachedTokens) {
    for (int i = tid; i < uniqueTokens; i += kThreads) {
      int a = tokenOwner[i];
      int j = missOffset - 1 - a;
      int slot = a < 0 ? victims[j] : snapshot[a] & SlotMask;
      int value = local_physical_row(scratch + HotPages, slot, 0);
      // Preserve the miss bit until each query has emitted its signed route.
      tokenOwner[i] = a < 0 ? ~value : value;
      if (a < 0) {
        int token = scratch[UniqueTokens + i];
        int pages = rows <= MaxRowsWithHostPages ? RetainedPages : CachedHostPages;
        int host = physical_row(scratch + pages, source, columns, token, MaxRetainedPages);
        scratch[UniqueTokens + i] = host;
        asc_stcg(cachedTokens + slot, token);
        asc_stcg(hostRows + slot, host);
        if (hasSwaps) {
          asc_stcg(src + j, host);
          asc_stcg(dst + j, value);
        }
      }
    }
    asc_syncthreads();
  }
  // Inactive lanes must still reach the refill mask barrier below.
  if (row < rows) {
    const int begin = scratch[BeginCol + row], end = rank == teamSize - 1 ? kTopK : scratch[EndCol + row];
    GlobalRows physical = (GlobalRows)params[PhysicalIndices] + (first + row) * kTopK;
    GlobalRows attention = params[AttentionIndices]
                               ? (GlobalRows)params[AttentionIndices] + (first + row) * params[AttentionStride]
                               : nullptr;
    const bool hasPlan = params[RefillPlan] != 0;
    GlobalRows plan = hasPlan ? (GlobalRows)params[RefillPlan] + (first + row) * kRefillStride : nullptr;
    const int blockStride = params[AttentionBlockStride];
    const int bias = prior - scratch[Prefix + row * 64];
    const int colStep = 1 << shift;
    const int colInit = begin + (tid & (colStep - 1));
    const bool unsortedRow = scratch[RowCount + row] != 0;
    GlobalRows origColsRow = unsortedRow ? ((GlobalRows)params[ExchangeOrigCols] + row * kTopK) : nullptr;
    if (useCachedTokens) {
      for (int col = colInit; col < end; col += colStep) {
        const int i = row * kTopK + col;
        int value = scratch[i];
        int route = -1;
        if (value < -1) {
          const int taggedId = -2 - value;
          const int id = taggedId & SlotMask;
          value = tokenOwner[id];
          if (value < 0) {
            value = ~value;
            const int host = scratch[UniqueTokens + id];
            route = (taggedId & SlotFlag) ? host : -2 - host;
          }
        }
        int destPhys, destAttn;
        if (!unsortedRow) {
          const int tile = i >> 5;
          const int p = bias + scratch[Prefix + tile];
          const unsigned strong = scratch[AboveCutoff + tile], tie = scratch[CutoffTies + tile];
          const int aboveRank = (p >> 16) + count_prior_bits(strong, col);
          const int tieRank = (p & 65535) + count_prior_bits(tie, col);
          destPhys = value < 0 ? kTopK - 1 - col + aboveRank + tieRank
                               : ((tie >> (col & 31)) & 1U ? aboveCount + tieRank : aboveRank);
          destAttn = destPhys;
        } else {
          const uint32_t packedDest = uint32_t(asc_ldcg(origColsRow + col));
          destPhys = int(packedDest >> 16);
          destAttn = int(packedDest & 0xffffU);
        }
        const int packed = value < 0 ? -1 : (value >> 7) * blockStride + (value & 127);
        asc_stcg(physical + destPhys, value);
        if (attention) asc_stcg(attention + destAttn, packed);
        if (hasPlan) {
          asc_stcg(plan + destAttn, value < 0 ? -1 : route);
          if (value >= 0 && route != -1) {
            const int group = destAttn >> 5;
            const unsigned bit = 1U << (group & 31);
            lowMask |= group < 32 ? bit : 0;
            highMask |= group >= 32 ? bit : 0;
          }
        }
      }
    } else {
      GlobalRows exchangeTokens = (GlobalRows)params[ExchangeTokens];
      for (int col = colInit; col < end; col += colStep) {
        const int i = row * kTopK + col;
        int value = scratch[i];
        int route = -1;
        if (value < -1) {
          const int taggedId = -2 - value;
          const int id = taggedId & SlotMask;
          const int assignment = tokenOwner[id];
          const int j = missOffset - 1 - assignment;
          const int slot = assignment < 0 ? victims[j] : snapshot[assignment] & SlotMask;
          value = local_physical_row(scratch + HotPages, slot, 0);
          if (assignment < 0 && (hasPlan || (taggedId & SlotFlag))) {
            const int token = asc_ldcg(exchangeTokens + id);
            const int host = global_physical_row(source, params[SourceCols], token);
            route = (taggedId & SlotFlag) ? host : -2 - host;
            if (taggedId & SlotFlag) {
              asc_stcg(cachedTokens + slot, token);
              asc_stcg(hostRows + slot, host);
              if (hasSwaps) {
                asc_stcg(src + j, host);
                asc_stcg(dst + j, value);
              }
            }
          }
          if (unsigned(value) >= params[HotRows]) value = -1;
        }
        int destPhys, destAttn;
        if (!unsortedRow) {
          const int tile = i >> 5;
          const int p = bias + scratch[Prefix + tile];
          const unsigned strong = scratch[AboveCutoff + tile], tie = scratch[CutoffTies + tile];
          const int aboveRank = (p >> 16) + count_prior_bits(strong, col);
          const int tieRank = (p & 65535) + count_prior_bits(tie, col);
          destPhys = value < 0 ? kTopK - 1 - col + aboveRank + tieRank
                               : ((tie >> (col & 31)) & 1U ? aboveCount + tieRank : aboveRank);
          destAttn = destPhys;
        } else {
          const uint32_t packedDest = uint32_t(asc_ldcg(origColsRow + col));
          destPhys = int(packedDest >> 16);
          destAttn = int(packedDest & 0xffffU);
        }
        const int packed = value < 0 ? -1 : (value >> 7) * blockStride + (value & 127);
        asc_stcg(physical + destPhys, value);
        if (attention) asc_stcg(attention + destAttn, packed);
        if (hasPlan) {
          asc_stcg(plan + destAttn, value < 0 ? -1 : route);
          if (value >= 0 && route != -1) {
            const int group = destAttn >> 5;
            const unsigned bit = 1U << (group & 31);
            lowMask |= group < 32 ? bit : 0;
            highMask |= group >= 32 ? bit : 0;
          }
        }
      }
    }
  }
  if (params[RefillPlan]) {
    // Reconverge before shuffle, including lanes outside the last tile.
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
      lowMask |= asc_shfl_down(lowMask, delta, 32);
      highMask |= asc_shfl_down(highMask, delta, 32);
    }
    if (!(tid & 31)) {
      refillMask[tid >> 4] = lowMask;
      refillMask[(tid >> 4) + 1] = highMask;
    }
    asc_syncthreads();
    // Each core owns two words in the plan tail until the cross-core barrier.
    if (tid < rows * kRefillMaskWords) {
      GlobalRows out = (GlobalRows)params[RefillPlan] + (first + tid / kRefillMaskWords) * kRefillStride + kTopK;
      const int warps = 1 << (shift - 5);
      unsigned mask = 0;
      for (int w = 0; w < warps; ++w) mask |= refillMask[((tid >> 1) * warps + w) * 2 + (tid & 1)];
      asc_stcg(out + kRefillMaskWords * rank + (tid & 1), int32_t(mask));
    }
  }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void clear_inactive(Params params, int request) {
  const int rank = params[CoreRank], teamSize = params[CoresPerRequest];
  const int rows = params[Rows];
  const int stateFlag = int(params[StateIndex]);
  int from = min_int(rows, int(*((GlobalRows)params[ValidRows])));
  if (from < 0) from = 0;
  if (stateFlag < 0 && int(params[FirstRow]) >= 0) {
    // StateIndex == -2 marks a failed active request whose error code was already recorded.
    const bool clearErrors = (stateFlag == -1);
    for (int r = int(params[FirstRow]) + rank; r < int(params[RowLimit]); r += teamSize) {
      clear_rows(params, r, r + 1, clearErrors);
    }
  }
  for (int r = from + request * teamSize + rank; r < rows; r += int(params[Requests]) * teamSize) {
    clear_rows(params, r, r + 1, true);
  }
}

// Merge matching words from two or four cores. The attention kernel reads
// the first two words and expects the remaining tail to be zero.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void publish_refill_bitmap(Params params, int block, int blocks) {
  int tid = threadIdx.x;
  int teamSize = params[CoresPerRequest];
  for (int row = block; row < int(params[Rows]); row += blocks) {
    GlobalRows out = (GlobalRows)params[RefillPlan] + row * kRefillStride + kTopK;
    if (tid < 32) {
      unsigned word = tid < teamSize * kRefillMaskWords ? unsigned(asc_ldcg(out + tid)) : 0U;
      word |= asc_shfl_down(word, 2 * kRefillMaskWords, 32);
      word |= asc_shfl_down(word, kRefillMaskWords, 32);
      if (tid < kRefillTailWords) asc_stcg(out + tid, tid < kRefillMaskWords ? int32_t(word) : int32_t{0});
    }
  }
}

__aicore__ inline void stage_pages(AscendC::LocalTensor<int32_t> dst, GlobalRows table, int columns) {
  AscendC::GlobalTensor<int32_t> src;
  src.SetGlobalBuffer(table);
  if ((columns & 7) == 0) {
    AscendC::DataCopy(dst, src, columns);
  } else {
    AscendC::DataCopyExtParams params{1, uint32_t(columns * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, params, pad);
  }
}

__aicore__ inline void run(AscendC::TPipe& pipe, Params params, AscendC::LocalTensor<float> storage, int block) {
  auto scratch = (LocalWords)storage.GetPhyAddr();
  const int teamSize = params[CoresPerRequest], rank = block % teamSize, request = block / teamSize;
  params[CoreRank] = rank;
  auto mem = storage.ReinterpretCast<int32_t>();
  // Unassigned teams join the barrier without reading request data.
  const bool active = request < int(params[Requests]);
  if (active) {
    fence<AscendC::HardEvent::V_MTE2>(pipe);
    stage_pages(mem[ScanTmp], (GlobalRows)params[ValidRows], 1);
    stage_pages(mem[ScanTmp + 8], (GlobalRows)params[Starts] + request, 2);
    stage_pages(mem[ScanTmp + 16], (GlobalRows)params[RequestStates] + request, 1);
    fence<AscendC::HardEvent::MTE2_S>(pipe);
    const int totalRows = int(params[Rows]);
    const int rawValid = scratch[ScanTmp];
    const int validRows = rawValid < totalRows ? rawValid : totalRows;
    const int first = scratch[ScanTmp + 8];
    const int rawEnd = scratch[ScanTmp + 9];
    const int end = validRows < rawEnd ? validRows : rawEnd;
    const int state = scratch[ScanTmp + 16];
    constexpr int maxRows = MergeScratch / kTopK;
    params[ActiveRows] = validRows;
    params[FirstRow] = first;
    params[RowLimit] = end;
    params[StateIndex] = first >= 0 && first < end && end - first <= maxRows && unsigned(state) < params[NumStates]
                             ? uint64_t(state)
                             : uint64_t(-1);
  }
  fence<AscendC::HardEvent::S_V>(pipe);
  const bool valid = active && int(params[StateIndex]) >= 0;
  const int words = SummaryWords + 2 * (int(params[Capacity]) / 32);
  AscendC::GlobalTensor<int32_t> exchange;
  if (valid) {
    // Disjoint request summaries let the next round start while peers
    // finish reading this round. Only the local UB is reused.
    exchange.SetGlobalBuffer((GlobalRows)params[Exchange] + request * teamSize * words);
    const int first = int(params[FirstRow]), rows = int(params[RowLimit]) - first;
    AscendC::GlobalTensor<int32_t> q;
    q.SetGlobalBuffer((GlobalRows)params[LogicalIndices] + first * params[LogicalStride]);
    if (params[LogicalStride] == kTopK)
      AscendC::DataCopy(mem, q, rows * kTopK);
    else
      for (int r = 0; r < rows; ++r) AscendC::DataCopy(mem[r * kTopK], q[r * params[LogicalStride]], kTopK);
    const int pages = (rows == 1 || rows > 4) ? MergeScratch : MergedPairs;
    const bool retainHost = rows <= MaxRowsWithHostPages && params[SourceCols] <= MaxRetainedPages;
    const bool retainBoth = rows <= MaxRowsWithHostPages && params[SourceCols] <= 2048 && params[ResidentCols] <= 2048;
    fence<AscendC::HardEvent::MTE2_S>(pipe);
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    auto evTables = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
    if (retainHost)
      stage_pages(mem[RetainedPages], (GlobalRows)params[HostTable] + request * params[SourceStride], params[SourceCols]);
    if (retainBoth)
      stage_pages(mem[RetainedPages + 2048],
                  (GlobalRows)params[ResidentTable] + params[StateIndex] * params[ResidentStride], params[ResidentCols]);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evTables);
    AscendC::GlobalTensor<int16_t> lru;
    lru.SetGlobalBuffer((__gm__ int16_t*)params[Lru] + params[StateIndex] * params[Capacity]);
    const bool prefetchLru = rows <= MaxRowsWithEarlyLru && params[Capacity] <= PrefetchSlots;
    if (prefetchLru) AscendC::DataCopy(mem[EarlySnapshot].ReinterpretCast<int16_t>(), lru, int(params[Capacity]));
    merge_two_segment_rows(pipe, params, storage, scratch, request, rows);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evTables);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(evTables);
    if (!retainBoth) {
      fence<AscendC::HardEvent::V_MTE2>(pipe);
      if (!retainHost && params[SourceCols] <= 8192)
        stage_pages(mem[pages], (GlobalRows)params[HostTable] + request * params[SourceStride], params[SourceCols]);
      if (params[ResidentCols] <= 8192)
        stage_pages(mem[pages + 8192], (GlobalRows)params[ResidentTable] + params[StateIndex] * params[ResidentStride],
                    params[ResidentCols]);
      fence<AscendC::HardEvent::MTE2_V>(pipe);
    }
    asc_vf_call<map_selected_rows>(dim3(kThreads), params, scratch, request);
    fence<AscendC::HardEvent::V_S>(pipe);
    if (rows > 1 && params[UseSortedMerge]) merge_sorted_rows(storage, scratch, rows);
    const int cap = int(params[Capacity]);
    const int span = int(params[TokenLimit]) - int(params[FirstToken]);
    const bool fastMte2Plan = params[UseSortedMerge] && prefetchLru && retainHost && cap <= 8192 &&
                              span <= 131072 && int(params[CandidateCount]) <= 4096;
    if (fastMte2Plan) {
      params[TokenOwnerOff] = FastTokenOwnerOff;
      fence<AscendC::HardEvent::S_V>(pipe);
      AscendC::GlobalTensor<int32_t> ctGm, hrGm;
      ctGm.SetGlobalBuffer((GlobalRows)params[CachedTokens] + params[StateIndex] * cap);
      hrGm.SetGlobalBuffer((GlobalRows)params[HostRowTags] + params[StateIndex] * cap);
      const bool overlapHr = int(params[CandidateCount]) <= 3584;
      if (overlapHr) AscendC::DataCopy(mem[UbHostRowsOff], hrGm, cap);
      asc_vf_call<index_sorted_fast>(dim3(kThreads), params, scratch);
      fence<AscendC::HardEvent::V_MTE2>(pipe);
      AscendC::DataCopy(mem[UbCachedTokensOff], ctGm, cap);
      if (!overlapHr) AscendC::DataCopy(mem[UbHostRowsOff], hrGm, cap);
      fence<AscendC::HardEvent::MTE2_V>(pipe);
      asc_vf_call<plan_evictions_ub>(dim3(kThreads), params, scratch);
    } else {
      params[TokenOwnerOff] = MergeScratch;
      fence<AscendC::HardEvent::S_V>(pipe);
      asc_vf_call<match_cached_tokens>(dim3(kThreads), params, scratch, request);
      if (!prefetchLru) {
        fence<AscendC::HardEvent::V_MTE2>(pipe);
        AscendC::DataCopy(mem[Snapshot].ReinterpretCast<int16_t>(), lru, cap);
      }
      fence<AscendC::HardEvent::MTE2_V>(pipe);
      fence<AscendC::HardEvent::V_S>(pipe);
      if (span <= CompactTokenLimit &&
          params[UniqueCount] <= MaxCachedTokens && rows > MaxRowsWithHostPages && params[SourceCols] <= MaxRetainedPages)
        stage_pages(mem[CachedHostPages], (GlobalRows)params[HostTable] + request * params[SourceStride],
                    params[SourceCols]);
      asc_vf_call<plan_evictions>(dim3(kThreads), params, scratch);
    }
    fence<AscendC::HardEvent::V_MTE3>(pipe);
    AscendC::DataCopy(exchange[rank * words], mem[Summary], words);
    fence<AscendC::HardEvent::MTE3_S>(pipe);
  }
  // Even padded requests must reach the same grid-wide rendezvous.
  AscendC::SyncAll<true>();
  if (valid) {
    AscendC::DataCopy(mem[Peers], exchange, words * teamSize);
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    asc_vf_call<commit_refills>(dim3(kThreads), params, scratch, request);
  }
  fence<AscendC::HardEvent::V_S>(pipe);
  if (active && (int(params[StateIndex]) < 0 || int(params[ActiveRows]) < int(params[Rows]))) {
    asc_vf_call<clear_inactive>(dim3(kThreads), params, request);
    fence<AscendC::HardEvent::V_S>(pipe);
  }
}
}  // namespace plan_team
