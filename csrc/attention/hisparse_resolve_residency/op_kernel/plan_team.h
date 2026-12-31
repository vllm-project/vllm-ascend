// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "plan_request.h"

// One token interval per AIV. Peer summaries are the only inter-AIV
// intermediate: no [rows, K] route or [requests, capacity] state copy in GM.
namespace plan_team {
using LocalU32 = __ubuf__ unsigned*;
using LocalU16 = __ubuf__ uint16_t*;
using GlobalI64 = __gm__ int64_t*;
enum Extra : int {
  Capacity = CountsStride + 1,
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
  HotPageCount,
  SummaryStride,
  LruBackup,
  SummaryOutOff,
  StaleMaskOff
};
static_assert(StaleMaskOff < kDescriptorWords);
// UB offsets are in 32-bit words relative to storage, after Params.
// [0, MergeScratch)       input selections, then column routes
// [MergeScratch, AboveCutoff)  page tables and merge lists, then rank index,
//                  classification, LRU snapshot, peer masks and victims
// [AboveCutoff, ...)    score masks, packed prefixes, exchange and scan scratch
constexpr int PartitionAlignment = 256;
constexpr int MaxLogicalToken = 1 << 20;
constexpr int CompactTokenLimit = 1 << 18;
constexpr int MaxHotSlots = 16384;
constexpr int MaxBitmapSpan = MaxHotSlots * 32;
constexpr int MaxLargeHotSlots = 32768;
constexpr int MaxWords = MaxHotSlots / 32;
constexpr int MaxLargeWords = MaxLargeHotSlots / 32;
constexpr int MergeCapacity = 8704;
constexpr int MergeScratch = MaxHotSlots, MergedPairs = MergeScratch + 2 * MergeCapacity;
constexpr int Snapshot = 2 * MaxHotSlots;
// The unused tail of the route buffer can hold an early LRU snapshot
// after four rows and a Host page table after six. Check each fit separately.
constexpr int MaxRowsWithEarlyLru = 4;
constexpr int PrefetchSlots = MaxRowsWithEarlyLru * kMaxTopK;
constexpr int EarlySnapshot = MaxRowsWithEarlyLru * kMaxTopK;
constexpr int RetainedPages = EarlySnapshot + PrefetchSlots / 2;
constexpr int MaxRetainedPages = 4096;
constexpr int MaxRowsWithHostPages = RetainedPages / kMaxTopK;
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
constexpr int RowValid = RowOffset + 8, Written = RowValid + 8;
constexpr int HotPages = Written + 8;
constexpr int MaxLocalHotPages = 256;
constexpr int PageCache = MergedPairs;
// Bit 15 flags stale LRU slots and producer token routes (supports up to 32K slots and 16K unique tokens).
constexpr int SlotFlag = 1 << 15, SlotMask = SlotFlag - 1;
constexpr int ScanTmp = HotPages + MaxLocalHotPages;
// A compact shard can keep its union in the 16 KiB gap between
// the bitmap directory and the cached Host page table.
constexpr int UniqueTokens = MergeScratch + 12288;
constexpr int MaxCachedTokens = Snapshot - UniqueTokens;
constexpr int CachedHostPages = MergeScratch + 8192;

// LargeHot (>16K..32K) UB partition inside [MergeScratch, AboveCutoff):
constexpr int SlotMatches32k = AboveCutoff - MaxLargeHotSlots / 2;  // 34816..51200 (64 KiB, int16_t[32768])
constexpr int TempHostPages32k = Snapshot;                          // 32768..34816 (8 KiB)
constexpr int TempHostPages32kCap = SlotMatches32k - Snapshot;      // 2048 pages
constexpr int SummaryOutFast32k = MergeScratch + 4096;              // 20480..22544 (16 + 2048 words)
constexpr int StaleMaskFast32k = SummaryOutFast32k + SummaryWords + 2 * MaxLargeWords;  // 22544..23568
constexpr int MissMaskFast32k = StaleMaskFast32k + MaxLargeWords;                       // 23568..24080
constexpr int MissBaseFast32k = MissMaskFast32k + MaxWords;                             // 24080..24592
constexpr int SummaryOutSlow32k = Snapshot;                                             // 32768..34832
constexpr int MissMaskSlow32k = SummaryOutSlow32k + SummaryWords + 2 * MaxLargeWords;   // 34832..35344
constexpr int MissBaseSlow32k = MissMaskSlow32k + MaxWords;                             // 35344..35856
constexpr int Peers32k = Snapshot;                                                      // 32768..41024 (4 * 2064)
constexpr int Victims32k = Peers32k;                                                    // 32768..40960 (16384 u16)
constexpr int PeerHit32k = Peers32k + 4 * (SummaryWords + 2 * MaxLargeWords);           // 41024..42048
constexpr int PeerDup32k = PeerHit32k + MaxLargeWords;                                  // 42048..43072
constexpr int HitBase32k = PeerDup32k + MaxLargeWords;                                  // 43072..44096
constexpr int StaleMaskSlow32k = HitBase32k + MaxLargeWords;                            // 44096..45120

static_assert(CachedHostPages + MaxRetainedPages == UniqueTokens);
static_assert((ScanTmp + 32 + 288 + 288 + 2 * kDescriptorWords) * 4 <= 216 * 1024);
static_assert(PeerScratchEnd + 512 <= AboveCutoff && PageCache + 16384 <= AboveCutoff);
static_assert(MergedPairs + 8192 <= SlotMatches && Snapshot + MaxHotSlots / 2 <= SlotMatches);
static_assert(MissBase + MaxWords <= HitBase);
static_assert(UniqueTokens + MaxCachedTokens <= TempHostPages32k);
static_assert(MissBaseFast32k + MaxWords <= UniqueTokens);
static_assert(StaleMaskFast32k + MaxLargeWords <= CachedHostPages);
static_assert(Victims32k + MaxHotSlots / 2 <= PeerHit32k);
static_assert(MissBaseSlow32k + MaxWords <= StaleMaskSlow32k);
static_assert(StaleMaskSlow32k + MaxLargeWords <= AboveCutoff);
static_assert((Summary & 7) == 0 && (CachedHostPages & 7) == 0 && (ScanTmp & 7) == 0 && (Peers & 7) == 0);
static_assert((SummaryOutFast32k & 7) == 0 && (SummaryOutSlow32k & 7) == 0 && (Peers32k & 7) == 0);

template <BlockMode Mode, bool LargeHot>
__simt_callee__ inline int hot_page_block(LocalWords scratch, GlobalRows hotTable, int hotPageCount, unsigned page) {
  if constexpr (Mode == BlockMode::Fixed128 && !LargeHot) {
    (void)hotTable;
    (void)hotPageCount;
    return scratch[HotPages + page];
  } else {
    return hotPageCount <= MaxLocalHotPages ? scratch[HotPages + page] : asc_ldcg(hotTable + page);
  }
}

template <BlockMode Mode, bool LargeHot>
__simt_callee__ inline int hot_physical_row(const BlockGeom<Mode>& geom, LocalWords scratch, GlobalRows hotTable,
                                            int hotPageCount, int slot) {
  if (slot < 0) return -1;
  const unsigned page = geom.div(unsigned(slot));
  const int block = hot_page_block<Mode, LargeHot>(scratch, hotTable, hotPageCount, page);
  return geom.row_from_block(block, geom.rem(slot, page), 0);
}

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
  if (n == 32) return kMaxTopK;
  int i = 64 * n;
  int a = row[i + lane], b = row[i + lane + 32];
  return i + __popc(asc_ballot(a >= 0 && (a & (kCutoffBit - 1)) < key)) +
         __popc(asc_ballot(b >= 0 && (b & (kCutoffBit - 1)) < key));
}

constexpr int32_t kNegFloatBase = int32_t(0xbf800000);
constexpr int32_t kNegFloatInv = int32_t(0x40800000);
constexpr int kTailStageBase = MergeScratch + 16384;  // 32B-aligned staging for up to 3 leading segment-2 proposals per row.
static_assert(kTailStageBase + 4 * 256 == MergedPairs);
static_assert(kTailStageBase + (MergeScratch / kMaxTopK) * 8 <= MergedPairs);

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
  LocalWords rowPtr = scratch + globalRow * kMaxTopK;

  const int vl = scratch[ScanTmp + 4 * localRow + 2];
  const int sp0 = scratch[ScanTmp + 4 * localRow + 1];
  int s2 = sp0;
  if (sp0 == vl && vl > 64) {
    const int limit = vl - 64;
    const int limitPadded = (limit + 31) & ~31;
    for (int c = colOffset; c < limitPadded; c += lanesPerRow) {
      int curr = c < limit ? rowPtr[c] : 0;
      int prev = asc_shfl_up(curr, 1, 32);
      if (!lane) prev = (c > 0 && c < limit) ? rowPtr[c - 1] : -1;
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

__aicore__ inline bool merge_two_segment_rows(AscendC::TPipe& pipe, Params params,
                                              AscendC::LocalTensor<float> storage, LocalWords scratch, int rows,
                                              int topk) {
  auto memI32 = storage.ReinterpretCast<int32_t>();
  auto memU32 = storage.ReinterpretCast<uint32_t>();
  auto memI64 = storage.ReinterpretCast<int64_t>();
  for (int batchStart = 0; batchStart < rows; batchStart += 4) {
    const int batchRows = (rows - batchStart) > 4 ? 4 : (rows - batchStart);
    const int totalElems = batchRows * kMaxTopK;
    auto rawIn = memI32[batchStart * kMaxTopK];
    auto rawInU32 = memU32[batchStart * kMaxTopK];
    auto keysTmp = memI32[MergedPairs];
    auto keysTmpU32 = memU32[MergedPairs];
    // Speculatively encode (2 * token + kNegFloatBase) and Cast to 8B MrgSort proposals
    // IMMEDIATELY so Vector runs 100% in parallel with Scalar tail scan + MTE2!
    // Bit 0 carries GT(0)/EQ(1) through hardware MrgSort without breaking ascending order.
    if (topk == kMaxTopK) {
      AscendC::Add(keysTmp, rawIn, rawIn, totalElems);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Adds(keysTmp, keysTmp, kNegFloatBase, totalElems);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Cast<int64_t, int32_t>(memI64[MergeScratch / 2], keysTmp, AscendC::RoundMode::CAST_NONE, totalElems);
    } else {
      const int encLen = (topk + 7) & ~7;
      for (int r = 0; r < batchRows; ++r) {
        auto rowIn = memI32[(batchStart + r) * kMaxTopK];
        auto rTmp = memI32[MergedPairs + r * kMaxTopK];
        AscendC::Add(rTmp, rowIn, rowIn, encLen);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        auto rTmp = memI32[MergedPairs + r * kMaxTopK];
        AscendC::Adds(rTmp, rTmp, kNegFloatBase, encLen);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        auto rTmp = memI32[MergedPairs + r * kMaxTopK];
        AscendC::Cast<int64_t, int32_t>(memI64[MergeScratch / 2 + r * kMaxTopK], rTmp,
                                        AscendC::RoundMode::CAST_NONE, encLen);
      }
    }

    int spArr[4]{};
    int vlArr[4]{};
    bool anyMiss = false;
    bool anyMerge = false;

    for (int r = 0; r < batchRows; ++r) {
      LocalWords rowPtr = scratch + (batchStart + r) * kMaxTopK;
      int vl = topk;
      if (rowPtr[topk - 1] < 0) {
        int lo = 0, hi = topk;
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
      if (vl >= 64 && (vl & 7) == 0) {
        auto row64 = (__ubuf__ uint64_t*)rowPtr;
        int nextRight = int(rowPtr[vl - 1]);
        for (int base = vl - 8; base >= vl - 64; base -= 8) {
          int b64 = base >> 1;
          uint64_t p3 = row64[b64 + 3];
          uint64_t p2 = row64[b64 + 2];
          uint64_t p1 = row64[b64 + 1];
          uint64_t p0 = row64[b64 + 0];
          int v7 = int(p3 >> 32);
          int v6 = int(p3);
          int v5 = int(p2 >> 32);
          int v4 = int(p2);
          int v3 = int(p1 >> 32);
          int v2 = int(p1);
          int v1 = int(p0 >> 32);
          int v0 = int(p0);
          if (base + 8 < vl && nextRight <= v7) { sp = base + 8; break; }
          if (v7 <= v6) { sp = base + 7; break; }
          if (v6 <= v5) { sp = base + 6; break; }
          if (v5 <= v4) { sp = base + 5; break; }
          if (v4 <= v3) { sp = base + 4; break; }
          if (v3 <= v2) { sp = base + 3; break; }
          if (v2 <= v1) { sp = base + 2; break; }
          if (v1 <= v0) { sp = base + 1; break; }
          nextRight = v0;
        }
        if (sp == vl && vl > 64 && nextRight <= rowPtr[vl - 65]) sp = vl - 64;
      } else if (vl > 1) {
        int stop = vl > 64 ? (vl - 64) : 1;
        int prev = rowPtr[vl - 1];
        for (int c = vl - 1; c >= stop; --c) {
          int left = rowPtr[c - 1];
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

    // Validate unmasked raw segment endpoints before float-key encoding / MrgSort
    // so tokens >= 2^29 (NaN/positive float wrap) or >= 2^30 (bit-30 aliasing) fail closed.
    for (int r = 0; r < batchRows; ++r) {
      const int vl = vlArr[r], sp = spArr[r];
      if (vl > 0) {
        LocalWords rowPtr = scratch + (batchStart + r) * kMaxTopK;
        if (unsigned(rowPtr[0]) >= unsigned(MaxLogicalToken) ||
            unsigned(rowPtr[vl - 1]) >= unsigned(MaxLogicalToken) ||
            (sp > 0 && sp < vl &&
             (unsigned(rowPtr[sp - 1]) >= unsigned(MaxLogicalToken) ||
              unsigned(rowPtr[sp]) >= unsigned(MaxLogicalToken)))) {
          return false;
        }
      }
    }

    // For any unaligned split point ((sp & 3) != 0), stage ONLY the 1..3 leading
    // elements of segment 2 (with is_eq=1 in LSB) into 32B-aligned kTailStageBase + (batchStart + r) * 8.
    // The 32B-aligned tail [spAlign..vl) gets +1 on even int32 words via masked Vector Adds
    // and merges in one 3-way hardware MrgSort. Zero overflow, zero V_S stall, zero unpack VF.
    if (anyMerge) {
      for (int r = 0; r < batchRows; ++r) {
        const int sp = spArr[r], vl = vlArr[r];
        if (sp < vl && (sp & 3) != 0) {
          const int spAlign = (sp + 3) & ~3;
          const int headEnd = spAlign < vl ? spAlign : vl;
          const int headLen = headEnd - sp;
          LocalWords rowPtr = scratch + (batchStart + r) * kMaxTopK;
          auto tailDst64 = (__ubuf__ int64_t*)(scratch + kTailStageBase + (batchStart + r) * 8);
          for (int j = 0; j < headLen; ++j) {
            const int32_t tok = rowPtr[sp + j] & (kCutoffBit - 1);
            tailDst64[j] = int64_t(int32_t((tok << 1) + 1 + kNegFloatBase));
          }
        }
      }
    }
    fence<AscendC::HardEvent::S_V>(pipe);
    if (!anyMerge) {
      AscendC::PipeBarrier<PIPE_V>();
      continue;
    }

    // Wait for speculative Add + Adds + Cast<i64, i32> to complete.
    AscendC::PipeBarrier<PIPE_V>();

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
      const int baseOff = MergeScratch + r * (2 * kMaxTopK) + 2 * spAlign;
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
      if (vl != kMaxTopK) allFullMerged = false;
      int srcBase = MergeScratch + r * (2 * kMaxTopK);
      int dstBase = MergedPairs + r * (2 * kMaxTopK);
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
        const int headBase = kTailStageBase + (batchStart + r) * 8;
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
        auto dstRow = memI32[(batchStart + r) * kMaxTopK];
        AscendC::Cast<int32_t, int64_t>(dstRow, memI64[MergedPairs / 2 + r * kMaxTopK], AscendC::RoundMode::CAST_NONE,
                                        vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRow = memI32[(batchStart + r) * kMaxTopK];
        AscendC::Adds(dstRow, dstRow, kNegFloatInv, vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRowU = memU32[(batchStart + r) * kMaxTopK];
        auto tmpRowU = memU32[MergedPairs + r * kMaxTopK];
        AscendC::ShiftLeft(tmpRowU, dstRowU, uint32_t(31), vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRowU = memU32[(batchStart + r) * kMaxTopK];
        auto tmpRowU = memU32[MergedPairs + r * kMaxTopK];
        AscendC::ShiftRight(tmpRowU, tmpRowU, uint32_t(1), vl);
        AscendC::ShiftRight(dstRowU, dstRowU, uint32_t(1), vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
      for (int r = 0; r < batchRows; ++r) {
        if (spArr[r] >= vlArr[r]) continue;
        int vl = vlArr[r];
        auto dstRow = memI32[(batchStart + r) * kMaxTopK];
        auto tmpRow = memI32[MergedPairs + r * kMaxTopK];
        AscendC::Add(dstRow, dstRow, tmpRow, vl);
      }
      AscendC::PipeBarrier<PIPE_V>();
    }
  }
  return true;
}

// Keep the uniform partition if the quartiles do not form four distinct ranges.
__simt_callee__ inline void adjust_mtp_partition(LocalWords scratch, int rows, int topk, int teamSize, int rank,
                                                 int lower, int upper, int& low, int& high) {
  // Probe just before each quartile to balance tail-heavy selections. All
  // rows share the same boundaries so repeated tokens stay on one core.
  // Scale probe offset with topk (2048 -> 96, 1024 -> 48, 512 -> 24).
  const int probeOffset = (topk >> 6) * 3;
  // A fixed sample count keeps the loop unrolled. Short requests reuse rows.
  constexpr int sampleRows = 4;
  constexpr int quartileAlignment = sampleRows * PartitionAlignment;
  const int lane = threadIdx.x & 31;
  if (teamSize == 4 && topk >= 512 && upper - lower >= quartileAlignment && upper - lower <= CompactTokenLimit &&
      !asc_ballot(lane < rows && scratch[ValidColumns + (lane & 7)] != topk)) {
    int boundary[5] = {lower, 0, 0, 0, upper};
#pragma unroll
    for (int part = 1; part < 4; ++part) {
      int sum = 0;
#pragma unroll
      for (int r = 0; r < sampleRows; ++r)
        sum += scratch[((r * rows) / sampleRows) * kMaxTopK + part * (topk / 4) - probeOffset] & (kCutoffBit - 1);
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
template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void map_selected_rows(Params params, LocalWords scratch,
                                                                            int request) {
  const auto geom = BlockGeom<Mode>::load(params);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rows = int(params[RowLimit]) - int(params[FirstRow]), first = params[FirstRow], state = params[StateIndex];
  const int rank = params[CoreRank], teamSize = params[CoresPerRequest];
  const int boundsRow = tid / 64;
  const bool writes = params[HasWrites];
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  GlobalRows resident = (GlobalRows)params[ResidentTable] + state * params[ResidentStride];
  if (tid == 0) {
    const int seqLen = writes ? ((GlobalRows)params[Lengths])[request] : 0;
    scratch[ScanTmp + 2] = (writes && seqLen >= rows) ? (seqLen - rows) : MaxLogicalToken;
  }
  if (tid < rows) {
    int r = first + tid;
    scratch[RowValid + tid] = ((GlobalRows)params[RequestIds])[r] == request;
    const int64_t nullBlk = int64_t(params[ResidentNullBlock]);
    int64_t p =
        !writes ? -1 : (params[Slots64] ? ((GlobalI64)params[WriteSlots])[r] : ((GlobalRows)params[WriteSlots])[r]);
    scratch[Written + tid] = (p >= 0 && p < 0x7fffffff && int64_t(geom.div(unsigned(p))) != nullBlk) ? int(p) : -1;
  }
  const int hotPageCount = int(params[HotPageCount]);
  if (hotPageCount <= MaxLocalHotPages) {
    GlobalRows hotTable = (GlobalRows)params[HotTable] + request * params[HotStride];
    for (int p = tid; p < hotPageCount; p += kThreads) {
      scratch[HotPages + p] = hotTable[p];
    }
  }
  if (warp == 2) {
    int lower = MaxLogicalToken, upper = 0;
    for (int i = 0; i < rows; ++i) {
      int n = scratch[ValidColumns + i];
      if (n > 0) {
        lower = min_int(lower, scratch[i * kMaxTopK] & (kCutoffBit - 1));
        int end = (scratch[i * kMaxTopK + n - 1] & (kCutoffBit - 1)) + 1;
        upper = upper > end ? upper : end;
      }
    }
    bool rangeInvalid = (upper > MaxLogicalToken);
    int low0 = 0, high0 = 0;
    if (!rangeInvalid && lower < upper) {
      lower &= ~(PartitionAlignment - 1);
      const int teamAlignment = teamSize * PartitionAlignment;
      const int chunk = ((upper - lower + teamAlignment - 1) / teamAlignment) * PartitionAlignment;
      low0 = min_int(upper, lower + rank * chunk);
      high0 = min_int(upper, low0 + chunk);
      adjust_mtp_partition(scratch, rows, int(params[TopK]), teamSize, rank, lower, upper, low0, high0);
      rangeInvalid = (chunk > MaxBitmapSpan) || (high0 - low0 > MaxBitmapSpan);
    }
    if (!lane) {
      scratch[ScanTmp + 0] = low0;
      scratch[ScanTmp + 1] = high0;
      scratch[ScanTmp + 3] = int(rangeInvalid);
    }
  }
  const int pages = (rows == 1 || rows > 4) ? MergeScratch : MergedPairs;
  asc_syncthreads();
  if (scratch[ScanTmp + 3]) {
    if (params[RefillPlan]) __trap();
    if (!rank && params[Errors] && tid < rows * 8) {
      ((GlobalRows)params[Errors])[first * 8 + tid] = tid == 0 ? -1 : 0;
    }
    if (!tid) params[StateIndex] = uint64_t(-2);
    return;
  }
  const int low = scratch[ScanTmp + 0], high = scratch[ScanTmp + 1], base = scratch[ScanTmp + 2];
  if (boundsRow < rows) {
    int col = lower_bound(scratch + boundsRow * kMaxTopK, (warp & 1) ? high : low, lane);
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
  const int topk = int(params[TopK]);
  const int begin = scratch[BeginCol + row], end = scratch[EndCol + row];
  const int stop = rank == teamSize - 1 && row < rows ? topk : end;
  const int offset = scratch[RowOffset + row];
  const bool retainBoth = rows <= MaxRowsWithHostPages && srcCols <= 2048 && devCols <= 2048;
  const int resOff = retainBoth ? (RetainedPages + 2048) : (pages + 8192);
  const int resCap = retainBoth ? 2048 : 8192;
  const bool ubTablesOnly = (devCols <= resCap && srcCols <= 8192);
  const int rowValidFlag = scratch[RowValid + row];
  const int64_t nullBlock = int64_t(params[ResidentNullBlock]);
  const int nullBlock32 = (nullBlock >= 0 && nullBlock <= 0x7fffffff) ? int(nullBlock) : -1;
  const bool hasOverlap = params[RefillPlan] != 0;
  const int mergeDstBase = (rows == 1 || rows > 4 ? MergedPairs : MergeScratch) + 2 * (offset - begin);
  if (ubTablesOnly) {
    LocalWords resTbl = scratch + resOff;
    LocalWords hstTbl = scratch + hostPages;
    for (int c = (begin & ~31) + colOffset; c - lane < stop; c += lanesPerRow) {
      const int pos = row * kMaxTopK + c;
      const bool live = c >= begin && c < end && rowValidFlag;
      const int raw = live ? scratch[pos] : -1;
      const int token = raw < 0 ? -1 : raw & (kCutoffBit - 1);
      const bool inShard = token >= 0 && unsigned(token - low) < unsigned(high - low);
      int physical = -1;
      bool current = false;
      bool needsHost = false;
      if (token >= 0) {
        current = writes && token >= base;
        if (current) {
          const int delta = token - base;
          physical = unsigned(delta) <= unsigned(row) ? scratch[Written + delta] : -1;
        } else {
          const unsigned pg = geom.div(unsigned(token));
          const int remTok = geom.rem(token, pg);
          if (pg < unsigned(devCols)) {
            const int blk = resTbl[pg];
            if (blk >= 0 && blk != nullBlock32) {
              const int cand = geom.row_from_block(blk, remTok, 0);
              if (cand >= 0 && unsigned(cand) < unsigned(nHot)) {
                physical = cand;
              } else if (hasOverlap) {
                __trap();
              }
            }
          }
          if (physical < 0 && pg < unsigned(srcCols)) {
            const int blk = hstTbl[pg];
            if (blk >= 1) {
              const int host = geom.row_from_block(blk, remTok, 1);
              needsHost = inShard && host >= 0 && unsigned(host) < unsigned(nHost);
              if (hasOverlap && !needsHost && inShard) __trap();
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
        scratch[dst] = inShard ? kDescendingKeyBase - token : kDescendingKeyBase - high;
        scratch[dst + 1] = needsHost ? pos : -1;
      }
    }
  } else {
    for (int c = (begin & ~31) + colOffset; c - lane < stop; c += lanesPerRow) {
      const int pos = row * kMaxTopK + c;
      const bool live = c >= begin && c < end && rowValidFlag;
      int raw = live ? scratch[pos] : -1;
      int token = raw < 0 ? -1 : raw & (kCutoffBit - 1);
      const bool inShard = token >= 0 && unsigned(token - low) < unsigned(high - low);
      bool current = writes && token >= base && token >= 0;
      bool badResident = false;
      int physical = current ? -1
                             : resident_physical_row(geom, scratch + resOff, resident, devCols, token, resCap,
                                                     nullBlock, badResident, nHot);
      if (current) {
        int delta = token - base;
        physical = unsigned(delta) <= unsigned(row) ? scratch[Written + delta] : -1;
      } else if (hasOverlap && badResident) {
        __trap();
      }
      int host = -1;
      if (!current && physical < 0 && token >= 0) {
        const unsigned pg = geom.div(unsigned(token));
        if (pg < unsigned(srcCols)) {
          const int blk = srcCols <= 8192 ? (scratch + hostPages)[pg] : source[pg];
          if (blk >= 1) {
            host = geom.row_from_block(blk, geom.rem(token, pg), 1);
            if (hasOverlap && inShard && (host < 0 || unsigned(host) >= unsigned(nHost))) __trap();
          }
        }
      }
      bool needsHost = inShard && !current && physical < 0 && host >= 0 && unsigned(host) < unsigned(nHost);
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
        scratch[dst] = inShard ? kDescendingKeyBase - token : kDescendingKeyBase - high;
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
      // Skip intervening non-Host entries so Resident tokens inside the same
      // 32-token or 256-token group cannot cause a later Host head to clobber base[].
      bool firstInGroup = !i;
      if (!firstInGroup) {
        int prev = i - 1;
        while (prev >= 0 && q[2 * prev + 1] < 0 &&
               ((kDescendingKeyBase - q[2 * prev] - low) >> group) == (key >> group)) {
          --prev;
        }
        firstInGroup = prev < 0 || ((kDescendingKeyBase - q[2 * prev] - low) >> group) != (key >> group);
      }
      if (firstInGroup) {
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
    int pos = row * kMaxTopK + col;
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
    int pos = row * kMaxTopK + col;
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

template <BlockMode Mode>
__simt_callee__ inline int classify_slot_compact(const BlockGeom<Mode>& geom, LocalWords cached, int cols,
                                                 LocalU32 bits, LocalU16 base, int low, int high, int token, int tag) {
  const unsigned page = token >= 0 ? geom.div(unsigned(token)) : unsigned(cols);
  const int block = page < unsigned(cols) ? cached[page] : 0;
  const int remTok = token >= 0 ? geom.rem(token, page) : 0;
  const bool live = geom.live_tag(tag, block, token, remTok);
  const bool current = live && token >= low && token < high;
  const int k = current ? token - low : 0;
  const unsigned word = bits[k >> 5];
  const bool hit = current && (word & (1U << (k & 31)));
  int match = live || (tag == -1 && token == -1) ? -1 : -2;
  if (hit) match = base[k >> 5] + count_prior_bits(word, k);
  return match;
}

template <BlockMode Mode>
__simt_callee__ inline int classify_slot_general(const BlockGeom<Mode>& geom, LocalWords cached, GlobalRows source,
                                                 int cols, int cacheLimit, LocalU32 bits, LocalU16 base, int low,
                                                 int high, bool compact, bool useSortedMerge, int token, int tag) {
  int check = physical_row(geom, cached, source, cols, token, cacheLimit);
  int match = (tag >= geom.size() && tag == check) || (tag == -1 && token == -1) ? -1 : -2;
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
  return match;
}

template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void match_cached_tokens(Params params, LocalWords scratch,
                                                                              int request) {
  const auto geom = BlockGeom<Mode>::load(params);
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
  const int cacheLimit = retained ? MaxRetainedPages : (compact || useSortedMerge ? 8192 : 0);
  if (!retained && cacheLimit && params[SourceCols] <= cacheLimit) {
    for (int i = tid; i < params[SourceCols]; i += kThreads) cached[i] = source[i];
  }
  asc_syncthreads();
  const int cols = params[SourceCols];
  // Process four coalesced tiles at a time. Keep all eight GM loads
  // independent of both page translation and UID selection.
  if (compact && cols <= 8192) {
    const int fullCap = capacity & ~(4 * kThreads - 1);
    for (int start = tid; start < fullCap; start += 4 * kThreads) {
      int keys[4], host[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        keys[j] = asc_ldcg(cachedTokens + start + j * kThreads);
        host[j] = asc_ldcg(hostRows + start + j * kThreads);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        flags[start + j * kThreads] =
            int16_t(classify_slot_compact(geom, cached, cols, bits, base, low, high, keys[j], host[j]));
      }
    }
    for (int s = fullCap + tid; s < capacity; s += kThreads) {
      int token = asc_ldcg(cachedTokens + s), tag = asc_ldcg(hostRows + s);
      flags[s] = int16_t(classify_slot_compact(geom, cached, cols, bits, base, low, high, token, tag));
    }
  } else {
#pragma unroll 4
    for (int s = tid; s < capacity; s += kThreads) {
      int token = asc_ldcg(cachedTokens + s), tag = asc_ldcg(hostRows + s);
      flags[s] = int16_t(classify_slot_general(geom, cached, source, cols, cacheLimit, bits, base, low, high, compact,
                                               useSortedMerge, token, tag));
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
static_assert(FastTokenOwnerOff + MaxCachedTokens <= CachedHostPages);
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

template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void plan_evictions_ub(Params params, LocalWords scratch,
                                                                            int request) {
  const auto geom = BlockGeom<Mode>::load(params);
  const int tid = threadIdx.x, uniqueTokens = params[UniqueCount], capacity = params[Capacity];
  const int words = (capacity + 31) >> 5;
  const int capPadded = (capacity + 511) & ~511;
  const int low = params[FirstToken], high = params[TokenLimit], cols = params[SourceCols];
  const int hotPageCount = int(params[HotPageCount]);
  const unsigned hotBlocks = geom.div(unsigned(params[HotRows]));
  GlobalRows hotTable = (GlobalRows)params[HotTable] + request * params[HotStride];
  auto bits = (LocalU32)(scratch + MergeScratch);
  auto base = (LocalU16)(scratch + MergeScratch + 8192);
  auto cachedPages = scratch + RetainedPages;
  auto ubCachedTokens = scratch + UbCachedTokensOff;
  auto ubHostRows = scratch + UbHostRowsOff;
  auto snapshot = (LocalU16)(scratch + EarlySnapshot);
  auto tokenOwner = scratch + FastTokenOwnerOff;
  auto hits = (LocalU32)(scratch + Summary + SummaryWords), duplicateMask = hits + words;

  for (int p = tid; p < hotPageCount; p += kThreads) {
    if (unsigned(hot_page_block<Mode, false>(scratch, hotTable, hotPageCount, p)) >= hotBlocks) {
      asc_atomic_max(scratch + Summary + MissingPage, 1);
    }
  }

  bool invalid = false, repeated = false;
  for (int r = tid; r < capPadded; r += kThreads) {
    const bool inCap = r < capacity;
    int id = -1;
    if (inCap) {
      int slot = int(snapshot[r]);
      const bool inBounds = unsigned(slot) < unsigned(capacity);
      invalid |= !inBounds;
      slot = inBounds ? slot : 0;
      int token = ubCachedTokens[slot];
      int tag = ubHostRows[slot];
      id = classify_slot_compact(geom, cachedPages, cols, bits, base, low, high, token, tag);
      if (id >= 0) {
        int prev = asc_atomic_max(tokenOwner + id, r);
        repeated |= prev >= 0;
      }
      snapshot[r] = uint16_t(slot | (id == -2 ? SlotFlag : 0));
    }
    unsigned mask = asc_ballot(inCap && id >= 0);
    if (!(tid & 31) && r < capacity) hits[r >> 5] = mask;
  }
  if (invalid) asc_atomic_max(scratch + Summary + InvalidSlot, 1);
  if (repeated) asc_atomic_max(scratch + Summary + RepeatedSlot, 1);
  asc_syncthreads();
  if (scratch[Summary + RepeatedSlot]) {
    for (int r = tid; r < capPadded; r += kThreads) {
      const bool inCap = r < capacity;
      int id = -1;
      if (inCap) {
        int slot = int(snapshot[r] & SlotMask);
        int token = ubCachedTokens[slot];
        int tag = ubHostRows[slot];
        id = classify_slot_compact(geom, cachedPages, cols, bits, base, low, high, token, tag);
      }
      unsigned mask = asc_ballot(inCap && id >= 0 && tokenOwner[id] != r);
      if (!(tid & 31) && r < capacity) duplicateMask[r >> 5] = mask;
    }
  } else if (tid < words) {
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
  if (uniqueTokens <= kMaxTopK) {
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

template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void plan_evictions(Params params, LocalWords scratch,
                                                                         int request) {
  const auto geom = BlockGeom<Mode>::load(params);
  int tid = threadIdx.x, uniqueTokens = params[UniqueCount], capacity = params[Capacity];
  const int words = (capacity + 31) >> 5;
  const int capPadded = (capacity + 511) & ~511;
  const int hotPageCount = int(params[HotPageCount]);
  const unsigned hotBlocks = geom.div(unsigned(params[HotRows]));
  GlobalRows hotTable = (GlobalRows)params[HotTable] + request * params[HotStride];
  auto flags = (__ubuf__ int16_t*)(scratch + SlotMatches);
  auto snapshot = lru_snapshot(params, scratch);
  auto tokenOwner = scratch + MergeScratch;
  auto hits = (LocalU32)(scratch + Summary + SummaryWords), duplicateMask = hits + words;
  bool invalid = false;
  for (int p = tid; p < hotPageCount; p += kThreads) {
    if (unsigned(hot_page_block<Mode, false>(scratch, hotTable, hotPageCount, p)) >= hotBlocks) {
      asc_atomic_max(scratch + Summary + MissingPage, 1);
    }
  }
  bool repeated = false;
  for (int r = tid; r < capPadded; r += kThreads) {
    const bool inCap = r < capacity;
    int id = -1;
    if (inCap) {
      int slot = int(snapshot[r]);
      // Core may reserve one extra TopK of slack, e.g. 10240 slots for
      // MTP3. Masking by cap-1 would alias valid non-power-of-two slots.
      const bool inBounds = unsigned(slot) < unsigned(capacity);
      invalid |= !inBounds;
      slot = inBounds ? slot : 0;
      id = flags[slot];
      if (id >= 0) {
        int prev = asc_atomic_max(tokenOwner + id, r);
        repeated |= prev >= 0;
      }
      snapshot[r] = uint16_t(slot | (id == -2 ? SlotFlag : 0));
    }
    unsigned mask = asc_ballot(inCap && id >= 0);
    if (!(tid & 31) && r < capacity) hits[r >> 5] = mask;
  }
  if (invalid) asc_atomic_max(scratch + Summary + InvalidSlot, 1);
  if (repeated) asc_atomic_max(scratch + Summary + RepeatedSlot, 1);
  asc_syncthreads();
  if (scratch[Summary + RepeatedSlot]) {
    for (int r = tid; r < capPadded; r += kThreads) {
      const bool inCap = r < capacity;
      int id = inCap ? int(flags[snapshot[r] & SlotMask]) : -1;
      unsigned mask = asc_ballot(inCap && id >= 0 && tokenOwner[id] != r);
      if (!(tid & 31) && r < capacity) duplicateMask[r >> 5] = mask;
    }
  } else if (tid < words) {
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
  if (uniqueTokens <= kMaxTopK) {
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

// Fused index + match + eviction plan + parallel LRU snapshot for >16K..32K Hot capacities.
// Packs (rank << 15) | slot in tokenOwner so commit_refills_32k resolves hits without holding a 64 KiB UB snapshot.
template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void match_and_plan_32k(Params params, LocalWords scratch,
                                                                             int request) {
  const auto geom = BlockGeom<Mode>::load(params);
  const int tid = threadIdx.x;
  const bool useSortedMerge = params[UseSortedMerge];
  const int uniqueTokens =
      useSortedMerge ? index_sorted_tokens(params, scratch, tid) : index_token_bitmap(params, scratch, tid);
  const int capacity = int(params[Capacity]), state = int(params[StateIndex]);
  const int low = int(params[FirstToken]), high = int(params[TokenLimit]);
  const int words = (capacity + 31) >> 5;
  const int capPadded = (capacity + 511) & ~511;
  const int teamSize = int(params[CoresPerRequest]), rank = int(params[CoreRank]);
  const bool compact = high - low <= CompactTokenLimit;
  const bool fast32k = compact && uniqueTokens <= MaxCachedTokens;

  auto bits = (LocalU32)(scratch + MergeScratch);
  auto base = (LocalU16)(scratch + MergeScratch + (compact ? 8192 : MaxHotSlots));
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  GlobalRows cachedTokens = (GlobalRows)params[CachedTokens] + state * capacity;
  GlobalRows hostRows = (GlobalRows)params[HostRowTags] + state * capacity;
  const int cols = int(params[SourceCols]);
  const bool retained =
      int(params[RowLimit]) - int(params[FirstRow]) <= MaxRowsWithHostPages && cols <= MaxRetainedPages;
  LocalWords cached = scratch + (retained ? RetainedPages : TempHostPages32k);
  const int cacheLimit = retained ? MaxRetainedPages : (fast32k ? TempHostPages32kCap : 0);
  if (!retained && cacheLimit && cols <= cacheLimit) {
    for (int i = tid; i < cols; i += kThreads) cached[i] = source[i];
  }
  asc_syncthreads();

  auto flagsUb = (__ubuf__ int16_t*)(scratch + SlotMatches32k);
  auto flagsGm = (__gm__ int16_t*)((GlobalRows)params[ExchangeTokens] + MaxHotSlots);
  if (fast32k && cols <= cacheLimit) {
    const int fullCap = capacity & ~(4 * kThreads - 1);
    for (int start = tid; start < fullCap; start += 4 * kThreads) {
      int keys[4], host[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        keys[j] = asc_ldcg(cachedTokens + start + j * kThreads);
        host[j] = asc_ldcg(hostRows + start + j * kThreads);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        flagsUb[start + j * kThreads] =
            int16_t(classify_slot_compact(geom, cached, cols, bits, base, low, high, keys[j], host[j]));
      }
    }
    for (int s = fullCap + tid; s < capacity; s += kThreads) {
      int token = asc_ldcg(cachedTokens + s), tag = asc_ldcg(hostRows + s);
      flagsUb[s] = int16_t(classify_slot_compact(geom, cached, cols, bits, base, low, high, token, tag));
    }
  } else {
#pragma unroll 4
    for (int s = tid; s < capacity; s += kThreads) {
      int token = asc_ldcg(cachedTokens + s), tag = asc_ldcg(hostRows + s);
      int match = classify_slot_general(geom, cached, source, cols, cacheLimit, bits, base, low, high, compact,
                                        useSortedMerge, token, tag);
      if (fast32k) {
        flagsUb[s] = int16_t(match);
      } else {
        asc_stcg(flagsGm + s, int16_t(match));
      }
    }
    if (!fast32k) asc_threadfence();
  }
  if (!tid) {
    params[UniqueCount] = uniqueTokens;
    params[TokenOwnerOff] = MergeScratch;
    params[SummaryOutOff] = fast32k ? SummaryOutFast32k : SummaryOutSlow32k;
    params[StaleMaskOff] = fast32k ? StaleMaskFast32k : StaleMaskSlow32k;
    scratch[Summary + InvalidSlot] = scratch[Summary + RepeatedSlot] = scratch[Summary + MissingPage] = 0;
  }
  asc_syncthreads();

  // bits/base in [MergeScratch, ...) are now dead; reuse MergeScratch for tokenOwner.
  auto tokenOwner = scratch + MergeScratch;
  for (int i = tid; i < uniqueTokens; i += kThreads) tokenOwner[i] = -1;
  const int hotPageCount = int(params[HotPageCount]);
  const unsigned hotBlocks = geom.div(unsigned(params[HotRows]));
  GlobalRows hotTable = (GlobalRows)params[HotTable] + request * params[HotStride];
  for (int p = tid; p < hotPageCount; p += kThreads) {
    if (unsigned(hot_page_block<Mode, true>(scratch, hotTable, hotPageCount, p)) >= hotBlocks) {
      asc_atomic_max(scratch + Summary + MissingPage, 1);
    }
  }
  asc_syncthreads();

  const int summaryOutOff = fast32k ? SummaryOutFast32k : SummaryOutSlow32k;
  const int staleMaskOff = fast32k ? StaleMaskFast32k : StaleMaskSlow32k;
  const int missMaskOff = fast32k ? MissMaskFast32k : MissMaskSlow32k;
  const int missBaseOff = fast32k ? MissBaseFast32k : MissBaseSlow32k;
  auto hits = (LocalU32)(scratch + summaryOutOff + SummaryWords);
  auto duplicateMask = hits + words;
  auto staleMask = (LocalU32)(scratch + staleMaskOff);

  auto lru = (__gm__ int16_t*)params[Lru] + state * capacity;
  const uint64_t lruBackupStride = (((uint64_t(capacity) + 15ULL) / 16ULL) * 8ULL);
  auto lruBackup = (__gm__ int16_t*)((GlobalRows)params[LruBackup] + uint64_t(request) * lruBackupStride);
  const int segStart = (capacity * rank) / teamSize;
  const int segEnd = (capacity * (rank + 1)) / teamSize;

  bool invalid = false, repeated = false;
  const int fullCapLru = capacity & ~(4 * kThreads - 1);
  for (int start = tid; start < fullCapLru; start += 4 * kThreads) {
    int rawSlots[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      rawSlots[j] = int(asc_ldcg(lru + start + j * kThreads));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = start + j * kThreads;
      const int rawSlot = rawSlots[j];
      if (r >= segStart && r < segEnd) asc_stcg(lruBackup + r, int16_t(rawSlot));
      const bool inBounds = unsigned(rawSlot) < unsigned(capacity);
      invalid |= !inBounds;
      const int slot = inBounds ? rawSlot : 0;
      const int id = fast32k ? int(flagsUb[slot]) : int(asc_ldcg(flagsGm + slot));
      if (id >= 0) {
        int prev = asc_atomic_max(tokenOwner + id, (r << 15) | slot);
        repeated |= prev >= 0;
      }
      unsigned hitWord = asc_ballot(id >= 0);
      unsigned staleWord = asc_ballot(id == -2);
      if (!(tid & 31)) {
        hits[r >> 5] = hitWord;
        staleMask[r >> 5] = staleWord;
      }
    }
  }
  for (int r = fullCapLru + tid; r < capPadded; r += kThreads) {
    const bool inCap = r < capacity;
    int id = -1;
    if (inCap) {
      int rawSlot = int(asc_ldcg(lru + r));
      if (r >= segStart && r < segEnd) asc_stcg(lruBackup + r, int16_t(rawSlot));
      const bool inBounds = unsigned(rawSlot) < unsigned(capacity);
      invalid |= !inBounds;
      int slot = inBounds ? rawSlot : 0;
      id = fast32k ? int(flagsUb[slot]) : int(asc_ldcg(flagsGm + slot));
      if (id >= 0) {
        int prev = asc_atomic_max(tokenOwner + id, (r << 15) | slot);
        repeated |= prev >= 0;
      }
    }
    unsigned hitWord = asc_ballot(inCap && id >= 0);
    unsigned staleWord = asc_ballot(inCap && id == -2);
    if (!(tid & 31) && r < capacity) {
      hits[r >> 5] = hitWord;
      staleMask[r >> 5] = staleWord;
    }
  }
  if (invalid) asc_atomic_max(scratch + Summary + InvalidSlot, 1);
  if (repeated) asc_atomic_max(scratch + Summary + RepeatedSlot, 1);
  asc_syncthreads();

  if (scratch[Summary + RepeatedSlot]) {
    for (int r = tid; r < capPadded; r += kThreads) {
      const bool inCap = r < capacity;
      int id = -1;
      if (inCap) {
        int rawSlot = int(asc_ldcg(lru + r));
        int slot = unsigned(rawSlot) < unsigned(capacity) ? rawSlot : 0;
        id = fast32k ? int(flagsUb[slot]) : int(asc_ldcg(flagsGm + slot));
      }
      unsigned mask = asc_ballot(inCap && id >= 0 && (tokenOwner[id] >> 15) != r);
      if (!(tid & 31) && r < capacity) duplicateMask[r >> 5] = mask;
    }
  } else {
    for (int w = tid; w < words; w += kThreads) duplicateMask[w] = 0;
  }
  asc_syncthreads();

  auto miss = (LocalU32)(scratch + missMaskOff);
  for (int i = tid; i < ((uniqueTokens + 511) & ~511); i += kThreads) {
    unsigned mask = asc_ballot(i < uniqueTokens && tokenOwner[i] < 0);
    if (!(tid & 31)) miss[i >> 5] = mask;
  }
  asc_syncthreads();
  int count = 0;
  if (uniqueTokens <= kMaxTopK) {
    if (tid < 32) {
      int w = 2 * tid;
      int a = w * 32 < uniqueTokens ? __popc(miss[w]) : 0;
      int b = (w + 1) * 32 < uniqueTokens ? __popc(miss[w + 1]) : 0;
      int prior = scan_word_pairs(a, b, tid, count);
      scratch[missBaseOff + w] = prior;
      scratch[missBaseOff + w + 1] = prior + a;
    }
  } else {
    scratch[missBaseOff + tid] =
        exclusive_scan(scratch + ScanTmp, tid * 32 < uniqueTokens ? __popc(miss[tid]) : 0, tid, count);
  }
  asc_syncthreads();
  for (int i = tid; i < uniqueTokens; i += kThreads) {
    if (tokenOwner[i] < 0) tokenOwner[i] = -1 - scratch[missBaseOff + (i >> 5)] - count_prior_bits(miss[i >> 5], i);
  }
  if (!tid) scratch[Summary + Misses] = count;
  asc_syncthreads();
  if (tid < SummaryWords) {
    scratch[summaryOutOff + tid] = scratch[Summary + tid];
  }
  asc_threadfence();
}

// Shared output emission tail for both UpTo16K (LargeHot=false) and UpTo32K (LargeHot=true):
// clears unused swap entries, writes updated Hot tags/cached_tokens/swaps, emits physical/attention/refill_plan,
// and publishes per-core refill group bitmaps.
template <BlockMode Mode, bool LargeHot>
__simt_callee__ inline void emit_commit_outputs(const BlockGeom<Mode>& geom, Params params, LocalWords scratch,
                                                int request, int tid, int teamSize, int rank, int first, int rows,
                                                int shift, int row, int totalMisses, int missOffset, int prior,
                                                int aboveCount, LocalU16 snapshot, LocalU16 victims,
                                                GlobalRows hotTable, int hotPageCount, GlobalRows hostRows,
                                                GlobalRows cachedTokens, bool hasSwaps, GlobalRows src,
                                                GlobalRows dst) {
  const int topk = int(params[TopK]);
  const int refillStride = topk + kRefillTailWords;
  unsigned lowMask = 0, highMask = 0;
  auto refillMask = (LocalU32)(scratch + ScanTmp);
  if (hasSwaps) {
    if (rank == 0 && tid < rows && params[SwapCounts]) {
      int left = totalMisses - tid * topk;
      int n = left > 0 ? min_int(topk, left) : 0;
      ((GlobalRows)params[SwapCounts])[first + tid] = n;
    }
    const int totalSlots = rows * topk;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15ULL) == 0;
    if (aligned16 && (totalSlots & 3) == 0) {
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
    } else {
      for (int idx = totalMisses + rank * kThreads + tid; idx < totalSlots; idx += teamSize * kThreads) {
        asc_stcg(src + idx, int32_t{-1});
        asc_stcg(dst + idx, int32_t{-1});
      }
    }
  }
  asc_syncthreads();
  const int uniqueTokens = params[UniqueCount];
  const bool useCachedTokens =
      params[TokenLimit] - params[FirstToken] <= CompactTokenLimit && uniqueTokens <= MaxCachedTokens;
  auto tokenOwner = scratch + int(params[TokenOwnerOff]);
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  const int columns = params[SourceCols];
  if (useCachedTokens) {
    for (int i = tid; i < uniqueTokens; i += kThreads) {
      int a = tokenOwner[i];
      int j = missOffset - 1 - a;
      int slot;
      if constexpr (LargeHot) {
        slot = a < 0 ? int(victims[-1 - a]) : (a & SlotMask);
      } else {
        slot = a < 0 ? int(victims[j]) : (snapshot[a] & SlotMask);
      }
      int value = hot_physical_row<Mode, LargeHot>(geom, scratch, hotTable, hotPageCount, slot);
      // Preserve the miss bit until each query has emitted its signed route.
      tokenOwner[i] = a < 0 ? ~value : value;
      if (a < 0) {
        int token = scratch[UniqueTokens + i];
        int pages = rows <= MaxRowsWithHostPages ? RetainedPages : CachedHostPages;
        int host = physical_row(geom, scratch + pages, source, columns, token, MaxRetainedPages);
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
    const int begin = scratch[BeginCol + row], end = rank == teamSize - 1 ? topk : scratch[EndCol + row];
    GlobalRows physical = (GlobalRows)params[PhysicalIndices] + (first + row) * topk;
    GlobalRows attention = params[AttentionIndices]
                               ? (GlobalRows)params[AttentionIndices] + (first + row) * params[AttentionStride]
                               : nullptr;
    const bool hasPlan = params[RefillPlan] != 0;
    GlobalRows plan = hasPlan ? (GlobalRows)params[RefillPlan] + (first + row) * refillStride : nullptr;
    const int blockStride = params[AttentionBlockStride];
    const int bias = prior - scratch[Prefix + row * 64];
    const int colStep = 1 << shift;
    const int colInit = begin + (tid & (colStep - 1));
    if (useCachedTokens) {
      for (int col = colInit; col < end; col += colStep) {
        const int i = row * kMaxTopK + col;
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
        const int tile = i >> 5;
        const int p = bias + scratch[Prefix + tile];
        const unsigned strong = scratch[AboveCutoff + tile], tie = scratch[CutoffTies + tile];
        const int aboveRank = (p >> 16) + count_prior_bits(strong, col);
        const int tieRank = (p & 65535) + count_prior_bits(tie, col);
        const int dest = value < 0 ? topk - 1 - col + aboveRank + tieRank
                                   : ((tie >> (col & 31)) & 1U ? aboveCount + tieRank : aboveRank);
        int packed = -1;
        if (value >= 0) {
          const unsigned blk = geom.div(unsigned(value));
          packed = int(blk) * blockStride + geom.rem(value, blk);
        }
        asc_stcg(physical + dest, value);
        if (attention) asc_stcg(attention + dest, packed);
        if (hasPlan) {
          asc_stcg(plan + dest, value < 0 ? -1 : route);
          if (value >= 0 && route != -1) {
            const int group = dest >> 5;
            const unsigned bit = 1U << (group & 31);
            lowMask |= group < 32 ? bit : 0;
            highMask |= group >= 32 ? bit : 0;
          }
        }
      }
    } else {
      GlobalRows exchangeTokens = (GlobalRows)params[ExchangeTokens];
      for (int col = colInit; col < end; col += colStep) {
        const int i = row * kMaxTopK + col;
        int value = scratch[i];
        int route = -1;
        if (value < -1) {
          const int taggedId = -2 - value;
          const int id = taggedId & SlotMask;
          const int assignment = tokenOwner[id];
          const int j = missOffset - 1 - assignment;
          int slot;
          if constexpr (LargeHot) {
            slot = assignment < 0 ? int(victims[-1 - assignment]) : (assignment & SlotMask);
          } else {
            slot = assignment < 0 ? int(victims[j]) : (snapshot[assignment] & SlotMask);
          }
          value = hot_physical_row<Mode, LargeHot>(geom, scratch, hotTable, hotPageCount, slot);
          if (assignment < 0 && (hasPlan || (taggedId & SlotFlag))) {
            const int token = asc_ldcg(exchangeTokens + id);
            const int host = global_physical_row(geom, source, params[SourceCols], token);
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
        const int tile = i >> 5;
        const int p = bias + scratch[Prefix + tile];
        const unsigned strong = scratch[AboveCutoff + tile], tie = scratch[CutoffTies + tile];
        const int aboveRank = (p >> 16) + count_prior_bits(strong, col);
        const int tieRank = (p & 65535) + count_prior_bits(tie, col);
        const int dest = value < 0 ? topk - 1 - col + aboveRank + tieRank
                                   : ((tie >> (col & 31)) & 1U ? aboveCount + tieRank : aboveRank);
        int packed = -1;
        if (value >= 0) {
          const unsigned blk = geom.div(unsigned(value));
          packed = int(blk) * blockStride + geom.rem(value, blk);
        }
        asc_stcg(physical + dest, value);
        if (attention) asc_stcg(attention + dest, packed);
        if (hasPlan) {
          asc_stcg(plan + dest, value < 0 ? -1 : route);
          if (value >= 0 && route != -1) {
            const int group = dest >> 5;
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
      GlobalRows out = (GlobalRows)params[RefillPlan] + (first + tid / kRefillMaskWords) * refillStride + topk;
      const int warps = 1 << (shift - 5);
      unsigned mask = 0;
      for (int w = 0; w < warps; ++w) mask |= refillMask[((tid >> 1) * warps + w) * 2 + (tid & 1)];
      asc_stcg(out + kRefillMaskWords * rank + (tid & 1), int32_t(mask));
    }
    asc_threadfence();
  }
}

// Assemble a request-wide LRU without moving token lists between cores.
// A duplicate is eligible only when ordinary victims cannot cover all misses.
template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void commit_refills(Params params, LocalWords scratch,
                                                                         int request) {
  const auto geom = BlockGeom<Mode>::load(params);
  const int tid = threadIdx.x, teamSize = params[CoresPerRequest], rank = params[CoreRank];
  const int first = params[FirstRow], rows = int(params[RowLimit]) - first, state = params[StateIndex],
            capacity = params[Capacity];
  const int words = (capacity + 31) >> 5, stride = int(params[SummaryStride]);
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
  const int topk = int(params[TopK]);
  const bool hasSwaps = params[SwapHost] != 0;
  GlobalRows src = hasSwaps ? (GlobalRows)params[SwapHost] + first * topk : nullptr;
  GlobalRows dst = hasSwaps ? (GlobalRows)params[SwapDevice] + first * topk : nullptr;
  int total;
  int prefix = exclusive_scan(scratch + ScanTmp, (__popc(hits) << 16) | __popc(duplicates), tid, total);
  scratch[PeerHit + tid] = hits;
  scratch[PeerDup + tid] = duplicates;
  scratch[HitBase + tid] = prefix;
  // The one word covering our first victim already knows its exact interval.
  const int victimBegin = 32 * tid - int(unsigned(prefix) >> 16);
  const int wordSlots = min_int(32, capacity - 32 * tid);
  if (tid < words && victimBegin <= missOffset && missOffset < victimBegin + wordSlots - __popc(hits)) {
    scratch[ScanTmp] = tid;
  }
  asc_syncthreads();
  const int totalHits = int(unsigned(total) >> 16);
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
  const int hotPageCount = int(params[HotPageCount]);
  const unsigned hotBlocks = geom.div(unsigned(params[HotRows]));
  GlobalRows hotTable = (GlobalRows)params[HotTable] + request * params[HotStride];
  // A short request may have unbacked trailing Hot pages. Require
  // backing only for selected hits and the actual victim prefix.
  if (scratch[Summary + MissingPage]) {
    int bad = 0;
    for (int r = tid; r < capacity; r += kThreads) {
      unsigned mask = scratch[PeerHit + (r >> 5)];
      int evict = r - int(unsigned(scratch[HitBase + (r >> 5)]) >> 16) - count_prior_bits(mask, r);
      int slot = snapshot[r] & SlotMask;
      if (((mask >> (r & 31)) & 1U) || evict < totalMisses)
        bad |= unsigned(hot_page_block<Mode, false>(scratch, hotTable, hotPageCount, geom.div(unsigned(slot)))) >=
               hotBlocks;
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
  if (!rank && tid < rows && params[Counts]) {
    int validCount = 0;
    for (int p = 0; p < teamSize; ++p) {
      const int c = scratch[Peers + p * stride + tid];
      validCount += (c >> 16) + (c & 65535);
    }
    ((GlobalRows)params[Counts])[int64_t(first + tid) * int64_t(params[CountsStride])] = validCount;
  }
  if (params[Counts]) asc_syncthreads();
  const int segStart = (capacity * rank) / teamSize;
  const int segEnd = (capacity * (rank + 1)) / teamSize;
  // Limit reads to this shard's interval of the old LRU and the
  // words containing its victims. An exceptional reclaim may span both.
  if (!reclaims && localMisses) {
    const int lo = scratch[ScanTmp];
    for (int r = 32 * lo + tid; r < capacity; r += kThreads) {
      int w = r >> 5;
      unsigned mask = scratch[PeerHit + w];
      int index = r - int(unsigned(scratch[HitBase + w]) >> 16) - count_prior_bits(mask, r);
      if (index >= missOffset + localMisses) break;
      if (index >= missOffset && !(mask & (1U << (r & 31)))) victims[index] = snapshot[r] & SlotMask;
    }
  }
  const int from = reclaims ? 0 : segStart;
  const int until = reclaims ? capacity : segEnd;
  for (int r = from + tid; r < until; r += kThreads) {
    int w = r >> 5;
    unsigned flag = 1U << (r & 31);
    unsigned mask = scratch[PeerHit + w];
    int h = int(unsigned(scratch[HitBase + w]) >> 16) + count_prior_bits(mask, r);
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
    if (!reclaims || (r >= segStart && r < segEnd)) {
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
  emit_commit_outputs<Mode, false>(geom, params, scratch, request, tid, teamSize, rank, first, rows, shift, row,
                                   totalMisses, missOffset, prior, aboveCount, snapshot, victims, hotTable,
                                   hotPageCount, hostRows, cachedTokens, hasSwaps, src, dst);
}

// LargeHot (>16K..32K) commit: scans 2 bitmap words per thread, reads immutable L2-hot lruBackup,
// and resolves hit slots directly from tokenOwner[id] & SlotMask without a 64 KiB UB snapshot.
template <BlockMode Mode>
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void commit_refills_32k(Params params, LocalWords scratch,
                                                                             int request) {
  const auto geom = BlockGeom<Mode>::load(params);
  const int tid = threadIdx.x, teamSize = params[CoresPerRequest], rank = params[CoreRank];
  const int first = params[FirstRow], rows = int(params[RowLimit]) - first, state = params[StateIndex],
            capacity = params[Capacity];
  const int words = (capacity + 31) >> 5, stride = int(params[SummaryStride]);
  const int shift = rows == 1 ? 9 : rows == 2 ? 8 : rows <= 4 ? 7 : 6;
  const int row = tid >> shift;
  const int localMisses = scratch[Summary + Misses];
  const int w0 = 2 * tid, w1 = w0 + 1;
  int totalMisses = 0, missOffset = 0, hostReferences = 0;
  int prior = 0, aboveCount = 0, invalid = 0, anyRepeated = 0;
  unsigned h0 = 0, h1 = 0, d0 = 0, d1 = 0;
  for (int p = 0; p < teamSize; ++p) {
    auto s = scratch + Peers32k + p * stride;
    if (p < rank) {
      missOffset += s[Misses];
      prior += s[row];
    }
    aboveCount += s[row] >> 16;
    totalMisses += s[Misses];
    invalid |= s[InvalidSlot];
    anyRepeated |= s[RepeatedSlot];
    hostReferences += s[References];
    if (w0 < words) h0 |= unsigned(s[SummaryWords + w0]);
    if (w1 < words) h1 |= unsigned(s[SummaryWords + w1]);
  }
  if (anyRepeated) {
    for (int p = 0; p < teamSize; ++p) {
      auto s = scratch + Peers32k + p * stride;
      if (w0 < words) d0 |= unsigned(s[SummaryWords + words + w0]);
      if (w1 < words) d1 |= unsigned(s[SummaryWords + words + w1]);
    }
  }
  if (!rank && tid < rows * 8 && params[Errors]) {
    ((GlobalRows)params[Errors])[first * 8 + tid] = 0;
  }
  if (invalid) {
    if (params[RefillPlan]) __trap();
    if (!rank && !tid && params[Errors]) ((GlobalRows)params[Errors])[first * 8] = -1;
    if (!tid) params[StateIndex] = uint64_t(-2);
    return;
  }
  auto victims = (LocalU16)(scratch + Victims32k);
  auto staleMask = (LocalU32)(scratch + int(params[StaleMaskOff]));
  const uint64_t lruBackupStride = (((uint64_t(capacity) + 15ULL) / 16ULL) * 8ULL);
  auto lruBackup = (__gm__ int16_t*)((GlobalRows)params[LruBackup] + uint64_t(request) * lruBackupStride);
  GlobalRows hostRows = (GlobalRows)params[HostRowTags] + state * capacity;
  GlobalRows cachedTokens = (GlobalRows)params[CachedTokens] + state * capacity;
  auto order = (__gm__ int16_t*)params[Lru] + state * capacity;
  const int topk = int(params[TopK]);
  const bool hasSwaps = params[SwapHost] != 0;
  GlobalRows src = hasSwaps ? (GlobalRows)params[SwapHost] + first * topk : nullptr;
  GlobalRows dst = hasSwaps ? (GlobalRows)params[SwapDevice] + first * topk : nullptr;

  const int c0 = (__popc(h0) << 16) | __popc(d0);
  const int c1 = (__popc(h1) << 16) | __popc(d1);
  int total;
  const int prefix0 = exclusive_scan(scratch + ScanTmp, c0 + c1, tid, total);
  const int prefix1 = prefix0 + c0;
  if (w0 < words) {
    scratch[PeerHit32k + w0] = h0;
    scratch[PeerDup32k + w0] = d0;
    scratch[HitBase32k + w0] = prefix0;
    const int vb0 = 32 * w0 - int(unsigned(prefix0) >> 16);
    const int ws0 = min_int(32, capacity - 32 * w0);
    if (vb0 <= missOffset && missOffset < vb0 + ws0 - __popc(h0)) scratch[ScanTmp] = w0;
  }
  if (w1 < words) {
    scratch[PeerHit32k + w1] = h1;
    scratch[PeerDup32k + w1] = d1;
    scratch[HitBase32k + w1] = prefix1;
    const int vb1 = 32 * w1 - int(unsigned(prefix1) >> 16);
    const int ws1 = min_int(32, capacity - 32 * w1);
    if (vb1 <= missOffset && missOffset < vb1 + ws1 - __popc(h1)) scratch[ScanTmp] = w1;
  }
  asc_syncthreads();

  const int totalHits = int(unsigned(total) >> 16);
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
  const int hotPageCount = int(params[HotPageCount]);
  const unsigned hotBlocks = geom.div(unsigned(params[HotRows]));
  GlobalRows hotTable = (GlobalRows)params[HotTable] + request * params[HotStride];
  if (scratch[Summary + MissingPage]) {
    int bad = 0;
    for (int r = tid; r < capacity; r += kThreads) {
      unsigned mask = scratch[PeerHit32k + (r >> 5)];
      int evict = r - int(unsigned(scratch[HitBase32k + (r >> 5)]) >> 16) - count_prior_bits(mask, r);
      if (((mask >> (r & 31)) & 1U) || evict < totalMisses) {
        int slot = int(asc_ldcg(lruBackup + r));
        bad |= unsigned(hot_page_block<Mode, true>(scratch, hotTable, hotPageCount, geom.div(unsigned(slot)))) >=
               hotBlocks;
      }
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
  if (!rank && tid < rows && params[Counts]) {
    int validCount = 0;
    for (int p = 0; p < teamSize; ++p) {
      const int c = scratch[Peers32k + p * stride + tid];
      validCount += (c >> 16) + (c & 65535);
    }
    ((GlobalRows)params[Counts])[int64_t(first + tid) * int64_t(params[CountsStride])] = validCount;
  }
  if (params[Counts]) asc_syncthreads();
  const int segStart = (capacity * rank) / teamSize;
  const int segEnd = (capacity * (rank + 1)) / teamSize;
  if (!reclaims && localMisses) {
    const int lo = scratch[ScanTmp];
    for (int r = 32 * lo + tid; r < capacity; r += kThreads) {
      int w = r >> 5;
      unsigned mask = scratch[PeerHit32k + w];
      int index = r - int(unsigned(scratch[HitBase32k + w]) >> 16) - count_prior_bits(mask, r);
      if (index >= missOffset + localMisses) break;
      if (index >= missOffset && !(mask & (1U << (r & 31)))) {
        victims[index - missOffset] = uint16_t(asc_ldcg(lruBackup + r));
      }
    }
  }
  const int from = reclaims ? 0 : segStart;
  const int until = reclaims ? capacity : segEnd;
  for (int r = from + tid; r < until; r += kThreads) {
    int w = r >> 5;
    unsigned flag = 1U << (r & 31);
    unsigned mask = scratch[PeerHit32k + w];
    int h = int(unsigned(scratch[HitBase32k + w]) >> 16) + count_prior_bits(mask, r);
    int reclaimed = 0;
    bool recycle = false;
    if (reclaims) {
      unsigned duplicateMask = scratch[PeerDup32k + w];
      int priorDuplicates = (scratch[HitBase32k + w] & 65535) + count_prior_bits(duplicateMask, r);
      recycle = (duplicateMask & flag) && priorDuplicates < reclaims;
      reclaimed = min_int(priorDuplicates, reclaims);
    }
    int slot = int(asc_ldcg(lruBackup + r));
    bool victim = !(mask & flag) || recycle;
    int index = recycle ? unmatched + reclaimed : r - h;
    if (reclaims && victim && index >= missOffset && index < missOffset + localMisses) {
      victims[index - missOffset] = uint16_t(slot);
    }
    if (!reclaims || (r >= segStart && r < segEnd)) {
      int out = available + h - reclaimed;
      if (victim) {
        out = index < totalMisses ? available - totalMisses + index : index - totalMisses;
        if (index >= totalMisses && (staleMask[w] & flag)) {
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
  emit_commit_outputs<Mode, true>(geom, params, scratch, request, tid, teamSize, rank, first, rows, shift, row,
                                  totalMisses, missOffset, prior, aboveCount, nullptr, victims, hotTable, hotPageCount,
                                  hostRows, cachedTokens, hasSwaps, src, dst);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void report_request_error(Params params) {
  if (params[RefillPlan]) __trap();
  if (params[CoreRank] == 0 && params[Errors]) {
    const int first = int(params[FirstRow]);
    const int end = int(params[RowLimit]);
    const int count = (end - first) * 8;
    for (int i = threadIdx.x; i < count; i += kThreads) {
      ((GlobalRows)params[Errors])[first * 8 + i] = i == 0 ? -1 : 0;
    }
  }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void clear_inactive(Params params, int request) {
  const int rank = params[CoreRank], teamSize = params[CoresPerRequest];
  const int rows = params[Rows];
  const int stateFlag = int(params[StateIndex]);
  int from = params[ValidRows] ? min_int(rows, int(*((GlobalRows)params[ValidRows]))) : rows;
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
  if (params[RefillPlan]) asc_threadfence();
}

// Merge matching words from two or four cores. The attention kernel reads
// the first two words and expects the remaining tail to be zero.
__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void publish_refill_bitmap(Params params, int block, int blocks) {
  const int tid = threadIdx.x;
  const int teamSize = params[CoresPerRequest];
  const int topk = int(params[TopK]);
  const int refillStride = topk + kRefillTailWords;
  for (int row = block; row < int(params[Rows]); row += blocks) {
    GlobalRows out = (GlobalRows)params[RefillPlan] + row * refillStride + topk;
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
  if ((columns & 7) == 0 && (reinterpret_cast<uintptr_t>(table) & 31ULL) == 0) {
    AscendC::DataCopy(dst, src, columns);
  } else {
    AscendC::DataCopyExtParams params{1, uint32_t(columns * sizeof(int32_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, params, pad);
  }
}

__aicore__ inline void stage_i16(AscendC::LocalTensor<int16_t> dst, __gm__ int16_t* table, int count) {
  AscendC::GlobalTensor<int16_t> src;
  src.SetGlobalBuffer(table);
  if ((count & 15) == 0 && (reinterpret_cast<uintptr_t>(table) & 31ULL) == 0) {
    AscendC::DataCopy(dst, src, count);
  } else {
    AscendC::DataCopyExtParams params{1, uint32_t(count * sizeof(int16_t)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int16_t> pad{false, 0, 0, 0};
    AscendC::DataCopyPad(dst, src, params, pad);
  }
}

template <BlockMode Mode, bool LargeHot>
__aicore__ inline void run(AscendC::TPipe& pipe, Params params, AscendC::LocalTensor<float> storage, int block) {
  auto scratch = (LocalWords)storage.GetPhyAddr();
  const int teamSize = params[CoresPerRequest], rank = block % teamSize, request = block / teamSize;
  params[CoreRank] = rank;
  auto mem = storage.ReinterpretCast<int32_t>();
  // Unassigned teams join the barrier without reading request data.
  const bool active = request < int(params[Requests]);
  bool tooManyRows = false;
  if (active) {
    fence<AscendC::HardEvent::V_MTE2>(pipe);
    if (params[ValidRows]) stage_pages(mem[ScanTmp], (GlobalRows)params[ValidRows], 1);
    stage_pages(mem[ScanTmp + 8], (GlobalRows)params[Starts] + request, 2);
    stage_pages(mem[ScanTmp + 16], (GlobalRows)params[RequestStates] + request, 1);
    fence<AscendC::HardEvent::MTE2_S>(pipe);
    const int totalRows = int(params[Rows]);
    const int rawValid = params[ValidRows] ? scratch[ScanTmp] : totalRows;
    const int validRows = rawValid < totalRows ? rawValid : totalRows;
    const int first = scratch[ScanTmp + 8];
    const int rawEnd = scratch[ScanTmp + 9];
    const int end = validRows < rawEnd ? validRows : rawEnd;
    const int state = scratch[ScanTmp + 16];
    constexpr int maxRows = MergeScratch / kMaxTopK;
    const bool activeReq = first >= 0 && first < end && unsigned(state) < params[NumStates];
    tooManyRows = activeReq && end - first > maxRows;
    params[ActiveRows] = validRows;
    params[FirstRow] = first;
    params[RowLimit] = end;
    params[StateIndex] = activeReq ? (tooManyRows ? uint64_t(-2) : uint64_t(state)) : uint64_t(-1);
  }
  fence<AscendC::HardEvent::S_V>(pipe);
  if (tooManyRows) {
    asc_vf_call<report_request_error>(dim3(kThreads), params);
  }
  const bool valid = active && int(params[StateIndex]) >= 0;
  bool requestOk = false;
  const int words = int(params[SummaryStride]);
  int rows = 0;
  int span = 0;
  AscendC::GlobalTensor<int32_t> exchange;
  if (valid) {
    // Disjoint request summaries let the next round start while peers
    // finish reading this round. Only the local UB is reused.
    exchange.SetGlobalBuffer((GlobalRows)params[Exchange] + uint64_t(request) * uint64_t(teamSize) * uint64_t(words));
    const int first = int(params[FirstRow]);
    const int topk = int(params[TopK]);
    rows = int(params[RowLimit]) - first;
    GlobalRows qPtr = (GlobalRows)params[LogicalIndices] + first * params[LogicalStride];
    if (topk == kMaxTopK && params[LogicalStride] == kMaxTopK && (reinterpret_cast<uintptr_t>(qPtr) & 31ULL) == 0) {
      AscendC::GlobalTensor<int32_t> q;
      q.SetGlobalBuffer(qPtr);
      AscendC::DataCopy(mem, q, rows * kMaxTopK);
    } else {
      for (int r = 0; r < rows; ++r) stage_pages(mem[r * kMaxTopK], qPtr + r * params[LogicalStride], topk);
    }
    stage_pages(mem[RowValid], (GlobalRows)params[RequestIds] + first, rows);
    const int pages = (rows == 1 || rows > 4) ? MergeScratch : MergedPairs;
    const bool retainHost = rows <= MaxRowsWithHostPages && params[SourceCols] <= MaxRetainedPages;
    const bool retainBoth = rows <= MaxRowsWithHostPages && params[SourceCols] <= 2048 && params[ResidentCols] <= 2048;
    fence<AscendC::HardEvent::MTE2_S>(pipe);
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    auto evTables = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
    if (retainHost)
      stage_pages(mem[RetainedPages], (GlobalRows)params[HostTable] + request * params[SourceStride], params[SourceCols]);
    if (retainBoth && params[ResidentCols] > 0)
      stage_pages(mem[RetainedPages + 2048],
                  (GlobalRows)params[ResidentTable] + params[StateIndex] * params[ResidentStride], params[ResidentCols]);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evTables);
    __gm__ int16_t* lruPtr = (__gm__ int16_t*)params[Lru] + params[StateIndex] * params[Capacity];
    const bool prefetchLru = !LargeHot && rows <= MaxRowsWithEarlyLru && int(params[Capacity]) <= PrefetchSlots;
    if (prefetchLru) stage_i16(mem[EarlySnapshot].ReinterpretCast<int16_t>(), lruPtr, int(params[Capacity]));
    // Clear masked rows (RequestIds[first + r] != request) before merge_two_segment_rows
    // so stale/out-of-range tokens in masked rows never fail-close or trap active sibling rows.
    bool anyMaskedRow = false;
    bool anyScalarPad = false;
    const int padAlign = (topk + 7) & ~7;
    for (int r = 0; r < rows; ++r) {
      const int rowOff = r * kMaxTopK;
      if (scratch[RowValid + r] != request) {
        AscendC::Duplicate(mem[rowOff], int32_t{-1}, kMaxTopK);
        anyMaskedRow = true;
      } else if (topk < kMaxTopK) {
        for (int c = topk; c < padAlign; ++c) scratch[rowOff + c] = -1;
        if (topk < padAlign) anyScalarPad = true;
        if (padAlign < kMaxTopK) AscendC::Duplicate(mem[rowOff + padAlign], int32_t{-1}, kMaxTopK - padAlign);
      }
    }
    if (anyScalarPad) fence<AscendC::HardEvent::S_V>(pipe);
    if (anyMaskedRow) fence<AscendC::HardEvent::V_S>(pipe);
    if (anyMaskedRow || topk < kMaxTopK) AscendC::PipeBarrier<PIPE_V>();
    const bool tokensOk = merge_two_segment_rows(pipe, params, storage, scratch, rows, topk);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evTables);
    pipe.ReleaseEventID<AscendC::HardEvent::MTE2_V>(evTables);
    if (!tokensOk) {
      params[StateIndex] = uint64_t(-2);
      fence<AscendC::HardEvent::S_V>(pipe);
      asc_vf_call<report_request_error>(dim3(kThreads), params);
    } else {
      if (!retainBoth) {
        fence<AscendC::HardEvent::V_MTE2>(pipe);
        if (!retainHost && params[SourceCols] <= 8192)
          stage_pages(mem[pages], (GlobalRows)params[HostTable] + request * params[SourceStride], params[SourceCols]);
        if (params[ResidentCols] > 0 && params[ResidentCols] <= 8192)
          stage_pages(mem[pages + 8192], (GlobalRows)params[ResidentTable] + params[StateIndex] * params[ResidentStride],
                      params[ResidentCols]);
        fence<AscendC::HardEvent::MTE2_V>(pipe);
      }
      asc_vf_call<map_selected_rows<Mode>>(dim3(kThreads), params, scratch, request);
      fence<AscendC::HardEvent::V_S>(pipe);
      requestOk = int(params[StateIndex]) >= 0;
    }
    if (requestOk) {
      if (rows > 1 && params[UseSortedMerge]) merge_sorted_rows(storage, scratch, rows);
      const int cap = int(params[Capacity]);
      span = int(params[TokenLimit]) - int(params[FirstToken]);
      if constexpr (LargeHot) {
        fence<AscendC::HardEvent::S_V>(pipe);
        asc_vf_call<match_and_plan_32k<Mode>>(dim3(kThreads), params, scratch, request);
        fence<AscendC::HardEvent::V_S>(pipe);
        const int summaryOff = int(params[SummaryOutOff]);
        fence<AscendC::HardEvent::V_MTE3>(pipe);
        AscendC::DataCopy(exchange[rank * words], mem[summaryOff], words);
        fence<AscendC::HardEvent::MTE3_S>(pipe);
      } else {
        const bool fastMte2Plan = params[UseSortedMerge] && prefetchLru && retainHost && cap <= 8192 &&
                                  span <= 131072 && int(params[CandidateCount]) <= 4096;
        if (fastMte2Plan) {
          params[TokenOwnerOff] = FastTokenOwnerOff;
          fence<AscendC::HardEvent::S_V>(pipe);
          GlobalRows ctPtr = (GlobalRows)params[CachedTokens] + params[StateIndex] * cap;
          GlobalRows hrPtr = (GlobalRows)params[HostRowTags] + params[StateIndex] * cap;
          const bool overlapHr = int(params[CandidateCount]) <= 3584;
          if (overlapHr) stage_pages(mem[UbHostRowsOff], hrPtr, cap);
          asc_vf_call<index_sorted_fast>(dim3(kThreads), params, scratch);
          fence<AscendC::HardEvent::V_MTE2>(pipe);
          stage_pages(mem[UbCachedTokensOff], ctPtr, cap);
          if (!overlapHr) stage_pages(mem[UbHostRowsOff], hrPtr, cap);
          fence<AscendC::HardEvent::MTE2_V>(pipe);
          asc_vf_call<plan_evictions_ub<Mode>>(dim3(kThreads), params, scratch, request);
        } else {
          params[TokenOwnerOff] = MergeScratch;
          fence<AscendC::HardEvent::S_V>(pipe);
          asc_vf_call<match_cached_tokens<Mode>>(dim3(kThreads), params, scratch, request);
          if (!prefetchLru) {
            fence<AscendC::HardEvent::V_MTE2>(pipe);
            stage_i16(mem[Snapshot].ReinterpretCast<int16_t>(), lruPtr, cap);
          }
          fence<AscendC::HardEvent::MTE2_V>(pipe);
          fence<AscendC::HardEvent::V_S>(pipe);
          if (span <= CompactTokenLimit && params[UniqueCount] <= MaxCachedTokens && rows > MaxRowsWithHostPages &&
              params[SourceCols] <= MaxRetainedPages)
            stage_pages(mem[CachedHostPages], (GlobalRows)params[HostTable] + request * params[SourceStride],
                        params[SourceCols]);
          asc_vf_call<plan_evictions<Mode>>(dim3(kThreads), params, scratch, request);
        }
        fence<AscendC::HardEvent::V_MTE3>(pipe);
        AscendC::DataCopy(exchange[rank * words], mem[Summary], words);
        fence<AscendC::HardEvent::MTE3_S>(pipe);
      }
    }
  }
  // Even padded or failed requests must reach the same grid-wide rendezvous.
  AscendC::SyncAll<true>();
  if (valid && requestOk) {
    if constexpr (LargeHot) {
      fence<AscendC::HardEvent::V_MTE2>(pipe);
      if (span <= CompactTokenLimit && params[UniqueCount] <= MaxCachedTokens && rows > MaxRowsWithHostPages &&
          params[SourceCols] <= MaxRetainedPages)
        stage_pages(mem[CachedHostPages], (GlobalRows)params[HostTable] + request * params[SourceStride],
                    params[SourceCols]);
      AscendC::DataCopy(mem[Peers32k], exchange, words * teamSize);
      fence<AscendC::HardEvent::MTE2_V>(pipe);
      asc_vf_call<commit_refills_32k<Mode>>(dim3(kThreads), params, scratch, request);
    } else {
      AscendC::DataCopy(mem[Peers], exchange, words * teamSize);
      fence<AscendC::HardEvent::MTE2_V>(pipe);
      asc_vf_call<commit_refills<Mode>>(dim3(kThreads), params, scratch, request);
    }
  }
  fence<AscendC::HardEvent::V_S>(pipe);
  if (active && (int(params[StateIndex]) < 0 || int(params[ActiveRows]) < int(params[Rows]))) {
    asc_vf_call<clear_inactive>(dim3(kThreads), params, request);
    fence<AscendC::HardEvent::V_S>(pipe);
  }
}
}  // namespace plan_team
