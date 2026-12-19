// SPDX-License-Identifier: Apache-2.0
#pragma once

// One token interval per AIV. Peer summaries are the only inter-AIV
// intermediate: no [rows, K] route or [requests, capacity] state copy in GM.
namespace ordered_team {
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
  UniqueCount
};
static_assert(UniqueCount < kDescriptorWords);
// UB offsets are in 32-bit words relative to storage, after Params.
// [0, MergeScratch)       input selections, then column routes
// [MergeScratch, AboveCutoff)  page tables and merge lists, then rank index,
//                  classification, LRU snapshot, peer masks and victims
// [AboveCutoff, ...)    score masks, packed prefixes, exchange and scan scratch
constexpr int MaxHotSlots = 16384;
constexpr int MaxWords = MaxHotSlots / 32;
constexpr int MergeCapacity = 8704;
constexpr int MergeScratch = MaxHotSlots, MergedPairs = MergeScratch + 2 * MergeCapacity;
constexpr int Snapshot = 2 * MaxHotSlots;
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
static_assert(CachedHostPages + 4096 == UniqueTokens);
static_assert((ScanTmp + 128 + 2 * kDescriptorWords) * 4 <= 216 * 1024);
static_assert(PeerScratchEnd + 512 <= AboveCutoff && PageCache + 16384 <= AboveCutoff);
static_assert(MergedPairs + 8192 <= SlotMatches && Snapshot + MaxHotSlots / 2 <= SlotMatches);
static_assert(MissBase + MaxWords <= HitBase);

__simt_callee__ inline int exclusive_scan(LocalWords scratch, int value, int tid, int& total) {
  int lane = tid & 31, warp = tid >> 5;
  int n = value;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    int v = asc_shfl_up(n, delta, 32);
    if (lane >= delta) n += v;
  }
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

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void open_request(Params params, LocalWords scratch, int request) {
  int tid = threadIdx.x;
  if (tid) return;
  const int valid = min_int(int(params[Rows]), *((GlobalRows)params[ValidRows]));
  params[ActiveRows] = valid;
  int first = ((GlobalRows)params[Starts])[request], end = min_int(valid, ((GlobalRows)params[Starts])[request + 1]);
  int state = ((GlobalRows)params[RequestStates])[request];
  params[FirstRow] = first;
  params[RowLimit] = end;
  params[StateIndex] = first >= 0 && first < end && end - first <= min_int(8, int(params[Capacity]) / kTopK) &&
                               unsigned(state) < params[NumStates]
                           ? uint64_t(state)
                           : uint64_t(-1);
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
  const int row = tid / 64;
  const bool writes = params[HasWrites];
  const int base = writes ? ((GlobalRows)params[Lengths])[request] - rows : 0;
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  GlobalRows resident = (GlobalRows)params[ResidentTable] + state * params[ResidentStride];
  if (tid < rows) {
    int r = first + tid;
    scratch[RowValid + tid] = ((GlobalRows)params[RequestIds])[r] == request;
    int64_t p =
        !writes ? -1 : (params[Slots64] ? ((GlobalI64)params[WriteSlots])[r] : ((GlobalRows)params[WriteSlots])[r]);
    scratch[Written + tid] = p >= 128 && p < 0x7fffffff ? int(p) : -1;
  }
  if (row < rows && !(warp & 1)) {
    int n = lower_bound(scratch + row * kTopK, 1 << 20, lane);
    if (!lane) scratch[ValidColumns + row] = n;
  }
  if (tid < int(params[Capacity]) / 128) {
    int page = ((GlobalRows)params[HotTable])[request * params[HotStride] + tid];
    scratch[HotPages + tid] = page;
  }
  const int pages = (rows == 1 || rows > 4) ? MergeScratch : MergedPairs;

  asc_syncthreads();
  int lower = 1 << 20, upper = 0;
  for (int i = 0; i < rows; ++i) {
    int n = scratch[ValidColumns + i];
    if (n > 0) {
      lower = min_int(lower, scratch[i * kTopK] & (kCutoffBit - 1));
      int end = (scratch[i * kTopK + n - 1] & (kCutoffBit - 1)) + 1;
      upper = upper > end ? upper : end;
    }
  }
  lower = lower < upper ? (lower & ~255) : 0;
  int chunk = ((upper - lower + teamSize * 256 - 1) / (teamSize * 256)) * 256;
  int low = min_int(upper, lower + rank * chunk), high = min_int(upper, low + chunk);
  if (row < rows) {
    int col = lower_bound(scratch + row * kTopK, (warp & 1) ? high : low, lane);
    if (!lane) scratch[((warp & 1) ? EndCol : BeginCol) + row] = col;
  } else if (!(tid & 63)) {
    scratch[BeginCol + row] = scratch[EndCol + row] = scratch[ValidColumns + row] = 0;
  }
  asc_syncthreads();
  int count = 0, padded = 0, offset = 0, nonemptyRows = 0;
  for (int r = 0; r < rows; ++r) {
    int len = scratch[EndCol + r] - scratch[BeginCol + r];
    if (row == r) offset = padded;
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
  if (!(tid & 63)) scratch[RowOffset + row] = offset;
  const int begin = scratch[BeginCol + row], end = scratch[EndCol + row];
  const int stop = rank == teamSize - 1 && row < rows ? kTopK : end;
  // Nonnegative routes go straight to SFA. -1 denotes a hole.
  // Host routes start at -2-token and become -2-encodedUID after indexing.
  int hostReferences = 0;
  const int nHost = params[HostRows], nHot = params[HotRows], srcCols = params[SourceCols],
            devCols = params[ResidentCols];
  scratch[AboveCutoff + tid] = scratch[CutoffTies + tid] = 0;
  asc_syncthreads();
  for (int c = (begin & ~31) + (tid & 63); c - lane < stop; c += 64) {
    const int pos = row * kTopK + c;
    const bool live = c >= begin && c < end && scratch[RowValid + row];
    int raw = live ? scratch[pos] : -1;
    int token = raw < 0 ? -1 : raw & (kCutoffBit - 1);
    int physical = physical_row(scratch + pages + 8192, resident, devCols, token, 8192);
    bool current = writes && token >= base && token >= 0;
    if (current) {
      int delta = token - base;
      physical = delta <= row ? scratch[Written + delta] : -1;
    }
    int host = physical_row(scratch + pages, source, srcCols, token, 8192);
    bool needsHost = !current && physical < 0 && unsigned(host) < unsigned(nHost);
    bool present = needsHost || unsigned(physical) < unsigned(nHot);
    unsigned strong = asc_ballot(present && raw < kCutoffBit), tie = asc_ballot(present && raw >= kCutoffBit);
    if (!lane) {
      scratch[AboveCutoff + (pos >> 5)] = strong;
      scratch[CutoffTies + (pos >> 5)] = tie;
    }
    if (c >= begin && c < stop) scratch[pos] = needsHost ? -2 - token : (present ? physical : -1);
    hostReferences += int(needsHost);
    if (useSortedMerge && c >= begin && c < end) {
      int dst = (rows == 1 || rows > 4 ? MergedPairs : MergeScratch) + 2 * (offset + c - begin);
      scratch[dst] = raw >= 0 ? kDescendingKeyBase - token : 0;
      scratch[dst + 1] = needsHost ? pos : -1;
    }
  }
  asc_syncthreads();
  int total = 0;
  int packed = (__popc(unsigned(scratch[AboveCutoff + tid])) << 16) + __popc(unsigned(scratch[CutoffTies + tid]));
  scratch[Prefix + tid] = exclusive_scan(scratch + ScanTmp, packed, tid, total);
  asc_syncthreads();
  if (tid < 8)
    scratch[Summary + tid] = (tid == 7 ? total : scratch[Prefix + (tid + 1) * 64]) - scratch[Prefix + tid * 64];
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

// Map Host positions to their union ID while marking exactly one producer
// per token. Unmapped, current and Resident positions retain their route.
__simt_callee__ inline int index_sorted_tokens(Params params, LocalWords scratch, int tid) {
  const int low = params[FirstToken], size = params[CandidateCount];
  auto bits = (LocalU32)(scratch + MergeScratch);
  bool compact = int(params[TokenLimit]) - low <= (1 << 18);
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
  int count = tid * 32 < size ? __popc(unsigned(scratch[HeadMask + tid])) : 0;
  int prefix = exclusive_scan(scratch + ScanTmp, count, tid, total);
  if (tid * 32 < size) scratch[HeadRank + tid] = prefix;
  asc_syncthreads();
  for (int i = tid; i < size; i += kThreads) {
    int pos = q[2 * i + 1];
    if (pos < 0) continue;
    unsigned mask = scratch[HeadMask + (i >> 5)];
    bool head = (mask >> (i & 31)) & 1;
    int id = scratch[HeadRank + (i >> 5)] + count_prior_bits(mask, i) + head - 1;
    if (head) {
      int key = kDescendingKeyBase - q[2 * i] - low;
      asc_atomic_or(bits + (key >> 5), 1U << (key & 31));
      if (compact && total <= MaxCachedTokens) scratch[UniqueTokens + id] = key + low;
      // The large index holds one base per 256-token group. A group
      // covers at most two pages and any live writes form a suffix.
      if (!i || q[2 * i - 1] < 0 || ((kDescendingKeyBase - q[2 * i - 2] - low) >> group) != (key >> group)) {
        base[key >> group] = uint16_t(id);
      }
    }
    scratch[pos] = -2 - (id | (head ? SlotFlag : 0));
  }
  asc_syncthreads();
  return total;
}

// Large or skewed intervals may exceed one hardware packet. A 512K-bit
// bank and exact word ranks cover half of the full 1M token space.
__simt_callee__ inline int index_token_bitmap(Params params, LocalWords scratch, int tid) {
  auto bits = (LocalU32)(scratch + MergeScratch);
  auto base =
      (LocalU16)(scratch + MergeScratch + (params[TokenLimit] - params[FirstToken] <= (1 << 18) ? 8192 : MaxHotSlots));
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
  for (int col = scratch[BeginCol + row] + (tid & 63); col < scratch[EndCol + row]; col += 64) {
    int pos = row * kTopK + col;
    if (scratch[pos] >= -1) continue;
    int token = -2 - scratch[pos];
    int key = (token & ((1 << 21) - 1)) - low;
    int id = base[key >> 5] + count_prior_bits(bits[key >> 5], key);
    scratch[pos] = -2 - (id | (token >= (1 << 21) ? SlotFlag : 0));
  }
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
  bool compact = high - low <= (1 << 18);
  auto base = (LocalU16)(scratch + MergeScratch + (compact ? 8192 : MaxHotSlots));
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  GlobalRows cachedTokens = (GlobalRows)params[CachedTokens] + state * capacity,
             hostRows = (GlobalRows)params[HostRowTags] + state * capacity;
  // A reused Host page may have changed even with an identical logical ID.
  LocalWords cached = scratch + (compact ? Snapshot : MergedPairs);
  const int cacheLimit = compact ? 8192 : (useSortedMerge ? 8192 : 0);
  if (cacheLimit && params[SourceCols] <= cacheLimit) {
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

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void plan_evictions(Params params, LocalWords scratch) {
  int tid = threadIdx.x, uniqueTokens = params[UniqueCount], capacity = params[Capacity];
  auto flags = (__ubuf__ int16_t*)(scratch + SlotMatches);
  auto snapshot = (LocalU16)(scratch + Snapshot);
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
  int count;
  int prefix = exclusive_scan(scratch + ScanTmp, tid * 32 < uniqueTokens ? __popc(miss[tid]) : 0, tid, count);
  scratch[MissBase + tid] = prefix;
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
  int prior = 0, aboveCount = 0, invalid = 0;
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
    hostReferences += s[References];
    if (tid < words) {
      hits |= unsigned(s[SummaryWords + tid]);
      duplicates |= unsigned(s[SummaryWords + words + tid]);
    }
  }
  // Fail closed for an invalid LRU slot. All peers have joined by
  // this point and the previous Hot state has not yet been modified.
  if (invalid) {
    if (!tid) params[StateIndex] = uint64_t(-1);
    return;
  }
  auto snapshot = (LocalU16)(scratch + Snapshot), victims = (LocalU16)(scratch + Victims);
  GlobalRows hostRows = (GlobalRows)params[HostRowTags] + state * capacity;
  GlobalRows cachedTokens = (GlobalRows)params[CachedTokens] + state * capacity;
  auto order = (__gm__ int16_t*)params[Lru] + state * capacity;
  GlobalRows src = (GlobalRows)params[SwapHost] + first * kTopK;
  GlobalRows dst = (GlobalRows)params[SwapDevice] + first * kTopK;
  int total;
  int prefix = exclusive_scan(scratch + ScanTmp, (__popc(hits) << 16) | __popc(duplicates), tid, total);
  scratch[PeerHit + tid] = hits;
  scratch[PeerDup + tid] = duplicates;
  scratch[HitBase + tid] = prefix;
  asc_syncthreads();
  const int unmatched = capacity - (total >> 16);
  const int reclaims = totalMisses > unmatched ? totalMisses - unmatched : 0;
  const int available = unmatched + reclaims;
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
      if (!tid) params[StateIndex] = uint64_t(-1);
      return;
    }
  }
  const int segment = capacity / teamSize;
  // Limit reads to this shard's interval of the old LRU and the
  // words containing its victims. An exceptional reclaim may span both.
  if (!reclaims && localMisses) {
    int lo = 0, hi = words;
    while (lo + 1 < hi) {
      int w = (lo + hi) >> 1;
      if (32 * w - (scratch[HitBase + w] >> 16) <= missOffset)
        lo = w;
      else
        hi = w;
    }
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
  if (!rank && !tid) {
    auto stats = (GlobalI64)params[Stats];
    asc_atomic_add(stats, int64_t(hostReferences) - totalMisses);
    asc_atomic_add(stats + 1, int64_t(totalMisses));
  }
  if (rank == 0 && tid < rows) {
    int left = totalMisses - tid * kTopK;
    int n = left > 0 ? min_int(kTopK, left) : 0;
    ((GlobalRows)params[SwapCounts])[first + tid] = n;
  }
  for (int i = totalMisses + rank * kThreads + tid; i < rows * kTopK; i += teamSize * kThreads) {
    asc_stcg(src + i, int32_t{-1});
    asc_stcg(dst + i, int32_t{-1});
  }
  asc_syncthreads();
  int uniqueTokens = params[UniqueCount];
  bool useCachedTokens =
      params[UseSortedMerge] && params[TokenLimit] - params[FirstToken] <= (1 << 18) && uniqueTokens <= MaxCachedTokens;
  auto tokenOwner = scratch + MergeScratch;
  GlobalRows source = (GlobalRows)params[HostTable] + request * params[SourceStride];
  const int columns = params[SourceCols];
  if (useCachedTokens) {
    for (int i = tid; i < uniqueTokens; i += kThreads) {
      int a = tokenOwner[i];
      int j = missOffset - 1 - a;
      int slot = a < 0 ? victims[j] : snapshot[a] & SlotMask;
      int value = local_physical_row(scratch + HotPages, slot, 0);
      tokenOwner[i] = value;
      if (a < 0) {
        int token = scratch[UniqueTokens + i];
        int host = physical_row(scratch + CachedHostPages, source, columns, token, 4096);
        asc_stcg(cachedTokens + slot, token);
        asc_stcg(hostRows + slot, host);
        asc_stcg(src + j, host);
        asc_stcg(dst + j, value);
      }
    }
    asc_syncthreads();
  }
  if (row >= rows) return;
  int begin = scratch[BeginCol + row], end = rank == teamSize - 1 ? kTopK : scratch[EndCol + row];
  GlobalRows logical = (GlobalRows)params[OrderedIndices] + (first + row) * params[LogicalStride];
  GlobalRows physical = (GlobalRows)params[PhysicalIndices] + (first + row) * kTopK;
  GlobalRows attention = (GlobalRows)params[AttentionIndices] + (first + row) * params[AttentionStride];
  int blockStride = params[AttentionBlockStride];
  int bias = prior - scratch[Prefix + row * 64];
  for (int col = begin + (tid & ((1 << shift) - 1)); col < end; col += 1 << shift) {
    int i = row * kTopK + col;
    int value = scratch[i];
    if (useCachedTokens && value < -1) {
      value = tokenOwner[(-2 - value) & SlotMask];
    } else if (value < -1) {
      int taggedId = -2 - value;
      int assignment = tokenOwner[taggedId & SlotMask];
      int j = missOffset - 1 - assignment;
      int slot = assignment < 0 ? victims[j] : snapshot[assignment] & SlotMask;
      value = local_physical_row(scratch + HotPages, slot, 0);
      if (assignment < 0 && (taggedId & SlotFlag)) {
        int token = logical[col] & (kCutoffBit - 1);
        int host = global_physical_row(source, params[SourceCols], token);
        asc_stcg(cachedTokens + slot, token);
        asc_stcg(hostRows + slot, host);
        asc_stcg(src + j, host);
        asc_stcg(dst + j, value);
      }
      if (unsigned(value) >= params[HotRows]) value = -1;
    }
    int tile = i >> 5;
    int p = bias + scratch[Prefix + tile];
    unsigned strong = scratch[AboveCutoff + tile], tie = scratch[CutoffTies + tile];
    int aboveRank = (p >> 16) + count_prior_bits(strong, col), tieRank = (p & 65535) + count_prior_bits(tie, col);
    int dest = value < 0 ? kTopK - 1 - col + aboveRank + tieRank
                         : ((tie >> (col & 31)) & 1U ? aboveCount + tieRank : aboveRank);
    int packed = value < 0 ? -1 : (value >> 7) * blockStride + (value & 127);
    asc_stcg(physical + col, value);
    asc_stcg(attention + dest, packed);
  }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreads) inline void clear_inactive(Params params, int request) {
  const int rank = params[CoreRank], teamSize = params[CoresPerRequest];
  const int rows = params[Rows];
  int from = min_int(rows, int(*((GlobalRows)params[ValidRows])));
  if (from < 0) from = 0;
  if (int(params[StateIndex]) < 0 && int(params[FirstRow]) >= 0) {
    for (int r = int(params[FirstRow]) + rank; r < int(params[RowLimit]); r += teamSize) {
      clear_rows(params, r, r + 1);
    }
  }
  for (int r = from + request * teamSize + rank; r < rows; r += int(params[Requests]) * teamSize) {
    clear_rows(params, r, r + 1);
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
  fence<AscendC::HardEvent::S_V>(pipe);
  // Unassigned teams join the barrier without reading request data.
  const bool active = request < int(params[Requests]);
  if (active) asc_vf_call<open_request>(dim3(32), params, scratch, request);
  fence<AscendC::HardEvent::V_S>(pipe);
  const bool valid = active && int(params[StateIndex]) >= 0;
  const int words = SummaryWords + 2 * (int(params[Capacity]) / 32);
  AscendC::GlobalTensor<int32_t> exchange;
  auto mem = storage.ReinterpretCast<int32_t>();
  if (valid) {
    // Disjoint request summaries let the next round start while peers
    // finish reading this round. Only the local UB is reused.
    exchange.SetGlobalBuffer((GlobalRows)params[Exchange] + request * teamSize * words);
    const int first = int(params[FirstRow]), rows = int(params[RowLimit]) - first;
    AscendC::GlobalTensor<int32_t> q;
    q.SetGlobalBuffer((GlobalRows)params[OrderedIndices] + first * params[LogicalStride]);
    if (params[LogicalStride] == kTopK)
      AscendC::DataCopy(mem, q, rows * kTopK);
    else
      for (int r = 0; r < rows; ++r) AscendC::DataCopy(mem[r * kTopK], q[r * params[LogicalStride]], kTopK);
    const int pages = (rows == 1 || rows > 4) ? MergeScratch : MergedPairs;
    if (params[SourceCols] <= 8192)
      stage_pages(mem[pages], (GlobalRows)params[HostTable] + request * params[SourceStride], params[SourceCols]);
    if (params[ResidentCols] <= 8192)
      stage_pages(mem[pages + 8192], (GlobalRows)params[ResidentTable] + params[StateIndex] * params[ResidentStride],
                  params[ResidentCols]);
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    asc_vf_call<map_selected_rows>(dim3(kThreads), params, scratch, request);
    fence<AscendC::HardEvent::V_S>(pipe);
    if (rows > 1 && params[UseSortedMerge]) merge_sorted_rows(storage, scratch, rows);
    AscendC::GlobalTensor<int16_t> lru;
    lru.SetGlobalBuffer((__gm__ int16_t*)params[Lru] + params[StateIndex] * params[Capacity]);
    asc_vf_call<match_cached_tokens>(dim3(kThreads), params, scratch, request);
    fence<AscendC::HardEvent::V_MTE2>(pipe);
    AscendC::DataCopy(mem[Snapshot].ReinterpretCast<int16_t>(), lru, int(params[Capacity]));
    fence<AscendC::HardEvent::MTE2_V>(pipe);
    fence<AscendC::HardEvent::V_S>(pipe);
    if (params[UseSortedMerge] && params[TokenLimit] - params[FirstToken] <= (1 << 18) &&
        params[UniqueCount] <= MaxCachedTokens && params[SourceCols] <= 4096)
      stage_pages(mem[CachedHostPages], (GlobalRows)params[HostTable] + request * params[SourceStride],
                  params[SourceCols]);
    asc_vf_call<plan_evictions>(dim3(kThreads), params, scratch);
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
}  // namespace ordered_team
