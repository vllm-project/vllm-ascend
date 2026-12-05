// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "kernel_operator.h"
#include "miss_resolver_abi.h"

using namespace AscendC;
using namespace hisparse_device;

namespace {
constexpr int32_t kMaxQueries = 14;
constexpr int32_t kPartitions = kMaxQueries * (kMaxTopK / kTile);
constexpr int32_t kLruTile = 1024;
constexpr int32_t kHotBlockRows = 128;
constexpr int32_t kSmallHashSize = 2048;
constexpr int32_t kReferenceIdBits = 11;
constexpr int32_t kWriter = 1 << kReferenceIdBits;
constexpr int32_t kReferencePositionShift = kReferenceIdBits + 1;
static_assert(kMissLimit <= kWriter);
static_assert(kMaxQueries * kMaxTopK <= (INT32_MAX >> kReferencePositionShift));

template <HardEvent event>
__aicore__ inline void Sync(TPipe &pipe)
{
    event_t id = static_cast<event_t>(pipe.FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <class T>
__aicore__ inline GlobalTensor<T> Global(uint64_t address)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return tensor;
}

template <class T>
__aicore__ inline void Load(LocalTensor<T> local, GlobalTensor<T> global, int32_t size)
{
    DataCopyPad(local, global, DataCopyExtParams{1, uint32_t(size * sizeof(T)), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
}

class MissResolver {
public:
    __aicore__ inline explicit MissResolver(TPipe &p) : pipe(p) {}

    __aicore__ inline void Process(const uint64_t (&words)[DescriptorWords])
    {
        for (int32_t i = 0; i < DescriptorWords; ++i) args[i] = words[i];
        group = GetBlockIdx();
        if (group >= args[GroupCount]) return;
        pipe.InitBuffer(statusBuffer, kStatusWords * sizeof(int32_t));
        const auto groups = Global<int32_t>(args[Groups]);
        const int64_t base = int64_t(group) * kGroupWords;
        queryRows = groups.GetValue(base + QueryRows);
        if (!queryRows) {
            PublishStatus(Complete);
            return;
        }
        first = groups.GetValue(base + First);
        state = groups.GetValue(base + State);
        owner = groups.GetValue(base + Owner);
        request = groups.GetValue(base + Request);
        topk = args[hisparse_device::TopK];
        hot = args[Hot];
        if (!groups.GetValue(base + Eligible) || first < 0 || queryRows < 0 || queryRows > kMaxQueries ||
            int64_t(first) + queryRows > args[Rows] || state < 0 || state >= args[StateRows] ||
            owner < 0 || owner >= args[OwnerRows] || request < 0 || request >= args[RequestRows] ||
            topk <= 0 || topk > kMaxTopK || topk % kTile || hot <= 0 || hot > kMaxHot ||
            args[TagStride] < hot || args[LruStride] < hot || args[PlanStride] != topk + kPlanSuffix ||
            args[TableStride] < args[TableWidth] || !args[TableWidth] ||
            args[HotBlock] != kHotBlockRows || !args[BankWidth] || !args[AttentionStride] || !args[AttentionCapacity]) {
            PublishStatus(Unsupported);
            return;
        }
        InitScratch();
        const Status prepared = ReadMisses();
        if (prepared != Complete) {
            PublishStatus(prepared);
            return;
        }
        if (!ProtectHits() || hits + misses > hot || hits + misses > args[MaxUnion]) {
            PublishStatus(InvalidState);
            return;
        }
        if (hits || misses) {
            Sync<HardEvent::S_MTE2>(pipe);
            Load(oldLru, Global<int16_t>(args[Lru])[int64_t(state) * args[LruStride]], hot);
            Sync<HardEvent::MTE2_S>(pipe);
            const Status assigned = AssignVictims();
            if (assigned != Complete) {
                PublishStatus(assigned);
                return;
            }
            UpdateHot();
            PublishLru();
            PublishMisses();
        }
        PublishStatus(Complete);
    }

private:
    __aicore__ inline void InitScratch()
    {
        pipe.InitBuffer(packetsBuffer, 2 * kPartitions * sizeof(int32_t));
        pipe.InitBuffer(lookupBuffer, kHashSize * sizeof(int32_t));
        pipe.InitBuffer(uniqueBuffer, 2 * kMissLimit * sizeof(int32_t));
        pipe.InitBuffer(referenceBuffer, kMissLimit * sizeof(int32_t));
        pipe.InitBuffer(guardBuffer, kMaxHot * sizeof(int16_t));
        pipe.InitBuffer(protectionBuffer, kMaxHot * sizeof(float));
        pipe.InitBuffer(oldLruBuffer, kMaxHot * sizeof(int16_t));
        pipe.InitBuffer(hitInputBuffer, kMaxTopK * sizeof(int16_t));
        pipe.InitBuffer(partitionBuffer, kMaxHot * sizeof(int32_t));
        packets = packetsBuffer.Get<int32_t>();
        lookup = lookupBuffer.Get<int32_t>();
        uniqueData = uniqueBuffer.Get<int32_t>();
        refs = referenceBuffer.Get<int32_t>();
        protectedSlots = guardBuffer.Get<int16_t>();
        oldLru = oldLruBuffer.Get<int16_t>();
        hitInput = hitInputBuffer.Get<int16_t>();
        partition = partitionBuffer.Get<int32_t>();
    }

    __aicore__ inline void PublishStatus(Status code)
    {
        auto output = Global<int32_t>(args[Result]);
        auto row = statusBuffer.Get<int32_t>();
        const int64_t base = int64_t(group) * kStatusWords;
        row.SetValue(0, int32_t(code));
        row.SetValue(1, code == Complete ? hitReferences + references - misses : 0);
        row.SetValue(2, code == Complete ? misses : 0);
        row.SetValue(3, code == Complete ? hits : 0);
        for (int32_t i = 4; i < kStatusWords; ++i) row.SetValue(i, 0);
        // Adjacent 32-byte owner records may share a scalar cache line.
        // Publish exactly this record via MTE3, as the legacy resolver does.
        Sync<HardEvent::S_MTE3>(pipe);
        DataCopyPad(output[base], row, DataCopyExtParams{1, uint32_t(kStatusWords * sizeof(int32_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>(pipe);
    }

    template <int32_t hashSize>
    __aicore__ inline int32_t Lookup(int32_t host)
    {
        static_assert(hashSize == 2048 || hashSize == 4096);
        constexpr int32_t shift = hashSize == 2048 ? 21 : 20;
        auto key = (uint32_t(host) * 2654435761U) >> shift;
        while (true) {
            int32_t i = lookup.GetValue(key);
            if (i < 0) {
                lookup.SetValue(key, misses);
                uniqueData.SetValue(misses, host);
                return misses++;
            }
            if (uniqueData.GetValue(i) == host) return i;
            key = (key + 1) % hashSize;
        }
    }

    __aicore__ inline Status ReadMisses()
    {
        const int32_t packetsPerRow = topk / kTile;
        const int64_t offset = int64_t(first) * packetsPerRow;
        const int32_t length = queryRows * packetsPerRow;
        Load(packets, Global<int32_t>(args[MissCount])[offset], length);
        Load(packets[kPartitions], Global<int32_t>(args[BadCount])[offset], length);
        Sync<HardEvent::MTE2_S>(pipe);
        int32_t total = 0;
        for (int32_t i = 0; i < length; ++i) {
            if (packets.GetValue(kPartitions + i)) return InvalidPositions;
            const int32_t count = packets.GetValue(i);
            if (count < 0 || count > kTile) return InvalidPacket;
            total += count;
        }
        if (total > kMissLimit) return MissOverflow;
        if (!total) return Complete;

        // Keep the original hash work for groups within the previous limit.
        return total <= kSmallHashSize / 2 ? ReadPackedMisses<kSmallHashSize>(packetsPerRow)
                                          : ReadPackedMisses<kHashSize>(packetsPerRow);
    }

    template <int32_t hashSize>
    __aicore__ inline Status ReadPackedMisses(int32_t packetsPerRow)
    {
        Duplicate(lookup, int32_t(-1), hashSize);
        Sync<HardEvent::V_S>(pipe);
        static_assert(kTile == 128);
        const auto packed = Global<int32_t>(args[MissPackets]);
        // The protection row is idle until ProtectHits.
        const auto packedRow = protectedSlots.ReinterpretCast<int32_t>();
        for (int32_t row = 0; row < queryRows; ++row) {
            int32_t rowReferences = 0;
            for (int32_t t = 0; t < packetsPerRow; ++t) rowReferences += packets.GetValue(row * packetsPerRow + t);
            if (!rowReferences) continue;
            missRows |= uint32_t(1) << row;
            const int64_t rowBase = int64_t(first + row) * topk;
            Sync<HardEvent::S_MTE2>(pipe);
            Load(packedRow, packed[rowBase], topk);
            Sync<HardEvent::MTE2_S>(pipe);
            for (int32_t t = 0; t < packetsPerRow; ++t) {
                const int32_t count = packets.GetValue(row * packetsPerRow + t);
                const int32_t start = t * kTile;
                int32_t last = start - 1;
                for (int32_t j = 0; j < count; ++j) {
                    const int32_t word = packedRow.GetValue(start + j);
                    const int32_t host = uint32_t(word) >> 7;
                    const int32_t col = start + (word & (kTile - 1));
                    if (word < 0 || host >= args[BankWidth] || col <= last) return InvalidPacket;
                    last = col;
                    const int32_t prior = misses;
                    const int32_t index = Lookup<hashSize>(host);
                    const int32_t position = (row * topk + col) << kReferencePositionShift;
                    refs.SetValue(references++, position | index | (index == prior ? kWriter : 0));
                }
            }
        }
        return Complete;
    }

    __aicore__ inline bool ProtectHits()
    {
        // The v6 HitSlots lane points to FP32 0/1 slot words followed by
        // exact Hot reference counts for the public row-by-tile layout.
        const int64_t wordCount = int64_t(args[OwnerRows]) * hot;
        const int32_t packetsPerRow = topk / kTile;
        const int32_t packetLength = queryRows * packetsPerRow;
        auto fp32 = protectionBuffer.Get<float>();
        const auto flags = Global<float>(args[HitSlots]);
        const auto counts = Global<int32_t>(args[HitSlots]);
        Sync<HardEvent::S_MTE2>(pipe);
        Load(fp32, flags[int64_t(owner) * hot], hot);
        Load(packets, counts[wordCount + int64_t(first) * packetsPerRow], packetLength);
        Sync<HardEvent::MTE2_S>(pipe);
        Sync<HardEvent::S_V>(pipe);
        Cast(protectedSlots.ReinterpretCast<half>(), fp32, RoundMode::CAST_NONE, hot);
        auto sum = partition.ReinterpretCast<float>();
        auto work = partition[kLruTile].ReinterpretCast<float>();
        PipeBarrier<PIPE_V>();
        ReduceSum(sum, fp32, work, hot);
        Sync<HardEvent::V_S>(pipe);
        hits = int32_t(sum.GetValue(0));
        for (int32_t i = 0; i < packetLength; ++i) {
            const int32_t count = packets.GetValue(i);
            if (count < 0 || count > kTile) return false;
            hitReferences += count;
        }
        return hits >= 0 && hits <= hot && hits <= hitReferences;
    }

    __aicore__ inline bool PartitionLru()
    {
        // The FP32 protection row is idle once ProtectHits has cast and counted it.
        auto values = protectionBuffer.Get<float>();
        auto extrema = partition.ReinterpretCast<float>();
        auto work = partition[kLruTile].ReinterpretCast<float>();
        Sync<HardEvent::S_V>(pipe);
        Cast(values, oldLru, RoundMode::CAST_NONE, hot);
        PipeBarrier<PIPE_V>();
        ReduceMin(extrema, values, work, hot, false);
        PipeBarrier<PIPE_V>();
        ReduceMax(extrema[8], values, work, hot, false);
        Sync<HardEvent::V_S>(pipe);
        if (extrema.GetValue(0) < 0 || extrema.GetValue(8) >= hot) return false;

        if (!hits) {
            eligibleSlots = oldLru;
            return true;
        }

        constexpr int32_t kMaskBytes = kMaxHot / 8;
        auto eligibleMask = partition[2 * kLruTile].ReinterpretCast<uint8_t>();
        auto protectedMask = eligibleMask[kMaskBytes];
        auto indices = partition.ReinterpretCast<uint32_t>();
        auto flags = work.ReinterpretCast<half>();
        auto protect = protectedSlots.ReinterpretCast<half>();
        Sync<HardEvent::S_V>(pipe);
        for (int32_t base = 0; base < hot; base += kLruTile) {
            const int32_t count = hot - base < kLruTile ? hot - base : kLruTile;
            Cast(partition, values[base], RoundMode::CAST_TRUNC, count);
            PipeBarrier<PIPE_V>();
            ShiftLeft(indices, indices, uint32_t(1), count);
            PipeBarrier<PIPE_V>();
            Gather(flags, protect, indices, 0, uint32_t(count));
            PipeBarrier<PIPE_V>();
            CompareScalar(eligibleMask[base / 8], flags, half(0), CMPMODE::EQ, count);
            CompareScalar(protectedMask[base / 8], flags, half(0), CMPMODE::GT, count);
            PipeBarrier<PIPE_V>();
        }

        eligibleSlots = protectionBuffer.Get<int16_t>();
        auto protectedOrder = eligibleSlots[kMaxHot];
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        uint64_t keptEligible = 0, keptProtected = 0;
        GatherMask(eligibleSlots, oldLru, eligibleMask.ReinterpretCast<uint16_t>(),
                   true, uint32_t(hot), params, keptEligible);
        PipeBarrier<PIPE_V>();
        GatherMask(protectedOrder, oldLru, protectedMask.ReinterpretCast<uint16_t>(),
                   true, uint32_t(hot), params, keptProtected);
        Sync<HardEvent::V_S>(pipe);
        return keptEligible == uint32_t(hot - hits) && keptProtected == uint32_t(hits);
    }

    __aicore__ inline Status AssignVictims()
    {
        if (!PartitionLru()) return InvalidState;
        if (!misses) return Complete;
        const auto table = Global<int32_t>(args[HotTable]);
        constexpr int32_t hotBlock = kHotBlockRows;
        const int64_t tableBase = int64_t(request) * args[TableStride];
        const int32_t pages = 1 + (hot - 1) / hotBlock;
        auto localTable = hitInput.ReinterpretCast<int32_t>();
        const bool stageTable = pages <= kMaxTopK / 2 && pages <= args[TableWidth];
        if (stageTable) {
            Sync<HardEvent::S_MTE2>(pipe);
            Load(localTable, table[tableBase], pages);
            Sync<HardEvent::MTE2_S>(pipe);
        }
        for (int32_t n = 0; n < misses; ++n) {
            const int32_t slot = eligibleSlots.GetValue(n);
            const int32_t page = slot / hotBlock;
            if (page >= args[TableWidth]) return InvalidDestination;
            const int32_t block = stageTable ? localTable.GetValue(page) : table.GetValue(tableBase + page);
            const int64_t physical = int64_t(block) * int64_t(args[AttentionStride]) + slot % hotBlock;
            if (block < 0 || physical < 0 || physical >= args[AttentionCapacity] || physical > INT32_MAX)
                return InvalidDestination;
            uniqueData.SetValue(kMissLimit + n, int32_t(physical));
        }
        return Complete;
    }

    __aicore__ inline void UpdateHot()
    {
        auto tags = Global<int32_t>(args[Tags]);
        auto reverse = Global<int16_t>(args[Reverse]);
        const int64_t tagBase = int64_t(state) * args[TagStride];
        const int64_t reverseBase = int64_t(owner) * args[BankWidth];
        for (int32_t i = 0; i < misses; ++i) {
            const int32_t host = uniqueData.GetValue(i);
            const int16_t slot = eligibleSlots.GetValue(i);
            tags.SetValue(tagBase + slot, host);
            reverse.SetValue(reverseBase + host, slot);
        }
    }

    __aicore__ inline void FillLruOffsets(int32_t dest, int32_t source, int32_t count)
    {
        constexpr int32_t kBlock = 32 / sizeof(int32_t);
        constexpr int32_t kStride = sizeof(int16_t);
        int32_t i = 0;
        // Keep vector operands aligned and write only each range's own indices.
        while (i < count && (dest + i) % kBlock) {
            partition.SetValue(dest + i, (source + i) * kStride);
            ++i;
        }
        const int32_t vectorCount = (count - i) / kBlock * kBlock;
        if (vectorCount) {
            Sync<HardEvent::S_V>(pipe);
            ArithProgression(partition[dest + i], (source + i) * kStride, kStride, vectorCount);
            PipeBarrier<PIPE_V>();
            i += vectorCount;
        }
        for (; i < count; ++i) partition.SetValue(dest + i, (source + i) * kStride);
    }

    __aicore__ inline void PublishLru()
    {
        auto output = Global<int16_t>(args[Lru])[int64_t(state) * args[LruStride]];
        const int32_t evictable = hot - hits;
        // Untouched residents keep relative order, followed by victims and hits.
        FillLruOffsets(0, misses, evictable - misses);
        FillLruOffsets(evictable - misses, 0, misses);
        FillLruOffsets(evictable, kMaxHot, hits);
        Sync<HardEvent::S_V>(pipe);
        Gather(protectedSlots, eligibleSlots, partition.ReinterpretCast<uint32_t>(), 0, uint32_t(hot));
        Sync<HardEvent::V_S>(pipe);
        Sync<HardEvent::S_MTE3>(pipe);
        DataCopyPad(output, protectedSlots, DataCopyExtParams{1, uint32_t(hot * sizeof(int16_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>(pipe);
    }

    __aicore__ inline void PublishMisses()
    {
        if (!references) return;
        constexpr int32_t kPair = 2;
        static_assert(kMaxHot * sizeof(int16_t) >= kPair * (kMaxTopK + kPlanSuffix) * sizeof(int32_t));
        auto attention = Global<int32_t>(args[Attention]);
        auto plan = Global<int32_t>(args[Plan]);
        // Cache state and LRU are already published. Reuse their UB buffers
        // to publish adjacent query rows without scalar GM writes.
        auto attentionRows = oldLru.ReinterpretCast<int32_t>();
        auto planRows = protectedSlots.ReinterpretCast<int32_t>();
        const int32_t width = topk + kPlanSuffix;
        int32_t i = 0;
        int32_t entry = refs.GetValue(0);
        for (int32_t row = 0; row < queryRows && i < references;) {
            if (!(missRows & (uint32_t(1) << row))) {
                ++row;
                continue;
            }
            const int32_t n = (missRows & (uint32_t(1) << (row + 1))) ? kPair : 1;
            const int64_t attentionBase = int64_t(first + row) * topk;
            const int64_t planBase = int64_t(first + row) * args[PlanStride];
            Sync<HardEvent::S_MTE2>(pipe);
            Load(attentionRows, attention[attentionBase], n * topk);
            Sync<HardEvent::S_V>(pipe);
            Duplicate(planRows, int32_t(-1), n * width);
            Sync<HardEvent::V_S>(pipe);
            Sync<HardEvent::MTE2_S>(pipe);
            for (int32_t offset = 0; offset < n; ++offset) {
                const int32_t firstCol = (row + offset) * topk;
                auto attentionRow = attentionRows[offset * topk];
                auto planRow = planRows[offset * width];
                uint64_t bitmap = 0;
                while (i < references) {
                    const int32_t col = (entry >> kReferencePositionShift) - firstCol;
                    if (col >= topk) break;
                    const int32_t id = entry & (kWriter - 1);
                    const int32_t host = uniqueData.GetValue(id);
                    attentionRow.SetValue(col, uniqueData.GetValue(kMissLimit + id));
                    planRow.SetValue(col, entry & kWriter ? host : -host - 2);
                    bitmap |= uint64_t(1) << (col / kPlanGroup);
                    if (++i < references) entry = refs.GetValue(i);
                }
                planRow.SetValue(topk, int32_t(bitmap));
                planRow.SetValue(topk + 1, int32_t(bitmap >> 32));
                for (int32_t lane = 2; lane < kPlanSuffix; ++lane) planRow.SetValue(topk + lane, 0);
            }
            Sync<HardEvent::S_MTE3>(pipe);
            DataCopyPad(attention[attentionBase], attentionRows,
                        DataCopyExtParams{1, uint32_t(n * topk * sizeof(int32_t)), 0, 0, 0});
            DataCopyPad(plan[planBase], planRows,
                        DataCopyExtParams{1, uint32_t(n * width * sizeof(int32_t)), 0, 0, 0});
            Sync<HardEvent::MTE3_S>(pipe);
            row += n;
        }
    }

    TPipe &pipe;
    uint64_t args[DescriptorWords];
    int32_t group = 0, first = 0, queryRows = 0, state = 0, owner = 0, request = 0;
    int32_t topk = 0, hot = 0, misses = 0, references = 0, hits = 0, hitReferences = 0;
    TBuf<TPosition::VECCALC> statusBuffer, packetsBuffer, lookupBuffer, uniqueBuffer, referenceBuffer,
        guardBuffer, oldLruBuffer, hitInputBuffer, partitionBuffer, protectionBuffer;
    uint32_t missRows = 0;
    LocalTensor<int32_t> packets, lookup, uniqueData, refs, partition;
    LocalTensor<int16_t> protectedSlots, oldLru, hitInput, eligibleSlots;
};
} // namespace

extern "C" __global__ __aicore__ void hisparse_device_miss_kernel(
    uint64_t groupsAddress, uint64_t attentionAddress, uint64_t flagsAddress, uint64_t missCountAddress, uint64_t badCountAddress,
    uint64_t missPacketsAddress, uint64_t planAddress, uint64_t tagsAddress, uint64_t lruAddress,
    uint64_t reverseAddress, uint64_t hotTableAddress, uint64_t statusAddress, uint64_t rows, uint64_t topk,
    uint64_t groupCount, uint64_t stateRows, uint64_t ownerRows, uint64_t hot, uint64_t bankWidth,
    uint64_t requestRows, uint64_t tableWidth, uint64_t tableStride, uint64_t hotBlock, uint64_t attentionStride,
    uint64_t attentionCapacity, uint64_t maxUnion, uint64_t tagStride, uint64_t lruStride, uint64_t planStride)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    MissResolver op(pipe);
    const uint64_t args[DescriptorWords] = {groupsAddress, attentionAddress, flagsAddress, missCountAddress,
        badCountAddress, missPacketsAddress, planAddress, tagsAddress, lruAddress, reverseAddress, hotTableAddress,
        statusAddress, rows, topk, groupCount, stateRows, ownerRows, hot, bankWidth, requestRows, tableWidth,
        tableStride, hotBlock, attentionStride, attentionCapacity, maxUnion, tagStride, lruStride, planStride};
    op.Process(args);
}

extern "C" void hisparse_launch_miss_resolver(uint32_t blocks, void *stream, const uint64_t *descriptor)
{
    hisparse_device_miss_kernel<<<blocks, nullptr, stream>>>(
        descriptor[0], descriptor[1], descriptor[2], descriptor[3], descriptor[4],
        descriptor[5], descriptor[6], descriptor[7], descriptor[8], descriptor[9],
        descriptor[10], descriptor[11], descriptor[12], descriptor[13], descriptor[14],
        descriptor[15], descriptor[16], descriptor[17], descriptor[18], descriptor[19],
        descriptor[20], descriptor[21], descriptor[22], descriptor[23], descriptor[24],
        descriptor[25], descriptor[26], descriptor[27], descriptor[28]);
}
