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
constexpr int32_t kWriter = 0x40000000;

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
        pipe.InitBuffer(referenceBuffer, 2 * kMissLimit * sizeof(int32_t));
        pipe.InitBuffer(guardBuffer, kMaxHot * sizeof(int16_t));
        pipe.InitBuffer(protectionBuffer, kMaxHot * sizeof(float));
        pipe.InitBuffer(oldLruBuffer, kMaxHot * sizeof(int16_t));
        pipe.InitBuffer(hitInputBuffer, kMaxTopK * sizeof(int16_t));
        pipe.InitBuffer(victimBuffer, kMissLimit * sizeof(int16_t));
        pipe.InitBuffer(partitionBuffer, 5 * kLruTile * sizeof(int32_t));
        packets = packetsBuffer.Get<int32_t>();
        lookup = lookupBuffer.Get<int32_t>();
        uniqueData = uniqueBuffer.Get<int32_t>();
        refs = referenceBuffer.Get<int32_t>();
        protectedSlots = guardBuffer.Get<int16_t>();
        oldLru = oldLruBuffer.Get<int16_t>();
        hitInput = hitInputBuffer.Get<int16_t>();
        victims = victimBuffer.Get<int16_t>();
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
                    refs.SetValue(references, index | (index == prior ? kWriter : 0));
                    refs.SetValue(kMissLimit + references, row * topk + col);
                    ++references;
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

    __aicore__ inline Status AssignVictims()
    {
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
        int32_t n = 0;
        for (int32_t i = 0; i < hot && n < misses; ++i) {
            const int32_t slot = oldLru.GetValue(i);
            if (slot < 0 || slot >= hot) return InvalidState;
            if (protectedSlots.GetValue(slot)) continue;
            const int32_t page = slot / hotBlock;
            if (page >= args[TableWidth]) return InvalidDestination;
            const int32_t block = stageTable ? localTable.GetValue(page) : table.GetValue(tableBase + page);
            const int64_t physical = int64_t(block) * int64_t(args[AttentionStride]) + slot % hotBlock;
            if (block < 0 || physical < 0 || physical >= args[AttentionCapacity] || physical > INT32_MAX)
                return InvalidDestination;
            victims.SetValue(n, int16_t(slot));
            uniqueData.SetValue(kMissLimit + n, int32_t(physical));
            ++n;
        }
        return n == misses ? Complete : InvalidState;
    }

    __aicore__ inline void UpdateHot()
    {
        auto tags = Global<int32_t>(args[Tags]);
        auto reverse = Global<int16_t>(args[Reverse]);
        const int64_t tagBase = int64_t(state) * args[TagStride];
        const int64_t reverseBase = int64_t(owner) * args[BankWidth];
        for (int32_t i = 0; i < misses; ++i) {
            const int32_t host = uniqueData.GetValue(i);
            const int16_t slot = victims.GetValue(i);
            tags.SetValue(tagBase + slot, host);
            reverse.SetValue(reverseBase + host, slot);
        }
    }

    __aicore__ inline void StoreLru(GlobalTensor<int16_t> dest, LocalTensor<int16_t> data, int32_t count)
    {
        if (!count) return;
        Sync<HardEvent::S_MTE3>(pipe);
        DataCopyPad(dest, data, DataCopyExtParams{1, uint32_t(count * sizeof(int16_t)), 0, 0, 0});
        Sync<HardEvent::MTE3_S>(pipe);
    }

    __aicore__ inline void PublishLru()
    {
        auto output = Global<int16_t>(args[Lru])[int64_t(state) * args[LruStride]];
        auto indices = partition;
        auto slotsFloat = partition[kLruTile].ReinterpretCast<float>();
        auto flags = partition[kLruTile].ReinterpretCast<half>();
        auto mask = partition[2 * kLruTile].ReinterpretCast<uint8_t>();
        auto gathered = partition[3 * kLruTile].ReinterpretCast<int16_t>();
        auto trimmed = partition[4 * kLruTile].ReinterpretCast<int16_t>();
        const auto protect = protectedSlots.ReinterpretCast<half>();
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        const int32_t hitBase = hot - hits;
        int32_t spare = 0, keptHits = 0;
        for (int32_t base = 0; base < hot; base += kLruTile) {
            Sync<HardEvent::S_V>(pipe);
            const int32_t count = hot - base < kLruTile ? hot - base : kLruTile;
            // DAV_C220's int16-to-int32 vector cast is unavailable in this
            // toolkit. FP32 preserves every int16 slot exactly.
            Cast(slotsFloat, oldLru[base], RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Cast(indices, slotsFloat, RoundMode::CAST_TRUNC, count);
            PipeBarrier<PIPE_V>();
            ShiftLeft(indices.ReinterpretCast<uint32_t>(), indices.ReinterpretCast<uint32_t>(), uint32_t(1), count);
            PipeBarrier<PIPE_V>();
            Gather(flags, protect, indices.ReinterpretCast<uint32_t>(), 0, uint32_t(count));
            PipeBarrier<PIPE_V>();
            CompareScalar(mask, flags, half(0), CMPMODE::EQ, count);
            PipeBarrier<PIPE_V>();
            uint64_t retained = 0;
            GatherMask(gathered, oldLru[base], mask.ReinterpretCast<uint16_t>(), true, uint32_t(count), params, retained);
            Sync<HardEvent::V_S>(pipe);
            const int32_t evictable = int32_t(retained);
            const int32_t trim = spare >= misses ? 0 : (misses - spare < evictable ? misses - spare : evictable);
            if (trim < evictable) {
                if (trim) {
                    for (int32_t i = trim; i < evictable; ++i) trimmed.SetValue(i - trim, gathered.GetValue(i));
                }
                StoreLru(output[spare + trim - misses], trim ? trimmed : gathered, evictable - trim);
            }
            spare += evictable;
            if (evictable == count) continue;
            Sync<HardEvent::S_V>(pipe);
            CompareScalar(mask, flags, half(0), CMPMODE::GT, count);
            PipeBarrier<PIPE_V>();
            GatherMask(gathered, oldLru[base], mask.ReinterpretCast<uint16_t>(), true, uint32_t(count), params, retained);
            Sync<HardEvent::V_S>(pipe);
            StoreLru(output[hitBase + keptHits], gathered, int32_t(retained));
            keptHits += int32_t(retained);
        }
        StoreLru(output[hitBase - misses], victims, misses);
    }

    __aicore__ inline void PublishMisses()
    {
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
        for (int32_t row = 0; row < queryRows && i < references; row += kPair) {
            const int32_t n = queryRows - row < kPair ? queryRows - row : kPair;
            if (refs.GetValue(kMissLimit + i) >= (row + n) * topk) continue;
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
                while (i < references && refs.GetValue(kMissLimit + i) < firstCol + topk) {
                    const int32_t col = refs.GetValue(kMissLimit + i) - firstCol;
                    const int32_t entry = refs.GetValue(i);
                    const int32_t id = entry & ~kWriter;
                    const int32_t host = uniqueData.GetValue(id);
                    attentionRow.SetValue(col, uniqueData.GetValue(kMissLimit + id));
                    planRow.SetValue(col, entry & kWriter ? host : -host - 2);
                    bitmap |= uint64_t(1) << (col / kPlanGroup);
                    ++i;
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
        }
    }

    TPipe &pipe;
    uint64_t args[DescriptorWords];
    int32_t group = 0, first = 0, queryRows = 0, state = 0, owner = 0, request = 0;
    int32_t topk = 0, hot = 0, misses = 0, references = 0, hits = 0, hitReferences = 0;
    TBuf<TPosition::VECCALC> statusBuffer, packetsBuffer, lookupBuffer, uniqueBuffer, referenceBuffer,
        guardBuffer, oldLruBuffer, hitInputBuffer, victimBuffer, partitionBuffer, protectionBuffer;
    LocalTensor<int32_t> packets, lookup, uniqueData, refs, partition;
    LocalTensor<int16_t> protectedSlots, oldLru, hitInput, victims;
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
