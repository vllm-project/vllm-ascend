// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "kernel_operator.h"
#include "../../attention/hisparse_resolve_residency/op_kernel/arch22/hisparse_resolver_kernel.h"
#include "miss_resolver_abi.h"

namespace {
using namespace AscendC;
using namespace hisparse_device;

constexpr int32_t kLegacyPointers = 19;
constexpr int32_t kLegacyGeometry = 26;
constexpr int32_t kLegacyStats = 16;
constexpr int32_t kMaxRows = 16;
static_assert(sizeof(HiSparseArch22Descriptor) == (kLegacyPointers + kLegacyGeometry) * sizeof(uint64_t));

enum Field : int32_t {
    FastStatus, GroupRows, ReverseBank, ReverseRows, ReverseWidth, LegacyBase,
};

template <class T>
__aicore__ inline GlobalTensor<T> View(uint64_t address)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return tensor;
}

__aicore__ inline int32_t FailedLeader(const uint64_t (&args)[LegacyBase + kLegacyPointers + kLegacyGeometry], int32_t row)
{
    const int32_t rows = args[LegacyBase + kLegacyPointers];
    const auto live = View<int32_t>(args[LegacyBase + 18]);
    const int32_t count = live.GetValue(0);
    if (row >= rows || row >= count) return -1;
    const auto requests = View<int32_t>(args[LegacyBase + 1]);
    const int32_t request = requests.GetValue(row);
    if (request < 0) return -1;
    int32_t first = row;
    while (first > 0 && requests.GetValue(first - 1) == request) --first;
    const auto status = View<int32_t>(args[FastStatus]);
    return status.GetValue(int64_t(first) * kStatusWords) == Complete ? -1 : first;
}

template <HardEvent event>
__aicore__ inline void SyncStats(TPipe &pipe)
{
    const auto id = static_cast<event_t>(pipe.FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

__aicore__ inline void AccumulateStats(uint64_t statsAddress, uint64_t fastAddress, uint64_t fallbackAddress,
                                     int32_t rows)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> counterBuffer, statusBuffer;
    pipe.InitBuffer(counterBuffer, 32);
    pipe.InitBuffer(statusBuffer, kMaxRows * kStatusWords * sizeof(int32_t));
    auto stats = View<int64_t>(statsAddress);
    auto local = counterBuffer.Get<int64_t>();
    const DataCopyExtParams copy{1, 2 * sizeof(int64_t), 0, 0, 0};
    DataCopyPad(local, stats, copy, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
    auto fast = statusBuffer.Get<int32_t>();
    DataCopy(fast, View<int32_t>(fastAddress), rows * kStatusWords);
    SyncStats<HardEvent::MTE2_S>(pipe);

    const auto slow = View<int32_t>(fallbackAddress);
    uint64_t hits = 0, misses = 0;
    for (int32_t row = 0; row < rows; ++row) {
        const int32_t offset = row * kStatusWords;
        if (fast.GetValue(offset) == Complete) {
            hits += fast.GetValue(offset + 1);
            misses += fast.GetValue(offset + 2);
        } else {
            hits += slow.GetValue(offset + 1);
            misses += slow.GetValue(offset + 2);
        }
    }
    if (!hits && !misses) return;

    // Unsigned addition preserves the wrapping int64 counter semantics.
    auto words = local.ReinterpretCast<uint64_t>();
    words.SetValue(0, words.GetValue(0) + hits);
    words.SetValue(1, words.GetValue(1) + misses);
    SyncStats<HardEvent::S_MTE3>(pipe);
    DataCopyPad(stats, local, copy);
    SyncStats<HardEvent::MTE3_S>(pipe);
}
} // namespace

extern "C" __global__ __aicore__ void hisparse_device_fallback_kernel(
    uint64_t fastStatusAddress, uint64_t groupsAddress, uint64_t reverseAddress, uint64_t reverseRows, uint64_t reverseWidth,
    uint64_t logicalAddress, uint64_t requestsAddress, uint64_t statesAddress, uint64_t sourceAddress, uint64_t residentAddress,
    uint64_t hotTableAddress, uint64_t tagsAddress, uint64_t lruAddress, uint64_t virtualAddress, uint64_t attentionAddress,
    uint64_t planAddress, uint64_t countsAddress, uint64_t swapAddresses, uint64_t swapSlots, uint64_t swapCountsAddress,
    uint64_t missMaskAddress, uint64_t statsAddress, uint64_t fallbackStatusAddress, uint64_t validRowsAddress, uint64_t rows,
    uint64_t topk, uint64_t hot, uint64_t hostRows, uint64_t logicalStride, uint64_t requestRows,
    uint64_t stateRows, uint64_t sourceRows, uint64_t sourceCols, uint64_t sourceStride, uint64_t sourceBlock,
    uint64_t residentRows, uint64_t residentCols, uint64_t residentStride, uint64_t residentBlock, uint64_t residentNull,
    uint64_t hotBlock, uint64_t tableStride, uint64_t attentionRowStride, uint64_t attentionBlockStride, uint64_t countStride,
    uint64_t maxUnion, uint64_t hashSize, uint64_t attentionCapacity, uint64_t missMaskBytes, uint64_t planMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const uint64_t args[LegacyBase + kLegacyPointers + kLegacyGeometry] = {fastStatusAddress, groupsAddress, reverseAddress, reverseRows, reverseWidth, logicalAddress, requestsAddress, statesAddress, sourceAddress, residentAddress, hotTableAddress, tagsAddress, lruAddress, virtualAddress, attentionAddress, planAddress, countsAddress, swapAddresses, swapSlots, swapCountsAddress, missMaskAddress, statsAddress, fallbackStatusAddress, validRowsAddress, rows, topk, hot, hostRows, logicalStride, requestRows, stateRows, sourceRows, sourceCols, sourceStride, sourceBlock, residentRows, residentCols, residentStride, residentBlock, residentNull, hotBlock, tableStride, attentionRowStride, attentionBlockStride, countStride, maxUnion, hashSize, attentionCapacity, missMaskBytes, planMode};
    if (FailedLeader(args, GetBlockIdx()) < 0) return;

    // Preserve the old per-row resident fast path as well as its single-writer
    // mixed path: all raw rows in this failed request may run the same code
    // they would in an unguarded invocation. No successful request enters it.
    HiSparseArch22Descriptor legacy{};
    for (int32_t n = 0; n < kLegacyPointers; ++n) {
        legacy.pointers[n] = args[LegacyBase + n];
    }
    legacy.pointers[kLegacyStats] = 0;
    for (int32_t n = 0; n < kLegacyGeometry; ++n) {
        legacy.geometry[n] = args[LegacyBase + kLegacyPointers + n];
    }
    TPipe pipe;
    Resolver<true>(legacy, pipe).Process();
}

extern "C" __global__ __aicore__ void hisparse_device_fallback_reverse_kernel(
    uint64_t fastStatusAddress, uint64_t groupsAddress, uint64_t reverseAddress, uint64_t reverseRows, uint64_t reverseWidth,
    uint64_t logicalAddress, uint64_t requestsAddress, uint64_t statesAddress, uint64_t sourceAddress, uint64_t residentAddress,
    uint64_t hotTableAddress, uint64_t tagsAddress, uint64_t lruAddress, uint64_t virtualAddress, uint64_t attentionAddress,
    uint64_t planAddress, uint64_t countsAddress, uint64_t swapAddresses, uint64_t swapSlots, uint64_t swapCountsAddress,
    uint64_t missMaskAddress, uint64_t statsAddress, uint64_t fallbackStatusAddress, uint64_t validRowsAddress, uint64_t rows,
    uint64_t topk, uint64_t hot, uint64_t hostRows, uint64_t logicalStride, uint64_t requestRows,
    uint64_t stateRows, uint64_t sourceRows, uint64_t sourceCols, uint64_t sourceStride, uint64_t sourceBlock,
    uint64_t residentRows, uint64_t residentCols, uint64_t residentStride, uint64_t residentBlock, uint64_t residentNull,
    uint64_t hotBlock, uint64_t tableStride, uint64_t attentionRowStride, uint64_t attentionBlockStride, uint64_t countStride,
    uint64_t maxUnion, uint64_t hashSize, uint64_t attentionCapacity, uint64_t missMaskBytes, uint64_t planMode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int32_t row = GetBlockIdx();
    if (row == rows) {
        if (statsAddress) AccumulateStats(statsAddress, fastStatusAddress, fallbackStatusAddress, rows);
        return;
    }
    const uint64_t args[LegacyBase + kLegacyPointers + kLegacyGeometry] = {fastStatusAddress, groupsAddress, reverseAddress, reverseRows, reverseWidth, logicalAddress, requestsAddress, statesAddress, sourceAddress, residentAddress, hotTableAddress, tagsAddress, lruAddress, virtualAddress, attentionAddress, planAddress, countsAddress, swapAddresses, swapSlots, swapCountsAddress, missMaskAddress, statsAddress, fallbackStatusAddress, validRowsAddress, rows, topk, hot, hostRows, logicalStride, requestRows, stateRows, sourceRows, sourceCols, sourceStride, sourceBlock, residentRows, residentCols, residentStride, residentBlock, residentNull, hotBlock, tableStride, attentionRowStride, attentionBlockStride, countStride, maxUnion, hashSize, attentionCapacity, missMaskBytes, planMode};
    const auto fast = View<int32_t>(args[FastStatus]);
    if (fast.GetValue(int64_t(row) * kStatusWords) == Complete) return;

    const auto groups = View<int32_t>(args[GroupRows]);
    const int64_t group = int64_t(row) * kGroupWords;
    if (!groups.GetValue(group + QueryRows) || groups.GetValue(group + First) != row) return;
    const auto errors = View<int32_t>(args[LegacyBase + 17]);
    if (errors.GetValue(int64_t(row) * kStatusWords)) return;
    const int32_t state = groups.GetValue(group + State);
    const int32_t owner = groups.GetValue(group + Owner);
    const int32_t states = args[LegacyBase + kLegacyPointers + 6];
    const int32_t hotSlots = args[LegacyBase + kLegacyPointers + 2];
    const int64_t owners = args[ReverseRows];
    const int64_t width = args[ReverseWidth];
    if (state < 0 || state >= states || owner < 0 || owner >= owners) return;

    // The preceding launch has committed canonical Hot tags everywhere, so
    // this read sees the complete new owner state. Stale bank entries for
    // evicted or invalidated rows are safe under lookup's tag equality check.
    const auto tags = View<int32_t>(args[LegacyBase + 6]);
    auto reverse = View<int16_t>(args[ReverseBank]);
    for (int32_t slot = hotSlots - 1; slot >= 0; --slot) {
        const int32_t host = tags.GetValue(int64_t(state) * hotSlots + slot);
        if (host >= 0 && host < width) reverse.SetValue(int64_t(owner) * width + host, int16_t(slot));
    }
}

extern "C" void hisparse_launch_device_fallback(uint32_t rows, void *stream, const uint64_t *descriptor)
{
    hisparse_device_fallback_kernel<<<rows, nullptr, stream>>>(
        descriptor[0], descriptor[1], descriptor[2], descriptor[3], descriptor[4],
        descriptor[5], descriptor[6], descriptor[7], descriptor[8], descriptor[9],
        descriptor[10], descriptor[11], descriptor[12], descriptor[13], descriptor[14],
        descriptor[15], descriptor[16], descriptor[17], descriptor[18], descriptor[19],
        descriptor[20], descriptor[21], descriptor[22], descriptor[23], descriptor[24],
        descriptor[25], descriptor[26], descriptor[27], descriptor[28], descriptor[29],
        descriptor[30], descriptor[31], descriptor[32], descriptor[33], descriptor[34],
        descriptor[35], descriptor[36], descriptor[37], descriptor[38], descriptor[39],
        descriptor[40], descriptor[41], descriptor[42], descriptor[43], descriptor[44],
        descriptor[45], descriptor[46], descriptor[47], descriptor[48], descriptor[49]);
    const uint32_t reverseRows = rows + (descriptor[LegacyBase + kLegacyStats] != 0);
    hisparse_device_fallback_reverse_kernel<<<reverseRows, nullptr, stream>>>(
        descriptor[0], descriptor[1], descriptor[2], descriptor[3], descriptor[4],
        descriptor[5], descriptor[6], descriptor[7], descriptor[8], descriptor[9],
        descriptor[10], descriptor[11], descriptor[12], descriptor[13], descriptor[14],
        descriptor[15], descriptor[16], descriptor[17], descriptor[18], descriptor[19],
        descriptor[20], descriptor[21], descriptor[22], descriptor[23], descriptor[24],
        descriptor[25], descriptor[26], descriptor[27], descriptor[28], descriptor[29],
        descriptor[30], descriptor[31], descriptor[32], descriptor[33], descriptor[34],
        descriptor[35], descriptor[36], descriptor[37], descriptor[38], descriptor[39],
        descriptor[40], descriptor[41], descriptor[42], descriptor[43], descriptor[44],
        descriptor[45], descriptor[46], descriptor[47], descriptor[48], descriptor[49]);
}
