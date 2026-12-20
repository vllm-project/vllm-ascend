#pragma once

// Dedicated peer workers send remote primary activations over UDMA. The other
// AIVs share local primary copies, MXFP8 scale writes and optional route weights.
// A cross-rank barrier separates all scatter writes from duplicate expansion.

#include "kernel_operator.h"
#include "ascend_moonep/kernels/types.h"
#include "shmem.h"
#include "mxfp8_wire_kernels.h"
#include "device/shmem_def.h"
#include "simt_api/device_sync_functions.h"

namespace DispatchMoonep {

constexpr uint32_t kUdmaWqeBatchSize = 128;
constexpr uint32_t kUdmaWqeBytes = 64;
// Dispatch uses QPs 0, 1, 2 and 4. Flag slot 5 holds peer credits.
constexpr uint32_t kMaxCreatedUdmaQpCount = 6;
constexpr uint32_t kMaxActiveUdmaQpCount = 4;
constexpr uint32_t kActiveUdmaQpIndices[kMaxActiveUdmaQpCount] = {0, 1, 2, 4};
constexpr uint32_t kPeerCreditFlagSlot = 5;
static_assert(kActiveUdmaQpIndices[kMaxActiveUdmaQpCount - 1] < kMaxCreatedUdmaQpCount);
static_assert(kPeerCreditFlagSlot < kMaxCreatedUdmaQpCount);
static_assert(kPeerCreditFlagSlot > kActiveUdmaQpIndices[kMaxActiveUdmaQpCount - 1]);

// Batch data puts with relaxed ordering and request a CQE only on submission.
// A strongly ordered flag on each QP publishes the preceding writes.
// SHMEM exposes these configuration types only to the device and kernel tests.
#if defined(__CCE_AICORE__) || defined(__CCE_KT_TEST__)
inline constexpr aclshmemx_udma_op_config_t kUdmaDataRoNoCqeConfig{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUdmaDataRoCqeConfig{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
inline constexpr aclshmemx_udma_op_config_t kUdmaSyncSoCqeConfig{1U, 0U, 0U, ACLSHMEMX_UDMA_ODR_SO};
#endif

constexpr uint32_t kUdmaWqeScratchBytes = kUdmaWqeBatchSize * kUdmaWqeBytes;
// A SIMT block owns one 512-byte window of route weights.
constexpr uint32_t kWeightGmConflictGroupBytes = 512;
constexpr uint32_t kWeightsPerGmConflictGroup = kWeightGmConflictGroupBytes / sizeof(float);
constexpr uint32_t kWeightSimtThreadCount = kWeightsPerGmConflictGroup;
// Epilogue metadata and local copies use separate UB tiles.
constexpr uint32_t kMteUbBytes          = 16 * 1024;
constexpr uint32_t kLocalCopyTileBytes  = 16 * 1024;
constexpr uint32_t slotChunkCount = 8192;
constexpr uint32_t kSlotTensorBytes = slotChunkCount * sizeof(int32_t);
constexpr uint32_t kSlotCompareMaskBytes = ((slotChunkCount / 8 + 31) / 32) * 32;
constexpr uint32_t kSlotSelectUbBytes = 4 * kSlotTensorBytes + kSlotCompareMaskBytes;
constexpr uint32_t kDuplicateHiddenStageBytes = 65504;
constexpr uint32_t kDuplicateHiddenStagingBytes = 2 * kDuplicateHiddenStageBytes;
constexpr uint32_t kDuplicateGroupFields = 3;
constexpr uint32_t kDuplicateGroupStagingBytes = kMteUbBytes;
constexpr uint32_t kDuplicateLoffStagingBytes = kLocalCopyTileBytes;
constexpr uint32_t kDuplicateGroupsPerTile =
    kDuplicateGroupStagingBytes / (kDuplicateGroupFields * sizeof(int32_t));
constexpr uint32_t kAivUbCapacityBytes = 192 * 1024;
constexpr uint32_t kMaxDispatchGroupWidth = 16;
// 128P production topology: two 64P frames, each laid out as 8 direct-link
// rows x 8 columns.  A dispatch group is one 4-row x 4-column tile,
// so each frame contains two row blocks x two left/right sides = four groups.
constexpr uint32_t kDispatchFrameCount = 2;
constexpr uint32_t kDispatchRanksPerFrame = 64;
constexpr uint32_t kDispatchRanksPerDirectRow = 8;
constexpr uint32_t kDispatchRowsPerFrame = 8;
constexpr uint32_t kDispatchGroupRows = 4;
constexpr uint32_t kDispatchGroupColumns = 4;
constexpr uint32_t kDispatchGroupRowBlocks =
    kDispatchRowsPerFrame / kDispatchGroupRows;
constexpr uint32_t kDispatchGroupSides =
    kDispatchRanksPerDirectRow / kDispatchGroupColumns;
constexpr uint32_t kDispatchGroupsPerFrame =
    kDispatchGroupRowBlocks * kDispatchGroupSides;
constexpr uint32_t kTwoFrameDispatchWorldSize =
    kDispatchFrameCount * kDispatchRanksPerFrame;

constexpr int64_t kPeerSyncFlagBytes = 512;
constexpr int64_t kPeerSyncSlotBytes = kMaxCreatedUdmaQpCount * kPeerSyncFlagBytes;
constexpr int64_t kRankSyncSlotBytes = kMaxDispatchGroupWidth * kPeerSyncSlotBytes;
constexpr uint32_t kMaxDispatchAivCount = 32;
constexpr int64_t kGroupSyncFlagBytes = 512;
constexpr uint32_t kGroupSyncRoundCount = 4;
constexpr uint32_t kGroupSyncPhasesPerGroup = 2;
constexpr uint32_t kGroupSyncCompletionPhase = 0;
constexpr uint32_t kGroupSyncDonePhase = 1;
constexpr int32_t kStrictGroupSyncMaxWorldSize = 64;
static_assert(kPeerSyncFlagBytes >= sizeof(uint64_t));
static_assert(kPeerSyncFlagBytes % sizeof(uint64_t) == 0);
static_assert(kGroupSyncFlagBytes >= sizeof(uint64_t));
static_assert(kGroupSyncFlagBytes % sizeof(uint64_t) == 0);
static_assert(kMaxDispatchGroupWidth % 2 == 0);
static_assert(kMaxDispatchAivCount > kMaxDispatchGroupWidth);
static_assert((1U << kGroupSyncRoundCount) >= kMaxDispatchGroupWidth);
static_assert(kDispatchGroupRows * kDispatchGroupColumns == kMaxDispatchGroupWidth);
static_assert(
    kDispatchRowsPerFrame * kDispatchRanksPerDirectRow == kDispatchRanksPerFrame);
static_assert(
    kDispatchGroupsPerFrame * kMaxDispatchGroupWidth == kDispatchRanksPerFrame);
static_assert(kDispatchGroupRowBlocks == 2);
static_assert(kDispatchGroupSides == 2);
static_assert(kDispatchGroupsPerFrame == 4);
static_assert(kTwoFrameDispatchWorldSize == 128);
static_assert(kWeightGmConflictGroupBytes % sizeof(float) == 0);
static_assert(kWeightSimtThreadCount == 128);
static_assert(kDuplicateHiddenStagingBytes <= kSlotSelectUbBytes);
// Reserve 8 KiB of UB for SIMT immediate data.
static_assert(kUdmaWqeScratchBytes + kMteUbBytes + kLocalCopyTileBytes + kSlotSelectUbBytes <=
    kAivUbCapacityBytes - 8 * 1024);

constexpr uint32_t kVectorSlotSelectCountAlign = 64;
// Dispatch counts payload bytes in 16-bit units, including packed MXFP8 rows.
using DataType = uint16_t;
// Split chunks 3:1 for two QPs and round-robin for all other queue counts.
__aicore__ inline uint32_t GetChunkQpSlot(int64_t chunk_index, uint32_t active_qp_count)
{
    if (active_qp_count == 2) {
        return chunk_index % 4 == 3 ? 1U : 0U;
    }
    return static_cast<uint32_t>(chunk_index % active_qp_count);
}

// Isolate each (AIV, QP) completion flag in a 512-byte region.
__aicore__ inline __gm__ uint64_t *GetPeerCompletionFlag(
    int32_t src_rank, uint32_t peer_rank_index, uint32_t qp_idx, __gm__ uint8_t *sync_buffer)
{
    return reinterpret_cast<__gm__ uint64_t *>(
        sync_buffer +
        static_cast<int64_t>(src_rank) * kRankSyncSlotBytes +
        static_cast<int64_t>(peer_rank_index) * kPeerSyncSlotBytes +
        qp_idx * kPeerSyncFlagBytes);
}

// Each active AIV uses its own credit slot.
__aicore__ inline __gm__ uint64_t *GetPeerCreditFlag(
    int32_t src_rank, uint32_t peer_rank_index, __gm__ uint8_t *sync_buffer)
{
    return reinterpret_cast<__gm__ uint64_t *>(
        sync_buffer +
        static_cast<int64_t>(src_rank) * kRankSyncSlotBytes +
        static_cast<int64_t>(peer_rank_index) * kPeerSyncSlotBytes +
        kPeerCreditFlagSlot * kPeerSyncFlagBytes);
}

// Encode both the launch and group generation to reject stale credits.
__aicore__ inline uint64_t GetPeerCreditToken(uint64_t magic, uint32_t group, uint32_t group_count)
{
    return magic * (static_cast<uint64_t>(group_count) + 1U) + group + 1U;
}

__aicore__ inline __gm__ uint64_t *GetGroupSyncFlag(
    uint32_t aiv_index, uint32_t round, __gm__ uint8_t *group_sync_buffer)
{
    const int64_t flag_index = static_cast<int64_t>(aiv_index) * kGroupSyncRoundCount + round;
    return reinterpret_cast<__gm__ uint64_t *>(group_sync_buffer + flag_index * kGroupSyncFlagBytes);
}

// Tokens increase across initialization and the completion and done phases of each group.
__aicore__ inline uint64_t GetGroupSyncInitToken(uint64_t magic, uint32_t group_count)
{
    const uint64_t token_count = static_cast<uint64_t>(group_count) * kGroupSyncPhasesPerGroup + 1U;
    return magic * token_count + 1U;
}

__aicore__ inline uint64_t GetGroupSyncPhaseToken(
    uint64_t magic, uint32_t group, uint32_t group_count, uint32_t phase)
{
    const uint64_t token_count = static_cast<uint64_t>(group_count) * kGroupSyncPhasesPerGroup + 1U;
    const uint64_t group_token_offset =
        static_cast<uint64_t>(group) * kGroupSyncPhasesPerGroup + phase + 2U;
    return magic * token_count + group_token_offset;
}

// Each dissemination round doubles the reach. Four rounds cover up to 16 AIVs.
__aicore__ inline void SyncActiveAivs(uint32_t aiv_index, uint32_t active_aiv_count,
    uint64_t sync_token, __gm__ uint8_t *group_sync_buffer)
{
    uint32_t distance = 1U;
    uint32_t round = 0U;
    while (distance < active_aiv_count) {
        const uint32_t next_aiv = (aiv_index + distance) % active_aiv_count;
        __gm__ uint64_t *next_flag = GetGroupSyncFlag(next_aiv, round, group_sync_buffer);
        *next_flag = sync_token;
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(next_flag));

        // A faster peer may already have published the next generation.
        aclshmem_uint64_wait_until(
            GetGroupSyncFlag(aiv_index, round, group_sync_buffer), ACLSHMEM_CMP_GE, sync_token);
        distance <<= 1U;
        ++round;
    }
}

__aicore__ inline uint32_t GetDispatchGroupWidth(int32_t world_size)
{
    return world_size < static_cast<int32_t>(kMaxDispatchGroupWidth) ?
        static_cast<uint32_t>(world_size) : kMaxDispatchGroupWidth;
}

// The first group_width AIVs own the peer queues, leaving AIVs for local scatter.
__aicore__ inline bool CanUseGroupFlowControl(int32_t world_size, int64_t aiv_count)
{
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    return world_size >= 2 && world_size % 2 == 0 &&
        static_cast<uint32_t>(world_size) % group_width == 0 &&
        aiv_count == static_cast<int64_t>(kMaxDispatchAivCount) &&
        static_cast<int64_t>(group_width) < aiv_count;
}

__aicore__ inline bool UseTwoFrameDispatchSchedule(int32_t world_size)
{
    return world_size == static_cast<int32_t>(kTwoFrameDispatchWorldSize);
}

// The 128-rank schedule runs four subrounds per destination frame.
__aicore__ inline uint32_t GetDispatchFrameToggle(uint32_t group)
{
    return group / kDispatchGroupsPerFrame;
}

__aicore__ inline uint32_t GetDispatchFrameSubround(uint32_t group)
{
    return group % kDispatchGroupsPerFrame;
}

__aicore__ inline int32_t BuildTwoFrameDispatchRank(
    uint32_t frame, uint32_t group_row, uint32_t group_side, uint32_t group_rank_index)
{
    const uint32_t lane_row = group_rank_index / kDispatchGroupColumns;
    const uint32_t lane_column = group_rank_index % kDispatchGroupColumns;
    const uint32_t row = group_row * kDispatchGroupRows + lane_row;
    const uint32_t column = group_side * kDispatchGroupColumns + lane_column;
    return static_cast<int32_t>(
        frame * kDispatchRanksPerFrame + row * kDispatchRanksPerDirectRow + column);
}

// Index ranks within a 4x4 tile at 128 ranks and across the two world halves otherwise.
__aicore__ inline uint32_t GetGroupRankIndex(int32_t rank, int32_t world_size)
{
    if (UseTwoFrameDispatchSchedule(world_size)) {
        const uint32_t local_rank = static_cast<uint32_t>(rank) % kDispatchRanksPerFrame;
        const uint32_t row = local_rank / kDispatchRanksPerDirectRow;
        const uint32_t column = local_rank % kDispatchRanksPerDirectRow;
        // Use the same row-major lane order as BuildTwoFrameDispatchRank for peer flags.
        return (row % kDispatchGroupRows) * kDispatchGroupColumns +
            column % kDispatchGroupColumns;
    }

    const int32_t half_world_size = world_size / 2;
    const uint32_t half_group_width = GetDispatchGroupWidth(world_size) / 2;
    return static_cast<uint32_t>(rank / half_world_size) * half_group_width +
        static_cast<uint32_t>(rank % static_cast<int32_t>(half_group_width));
}

// Each round maps every destination group to exactly one source group.
__aicore__ inline int32_t GetGroupDstRank(
    int32_t rank, int32_t world_size, uint32_t group, uint32_t group_rank_index)
{
    if (UseTwoFrameDispatchSchedule(world_size)) {
        const uint32_t source_frame = static_cast<uint32_t>(rank) / kDispatchRanksPerFrame;
        const uint32_t local_rank = static_cast<uint32_t>(rank) % kDispatchRanksPerFrame;
        const uint32_t source_row = local_rank / kDispatchRanksPerDirectRow;
        const uint32_t source_column = local_rank % kDispatchRanksPerDirectRow;
        const uint32_t source_group_row = source_row / kDispatchGroupRows;
        const uint32_t source_group_side = source_column / kDispatchGroupColumns;

        // Each frame contains four groups. The subround selects a row block and a side.
        const uint32_t frame_toggle = GetDispatchFrameToggle(group);
        const uint32_t subround = GetDispatchFrameSubround(group);

        const uint32_t group_row_delta = subround / 2U;
        const uint32_t group_side_delta = subround % 2U;

        // Opposite sides alternate between local and remote frames in opposite phases
        // to spread traffic across both link tiers.
        const uint32_t destination_frame =
            source_frame ^ source_group_side ^ frame_toggle;
        const uint32_t destination_group_row =
            (source_group_row + group_row_delta) % kDispatchGroupRowBlocks;
        const uint32_t destination_group_side = source_group_side ^ group_side_delta;

        return BuildTwoFrameDispatchRank(
            destination_frame, destination_group_row, destination_group_side, group_rank_index);
    }

    const int32_t half_world_size = world_size / 2;
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    const uint32_t half_group_width = group_width / 2;
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;
    const uint32_t rank_group = static_cast<uint32_t>(rank % half_world_size) /
        half_group_width;
    const uint32_t peer_group = (rank_group + group) % group_count;
    return static_cast<int32_t>(group_rank_index / half_group_width) * half_world_size +
        static_cast<int32_t>(peer_group * half_group_width + group_rank_index % half_group_width);
}

// Invert the destination mapping so completion and credit slots identify the same peer.
__aicore__ inline int32_t GetGroupIncomingPeer(
    int32_t rank, int32_t world_size, uint32_t group, uint32_t group_rank_index)
{
    if (UseTwoFrameDispatchSchedule(world_size)) {
        const uint32_t destination_frame = static_cast<uint32_t>(rank) / kDispatchRanksPerFrame;
        const uint32_t local_rank = static_cast<uint32_t>(rank) % kDispatchRanksPerFrame;
        const uint32_t destination_row = local_rank / kDispatchRanksPerDirectRow;
        const uint32_t destination_column = local_rank % kDispatchRanksPerDirectRow;
        const uint32_t destination_group_row = destination_row / kDispatchGroupRows;
        const uint32_t destination_group_side = destination_column / kDispatchGroupColumns;

        const uint32_t frame_toggle = GetDispatchFrameToggle(group);
        const uint32_t subround = GetDispatchFrameSubround(group);
        const uint32_t group_row_delta = subround / 2U;
        const uint32_t group_side_delta = subround % 2U;
        // Recover the source side before undoing the frame selection.
        const uint32_t source_group_side = destination_group_side ^ group_side_delta;
        const uint32_t source_group_row =
            (destination_group_row + kDispatchGroupRowBlocks - group_row_delta) %
            kDispatchGroupRowBlocks;
        const uint32_t source_frame =
            destination_frame ^ source_group_side ^ frame_toggle;

        return BuildTwoFrameDispatchRank(
            source_frame, source_group_row, source_group_side, group_rank_index);
    }

    const int32_t half_world_size = world_size / 2;
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    const uint32_t half_group_width = group_width / 2;
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;

    const uint32_t rank_group = static_cast<uint32_t>(rank % half_world_size) / half_group_width;
    const uint32_t incoming_group = (rank_group + group_count - group % group_count) % group_count;

    return static_cast<int32_t>(group_rank_index / half_group_width) * half_world_size +
        static_cast<int32_t>(incoming_group * half_group_width + group_rank_index % half_group_width);
}

// Grant the next incoming peer credit once the current group completes.
__aicore__ inline int32_t GetNextGroupCreditPeer(
    int32_t rank, int32_t world_size, uint32_t group, uint32_t group_rank_index)
{
    return GetGroupIncomingPeer(rank, world_size, group + 1U, group_rank_index);
}

__aicore__ inline void CopyLocalBytes(GM_ADDR destination_gm, GM_ADDR source_gm, int64_t bytes,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &copy_buffer)
{
    AscendC::LocalTensor<uint8_t> local_tensor = copy_buffer.Get<uint8_t>();
    AscendC::GlobalTensor<uint8_t> source_tensor;
    AscendC::GlobalTensor<uint8_t> destination_tensor;
    source_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source_gm), bytes);
    destination_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(destination_gm), bytes);

    for (int64_t copied_bytes = 0; copied_bytes < bytes; copied_bytes += kLocalCopyTileBytes) {
        int64_t current_tile_bytes = bytes - copied_bytes;
        if (current_tile_bytes > static_cast<int64_t>(kLocalCopyTileBytes)) {
            current_tile_bytes = kLocalCopyTileBytes;
        }
        AscendC::DataCopyPadExtParams<uint8_t> pad_parameters {false, 0, 0, 0};
        AscendC::DataCopyExtParams copy_parameters {
            1, static_cast<uint32_t>(current_tile_bytes), 0, 0, 0};
        AscendC::DataCopyPad(local_tensor, source_tensor[copied_bytes], copy_parameters, pad_parameters);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(destination_tensor[copied_bytes], local_tensor, copy_parameters);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void DispatchSplitRange(int64_t total, int64_t part_count, int64_t part_index,
    int64_t &range_begin, int64_t &range_end)
{
    if (total <= 0 || part_count <= 0 || part_index < 0 || part_index >= part_count) {
        range_begin = 0;
        range_end = 0;
        return;
    }
    const int64_t base_count = total / part_count;
    const int64_t remainder = total - base_count * part_count;
    range_begin = part_index * base_count + (part_index < remainder ? part_index : remainder);
    range_end = range_begin + base_count + (part_index < remainder ? 1 : 0);
}

// Assign whole 512-byte windows so adjacent AIVs never split a weight group.
__aicore__ inline void DispatchSplitWeightRange(int64_t total, int64_t part_count, int64_t part_index,
    int64_t &range_begin, int64_t &range_end)
{
    const int64_t group_size = static_cast<int64_t>(kWeightsPerGmConflictGroup);
    const int64_t group_count = total > 0 ? total / group_size + (total % group_size != 0 ? 1 : 0) : 0;
    int64_t group_begin = 0;
    int64_t group_end = 0;
    DispatchSplitRange(group_count, part_count, part_index, group_begin, group_end);
    range_begin = group_begin * group_size;
    range_end = group_end * group_size;
    if (range_begin > total) {
        range_begin = total;
    }
    if (range_end > total) {
        range_end = total;
    }
}

__aicore__ inline void CopyGmInt32ToUb(AscendC::LocalTensor<int32_t> destination_ub,
    __gm__ int32_t *source_gm, uint32_t element_count)
{
    AscendC::GlobalTensor<int32_t> source_tensor;
    source_tensor.SetGlobalBuffer(source_gm, element_count);
    AscendC::DataCopyParams copy_parameters {
        1, static_cast<uint16_t>(element_count * sizeof(int32_t)), 0, 0};
    AscendC::DataCopyPad(
        destination_ub, source_tensor, copy_parameters, AscendC::DataCopyPadParams {});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
}

__aicore__ inline void CopyGmBytesToUb(AscendC::LocalTensor<uint8_t> destination_ub,
    GM_ADDR source_gm, uint32_t bytes, AscendC::TEventID event_id)
{
    AscendC::GlobalTensor<uint8_t> source_tensor;
    source_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(source_gm), bytes);
    AscendC::DataCopyPadExtParams<uint8_t> pad_parameters {false, 0, 0, 0};
    AscendC::DataCopyExtParams copy_parameters {1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(destination_ub, source_tensor, copy_parameters, pad_parameters);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(event_id);
}

__aicore__ inline void IssueUbBytesToGm(GM_ADDR destination_gm,
    AscendC::LocalTensor<uint8_t> source_ub, uint32_t bytes)
{
    AscendC::GlobalTensor<uint8_t> destination_tensor;
    destination_tensor.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(destination_gm), bytes);
    AscendC::DataCopyExtParams copy_parameters {1, bytes, 0, 0, 0};
    AscendC::DataCopyPad(destination_tensor, source_ub, copy_parameters);
}

// Initialize local flags before any worker can start the peer protocol.
__aicore__ inline void PrepareTokenScatterPeerSignals(int32_t current_rank,
    uint32_t group_rank_index, uint64_t magic, uint32_t active_qp_count,
    uint32_t active_aiv_count, uint32_t group_count,
    __gm__ uint8_t *sync_buffer, __gm__ uint8_t *group_sync_buffer)
{
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        __gm__ uint64_t *signal_flag = GetPeerCompletionFlag(current_rank, group_rank_index, qp_idx, sync_buffer);
        *signal_flag = magic;
        dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(signal_flag));
    }
    __gm__ uint64_t *credit_flag = GetPeerCreditFlag(current_rank, group_rank_index, sync_buffer);
    *credit_flag = 0;
    dcci_cacheline(reinterpret_cast<__gm__ uint8_t *>(credit_flag));

    SyncActiveAivs(group_rank_index, active_aiv_count,
        GetGroupSyncInitToken(magic, group_count), group_sync_buffer);
}

__aicore__ inline void WaitPeerCredit(uint32_t group, int32_t dst_rank,
    int32_t current_rank, uint32_t current_rank_index, uint64_t magic,
    uint32_t group_count, __gm__ uint8_t *sync_buffer)
{
    // Self copies consume no remote receive credit.
    if (dst_rank == current_rank) {
        return;
    }
    const uint64_t credit_token = GetPeerCreditToken(magic, group, group_count);
    aclshmem_uint64_wait_until(
        GetPeerCreditFlag(dst_rank, current_rank_index, sync_buffer), ACLSHMEM_CMP_EQ, credit_token);
}

__aicore__ inline void WaitPeerCompletionSignal(int32_t incoming_peer,
    uint32_t current_rank_index, uint64_t magic, uint32_t active_qp_count,
    __gm__ uint8_t *sync_buffer)
{
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        aclshmem_uint64_wait_until(
            GetPeerCompletionFlag(incoming_peer, current_rank_index, qp_idx, sync_buffer),
            ACLSHMEM_CMP_EQ, magic);
    }
}

__aicore__ inline void PublishPeerCompletionSignal(int32_t dst_rank,
    int32_t current_rank, uint32_t group_rank_index, uint32_t active_qp_count,
    __gm__ uint8_t *sync_buffer, __ubuf__ uint8_t *udma_wqe_buffer)
{
    // A strongly ordered put on each QP publishes its relaxed data puts.
    for (uint32_t i = 0; i < active_qp_count; ++i) {
        const uint32_t qp_idx = kActiveUdmaQpIndices[i];
        __gm__ uint64_t *signal_flag = GetPeerCompletionFlag(
            current_rank, group_rank_index, qp_idx, sync_buffer);

        if (dst_rank == current_rank) {
            continue;
        }
        aclshmemx_udma_qp_put_nbi<uint64_t, PIPE_MTE3, kUdmaSyncSoCqeConfig>(
            signal_flag, signal_flag, reinterpret_cast<__ubuf__ uint64_t *>(udma_wqe_buffer),
            1, dst_rank, qp_idx, EVENT_ID0);
    }
}

__aicore__ inline void PublishNextPeerCredit(uint32_t group,
    int32_t current_rank, int32_t world_size, uint32_t group_rank_index,
    uint64_t magic, uint32_t group_count, __gm__ uint8_t *sync_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    const int32_t next_peer = GetNextGroupCreditPeer(
        current_rank, world_size, group, group_rank_index);
    if (next_peer == current_rank) {
        return;
    }

    constexpr uint32_t credit_word_count = kPeerSyncFlagBytes / sizeof(uint64_t);
    const uint64_t next_credit_token = GetPeerCreditToken(magic, group + 1U, group_count);
    // Reuse the local copy tile to build the credit flag.
    AscendC::LocalTensor<uint64_t> credit_local = local_copy_buffer.Get<uint64_t>();
    // Write the full region to avoid contention with adjacent flags.
    for (uint32_t i = 0; i < credit_word_count; ++i) {
        credit_local.SetValue(i, i == 0U ? next_credit_token : 0U);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    __gm__ uint64_t *local_credit = GetPeerCreditFlag(current_rank, group_rank_index, sync_buffer);
    __gm__ uint64_t *remote_credit = reinterpret_cast<__gm__ uint64_t *>(
        aclshmem_ptr(local_credit, next_peer));
    AscendC::GlobalTensor<uint64_t> remote_credit_tensor;
    remote_credit_tensor.SetGlobalBuffer(remote_credit, credit_word_count);
    AscendC::DataCopy(remote_credit_tensor, credit_local, credit_word_count);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline void CompleteTokenScatterPeerWithSignal(uint32_t group, int32_t dst_rank,
    int32_t current_rank, int32_t world_size, uint32_t group_rank_index,
    uint32_t current_rank_index, uint64_t magic, uint32_t active_qp_count, bool enable_strict_group_sync,
    __gm__ uint8_t *sync_buffer, __gm__ uint8_t *group_sync_buffer,
    __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer)
{
    const uint32_t active_aiv_count = GetDispatchGroupWidth(world_size);
    const uint32_t group_count = static_cast<uint32_t>(world_size) / active_aiv_count;
    PublishPeerCompletionSignal(
        dst_rank, current_rank, group_rank_index, active_qp_count, sync_buffer, udma_wqe_buffer);

    // The AIV index selects the incoming peer. Our lane selects the sender's flag slot.
    const int32_t incoming_peer = GetGroupIncomingPeer(current_rank, world_size, group, group_rank_index);
    WaitPeerCompletionSignal(
        incoming_peer, current_rank_index, magic, active_qp_count, sync_buffer);

    // In lockstep mode all local workers must finish before any can issue new credit.
    if (enable_strict_group_sync) {
        SyncActiveAivs(group_rank_index, active_aiv_count,
            GetGroupSyncPhaseToken(magic, group, group_count, kGroupSyncCompletionPhase),
            group_sync_buffer);
    }

    if (group + 1U < group_count) {
        PublishNextPeerCredit(
            group, current_rank, world_size, group_rank_index, magic, group_count,
            sync_buffer, local_copy_buffer);
    }

    if (dst_rank != current_rank) {
        // Drain outgoing CQEs only after incoming completion and any credit handoff.
        for (uint32_t qp_i = 0; qp_i < active_qp_count; ++qp_i) {
            aclshmemx_udma_qp_quiet(dst_rank, kActiveUdmaQpIndices[qp_i]);
        }
    }

    // Above 64 ranks, the protocol lets AIVs progress independently.
    if (enable_strict_group_sync) {
        SyncActiveAivs(group_rank_index, active_aiv_count,
            GetGroupSyncPhaseToken(magic, group, group_count, kGroupSyncDonePhase),
            group_sync_buffer);
    }
}

// Select primary routes in UB and batch token writes to each peer.
__aicore__ inline void DispatchScatterToken(
    GM_ADDR hidden_gm,
    GM_ADDR dst_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR sync_buffer_gm,
    int64_t num_tokens, int64_t hidden_dim, int64_t num_topk,
    int64_t nvs_slots, uint64_t magic,
    uint32_t active_qp_count,
    __ubuf__ uint8_t *udma_wqe_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &slot_select_buffer)
{
    __gm__ uint8_t *hidden = reinterpret_cast<__gm__ uint8_t *>(hidden_gm);
    __gm__ int32_t *encoded_destinations = reinterpret_cast<__gm__ int32_t *>(dst_gm);
    // route_count is the *walk bound* (real routed rows); nvs_slots is the
    // dst decode stride (capacity S*K chunk geometry). They differ once the
    // host passes num_valid_tokens < S.
    const int64_t route_count = num_tokens * num_topk;
    const int64_t hidden_row_bytes = hidden_dim * sizeof(DataType);
    __gm__ uint8_t *hidden_window = reinterpret_cast<__gm__ uint8_t *>(hidden_buf_gm);
    __gm__ uint8_t *sync_buffer = reinterpret_cast<__gm__ uint8_t *>(sync_buffer_gm);
    const int64_t aiv_index = AscendC::GetBlockIdx();
    const int32_t current_rank = aclshmem_my_pe();
    const int32_t world_size = aclshmem_n_pes();
    const uint32_t group_width = GetDispatchGroupWidth(world_size);
    const uint32_t group_count = static_cast<uint32_t>(world_size) / group_width;
    // Local barrier flags follow the peer control region.
    __gm__ uint8_t *group_sync_buffer =
        sync_buffer + static_cast<uint64_t>(world_size) * kRankSyncSlotBytes;
    const uint32_t group_rank_index = static_cast<uint32_t>(aiv_index) % group_width;
    const uint32_t current_rank_index = GetGroupRankIndex(current_rank, world_size);
    const bool enable_strict_group_sync = world_size <= kStrictGroupSyncMaxWorldSize;

    PrepareTokenScatterPeerSignals(
        current_rank, group_rank_index, magic, active_qp_count,
        group_width, group_count, sync_buffer, group_sync_buffer);

    // Keep selected indices separate from the original destinations.
    const uint32_t tensor_bytes = slotChunkCount * sizeof(int32_t);
    const uint32_t compare_mask_bytes = ((slotChunkCount / 8 + 31) / 32) * 32;
    AscendC::LocalTensor<int32_t> dst_local =
        slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, 0);
    // This scratch holds decoded ranks for the shift path, or the upper-bound mask.
    auto decoded_ranks = slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, tensor_bytes);
    auto upper_mask = decoded_ranks.ReinterpretCast<uint8_t>();
    AscendC::LocalTensor<int32_t> route_indices =
        slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, tensor_bytes * 2);
    AscendC::LocalTensor<int32_t> selected_route_indices =
        slot_select_buffer.GetWithOffset<int32_t>(slotChunkCount, tensor_bytes * 3);
    AscendC::LocalTensor<uint8_t> compare_mask =
        slot_select_buffer.GetWithOffset<uint8_t>(compare_mask_bytes, tensor_bytes * 4);

    AscendC::GlobalTensor<int32_t> dst_global;
    dst_global.SetGlobalBuffer(encoded_destinations, route_count);
    const bool power_of_two = (nvs_slots & (nvs_slots - 1)) == 0;
    int32_t slot_shift = 0;
    if (power_of_two) {
        for (int64_t slots = nvs_slots; slots > 1; slots >>= 1) {
            ++slot_shift;
        }
    }

    // The first group needs no credit. Later groups wait for the destination to grant it.
    for (uint32_t group = 0; group < group_count; ++group) {
        const int32_t dst_rank = GetGroupDstRank(current_rank, world_size, group, group_rank_index);
        const int32_t first_slot = static_cast<int32_t>(dst_rank * nvs_slots);
        const int32_t last_slot = static_cast<int32_t>(first_slot + nvs_slots - 1);

        if (group > 0U) {
            WaitPeerCredit(
                group, dst_rank, current_rank, current_rank_index, magic, group_count, sync_buffer);
        }

        for (int64_t chunk_start = 0; dst_rank != current_rank && chunk_start < route_count;
             chunk_start += slotChunkCount) {
            const int64_t chunk_index = chunk_start / static_cast<int64_t>(slotChunkCount);
            const uint32_t qp_slot = GetChunkQpSlot(chunk_index, active_qp_count);
            const uint32_t qp_idx = kActiveUdmaQpIndices[qp_slot];

            const int64_t remaining_count = route_count - chunk_start;
            const uint32_t chunk_count = static_cast<uint32_t>(
                remaining_count > static_cast<int64_t>(slotChunkCount) ? slotChunkCount : remaining_count);
            const uint32_t padded_count =
                ((chunk_count + kVectorSlotSelectCountAlign - 1) /
                kVectorSlotSelectCountAlign) * kVectorSlotSelectCountAlign;

            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::DataCopyExtParams dst_copy_parameters {
                1, static_cast<uint32_t>(chunk_count * sizeof(int32_t)), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> dst_pad_parameters {false, 0, 0, 0};
            AscendC::DataCopyPad(
                dst_local, dst_global[chunk_start], dst_copy_parameters, dst_pad_parameters);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            // A primary belongs to the peer when its encoded slot is in the
            // peer's capacity interval. This also excludes all negative duplicates.
            if (power_of_two) {
                AscendC::ShiftRight(decoded_ranks, dst_local, slot_shift, padded_count);
            } else {
                AscendC::Compares(compare_mask, dst_local, first_slot, AscendC::CMPMODE::GE, padded_count);
                AscendC::Compares(upper_mask, dst_local, last_slot, AscendC::CMPMODE::LE, padded_count);
            }
            AscendC::CreateVecIndex(
                route_indices, static_cast<int32_t>(chunk_start), padded_count);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

            if (power_of_two) {
                AscendC::Compares(compare_mask, decoded_ranks, dst_rank, AscendC::CMPMODE::EQ, padded_count);
            } else {
                auto selected_bits = compare_mask.ReinterpretCast<uint16_t>();
                AscendC::And(selected_bits, selected_bits, upper_mask.ReinterpretCast<uint16_t>(), padded_count / 16);
            }
            AscendC::PipeBarrier<PIPE_V>();
            uint64_t selected_route_count = 0;
            AscendC::GatherMask(selected_route_indices, route_indices,
                compare_mask.ReinterpretCast<uint32_t>(), true, chunk_count,
                {1U, 1U, 0U, 0U}, selected_route_count);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            // One sender owns this peer's compacted routes and batches writes on its QP.
            const uint64_t local_selected_count = selected_route_count;
            aclshmemx_submit_state_t udma_submit_state{};
            aclshmemx_defer_t defer_action(udma_submit_state);
            aclshmemx_submit_t submit_action(udma_submit_state);

            // Defer all but the last WQE so each batch needs a single submission.
            for (uint64_t batch_start = 0; batch_start < local_selected_count; batch_start += kUdmaWqeBatchSize) {
                const uint64_t batch_end = local_selected_count - batch_start > kUdmaWqeBatchSize ?
                    batch_start + kUdmaWqeBatchSize : local_selected_count;

                for (uint64_t selected = batch_start; selected + 1 < batch_end; ++selected) {
                    const int64_t route_index = selected_route_indices.GetValue(selected);
                    const int64_t token_index = route_index / num_topk;
                    const int64_t output_offset =
                        dst_local.GetValue(route_index - chunk_start) - first_slot;
                    __gm__ uint8_t *hidden_destination =
                        hidden_window + output_offset * hidden_row_bytes;
                    __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                    aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoNoCqeConfig>(hidden_destination, hidden_source,
                        udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), dst_rank, qp_idx,
                        EVENT_ID0, defer_action);
                }

                const uint64_t selected = batch_end - 1;
                const int64_t route_index = selected_route_indices.GetValue(selected);
                const int64_t token_index = route_index / num_topk;
                const int64_t output_offset =
                    dst_local.GetValue(route_index - chunk_start) - first_slot;
                __gm__ uint8_t *hidden_destination =
                    hidden_window + output_offset * hidden_row_bytes;
                __gm__ uint8_t *hidden_source = hidden + token_index * hidden_row_bytes;
                aclshmemx_udma_qp_put_nbi<uint8_t, PIPE_MTE3, kUdmaDataRoCqeConfig>(hidden_destination, hidden_source,
                    udma_wqe_buffer, static_cast<uint32_t>(hidden_row_bytes), dst_rank, qp_idx,
                    EVENT_ID0, submit_action);
            }
        }

        CompleteTokenScatterPeerWithSignal(group, dst_rank,
            current_rank, world_size, group_rank_index, current_rank_index,
            magic, active_qp_count, enable_strict_group_sync, sync_buffer, group_sync_buffer,
            udma_wqe_buffer, local_copy_buffer);
    }
}

constexpr uint32_t kScaleScatterThreads = 128;

// Each warp publishes one contiguous group32 scale row. MXFP8 hidden sizes
// are 1024-byte aligned, so every scale row contains whole uint32_t words.
__simt_vf__ __launch_bounds__(kScaleScatterThreads) inline void ScatterScaleRowsVf(
    __gm__ uint32_t *source, __gm__ uint32_t *receive, const __gm__ int32_t *dst,
    uint32_t begin, uint32_t end, uint32_t capacity, uint32_t topk, uint32_t words, uint32_t world)
{
    const auto warp = static_cast<uint32_t>(threadIdx.x) / warpSize;
    for (uint32_t route = begin + warp; route < end; route += kScaleScatterThreads / warpSize) {
        const int32_t encoded = dst[route];
        if (encoded < 0) continue;
        const uint32_t peer = static_cast<uint32_t>(encoded) / capacity;
        if (peer >= world) continue;
        const uint32_t row = static_cast<uint32_t>(encoded) - peer * capacity;
        ::simt::aclshmemx_uint32_put_warp(receive + static_cast<uint64_t>(row) * words,
            source + static_cast<uint64_t>(route / topk) * words, words, static_cast<int32_t>(peer));
    }
    asc_threadfence();
}

__aicore__ inline void ScatterScaleRows(GM_ADDR src, GM_ADDR dst, const __gm__ int32_t *routes,
    uint32_t begin, uint32_t end, uint32_t capacity, uint32_t topk, uint32_t bytes, uint32_t world)
{
    asc_vf_call<ScatterScaleRowsVf>(dim3(kScaleScatterThreads), reinterpret_cast<__gm__ uint32_t*>(src),
        reinterpret_cast<__gm__ uint32_t*>(dst), routes, begin, end, capacity, topk, bytes / sizeof(uint32_t), world);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// Auxiliary AIVs split primary rows by source route. Local activations use
// ordinary GM copies while the dedicated peer workers submit remote WQEs.
template <bool WithScales>
__aicore__ inline void ScatterLocalRowsAndScales(GM_ADDR hidden, GM_ADDR receive, GM_ADDR dst,
    GM_ADDR scales, GM_ADDR scale_plane, int64_t routes, int64_t capacity, int64_t topk,
    uint32_t row_bytes, uint32_t scale_bytes, int32_t rank, int32_t world,
    int64_t worker, int64_t workers, AscendC::LocalTensor<int32_t> indices,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &copy_buffer)
{
    int64_t begin, end;
    DispatchSplitRange(routes, workers, worker, begin, end);
    if constexpr (WithScales) {
        ScatterScaleRows(scales, scale_plane, reinterpret_cast<const __gm__ int32_t*>(dst),
                         begin, end, capacity, topk, scale_bytes, world);
    }
    constexpr int64_t tile_size = kMteUbBytes / sizeof(int32_t);
    for (int64_t tile = begin; tile < end; tile += tile_size) {
        const uint32_t count = static_cast<uint32_t>(end - tile < tile_size ? end - tile : tile_size);
        CopyGmInt32ToUb(indices, reinterpret_cast<__gm__ int32_t*>(dst) + tile, count);
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t encoded = indices.GetValue(i);
            if (encoded < 0) continue;
            const int32_t peer = encoded / capacity;
            const int64_t row = encoded - peer * capacity;
            const int64_t token = (tile + i) / topk;
            if (peer == rank) {
                CopyLocalBytes(receive + row * row_bytes, hidden + token * row_bytes, row_bytes, copy_buffer);
            }
        }
    }
}

// Each SIMT thread writes one route weight directly to its destination.
__simt_vf__ __launch_bounds__(kWeightSimtThreadCount) inline void
DispatchScatterWeightsSimtVf(__gm__ float *weights, __gm__ int32_t *encoded_destinations,
    __gm__ float *weight_window, uint32_t route_begin, uint32_t local_route_count,
    uint32_t route_count, uint32_t route_count_is_power_of_two, uint32_t route_shift,
    uint32_t first_group)
{
    const uint32_t thread_index = static_cast<uint32_t>(threadIdx.x);
    const uint32_t local_group_count =
        (local_route_count + kWeightsPerGmConflictGroup - 1U) / kWeightsPerGmConflictGroup;
    // Stagger the starting window across ranks and AIVs to reduce GM contention.
    for (uint32_t group_order = 0; group_order < local_group_count; ++group_order) {
        uint32_t group_index = first_group + group_order;
        if (group_index >= local_group_count) {
            group_index -= local_group_count;
        }
        const uint32_t local_route_index = group_index * kWeightsPerGmConflictGroup + thread_index;
        if (local_route_index >= local_route_count) {
            continue;
        }

        const uint32_t route_index = route_begin + local_route_index;
        const uint32_t encoded_bits = static_cast<uint32_t>(encoded_destinations[route_index]);
        const uint32_t sign_mask = 0U - (encoded_bits >> 31U);
        const uint32_t flat_destination = encoded_bits ^ sign_mask;
        uint32_t destination_rank = 0;
        uint32_t destination_local_offset = 0;
        if (route_count_is_power_of_two != 0U) {
            destination_rank = flat_destination >> route_shift;
            destination_local_offset = flat_destination & (route_count - 1U);
        } else {
            destination_rank = flat_destination / route_count;
            destination_local_offset = flat_destination - destination_rank * route_count;
        }

        // Unique destinations allow non-atomic stores, including local routes.
        ::simt::aclshmem_float_p(weight_window + destination_local_offset, weights[route_index],
            static_cast<int32_t>(destination_rank));
    }
    // Fence each thread's remote stores before the vector function returns.
    asc_threadfence();
}

// Launch one vector function per AIV and stride over windows of 128 routes.
__aicore__ inline void DispatchScatterWeightsSimt(GM_ADDR weights_gm, GM_ADDR dst_gm,
    GM_ADDR weights_buf_gm, int64_t route_count, int64_t nvs_slots,
    int64_t aiv_index, int64_t aiv_count)
{
    if (route_count <= 0 || aiv_count <= 0 || aiv_index < 0 || aiv_index >= aiv_count) {
        return;
    }

    int64_t route_begin = 0;
    int64_t route_end = 0;
    DispatchSplitWeightRange(route_count, aiv_count, aiv_index, route_begin, route_end);
    if (route_begin >= route_end) {
        return;
    }

    // Decode destinations with the capacity stride. The live route count only bounds iteration.
    const uint32_t nvs_slots_u32 = static_cast<uint32_t>(nvs_slots);
    const uint32_t route_count_is_power_of_two =
        (nvs_slots_u32 & (nvs_slots_u32 - 1U)) == 0U ? 1U : 0U;
    uint32_t route_shift = 0;
    if (route_count_is_power_of_two != 0U) {
        for (uint32_t value = nvs_slots_u32; value > 1U; value >>= 1U) {
            ++route_shift;
        }
    }

    __gm__ float *weights = reinterpret_cast<__gm__ float *>(weights_gm);
    __gm__ int32_t *encoded_destinations = reinterpret_cast<__gm__ int32_t *>(dst_gm);
    __gm__ float *weight_window = reinterpret_cast<__gm__ float *>(weights_buf_gm);
    const int32_t current_rank = aclshmem_my_pe();
    const uint32_t route_begin_u32 = static_cast<uint32_t>(route_begin);
    const uint32_t local_route_count = static_cast<uint32_t>(route_end - route_begin);
    const uint32_t local_group_count =
        (local_route_count + kWeightsPerGmConflictGroup - 1U) / kWeightsPerGmConflictGroup;
    const uint32_t first_group =
        (static_cast<uint32_t>(current_rank) + static_cast<uint32_t>(aiv_index)) % local_group_count;

    asc_vf_call<DispatchScatterWeightsSimtVf>(
        dim3(kWeightSimtThreadCount), weights, encoded_destinations, weight_window,
        route_begin_u32, local_route_count, nvs_slots_u32, route_count_is_power_of_two,
        route_shift, first_group);

    // Make SIMT stores visible before the cross-rank barrier.
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
}

// Double-buffer primary rows in UB while expanding duplicates in the local symmetric window.
template <bool Mxfp8>
__aicore__ inline void DispatchEpilogue(GM_ADDR hidden_buf_gm, GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm, GM_ADDR dup_counts_gm, int64_t route_count, int64_t hidden_dim,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &mte_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &local_copy_buffer,
    AscendC::TBuf<AscendC::QuePosition::VECCALC> &slot_select_buffer)
{
    const int64_t hidden_row_bytes = hidden_dim * sizeof(DataType);
    using namespace ascend_moonep::mxfp8;
    static_assert(kMaxPacketBytes <= kDuplicateHiddenStageBytes);
    const uint32_t scale_bytes = static_cast<uint32_t>(hidden_row_bytes) / kGroup;
    GM_ADDR scales = Mxfp8 ? ScalePlane(hidden_buf_gm, route_count, hidden_row_bytes) : nullptr;
    const int64_t aiv_index = AscendC::GetBlockIdx();
    const int64_t aiv_count = AscendC::GetBlockNum();
    __gm__ int32_t *duplicate_groups = reinterpret_cast<__gm__ int32_t *>(dup_groups_gm);
    __gm__ int32_t *duplicate_local_offsets = reinterpret_cast<__gm__ int32_t *>(dup_loffs_gm);
    __gm__ int32_t *duplicate_counts = reinterpret_cast<__gm__ int32_t *>(dup_counts_gm);
    int64_t number_of_groups = duplicate_counts[0];
    int64_t number_of_duplicate_offsets = duplicate_counts[1];
    if (number_of_groups <= 0 || number_of_duplicate_offsets <= 0) {
        return;
    }
    if (number_of_groups > route_count) {
        number_of_groups = route_count;
    }
    if (number_of_duplicate_offsets > route_count) {
        number_of_duplicate_offsets = route_count;
    }

    int64_t group_begin = 0;
    int64_t group_end = 0;
    DispatchSplitRange(number_of_groups, aiv_count, aiv_index, group_begin, group_end);
    if (group_begin >= group_end) {
        return;
    }

    AscendC::LocalTensor<int32_t> group_stage = mte_buffer.Get<int32_t>();
    AscendC::LocalTensor<int32_t> loff_stage = local_copy_buffer.Get<int32_t>();
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    uint32_t hidden_stage_index = 0;

    for (int64_t tile_begin = group_begin; tile_begin < group_end;) {
        int64_t tile_count = group_end - tile_begin;
        if (tile_count > static_cast<int64_t>(kDuplicateGroupsPerTile)) {
            tile_count = kDuplicateGroupsPerTile;
        }
        CopyGmInt32ToUb(group_stage,
            duplicate_groups + tile_begin * kDuplicateGroupFields,
            static_cast<uint32_t>(tile_count * kDuplicateGroupFields));

        int64_t loff_span_begin = number_of_duplicate_offsets;
        int64_t loff_span_end = 0;
        for (int64_t local_group_index = 0; local_group_index < tile_count; ++local_group_index) {
            const uint32_t group_offset = static_cast<uint32_t>(local_group_index * kDuplicateGroupFields);
            const int32_t primary_local_offset = group_stage.GetValue(group_offset);
            const int32_t duplicate_list_begin = group_stage.GetValue(group_offset + 1);
            int64_t duplicate_count = group_stage.GetValue(group_offset + 2);
            if (primary_local_offset < 0 || duplicate_list_begin < 0 || duplicate_count <= 0 ||
                primary_local_offset >= route_count || duplicate_list_begin >= number_of_duplicate_offsets) {
                continue;
            }
            const int64_t available_duplicates = number_of_duplicate_offsets - duplicate_list_begin;
            if (duplicate_count > available_duplicates) {
                duplicate_count = available_duplicates;
            }
            if (duplicate_list_begin < loff_span_begin) {
                loff_span_begin = duplicate_list_begin;
            }
            const int64_t duplicate_list_end = duplicate_list_begin + duplicate_count;
            if (duplicate_list_end > loff_span_end) {
                loff_span_end = duplicate_list_end;
            }
        }

        const int64_t loff_span = loff_span_end > loff_span_begin ?
            loff_span_end - loff_span_begin : 0;
        const bool stage_duplicate_offsets = loff_span > 0 &&
            loff_span <= static_cast<int64_t>(kDuplicateLoffStagingBytes / sizeof(int32_t));
        if (stage_duplicate_offsets) {
            CopyGmInt32ToUb(loff_stage, duplicate_local_offsets + loff_span_begin,
                static_cast<uint32_t>(loff_span));
        }

        for (int64_t local_group_index = 0; local_group_index < tile_count; ++local_group_index) {
            const uint32_t group_offset = static_cast<uint32_t>(local_group_index * kDuplicateGroupFields);
            const int32_t primary_local_offset = group_stage.GetValue(group_offset);
            const int32_t duplicate_list_begin = group_stage.GetValue(group_offset + 1);
            int64_t duplicate_count = group_stage.GetValue(group_offset + 2);
            if (primary_local_offset < 0 || duplicate_list_begin < 0 || duplicate_count <= 0 ||
                primary_local_offset >= route_count || duplicate_list_begin >= number_of_duplicate_offsets) {
                continue;
            }
            const int64_t available_duplicates = number_of_duplicate_offsets - duplicate_list_begin;
            if (duplicate_count > available_duplicates) {
                duplicate_count = available_duplicates;
            }

            GM_ADDR primary_hidden_row =
                hidden_buf_gm + static_cast<int64_t>(primary_local_offset) * hidden_row_bytes;
            for (int64_t hidden_offset_bytes = 0; hidden_offset_bytes < hidden_row_bytes;
                hidden_offset_bytes += kDuplicateHiddenStageBytes) {
                int64_t current_hidden_bytes = hidden_row_bytes - hidden_offset_bytes;
                if (current_hidden_bytes > static_cast<int64_t>(kDuplicateHiddenStageBytes)) {
                    current_hidden_bytes = kDuplicateHiddenStageBytes;
                }
                const AscendC::TEventID event_id = hidden_stage_index == 0 ? EVENT_ID0 : EVENT_ID1;
                AscendC::LocalTensor<uint8_t> hidden_stage = slot_select_buffer.GetWithOffset<uint8_t>(
                    kDuplicateHiddenStageBytes, hidden_stage_index * kDuplicateHiddenStageBytes);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
                CopyGmBytesToUb(hidden_stage, primary_hidden_row + hidden_offset_bytes,
                    static_cast<uint32_t>(current_hidden_bytes), event_id);

                if constexpr (Mxfp8) {
                    CopyGmBytesToUb(hidden_stage[hidden_row_bytes],
                        scales + static_cast<int64_t>(primary_local_offset) * scale_bytes, scale_bytes, event_id);
                }
                for (int64_t duplicate_index = 0; duplicate_index < duplicate_count; ++duplicate_index) {
                    const int64_t loff_index = duplicate_list_begin + duplicate_index;
                    const int32_t duplicate_local_offset = stage_duplicate_offsets ?
                        loff_stage.GetValue(static_cast<uint32_t>(loff_index - loff_span_begin)) :
                        duplicate_local_offsets[loff_index];
                    if (duplicate_local_offset < 0 || duplicate_local_offset >= route_count) {
                        continue;
                    }
                    GM_ADDR duplicate_hidden_chunk = hidden_buf_gm +
                        static_cast<int64_t>(duplicate_local_offset) * hidden_row_bytes + hidden_offset_bytes;
                    IssueUbBytesToGm(duplicate_hidden_chunk, hidden_stage,
                        static_cast<uint32_t>(current_hidden_bytes));
                    if constexpr (Mxfp8) {
                        IssueUbBytesToGm(scales + static_cast<int64_t>(duplicate_local_offset) * scale_bytes,
                            hidden_stage[hidden_row_bytes], scale_bytes);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(event_id);
                hidden_stage_index ^= 1U;
            }
        }

        tile_begin += tile_count;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_ALL>();
}

} // namespace DispatchMoonep

// ============================================================
// Shared UDMA Dispatch implementation for BF16 and fused MXFP8.
// ============================================================

template <bool FusedMxfp8>
__forceinline__ __aicore__ void MoonEPDispatchUdmaKernelImpl(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic,
    GM_ADDR mxfp8_input = nullptr,
    GM_ADDR mxfp8_input_scales = nullptr,
    GM_ADDR mxfp8_output = nullptr,
    GM_ADDR mxfp8_output_scales = nullptr,
    GM_ADDR mxfp8_row_bound = nullptr)
{
    if constexpr (g_coreType == AscendC::AIV) {
        if (hidden_gm == nullptr || weights_gm == nullptr || dst_gm == nullptr ||
            (!FusedMxfp8 && (dup_groups_gm == nullptr || dup_loffs_gm == nullptr || dup_counts_gm == nullptr)) ||
            hidden_buf_gm == nullptr || weights_buf_gm == nullptr ||
            sync_buffer_gm == nullptr) {
            return;
        }

        // Bound the scatter by live rows while keeping the capacity-based destination stride.
        const int64_t num_tokens = tiling.num_valid_tokens != 0
            ? static_cast<int64_t>(tiling.num_valid_tokens)
            : static_cast<int64_t>(tiling.S);
        const int64_t hidden_dim = static_cast<int64_t>(tiling.H);
        const int64_t num_topk = static_cast<int64_t>(tiling.K);
        const uint32_t with_weights = tiling.with_weights;

        if (num_tokens <= 0 || hidden_dim <= 0 || num_topk <= 0) {
            return;
        }

        __gm__ aclshmemi_aiv_udma_info_t* udma_info = aclshmemi_udma_qp_info_fetch();
        const uint32_t qp_num = udma_info->qp_num;
        const uint32_t active_qp_count = tiling.udma_dispatch_qp_count != 0U
            ? tiling.udma_dispatch_qp_count
            : ((qp_num >= 1U && qp_num < DispatchMoonep::kMaxActiveUdmaQpCount) ? qp_num :
               (qp_num == DispatchMoonep::kMaxCreatedUdmaQpCount) ? DispatchMoonep::kMaxActiveUdmaQpCount : 0U);
        if (tiling.udma_dispatch_qp_count != 0U &&
            !((qp_num == 3U && active_qp_count == 2U) ||
              (qp_num == 6U && active_qp_count == 4U))) {
            aclshmemi_kernel_abort("Invalid isolated dispatch QP layout: total=%u active=%u\n",
                                  qp_num, active_qp_count);
            return;
        }

        const int32_t world_size = aclshmem_n_pes();
        const int64_t aiv_count = AscendC::GetBlockNum();
        const int64_t aiv_index = AscendC::GetBlockIdx();
        if (!DispatchMoonep::CanUseGroupFlowControl(world_size, aiv_count) ||
            active_qp_count == 0U || active_qp_count > DispatchMoonep::kMaxActiveUdmaQpCount) {
            return;
        }
        const int64_t token_aiv_count = DispatchMoonep::GetDispatchGroupWidth(world_size);
        const bool token_worker = aiv_index < token_aiv_count;
        const bool auxiliary_worker = !token_worker;
        const int64_t auxiliary_index = aiv_index - token_aiv_count;
        const int64_t auxiliary_count = aiv_count - token_aiv_count;

        AscendC::TPipe pipe;
        AscendC::TBuf<AscendC::TPosition::VECOUT> udma_wqe_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> mte_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> local_copy_buffer;
        AscendC::TBuf<AscendC::QuePosition::VECCALC> slot_select_buffer;
        pipe.InitBuffer(udma_wqe_buffer, DispatchMoonep::kUdmaWqeScratchBytes);
        pipe.InitBuffer(mte_buffer, DispatchMoonep::kMteUbBytes);
        pipe.InitBuffer(local_copy_buffer, DispatchMoonep::kLocalCopyTileBytes);
        pipe.InitBuffer(slot_select_buffer, DispatchMoonep::kSlotSelectUbBytes);
        __ubuf__ uint8_t *udma_wqe =
            reinterpret_cast<__ubuf__ uint8_t *>(udma_wqe_buffer.Get<uint8_t>().GetPhyAddr());

        const int64_t route_count = num_tokens * num_topk;
        // Peers encode destinations using the same capacity even when their live row counts differ.
        const int64_t nvs_slots =
            static_cast<int64_t>(tiling.S) * num_topk;

        using namespace ascend_moonep::mxfp8;
        const uint32_t logical_hidden = FusedMxfp8
            ? LogicalHidden(static_cast<uint32_t>(hidden_dim) * 2U) : 0U;
        if constexpr (FusedMxfp8) {
            // UDMA reads from the registered send workspace, using dense FP8 rows.
            CopyPlane(slot_select_buffer.Get<uint8_t>(), hidden_gm, mxfp8_input,
                      static_cast<uint64_t>(num_tokens) * logical_hidden, static_cast<uint32_t>(aiv_count));
        }
        // All ranks must have initialized their symmetric windows before the first write.
        aclshmemx_sync_vec_all();

        // Peer workers own UDMA queues and publish per-peer completion credits.
        if (token_worker) {
            DispatchMoonep::DispatchScatterToken(
                hidden_gm, dst_gm, hidden_buf_gm, sync_buffer_gm,
                num_tokens, FusedMxfp8 ? logical_hidden / sizeof(DispatchMoonep::DataType) : hidden_dim,
                num_topk, nvs_slots, magic, active_qp_count,
                udma_wqe, local_copy_buffer, slot_select_buffer);
        }

        // Auxiliary workers can copy local rows and scatter scales while peers send remote tokens.
        if (auxiliary_worker) {
            const uint32_t row_bytes = FusedMxfp8 ? logical_hidden : hidden_dim * sizeof(DispatchMoonep::DataType);
            GM_ADDR scale_plane = FusedMxfp8 ? ScalePlane(hidden_buf_gm, nvs_slots, logical_hidden) : nullptr;
            DispatchMoonep::ScatterLocalRowsAndScales<FusedMxfp8>(
                hidden_gm, hidden_buf_gm, dst_gm, mxfp8_input_scales, scale_plane, route_count, nvs_slots,
                num_topk, row_bytes, logical_hidden / kGroup, aclshmem_my_pe(), world_size, auxiliary_index,
                auxiliary_count, mte_buffer.Get<int32_t>(), local_copy_buffer);
        }

        // The same auxiliary AIVs scatter any requested route weights.
        if (auxiliary_worker && with_weights != 0) {
            DispatchMoonep::DispatchScatterWeightsSimt(
                weights_gm, dst_gm, weights_buf_gm,
                route_count, nvs_slots, auxiliary_index, auxiliary_count);
        }

        // Duplicate expansion requires every local and remote primary to be visible.
        aclshmemx_sync_vec_all();

        if (!FusedMxfp8 || (dup_groups_gm != nullptr && dup_loffs_gm != nullptr && dup_counts_gm != nullptr)) {
            DispatchMoonep::DispatchEpilogue<FusedMxfp8>(
                hidden_buf_gm, dup_groups_gm, dup_loffs_gm, dup_counts_gm,
                nvs_slots, FusedMxfp8 ? logical_hidden / sizeof(DispatchMoonep::DataType) : hidden_dim,
                mte_buffer, local_copy_buffer, slot_select_buffer);
        }

        // Finish duplicate expansion on all ranks before consuming the output.
        aclshmemx_sync_vec_all();
        if constexpr (FusedMxfp8) {
            CopySeparateOutputs(slot_select_buffer.Get<uint8_t>(), mxfp8_output, mxfp8_output_scales,
                hidden_buf_gm, ScalePlane(hidden_buf_gm, nvs_slots, logical_hidden), mxfp8_row_bound,
                static_cast<uint32_t>(nvs_slots), logical_hidden, static_cast<uint32_t>(aiv_count));
        }
    }
}

// ============================================================
// AscendC kernel entry points
// ============================================================

__aicore__ inline void
moonep_dispatch_udma_kernel(
    GM_ADDR hidden_gm,
    GM_ADDR weights_gm,
    GM_ADDR dst_gm,
    GM_ADDR dup_groups_gm,
    GM_ADDR dup_loffs_gm,
    GM_ADDR dup_counts_gm,
    GM_ADDR hidden_buf_gm,
    GM_ADDR weights_buf_gm,
    GM_ADDR sync_buffer_gm,
    ascend_moonep::MoonEPDispatchTilingData tiling,
    uint64_t magic)
{
    MoonEPDispatchUdmaKernelImpl<false>(
        hidden_gm, weights_gm, dst_gm,
        dup_groups_gm, dup_loffs_gm, dup_counts_gm,
        hidden_buf_gm, weights_buf_gm, sync_buffer_gm,
        tiling, magic);
}

__aicore__ inline void
moonep_dispatch_mxfp8_udma_kernel(
    GM_ADDR input, GM_ADDR input_scales, GM_ADDR output, GM_ADDR output_scales, GM_ADDR row_bound,
    GM_ADDR packed_input, GM_ADDR weights, GM_ADDR dst, GM_ADDR dup_groups, GM_ADDR dup_loffs,
    GM_ADDR dup_counts, GM_ADDR hidden_buf, GM_ADDR weights_buf,
    GM_ADDR sync_buffer, ascend_moonep::MoonEPDispatchTilingData tiling, uint64_t magic) {
    MoonEPDispatchUdmaKernelImpl<true>(
        packed_input, weights, dst, dup_groups, dup_loffs, dup_counts,
        hidden_buf, weights_buf, sync_buffer, tiling, magic,
        input, input_scales, output, output_scales, row_bound);
}
