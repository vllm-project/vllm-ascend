// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220

// arch22 (A2/A3) entry: the Resolver consumes the legacy pointer/geometry ABI
// directly, keeping the classic AscendC UB path used on these SoCs. One block
// per logical row, exactly like the former csrc/hisparse launcher. Stats
// accumulate in the adapter, so this entry only serves the resolve launch
// (invalidation runs as the shared Triton kernel on every SoC).
#include "arch22/hisparse_resolver_kernel.h"

extern "C" __global__ __aicore__ void hisparse_resolve_residency(
    GM_ADDR logical,
    GM_ADDR hot_table,
    GM_ADDR requests,
    GM_ADDR states,
    GM_ADDR source,
    GM_ADDR resident,
    GM_ADDR valid_rows,
    GM_ADDR query_start_loc,
    GM_ADDR seq_lens,
    GM_ADDR slot_mapping,
    GM_ADDR tags,
    GM_ADDR lru,
    GM_ADDR physical,
    GM_ADDR resolved,
    GM_ADDR errors,
    GM_ADDR attention,
    GM_ADDR counts,
    GM_ADDR swap_host,
    GM_ADDR swap_device,
    GM_ADDR swap_counts,
    GM_ADDR miss_mask,
    GM_ADDR stats,
    GM_ADDR cached_tokens,
    GM_ADDR workspace, GM_ADDR tiling) {
    (void)query_start_loc;
    (void)seq_lens;
    (void)slot_mapping;
    (void)cached_tokens;
    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIV_1_0);

    HiSparseArch22Descriptor descriptor{};
    descriptor.pointers[0] = reinterpret_cast<uintptr_t>(logical);
    descriptor.pointers[1] = reinterpret_cast<uintptr_t>(requests);
    descriptor.pointers[2] = reinterpret_cast<uintptr_t>(states);
    descriptor.pointers[3] = reinterpret_cast<uintptr_t>(source);
    descriptor.pointers[4] = reinterpret_cast<uintptr_t>(resident);
    descriptor.pointers[5] = reinterpret_cast<uintptr_t>(hot_table);
    descriptor.pointers[6] = reinterpret_cast<uintptr_t>(tags);
    descriptor.pointers[7] = reinterpret_cast<uintptr_t>(lru);
    descriptor.pointers[8] = reinterpret_cast<uintptr_t>(physical);
    descriptor.pointers[9] = reinterpret_cast<uintptr_t>(attention);
    descriptor.pointers[10] = reinterpret_cast<uintptr_t>(resolved);
    descriptor.pointers[11] = reinterpret_cast<uintptr_t>(counts);
    descriptor.pointers[12] = reinterpret_cast<uintptr_t>(swap_host);
    descriptor.pointers[13] = reinterpret_cast<uintptr_t>(swap_device);
    descriptor.pointers[14] = reinterpret_cast<uintptr_t>(swap_counts);
    descriptor.pointers[15] = reinterpret_cast<uintptr_t>(miss_mask);
    descriptor.pointers[16] = reinterpret_cast<uintptr_t>(stats);
    descriptor.pointers[17] = reinterpret_cast<uintptr_t>(errors);
    descriptor.pointers[18] = reinterpret_cast<uintptr_t>(valid_rows);
    descriptor.pointers[19] = (tilingData.coopEnabled && workspace != nullptr)
                                  ? reinterpret_cast<uintptr_t>(AscendC::GetUserWorkspace(workspace))
                                  : 0;
    descriptor.geometry[0] = tilingData.rows;
    descriptor.geometry[1] = tilingData.topk;
    descriptor.geometry[2] = tilingData.hotSlots;
    descriptor.geometry[3] = tilingData.hostRows;
    descriptor.geometry[4] = tilingData.logicalStride;
    descriptor.geometry[5] = tilingData.stateIndexCount;
    descriptor.geometry[6] = tilingData.tagRows;
    descriptor.geometry[7] = tilingData.sourceRows;
    descriptor.geometry[8] = tilingData.sourceColumns;
    descriptor.geometry[9] = tilingData.sourceStride;
    descriptor.geometry[10] = tilingData.sourceBlockSize;
    descriptor.geometry[11] = tilingData.residentRows;
    descriptor.geometry[12] = tilingData.residentColumns;
    descriptor.geometry[13] = tilingData.residentStride;
    descriptor.geometry[14] = tilingData.residentBlockSize;
    descriptor.geometry[15] = tilingData.residentNullBlock;
    descriptor.geometry[16] = tilingData.hotBlockSize;
    descriptor.geometry[17] = tilingData.hotTableStride;
    descriptor.geometry[18] = tilingData.attentionStride;
    descriptor.geometry[19] = tilingData.attentionBlockStride;
    descriptor.geometry[20] = tilingData.countsStride;
    descriptor.geometry[21] = tilingData.maxUnionRows;
    descriptor.geometry[22] = tilingData.hashSize;
    descriptor.geometry[23] = tilingData.attentionCapacity;
    descriptor.geometry[24] = tilingData.byteMissMask;
    descriptor.geometry[25] = tilingData.coopEnabled;
    descriptor.geometry[26] = tilingData.coopGroupStrideBytes;
    descriptor.geometry[27] = tilingData.usedCoreNum;
    AscendC::TPipe pipe;
    Resolver resolver(descriptor, pipe);
    if (TILING_KEY_IS(1)) {
        resolver.ProcessCoopEntry();
    } else if (TILING_KEY_IS(0)) {
        resolver.ProcessLegacyEntry();
    }
}

#else

#include "hisparse_resolver_kernel.h"
#include "plan_team.h"

namespace {
template<bool kOverlap>
__aicore__ inline void dispatch_resolve(
    const HisparseResolveResidencyTilingData& tilingData,
    __ubuf__ uint64_t* descriptor,
    __ubuf__ int* scratch,
    int block) {
    const bool block128 = tilingData.sourceBlockSize == 128 &&
                          tilingData.residentBlockSize == 128 &&
                          tilingData.hotBlockSize == 128;
    const uint32_t hs = static_cast<uint32_t>(tilingData.hashSize);
    const bool pow2_hash = hs > 0U && (hs & (hs - 1U)) == 0U;
    if (block128 && tilingData.topk == 2048) {
        if (pow2_hash) {
            if (tilingData.hotSlots == 10240) {
                asc_vf_call<resolve_vf<true, 2048, 10240, true, kOverlap>>(dim3(kThreads), descriptor, scratch, block);
            } else if (tilingData.hotSlots == 14336) {
                asc_vf_call<resolve_vf<true, 2048, 14336, true, kOverlap>>(dim3(kThreads), descriptor, scratch, block);
            } else {
                asc_vf_call<resolve_vf<true, 2048, 0, true, kOverlap>>(dim3(kThreads), descriptor, scratch, block);
            }
        } else {
            asc_vf_call<resolve_vf<true, 2048, 0, false, kOverlap>>(dim3(kThreads), descriptor, scratch, block);
        }
    } else {
        asc_vf_call<resolve_vf<false, 0, 0, false, kOverlap>>(dim3(kThreads), descriptor, scratch, block);
    }
}

template<bool kOverlap>
__aicore__ inline void run_legacy_resolve(
    const HisparseResolveResidencyTilingData& tilingData,
    GM_ADDR logical,
    GM_ADDR hot_table,
    GM_ADDR requests,
    GM_ADDR states,
    GM_ADDR source,
    GM_ADDR resident,
    GM_ADDR valid_rows,
    GM_ADDR tags,
    GM_ADDR lru,
    GM_ADDR physical,
    GM_ADDR resolved,
    GM_ADDR errors,
    GM_ADDR attention,
    GM_ADDR counts,
    GM_ADDR swap_host,
    GM_ADDR swap_device,
    GM_ADDR swap_counts,
    GM_ADDR miss_mask,
    GM_ADDR stats) {
    using vllm_ascend::hisparse::kResolverDescriptorBytes;
    AscendC::TPipe resolverPipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> scratchBuf;
    resolverPipe.InitBuffer(scratchBuf, tilingData.ubBytes);
    auto descriptor = (__ubuf__ uint64_t*)scratchBuf.Get<int32_t>().GetPhyAddr();
    auto scratch = (__ubuf__ int32_t*)(descriptor + kResolverDescriptorBytes / sizeof(uint64_t));
    descriptor[0] = reinterpret_cast<uintptr_t>(logical);
    descriptor[1] = reinterpret_cast<uintptr_t>(requests);
    descriptor[2] = reinterpret_cast<uintptr_t>(states);
    descriptor[3] = reinterpret_cast<uintptr_t>(source);
    descriptor[4] = reinterpret_cast<uintptr_t>(resident);
    descriptor[5] = reinterpret_cast<uintptr_t>(hot_table);
    descriptor[6] = reinterpret_cast<uintptr_t>(tags);
    descriptor[7] = reinterpret_cast<uintptr_t>(lru);
    descriptor[8] = reinterpret_cast<uintptr_t>(physical);
    descriptor[9] = reinterpret_cast<uintptr_t>(attention);
    descriptor[10] = reinterpret_cast<uintptr_t>(resolved);
    descriptor[11] = reinterpret_cast<uintptr_t>(counts);
    descriptor[12] = reinterpret_cast<uintptr_t>(swap_host);
    descriptor[13] = reinterpret_cast<uintptr_t>(swap_device);
    descriptor[14] = reinterpret_cast<uintptr_t>(swap_counts);
    descriptor[15] = reinterpret_cast<uintptr_t>(miss_mask);
    descriptor[16] = reinterpret_cast<uintptr_t>(stats);
    descriptor[17] = reinterpret_cast<uintptr_t>(errors);
    descriptor[18] = reinterpret_cast<uintptr_t>(valid_rows);
    descriptor[32] = tilingData.rows;
    descriptor[33] = tilingData.topk;
    descriptor[34] = tilingData.hotSlots;
    descriptor[35] = tilingData.hostRows;
    descriptor[36] = tilingData.logicalStride;
    descriptor[37] = tilingData.stateIndexCount;
    descriptor[38] = tilingData.tagRows;
    descriptor[39] = tilingData.sourceRows;
    descriptor[40] = tilingData.sourceColumns;
    descriptor[41] = tilingData.sourceStride;
    descriptor[42] = tilingData.sourceBlockSize;
    descriptor[43] = tilingData.residentRows;
    descriptor[44] = tilingData.residentColumns;
    descriptor[45] = tilingData.residentStride;
    descriptor[46] = tilingData.residentBlockSize;
    descriptor[47] = tilingData.residentNullBlock;
    descriptor[48] = tilingData.hotBlockSize;
    descriptor[49] = tilingData.hotTableStride;
    descriptor[50] = tilingData.attentionStride;
    descriptor[51] = tilingData.attentionBlockStride;
    descriptor[52] = tilingData.countsStride;
    descriptor[53] = tilingData.maxUnionRows;
    descriptor[54] = tilingData.hashSize;
    descriptor[55] = tilingData.attentionCapacity;
    descriptor[56] = tilingData.byteMissMask;
    descriptor[57] = tilingData.emitGatherPlan;
    const int block = AscendC::GetBlockIdx();
    dispatch_resolve<kOverlap>(tilingData, descriptor, scratch, block);
}

template <plan_team::BlockMode Mode, bool LargeHot>
__aicore__ inline void run_plan_team(
    const HisparseResolveResidencyTilingData& t,
    GM_ADDR logical,
    GM_ADDR hot_table,
    GM_ADDR requests,
    GM_ADDR states,
    GM_ADDR source,
    GM_ADDR resident,
    GM_ADDR valid_rows,
    GM_ADDR query_start_loc,
    GM_ADDR seq_lens,
    GM_ADDR slot_mapping,
    GM_ADDR tags,
    GM_ADDR lru,
    GM_ADDR physical,
    GM_ADDR resolved,
    GM_ADDR errors,
    GM_ADDR attention,
    GM_ADDR counts,
    GM_ADDR swap_host,
    GM_ADDR swap_device,
    GM_ADDR swap_counts,
    GM_ADDR stats,
    GM_ADDR cached_tokens,
    GM_ADDR workspace) {
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, t.ubBytes);
    auto params = (plan_team::Params)buffer.Get<int32_t>().GetPhyAddr();
    auto storage = buffer.Get<float>()[2 * plan_team::kDescriptorWords];
    GM_ADDR exchange = AscendC::GetUserWorkspace(workspace);

    params[plan_team::LogicalIndices] = reinterpret_cast<uintptr_t>(logical);
    params[plan_team::Starts] = reinterpret_cast<uintptr_t>(query_start_loc);
    params[plan_team::RequestStates] = reinterpret_cast<uintptr_t>(states);
    params[plan_team::HostTable] = reinterpret_cast<uintptr_t>(source);
    params[plan_team::ResidentTable] = reinterpret_cast<uintptr_t>(resident);
    params[plan_team::HotTable] = reinterpret_cast<uintptr_t>(hot_table);
    params[plan_team::ValidRows] = reinterpret_cast<uintptr_t>(valid_rows);
    params[plan_team::Lengths] = reinterpret_cast<uintptr_t>(seq_lens);
    params[plan_team::WriteSlots] = reinterpret_cast<uintptr_t>(slot_mapping);
    params[plan_team::RequestIds] = reinterpret_cast<uintptr_t>(requests);
    params[plan_team::HostRowTags] = reinterpret_cast<uintptr_t>(tags);
    params[plan_team::CachedTokens] = reinterpret_cast<uintptr_t>(cached_tokens);
    params[plan_team::Lru] = reinterpret_cast<uintptr_t>(lru);
    params[plan_team::PhysicalIndices] = reinterpret_cast<uintptr_t>(physical);
    params[plan_team::AttentionIndices] = reinterpret_cast<uintptr_t>(attention);
    params[plan_team::SwapHost] = reinterpret_cast<uintptr_t>(swap_host);
    params[plan_team::SwapDevice] = reinterpret_cast<uintptr_t>(swap_device);
    params[plan_team::SwapCounts] = reinterpret_cast<uintptr_t>(swap_counts);
    params[plan_team::RefillPlan] = t.planOverlap ? reinterpret_cast<uintptr_t>(resolved) : 0ULL;
    params[plan_team::Stats] = reinterpret_cast<uintptr_t>(stats);
    params[plan_team::Errors] = reinterpret_cast<uintptr_t>(errors);
    params[plan_team::Rows] = t.rows;
    params[plan_team::NumStates] = t.tagRows;
    params[plan_team::SourceCols] = t.sourceColumns;
    params[plan_team::ResidentCols] = t.residentColumns;
    params[plan_team::LogicalStride] = t.logicalStride;
    params[plan_team::SourceStride] = t.sourceStride;
    params[plan_team::ResidentStride] = t.residentStride;
    params[plan_team::HotStride] = t.hotTableStride;
    params[plan_team::AttentionStride] = t.attentionStride;
    params[plan_team::HostRows] = t.hostRows;
    params[plan_team::HotRows] = t.hotRows;
    params[plan_team::AttentionBlockStride] = t.attentionBlockStride;
    params[plan_team::Requests] = t.numRequests;
    params[plan_team::Slots64] = t.slots64;
    params[plan_team::HasWrites] = t.hasWrites;
    params[plan_team::MaxUnionRows] = t.maxUnionRows;
    params[plan_team::ResidentNullBlock] = t.residentNullBlock;
    params[plan_team::BlockSize] = t.hotBlockSize;
    params[plan_team::BlockShift] = t.blockShift;
    params[plan_team::DivMul] = t.divMul;
    params[plan_team::DivShift] = t.divShift;
    params[plan_team::TopK] = t.topk;
    params[plan_team::Counts] = reinterpret_cast<uintptr_t>(counts);
    params[plan_team::CountsStride] = t.countsStride;
    params[plan_team::CoresPerRequest] = t.coresPerRequest;
    params[plan_team::Capacity] = t.hotSlots;
    params[plan_team::Exchange] = reinterpret_cast<uintptr_t>(exchange);

    const uint64_t capWords = (t.hotSlots + 31ULL) / 32ULL;
    const uint64_t summaryStride = plan_team::SummaryWords + ((2ULL * capWords + 7ULL) & ~7ULL);
    const uint64_t summaryWords = t.numRequests * t.coresPerRequest * summaryStride;
    const uint64_t lruBackupStride = LargeHot ? (((t.hotSlots + 15ULL) / 16ULL) * 8ULL) : 0ULL;
    const uint64_t lruBackupWords = t.numRequests * lruBackupStride;
    const uint64_t tokenOffset =
        summaryWords + lruBackupWords +
        static_cast<uint64_t>(AscendC::GetBlockIdx()) * (2ULL * plan_team::MaxHotSlots);
    __gm__ int32_t* blockScratch = reinterpret_cast<__gm__ int32_t*>(exchange) + tokenOffset;
    params[plan_team::ExchangeTokens] = reinterpret_cast<uintptr_t>(blockScratch);
    params[plan_team::HotPageCount] = (t.hotSlots + t.hotBlockSize - 1ULL) / t.hotBlockSize;
    params[plan_team::SummaryStride] = summaryStride;
    params[plan_team::LruBackup] =
        LargeHot ? reinterpret_cast<uintptr_t>(reinterpret_cast<__gm__ int32_t*>(exchange) + summaryWords) : 0ULL;

    const int blocks = AscendC::GetBlockNum();
    const int work = static_cast<int>(t.numRequests * t.coresPerRequest);
    for (int base = 0; base < work; base += blocks) {
        plan_team::run<Mode, LargeHot>(pipe, params, storage, base + AscendC::GetBlockIdx());
    }
    if (t.planOverlap) {
        AscendC::SyncAll<true>();
        asc_vf_call<plan_team::publish_refill_bitmap>(
            dim3(plan_team::kThreads), params, int(AscendC::GetBlockIdx()), blocks);
    }
}
}  // namespace

extern "C" __global__ __aicore__ void hisparse_resolve_residency(
    GM_ADDR logical,
    GM_ADDR hot_table,
    GM_ADDR requests,
    GM_ADDR states,
    GM_ADDR source,
    GM_ADDR resident,
    GM_ADDR valid_rows,
    GM_ADDR query_start_loc,
    GM_ADDR seq_lens,
    GM_ADDR slot_mapping,
    GM_ADDR tags,
    GM_ADDR lru,
    GM_ADDR physical,
    GM_ADDR resolved,
    GM_ADDR errors,
    GM_ADDR attention,
    GM_ADDR counts,
    GM_ADDR swap_host,
    GM_ADDR swap_device,
    GM_ADDR swap_counts,
    GM_ADDR miss_mask,
    GM_ADDR stats,
    GM_ADDR cached_tokens,
    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(3, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(5, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(6, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(7, KERNEL_TYPE_MIX_AIV_1_0);
    KERNEL_TASK_TYPE(8, KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA(tilingData, tiling);

    if (TILING_KEY_IS(3)) {
        run_plan_team<plan_team::BlockMode::Fixed128, false>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, query_start_loc, seq_lens,
            slot_mapping, tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device, swap_counts,
            stats, cached_tokens, workspace);
    } else if (TILING_KEY_IS(4)) {
        run_plan_team<plan_team::BlockMode::Pow2, false>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, query_start_loc, seq_lens,
            slot_mapping, tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device, swap_counts,
            stats, cached_tokens, workspace);
    } else if (TILING_KEY_IS(5)) {
        run_plan_team<plan_team::BlockMode::General, false>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, query_start_loc, seq_lens,
            slot_mapping, tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device, swap_counts,
            stats, cached_tokens, workspace);
    } else if (TILING_KEY_IS(6)) {
        run_plan_team<plan_team::BlockMode::Fixed128, true>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, query_start_loc, seq_lens,
            slot_mapping, tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device, swap_counts,
            stats, cached_tokens, workspace);
    } else if (TILING_KEY_IS(7)) {
        run_plan_team<plan_team::BlockMode::Pow2, true>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, query_start_loc, seq_lens,
            slot_mapping, tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device, swap_counts,
            stats, cached_tokens, workspace);
    } else if (TILING_KEY_IS(8)) {
        run_plan_team<plan_team::BlockMode::General, true>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, query_start_loc, seq_lens,
            slot_mapping, tags, lru, physical, resolved, errors, attention, counts, swap_host, swap_device, swap_counts,
            stats, cached_tokens, workspace);
    } else if (TILING_KEY_IS(2)) {
        run_legacy_resolve<true>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, tags, lru, physical,
            resolved, errors, attention, counts, swap_host, swap_device, swap_counts, miss_mask, stats);
    } else if (TILING_KEY_IS(0)) {
        run_legacy_resolve<false>(
            tilingData, logical, hot_table, requests, states, source, resident, valid_rows, tags, lru, physical,
            resolved, errors, attention, counts, swap_host, swap_device, swap_counts, miss_mask, stats);
    }
}

#endif
