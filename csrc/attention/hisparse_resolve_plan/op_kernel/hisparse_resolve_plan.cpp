// SPDX-License-Identifier: Apache-2.0
#include "plan_request.h"

namespace {
template <AscendC::HardEvent Event>
__aicore__ inline void fence(AscendC::TPipe& pipe) {
  auto id = pipe.AllocEventID<Event>();
  AscendC::SetFlag<Event>(id);
  AscendC::WaitFlag<Event>(id);
  pipe.ReleaseEventID<Event>(id);
}
}  // namespace

#include "plan_team.h"

extern "C" __global__ __aicore__ void hisparse_resolve_plan(
    GM_ADDR logical, GM_ADDR starts, GM_ADDR states, GM_ADDR source, GM_ADDR resident, GM_ADDR hot, GM_ADDR valid_rows,
    GM_ADDR lengths, GM_ADDR write_slots, GM_ADDR request_ids, GM_ADDR hostRows, GM_ADDR cachedTokens, GM_ADDR lru,
    GM_ADDR physical, GM_ADDR attention, GM_ADDR swap_host, GM_ADDR swap_device, GM_ADDR swap_counts, GM_ADDR stats,
    GM_ADDR exchange, GM_ADDR refillPlan, GM_ADDR errors, GM_ADDR workspace, GM_ADDR tiling) {
  (void)workspace;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  KERNEL_TASK_TYPE(1, KERNEL_TYPE_MIX_AIV_1_0);
  GET_TILING_DATA(t, tiling);
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
  pipe.InitBuffer(buffer, t.ubBytes);
  auto params = (Params)buffer.Get<int32_t>().GetPhyAddr();
  auto storage = buffer.Get<float>()[2 * kDescriptorWords];
  params[LogicalIndices] = reinterpret_cast<uintptr_t>(logical);
  params[Starts] = reinterpret_cast<uintptr_t>(starts);
  params[RequestStates] = reinterpret_cast<uintptr_t>(states);
  params[HostTable] = reinterpret_cast<uintptr_t>(source);
  params[ResidentTable] = reinterpret_cast<uintptr_t>(resident);
  params[HotTable] = reinterpret_cast<uintptr_t>(hot);
  params[ValidRows] = reinterpret_cast<uintptr_t>(valid_rows);
  params[Lengths] = reinterpret_cast<uintptr_t>(lengths);
  params[WriteSlots] = reinterpret_cast<uintptr_t>(write_slots);
  params[RequestIds] = reinterpret_cast<uintptr_t>(request_ids);
  params[HostRowTags] = reinterpret_cast<uintptr_t>(hostRows);
  params[CachedTokens] = reinterpret_cast<uintptr_t>(cachedTokens);
  params[Lru] = reinterpret_cast<uintptr_t>(lru);
  params[PhysicalIndices] = reinterpret_cast<uintptr_t>(physical);
  params[AttentionIndices] = reinterpret_cast<uintptr_t>(attention);
  params[SwapHost] = reinterpret_cast<uintptr_t>(swap_host);
  params[SwapDevice] = reinterpret_cast<uintptr_t>(swap_device);
  params[SwapCounts] = reinterpret_cast<uintptr_t>(swap_counts);
  params[RefillPlan] = t.overlap ? reinterpret_cast<uintptr_t>(refillPlan) : 0;
  params[Stats] = reinterpret_cast<uintptr_t>(stats);
  params[Errors] = reinterpret_cast<uintptr_t>(errors);
  params[Rows] = t.rows;
  params[NumStates] = t.numStates;
  params[SourceCols] = t.sourceCols;
  params[ResidentCols] = t.residentCols;
  params[LogicalStride] = t.logicalStride;
  params[SourceStride] = t.sourceStride;
  params[ResidentStride] = t.residentStride;
  params[HotStride] = t.hotStride;
  params[AttentionStride] = t.attentionStride;
  params[HostRows] = t.hostRows;
  params[HotRows] = t.hotRows;
  params[AttentionBlockStride] = t.attentionBlockStride;
  params[Requests] = t.requests;
  params[Slots64] = t.slots64;
  params[HasWrites] = t.hasWrites;
  params[MaxUnionRows] = t.maxUnionRows;
  params[ResidentNullBlock] = static_cast<uint64_t>(t.residentNullBlock);
  if (TILING_KEY_IS(1)) {
    params[plan_team::CoresPerRequest] = t.coresPerRequest;
    params[plan_team::Capacity] = t.capacity;
    params[plan_team::Exchange] = reinterpret_cast<uintptr_t>(exchange);
    const uint64_t summaryWords =
        t.requests * t.coresPerRequest * (plan_team::SummaryWords + 2ULL * (t.capacity / 32ULL));
    const uint64_t tokenOffset =
        summaryWords + static_cast<uint64_t>(AscendC::GetBlockIdx()) * (2ULL * plan_team::MaxHotSlots);
    __gm__ int32_t* blockScratch = reinterpret_cast<__gm__ int32_t*>(exchange) + tokenOffset;
    params[plan_team::ExchangeTokens] = reinterpret_cast<uintptr_t>(blockScratch);
    params[plan_team::ExchangeOrigCols] = reinterpret_cast<uintptr_t>(blockScratch + plan_team::MaxHotSlots);
    // Launch at most one hardware wave. Every AIV enters the same number
    // of barriers, including unused teams in the last round.
    const int blocks = AscendC::GetBlockNum();
    const int work = t.requests * t.coresPerRequest;
    for (int base = 0; base < work; base += blocks) {
      plan_team::run(pipe, params, storage, base + AscendC::GetBlockIdx());
    }
    if (t.overlap) {
      // Peers own token intervals, but cutoff ties can place their results
      // in the same 32-column group. Publish the bitmap after every writer.
      AscendC::SyncAll<true>();
      asc_vf_call<plan_team::publish_refill_bitmap>(dim3(kThreads), params, int(AscendC::GetBlockIdx()), blocks);
    }
  }
}
