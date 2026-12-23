// SPDX-License-Identifier: Apache-2.0
#include "hisparse_resolve_plan_tiling.h"
#include <algorithm>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr int64_t kTopK = 2048;
constexpr int64_t kPage = 128;
constexpr uint32_t kTeamUbBytes = 216 * 1024;
constexpr uint64_t kDcacheBytes = 32 * 1024;

enum Input : size_t { Logical, Starts, States, Source, Resident, Hot, ValidRows, Lengths, WriteSlots, RequestIds };
enum Output : size_t { Tags, Shadow, Lru, Physical, Attention, SwapHost, SwapDevice, SwapCounts, Stats, Exchange, RefillPlan };
enum Attribute : size_t {
  HostRows,
  HotRows,
  AttentionBlockStride,
  Requests,
  LogicalStride,
  SourceStride,
  ResidentStride,
  HotStride,
  AttentionStride,
  TeamSize,
  AttributeCount
};

bool matrix(const gert::StorageShape* tensor, int64_t rows, int64_t cols) {
  if (tensor == nullptr) return false;
  const auto& shape = tensor->GetOriginShape();
  return shape.GetDimNum() == 2 && shape.GetDim(0) == rows && shape.GetDim(1) == cols;
}

bool vectorAtLeast(const gert::StorageShape* tensor, int64_t count) {
  return tensor && tensor->GetOriginShape().GetDimNum() == 1 && tensor->GetOriginShape().GetDim(0) >= count;
}

bool table(const gert::StorageShape* tensor, int64_t rows, int64_t stride, int64_t minColumns = 1) {
  if (tensor == nullptr) return false;
  const auto& shape = tensor->GetOriginShape();
  return shape.GetDimNum() == 2 && shape.GetDim(0) >= rows && shape.GetDim(1) >= minColumns &&
         shape.GetDim(1) <= stride;
}

ge::graphStatus TileHisparseResolvePlan(gert::TilingContext* context) {
  if (!context || !context->GetAttrs() || !context->GetPlatformInfo()) return ge::GRAPH_FAILED;
  const auto* name = context->GetNodeName();
  int64_t attrs[AttributeCount];
  for (size_t index = 0; index < AttributeCount; ++index) {
    const auto* value = context->GetAttrs()->GetInt(index);
    OP_CHECK_IF(!value || (index < TeamSize && (*value <= 0 || *value > INT32_MAX)),
                OP_LOGE(name, "Missing or invalid attribute %zu.", index), return ge::GRAPH_FAILED);
    attrs[index] = *value;
  }
  const int64_t team = attrs[TeamSize];
  OP_CHECK_IF(team != 2 && team != 4, OP_LOGE(name, "Invalid HiSparse team size %lld.", static_cast<long long>(team)),
              return ge::GRAPH_FAILED);
  const auto* logical = context->GetInputShape(Logical);
  const auto* tags = context->GetOutputShape(Tags);
  OP_CHECK_IF(
      !logical || logical->GetOriginShape().GetDimNum() != 2 || !tags || tags->GetOriginShape().GetDimNum() != 2,
      OP_LOGE(name, "TopK and Hot tags must be matrices."), return ge::GRAPH_FAILED);
  const int64_t rows = logical->GetOriginShape().GetDim(0);
  const int64_t states = tags->GetOriginShape().GetDim(0);
  const int64_t capacity = tags->GetOriginShape().GetDim(1);
  OP_CHECK_IF(capacity < 4096 || capacity > 16384 || capacity % kTopK != 0,
              OP_LOGE(name, "Invalid Hot state capacity for HiSparse resolve plan."), return ge::GRAPH_FAILED);
  const int64_t requests = attrs[Requests];
  OP_CHECK_IF(rows < requests || rows > INT32_MAX / kTopK || states < requests || states > INT32_MAX / capacity ||
                  !matrix(logical, rows, kTopK) || attrs[LogicalStride] < kTopK || attrs[AttentionStride] < kTopK ||
                  attrs[AttentionBlockStride] < kPage,
              OP_LOGE(name, "Invalid request count or TopK layout."), return ge::GRAPH_FAILED);

  const auto* source = context->GetInputShape(Source);
  const auto* resident = context->GetInputShape(Resident);
  const auto* valid = context->GetInputShape(ValidRows);
  OP_CHECK_IF(!table(source, requests, attrs[SourceStride]) || !table(resident, states, attrs[ResidentStride]) ||
                  !table(context->GetInputShape(Hot), requests, attrs[HotStride], capacity / kPage) ||
                  !vectorAtLeast(context->GetInputShape(Starts), requests + 1) ||
                  !vectorAtLeast(context->GetInputShape(States), requests) ||
                  !vectorAtLeast(context->GetRequiredInputShape(RequestIds), rows) || !valid ||
                  valid->GetOriginShape().GetShapeSize() != 1,
              OP_LOGE(name, "Invalid HiSparse resolve plan page tables or request metadata."), return ge::GRAPH_FAILED);

  const auto* lengths = context->GetOptionalInputShape(Lengths);
  const auto* slots = context->GetOptionalInputShape(WriteSlots);
  const auto* desc = context->GetOptionalInputDesc(WriteSlots);
  OP_CHECK_IF((lengths != nullptr) != (slots != nullptr) ||
                  (slots && (!desc || !vectorAtLeast(lengths, requests) || !vectorAtLeast(slots, rows))),
              OP_LOGE(name, "Current KV requires both sequence lengths and write slots."), return ge::GRAPH_FAILED);

  for (size_t index : {Tags, Shadow, Lru}) {
    OP_CHECK_IF(!matrix(context->GetOutputShape(index), states, capacity),
                OP_LOGE(name, "Mismatched Hot state shapes."), return ge::GRAPH_FAILED);
  }
  for (size_t index : {Physical, Attention, SwapHost, SwapDevice}) {
    OP_CHECK_IF(!matrix(context->GetOutputShape(index), rows, kTopK),
                OP_LOGE(name, "Index and refill tensors must match TopK."), return ge::GRAPH_FAILED);
  }
  // Each participating AIV publishes a 16-word header and two bitsets.
  const int64_t exchangeWords = requests * team * (16 + 2 * (capacity / 32));
  OP_CHECK_IF(!vectorAtLeast(context->GetOutputShape(Exchange), exchangeWords),
              OP_LOGE(name, "Insufficient space for HiSparse resolve plan peer summaries."), return ge::GRAPH_FAILED);
  OP_CHECK_IF(
      !vectorAtLeast(context->GetOutputShape(SwapCounts), rows) || !vectorAtLeast(context->GetOutputShape(Stats), 2),
      OP_LOGE(name, "Invalid HiSparse resolve plan count buffers."), return ge::GRAPH_FAILED);

  platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAiv();
  uint64_t ub = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
  const uint32_t ubBytes = kTeamUbBytes;
  OP_CHECK_IF(!cores || ub < ubBytes + kDcacheBytes || context->SetDynUBufSize(ubBytes) != ge::GRAPH_SUCCESS,
              OP_LOGE(name, "Insufficient Vector cores or local memory."), return ge::GRAPH_FAILED);
  // SyncAll requires simultaneous residency. Never split a team across rounds.
  OP_CHECK_IF(cores < team || context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
              OP_LOGE(name, "Cannot schedule a full HiSparse team."), return ge::GRAPH_FAILED);
  const uint32_t blocks = std::min(requests, cores / team) * team;

  HisparseResolvePlanTilingData data;
  const auto* plan = context->GetOutputShape(RefillPlan);
  const bool overlap = matrix(plan, rows, kTopK + 8);
  OP_CHECK_IF(!overlap && (!plan || plan->GetOriginShape().GetShapeSize() != 1),
              OP_LOGE(name, "Expected a packed C8 plan or one unused word."), return ge::GRAPH_FAILED);
  data.set_overlap(overlap);
  data.set_rows(rows);
  data.set_numStates(states);
  data.set_sourceCols(source->GetOriginShape().GetDim(1));
  data.set_residentCols(resident->GetOriginShape().GetDim(1));
  data.set_logicalStride(attrs[LogicalStride]);
  data.set_sourceStride(attrs[SourceStride]);
  data.set_residentStride(attrs[ResidentStride]);
  data.set_hotStride(attrs[HotStride]);
  data.set_attentionStride(attrs[AttentionStride]);
  data.set_hostRows(attrs[HostRows]);
  data.set_hotRows(attrs[HotRows]);
  data.set_attentionBlockStride(attrs[AttentionBlockStride]);
  data.set_requests(requests);
  data.set_slots64(slots && desc->GetDataType() == ge::DT_INT64);
  data.set_hasWrites(slots != nullptr);
  data.set_ubBytes(ubBytes);
  data.set_capacity(capacity);
  data.set_coresPerRequest(team);
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  if (!raw || !workspace || raw->GetCapacity() < data.GetDataSize()) return ge::GRAPH_FAILED;
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetTilingKey(1U);
  context->SetBlockDim(blocks);
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus PrepareHisparseResolvePlan(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
}  // namespace

IMPL_OP_OPTILING(HisparseResolvePlan)
    .Tiling(TileHisparseResolvePlan)
    .TilingParse<HisparseResolvePlanCompileInfo>(PrepareHisparseResolvePlan);
}  // namespace optiling
