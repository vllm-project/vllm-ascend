#include <tuple>
#include <utility>

#include <torch/library.h>

#include "ops_common.h"
namespace custom {
#if ENABLE_AICPU_KERNEL
std::pair<at::Tensor, at::Tensor>
npu_hcomm_kvcache_pool_get_graph_io_views(
    int64_t stagingRegion, int64_t completionSlot, int64_t stagingTokens);
#endif

namespace {
constexpr int64_t BLOCK_SIZE = 128;
constexpr int64_t TOKEN_BYTES = 656;
constexpr int64_t COPY_CAP = 16384;
constexpr int64_t COMPLETION_BYTES = 64;

void CheckGraphInputs(
    const at::Tensor& packedHbmKv, const at::Tensor& hbmBlockTable,
    const at::Tensor& dstSlots, const at::Tensor& copyCounts)
{
    TORCH_CHECK(
        packedHbmKv.dim() == 3 && packedHbmKv.size(0) > 0 &&
            packedHbmKv.size(1) == BLOCK_SIZE &&
            packedHbmKv.size(2) == TOKEN_BYTES &&
            packedHbmKv.scalar_type() == at::kByte,
        "packed_hbm_kv must be uint8 [blocks,128,656].");
    TORCH_CHECK(
        hbmBlockTable.dim() == 2 && hbmBlockTable.size(0) > 0 &&
            hbmBlockTable.size(1) > 0 &&
            hbmBlockTable.scalar_type() == at::kInt,
        "hbm_block_table must be non-empty int32 [B,max_blocks].");
    TORCH_CHECK(
        dstSlots.dim() == 3 &&
            dstSlots.size(0) == hbmBlockTable.size(0) &&
            dstSlots.size(1) == 1 && dstSlots.size(2) == COPY_CAP &&
            dstSlots.scalar_type() == at::kInt,
        "dst_slots must be int32 [B,1,16384].");
    TORCH_CHECK(
        copyCounts.dim() == 1 &&
            copyCounts.size(0) == hbmBlockTable.size(0) &&
            copyCounts.scalar_type() == at::kInt,
        "copy_counts must be int32 [B].");
    TORCH_CHECK(
        packedHbmKv.is_contiguous() && hbmBlockTable.is_contiguous() &&
            dstSlots.is_contiguous() && copyCounts.is_contiguous(),
        "all graph ScatterIoFromStagingC8 inputs must be contiguous.");
}

void CheckInputs(
    const at::Tensor& packedHbmKv, const at::Tensor& staging,
    const at::Tensor& completion, const at::Tensor& hbmBlockTable,
    const at::Tensor& dstSlots, const at::Tensor& copyCounts)
{
    CheckGraphInputs(packedHbmKv, hbmBlockTable, dstSlots, copyCounts);
    TORCH_CHECK(
        staging.dim() == 2 && staging.size(0) > 0 &&
            staging.size(1) == TOKEN_BYTES &&
            staging.scalar_type() == at::kByte && staging.is_contiguous(),
        "staging must be contiguous uint8 [tokens,656].");
    TORCH_CHECK(
        completion.dim() == 1 &&
            completion.numel() >= COMPLETION_BYTES &&
            completion.scalar_type() == at::kByte &&
            completion.is_contiguous(),
        "completion must be a contiguous uint8 vector with at least 64 bytes.");
}
}  // namespace

void npu_scatter_io_from_staging_c8_npu(
    at::Tensor packedHbmKv, const at::Tensor& staging,
    const at::Tensor& completion, const at::Tensor& hbmBlockTable,
    const at::Tensor& dstSlots, const at::Tensor& copyCounts)
{
    CheckInputs(packedHbmKv, staging, completion, hbmBlockTable,
        dstSlots, copyCounts);
    // ACLNN-only 环境下也要能下发；KV 继续原地更新，不换输出存储。
    auto keepalive = std::make_tuple(
        packedHbmKv, staging, completion, hbmBlockTable, dstSlots, copyCounts);
    EXEC_NPU_CMD_ORDERED(
        aclnnScatterIoFromStagingC8,
        keepalive,
        packedHbmKv,
        staging,
        completion,
        hbmBlockTable,
        dstSlots,
        copyCounts,
        packedHbmKv);
}

void npu_scatter_io_from_staging_c8_meta(
    at::Tensor packedHbmKv, const at::Tensor& staging,
    const at::Tensor& completion, const at::Tensor& hbmBlockTable,
    const at::Tensor& dstSlots, const at::Tensor& copyCounts)
{
    CheckInputs(packedHbmKv, staging, completion, hbmBlockTable,
        dstSlots, copyCounts);
}

void CheckPlanInputs(
    const at::Tensor& packed, const at::Tensor& staging, const at::Tensor& completion,
    const at::Tensor& table, const at::Tensor& offsets, const at::Tensor& records,
    const at::Tensor& queryOffsets, const at::Tensor& routes,
    const at::Tensor& prepared, const at::Tensor& resolved)
{
    TORCH_CHECK(table.dim() == 2 && table.size(0) >= 1 && table.size(0) <= 32 &&
        table.size(1) >= 1 && table.size(1) <= 2048, "plan table must be [B<=32, blocks<=2048]");
    const auto b = table.size(0);
    TORCH_CHECK(packed.dim() == 3 && packed.size(0) > 0 && packed.size(1) == BLOCK_SIZE &&
        packed.size(2) == TOKEN_BYTES && staging.dim() == 2 && staging.size(0) > 0 &&
        staging.size(1) == TOKEN_BYTES && completion.dim() == 1 && completion.numel() >= COMPLETION_BYTES,
        "invalid plan packed KV, staging or completion");
    TORCH_CHECK(offsets.dim() == 1 && offsets.numel() == b + 1 &&
        records.dim() == 2 && records.size(1) == 3 && records.size(0) >= 1 && records.size(0) <= b * 8192 &&
        queryOffsets.dim() == 2 && queryOffsets.size(0) == b && queryOffsets.size(1) == 5 &&
        routes.dim() == 1 && routes.numel() >= 1 && routes.numel() <= b * 8192,
        "invalid plan offsets/records/query_offsets/routes shape");
    TORCH_CHECK(prepared.dim() == 3 && prepared.size(0) == b * 4 &&
        prepared.size(1) == 1 && prepared.size(2) == 2304 && resolved.sizes() == prepared.sizes(),
        "plan prepared and resolved slots must be [4B,1,2304]");
    for (const auto* t : {&packed, &staging, &completion}) {
        TORCH_CHECK(t->device() == packed.device() && t->is_contiguous() && t->scalar_type() == at::kByte,
            "plan byte tensors must be contiguous uint8 on the same device");
    }
    for (const auto* t : {&table, &offsets, &records, &queryOffsets, &routes, &prepared, &resolved}) {
        TORCH_CHECK(t->device() == packed.device() && t->is_contiguous() && t->scalar_type() == at::kInt,
            "plan index tensors must be contiguous int32 on the same device");
    }
}

void scatter_io_from_staging_c8_plan_out_npu(
    at::Tensor packed, const at::Tensor& staging, const at::Tensor& completion,
    const at::Tensor& table, const at::Tensor& offsets, const at::Tensor& records,
    const at::Tensor& queryOffsets, const at::Tensor& routes, const at::Tensor& prepared,
    bool resolveSlots, at::Tensor resolved)
{
    CheckPlanInputs(packed, staging, completion, table, offsets, records, queryOffsets, routes, prepared, resolved);
    TORCH_CHECK(!prepared.is_alias_of(resolved), "plan prepared and resolved slots must not alias");
    auto keepalive = std::make_tuple(
        packed, staging, completion, table, offsets, records, queryOffsets, routes, prepared, resolved);
    EXEC_NPU_CMD_ORDERED(aclnnScatterIoFromStagingC8Plan, keepalive, packed, staging, completion, table,
        offsets, records, queryOffsets, routes, prepared, resolveSlots, packed, resolved);
}

void scatter_io_from_staging_c8_plan_out_meta(
    at::Tensor packed, const at::Tensor& staging, const at::Tensor& completion,
    const at::Tensor& table, const at::Tensor& offsets, const at::Tensor& records,
    const at::Tensor& queryOffsets, const at::Tensor& routes, const at::Tensor& prepared,
    bool, at::Tensor resolved)
{
    CheckPlanInputs(packed, staging, completion, table, offsets, records, queryOffsets, routes, prepared, resolved);
}

#if ENABLE_AICPU_KERNEL
void scatter_io_from_staging_c8_graph_out_npu(
    at::Tensor packedHbmKv, const at::Tensor& hbmBlockTable,
    const at::Tensor& dstSlots, const at::Tensor& copyCounts,
    at::Tensor orderingTicket, int64_t stagingRegion,
    int64_t completionSlot, int64_t stagingTokens,
    int64_t runtimeHandle)
{
    auto graphViews = npu_hcomm_kvcache_pool_get_graph_io_views(
        stagingRegion, completionSlot, stagingTokens);
    at::Tensor& staging = graphViews.first;
    at::Tensor& completion = graphViews.second;
    CheckInputs(packedHbmKv, staging, completion, hbmBlockTable,
        dstSlots, copyCounts);
    auto keepalive = std::make_tuple(
        packedHbmKv, staging, completion, hbmBlockTable, dstSlots,
        copyCounts, orderingTicket);
    (void)runtimeHandle;
    EXEC_NPU_CMD_ORDERED(
        aclnnScatterIoFromStagingC8,
        keepalive,
        packedHbmKv,
        staging,
        completion,
        hbmBlockTable,
        dstSlots,
        copyCounts,
        packedHbmKv);
}

void scatter_io_from_staging_c8_graph_out_meta(
    at::Tensor packedHbmKv, const at::Tensor& hbmBlockTable,
    const at::Tensor& dstSlots, const at::Tensor& copyCounts,
    at::Tensor, int64_t, int64_t, int64_t, int64_t)
{
    CheckGraphInputs(packedHbmKv, hbmBlockTable, dstSlots, copyCounts);
}
#endif
}  // namespace custom

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("scatter_io_from_staging_c8_plan_out", &custom::scatter_io_from_staging_c8_plan_out_npu);
    m.impl("npu_scatter_io_from_staging_c8",
        &custom::npu_scatter_io_from_staging_c8_npu);
#if ENABLE_AICPU_KERNEL
    m.impl("scatter_io_from_staging_c8_graph_out",
        &custom::scatter_io_from_staging_c8_graph_out_npu);
#endif
}

TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("scatter_io_from_staging_c8_plan_out", &custom::scatter_io_from_staging_c8_plan_out_meta);
    m.impl("npu_scatter_io_from_staging_c8",
        &custom::npu_scatter_io_from_staging_c8_meta);
#if ENABLE_AICPU_KERNEL
    m.impl("scatter_io_from_staging_c8_graph_out",
        &custom::scatter_io_from_staging_c8_graph_out_meta);
#endif
}
