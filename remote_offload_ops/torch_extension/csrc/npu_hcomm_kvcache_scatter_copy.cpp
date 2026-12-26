#include <acl/acl.h>

#include <cstdlib>
#include <array>
#include <utility>
#include <torch/extension.h>

#include "ops_common.h"
#include "../../hcomm_kernel/kvcache_scatter_copy_hcomm_args.h"
#include "../../hcomm_kernel/raw_ub_hybrid_protocol.h"

namespace custom {
bool npu_hcomm_kvcache_pool_get_default_hybrid_context(HcommRawScatterRuntimeContext& context);
bool npu_hcomm_kvcache_pool_get_default_graph_context(
    HcommRawScatterRuntimeContext& context);
std::pair<at::Tensor, at::Tensor>
npu_hcomm_kvcache_pool_get_graph_io_views(
    int64_t stagingRegion, int64_t completionSlot, int64_t stagingTokens);
void npu_hcomm_kvcache_pool_mark_remote_attention_submission(
    uint64_t generation);

namespace {

aclrtFuncHandle GetScatterCopyKernel()
{
    static aclrtBinHandle binary = nullptr;
    static aclrtFuncHandle function = nullptr;
    if (function == nullptr) {
        const char* json = std::getenv("HCOMM_KVCACHE_SCATTER_COPY_JSON");
        if (json == nullptr) {
            json = "/usr/local/Ascend/cann/opp/built-in/op_impl/aicpu/config/ccl_kernel.json";
        }
        aclrtBinaryLoadOption option{};
        option.type = ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
        option.value.cpuKernelMode = 0;
        aclrtBinaryLoadOptions options{};
        options.numOpt = 1;
        options.options = &option;
        aclError result = aclrtBinaryLoadFromFile(json, &options, &binary);
        TORCH_CHECK(result == ACL_SUCCESS, "aclrtBinaryLoadFromFile failed for ", json, ": ", result);
        result = aclrtBinaryGetFunction(binary, "HcommKvcacheScatterCopy", &function);
        TORCH_CHECK(result == ACL_SUCCESS, "aclrtBinaryGetFunction(HcommKvcacheScatterCopy) failed: ", result);
    }
    return function;
}

void Append(aclrtArgsHandle args, HcommKvcacheScatterCopyArgs& value)
{
    aclrtParamHandle parameter;
    const aclError result = aclrtKernelArgsAppend(args, &value, sizeof(value), &parameter);
    TORCH_CHECK(result == ACL_SUCCESS, "aclrtKernelArgsAppend(HcommKvcacheScatterCopy) failed: ", result);
}

void LaunchParams(
    HcommKvcacheScatterCopyArgs& params, const c10_npu::NPUStream& stream)
{
    aclrtArgsHandle args = nullptr;
    aclrtFuncHandle function = GetScatterCopyKernel();
    aclError result = aclrtKernelArgsInit(function, &args);
    TORCH_CHECK(result == ACL_SUCCESS,
        "aclrtKernelArgsInit(HcommKvcacheScatterCopy) failed: ", result);
    Append(args, params);
    result = aclrtKernelArgsFinalize(args);
    TORCH_CHECK(result == ACL_SUCCESS,
        "aclrtKernelArgsFinalize(HcommKvcacheScatterCopy) failed: ", result);
    aclrtLaunchKernelAttr attribute{};
    attribute.id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    attribute.value.timeout = 30;
    aclrtLaunchKernelCfg config{};
    config.numAttrs = 1;
    config.attrs = &attribute;
    result = aclrtLaunchKernelWithConfig(
        function, 1, stream.stream(true), &config, args, nullptr);
    TORCH_CHECK(result == ACL_SUCCESS,
        "aclrtLaunchKernelWithConfig(HcommKvcacheScatterCopy) failed: ",
        result);
}

} // namespace

static void LaunchScatterCopy(
    const at::Tensor& hbmKpe, const at::Tensor& hbmCkv,
    const at::Tensor& hbmBlockTable, const at::Tensor& dramBlockTable,
    const at::Tensor& srcTokenIds, const at::Tensor& dstSlots, const at::Tensor& copyCounts,
    const at::Tensor& readyFlag, int64_t layerId, bool localOnly,
    bool requireIoOnly)
{
    // The current raw-Hcomm path receives a layer-local dram block-table view.
    // Keep this public argument for the future full [B, L, max_blocks] table.
    (void)layerId;

    HcommRawScatterRuntimeContext context{};
    TORCH_CHECK(npu_hcomm_kvcache_pool_get_default_hybrid_context(context),
        "no raw Hcomm connection in this Python process");
    if (requireIoOnly) {
        TORCH_CHECK(
            context.hostTokenGather != 0 &&
                context.scatterAfterGather == 0 &&
                context.ioBytes == kRawUbFlatC8TokenBytes,
            "npu_hcomm_kvcache_io requires host token gather with "
            "scatter_after_gather=false and io_bytes=656; "
            "AICPU scatter is forbidden.");
    }

    HcommKvcacheScatterCopyArgs params{
        hbmKpe.data_ptr(), hbmCkv.data_ptr(), context.hbmStaging,
        hbmBlockTable.data_ptr<int32_t>(), dramBlockTable.data_ptr<uint64_t>(),
        srcTokenIds.data_ptr<int32_t>(), dstSlots.data_ptr<int32_t>(), copyCounts.data_ptr<int32_t>(),
        readyFlag.data_ptr<int32_t>(), context.laneThreads[0], context.laneChannels[0],
        static_cast<uint64_t>(hbmKpe.size(0)), context.hbmStagingBlocks,
        static_cast<uint64_t>(hbmBlockTable.size(1)),
        static_cast<uint64_t>(dramBlockTable.size(1)), static_cast<uint64_t>(copyCounts.size(0)),
        context.laneCount, {}, {}, context.stagingGva, context.commandGva, context.deviceControl,
        context.generation, context.hostPushPercent, context.commandSlots,
        localOnly ? 1ULL : 0ULL, context.profileRing, context.profileSlots,
        context.hostTokenGather, context.scatterAfterGather,
        context.deferCompletionToAttention, context.ioBytes};
    params.tokenSourceMode = kHcommTokenSourceSwapped;
    for (uint64_t lane = 0; lane < context.laneCount; ++lane) {
        params.laneThreads[lane] = context.laneThreads[lane];
        params.laneChannels[lane] = context.laneChannels[lane];
    }

    LaunchParams(params, c10_npu::getCurrentNPUStream());
    if (!localOnly && context.hostTokenGather != 0 &&
        context.scatterAfterGather == 0 &&
        context.deferCompletionToAttention != 0) {
        npu_hcomm_kvcache_pool_mark_remote_attention_submission(
            context.generation);
    }
}

void hcomm_kvcache_io_graph_out(
    const at::Tensor& packedHbmKv,
    const at::Tensor& hbmBlockTable,
    const at::Tensor& dramBlockTable,
    const at::Tensor& srcTokenIds,
    const at::Tensor& dstSlots,
    const at::Tensor& copyCounts,
    const at::Tensor& readyGeneration,
    const at::Tensor& generation,
    at::Tensor orderingTicket,
    int64_t stagingRegion,
    int64_t completionSlot,
    int64_t stagingTokens,
    int64_t runtimeHandle)
{
    HcommRawScatterRuntimeContext context{};
    TORCH_CHECK(npu_hcomm_kvcache_pool_get_default_graph_context(context),
        "no raw Hcomm graph connection in this Python process");
    auto graphViews = npu_hcomm_kvcache_pool_get_graph_io_views(
        stagingRegion, completionSlot, stagingTokens);
    at::Tensor& staging = graphViews.first;
    at::Tensor& completion = graphViews.second;
    const uintptr_t stagingBase = reinterpret_cast<uintptr_t>(
        context.hbmStaging);
    const uintptr_t stagingAddress = reinterpret_cast<uintptr_t>(
        staging.data_ptr());
    const uint64_t stagingBytes =
        context.hbmStagingBlocks * kRawUbBlockBytes;
    TORCH_CHECK(stagingAddress >= stagingBase &&
            stagingAddress + staging.nbytes() <= stagingBase + stagingBytes,
        "Graph Hcomm staging view is outside the registered staging buffer");
    const uint64_t stagingOffset = stagingAddress - stagingBase;
    TORCH_CHECK(stagingOffset % kRawUbBlockBytes == 0,
        "Graph Hcomm staging view must be raw-pool-block aligned");
    HcommKvcacheScatterCopyArgs params{};
    params.hbmKpe = packedHbmKv.data_ptr();
    params.hbmCkv = packedHbmKv.data_ptr();
    params.hbmStaging = staging.data_ptr();
    params.hbmBlockTable = hbmBlockTable.data_ptr<int32_t>();
    params.dramBlockTable = dramBlockTable.data_ptr<uint64_t>();
    params.srcTokenIds = srcTokenIds.data_ptr<int32_t>();
    params.dstSlots = dstSlots.data_ptr<int32_t>();
    params.copyCounts = copyCounts.data_ptr<int32_t>();
    params.thread = context.laneThreads[0];
    params.channel = context.laneChannels[0];
    params.hbmBlockCount = packedHbmKv.size(0);
    params.hbmStagingBlocks = context.hbmStagingBlocks -
        stagingOffset / kRawUbBlockBytes;
    params.hbmMaxBlocks = hbmBlockTable.size(1);
    params.dramMaxBlocks = dramBlockTable.size(1);
    params.batchSize = copyCounts.size(0);
    params.laneCount = context.laneCount;
    params.stagingGva = context.stagingGva + stagingOffset;
    params.commandGva = context.commandGva;
    params.deviceControl = context.deviceControl;
    params.hostPushPercent = context.hostPushPercent;
    params.commandSlots = context.commandSlots;
    params.profileRing = context.profileRing;
    params.profileSlots = context.profileSlots;
    params.hostTokenGather = context.hostTokenGather;
    params.scatterAfterGather = context.scatterAfterGather;
    params.deferCompletionToAttention = context.deferCompletionToAttention;
    params.ioBytes = context.ioBytes;
    params.generation = (runtimeHandle & 1) == 0 ? 0 : 1;
    params.tokenSourceMode = static_cast<uint64_t>(runtimeHandle) >> 1;
    TORCH_CHECK(copyCounts.size(0) > 0 &&
            stagingTokens % copyCounts.size(0) == 0,
        "Graph staging token count must be divisible by batch size");
    params.syntheticCopyCount = static_cast<uint64_t>(
        stagingTokens / copyCounts.size(0));
    params.readyFlag = reinterpret_cast<int32_t*>(completion.data_ptr());
    params.readyGeneration = reinterpret_cast<const uint64_t*>(
        readyGeneration.data_ptr<int64_t>());
    params.generationTensor = reinterpret_cast<const uint64_t*>(
        generation.data_ptr<int64_t>());
    params.orderingTicket = reinterpret_cast<uint64_t*>(
        orderingTicket.data_ptr<int64_t>());
    for (uint64_t lane = 0; lane < context.laneCount; ++lane) {
        params.laneThreads[lane] = context.laneThreads[lane];
        params.laneChannels[lane] = context.laneChannels[lane];
    }
    LaunchParams(params, c10_npu::getCurrentNPUStream());
}

void hcomm_kvcache_io_graph_out_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, at::Tensor,
    int64_t, int64_t, int64_t, int64_t)
{
}

void npu_hcomm_kvcache_scatter_copy(
    const at::Tensor& hbmKpe, const at::Tensor& hbmCkv,
    const at::Tensor& hbmBlockTable, const at::Tensor& dramBlockTable,
    const at::Tensor& srcTokenIds, const at::Tensor& dstSlots, const at::Tensor& copyCounts,
    const at::Tensor& readyFlag, int64_t layerId)
{
    LaunchScatterCopy(hbmKpe, hbmCkv, hbmBlockTable, dramBlockTable,
        srcTokenIds, dstSlots, copyCounts, readyFlag, layerId, false, false);
}

void npu_hcomm_kvcache_io(
    const at::Tensor& packedHbmKv,
    const at::Tensor& hbmBlockTable,
    const at::Tensor& dramBlockTable,
    const at::Tensor& srcTokenIds,
    const at::Tensor& dstSlots,
    const at::Tensor& copyCounts,
    const at::Tensor& readyFlag,
    int64_t layerId)
{
    TORCH_CHECK(
        packedHbmKv.defined() && packedHbmKv.dim() == 4 &&
            packedHbmKv.size(0) > 0 && packedHbmKv.size(1) == 128 &&
            packedHbmKv.size(2) == 1 &&
            packedHbmKv.size(3) == kRawUbFlatC8TokenBytes &&
            packedHbmKv.element_size() == 1 &&
            packedHbmKv.is_contiguous(),
        "packed_hbm_kv must be a contiguous one-byte tensor "
        "[blocks,128,1,656].");
    LaunchScatterCopy(
        packedHbmKv, packedHbmKv, hbmBlockTable, dramBlockTable,
        srcTokenIds, dstSlots, copyCounts, readyFlag, layerId,
        false, true);
}

void npu_hcomm_kvcache_local_scatter(
    const at::Tensor& hbmKpe, const at::Tensor& hbmCkv,
    const at::Tensor& hbmBlockTable, const at::Tensor& dramBlockTable,
    const at::Tensor& srcTokenIds, const at::Tensor& dstSlots, const at::Tensor& copyCounts,
    const at::Tensor& readyFlag, int64_t layerId)
{
    LaunchScatterCopy(hbmKpe, hbmCkv, hbmBlockTable, dramBlockTable,
        srcTokenIds, dstSlots, copyCounts, readyFlag, layerId, true, false);
}

} // namespace custom

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("hcomm_kvcache_io_graph_out",
        &custom::hcomm_kvcache_io_graph_out);
}

TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("hcomm_kvcache_io_graph_out",
        &custom::hcomm_kvcache_io_graph_out_meta);
}
