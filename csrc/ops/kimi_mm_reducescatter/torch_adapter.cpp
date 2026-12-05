// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "kimi_mm_reducescatter.h"
#include "../../ops.h"

namespace vllm_ascend {
namespace {

using at::Tensor;

constexpr size_t kIpcKeyBytes = 256;

struct PeerExport {
    std::array<char, kIpcKeyBytes> key{};
    int32_t pid = 0;
};

struct HcclBootstrap {
    HcclComm comm;
    aclrtStream stream;
    uint32_t rank;
    uint32_t rank_count;
    Tensor send;
    Tensor receive;

    template <typename T>
    std::vector<T> gather(const T& value) const
    {
        static_assert(std::is_trivially_copyable_v<T>);
        constexpr size_t wordCount = (sizeof(T) + sizeof(int32_t) - 1) / sizeof(int32_t);
        using Record = std::array<int32_t, wordCount>;
        static_assert(sizeof(Record) <= sizeof(PeerExport));
        Record local{};
        std::memcpy(local.data(), &value, sizeof(T));
        auto* sendAddress = send.data_ptr<uint8_t>();
        auto* receiveAddress = receive.data_ptr<uint8_t>();
        TORCH_CHECK(aclrtMemcpy(sendAddress, sizeof(Record), local.data(), sizeof(Record), ACL_MEMCPY_HOST_TO_DEVICE)
                        == ACL_SUCCESS,
                    "Could not upload the Kimi Direct-UB setup record");
        const auto status = HcclAllGather(sendAddress, receiveAddress, wordCount, HCCL_DATA_TYPE_INT32, comm, stream);
        TORCH_CHECK(status == HCCL_SUCCESS, "Kimi Direct-UB setup all-gather failed, HCCL error ", status);
        TORCH_CHECK(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "Kimi Direct-UB setup all-gather did not complete");

        std::vector<Record> records(rank_count);
        const size_t bytes = rank_count * sizeof(Record);
        TORCH_CHECK(aclrtMemcpy(records.data(), bytes, receiveAddress, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
                    "Could not download the Kimi Direct-UB setup records");
        std::vector<T> peers(rank_count);
        for (uint32_t peer = 0; peer < rank_count; ++peer) {
            std::memcpy(&peers[peer], records[peer].data(), sizeof(T));
        }
        return peers;
    }

    bool allReady(bool ready) const
    {
        const auto peers = gather(static_cast<int32_t>(ready));
        return std::all_of(peers.begin(), peers.end(), [](int32_t peer) { return peer != 0; });
    }
};

struct KimiMMReduceScatterContext;

#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
// CANN 9.3.0 ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_UB_MULTI_PORT_PATH = 3
constexpr uint64_t kUbMultiPortPathAttrVal = 3ULL;

struct KimiMMReduceScatterContext {
    int32_t device_id = 0;
    uint32_t rank = 0;
    uint32_t rank_count = 0;
    uint32_t input_size = 0;
    uint64_t slot_data_bytes = kKimiSlotBytes;
    uint64_t sym_total_bytes = 0;
    uint64_t ready_flag_off = 0;
    uint64_t done_flag_off = 0;

    void* local_sym = nullptr;
    void* meta_dev = nullptr;
    KimiMMReduceScatterComm meta_host{};

    char export_key[kIpcKeyBytes]{};
    int32_t pid = 0;
    bool need_pid_whitelist = false;
    std::vector<std::array<char, kIpcKeyBytes>> imported_keys;
    Tensor full_weight;

    void closeImports()
    {
        for (auto& key : imported_keys) {
            aclrtIpcMemClose(key.data());
        }
        imported_keys.clear();
    }

    ~KimiMMReduceScatterContext()
    {
        if (local_sym == nullptr && meta_dev == nullptr && imported_keys.empty()) {
            return;
        }
        int32_t previous_device = -1;
        aclrtGetDevice(&previous_device);
        if (previous_device != device_id && aclrtSetDevice(device_id) != ACL_SUCCESS) {
            return;
        }
        closeImports();
        if (local_sym != nullptr) {
            aclrtFree(local_sym);
            local_sym = nullptr;
        }
        if (meta_dev != nullptr) {
            aclrtFree(meta_dev);
            meta_dev = nullptr;
        }
        if (previous_device >= 0 && previous_device != device_id) {
            aclrtSetDevice(previous_device);
        }
    }
};

bool exportContext(KimiMMReduceScatterContext& ctx, const HcclBootstrap& bootstrap)
{
    ctx.rank = bootstrap.rank;
    ctx.rank_count = bootstrap.rank_count;
    ctx.slot_data_bytes = kKimiSlotBytes * ctx.rank_count / kKimiMaxRankCount;
    ctx.ready_flag_off = kKimiSlotCount * ctx.slot_data_bytes;
    ctx.done_flag_off = ctx.ready_flag_off + 4096ULL;
    ctx.sym_total_bytes = ctx.ready_flag_off + kKimiFlagRegionBytes;

    aclError ret = aclrtGetDevice(&ctx.device_id);
    if (ret != ACL_SUCCESS) {
        return false;
    }
    if (!kimi_mm_reducescatter_has_required_cores()) {
        return false;
    }
    ret = aclrtMalloc(&ctx.local_sym, ctx.sym_total_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS || ctx.local_sym == nullptr) {
        return false;
    }
    ret = aclrtMemset(
        static_cast<uint8_t*>(ctx.local_sym) + ctx.ready_flag_off,
        kKimiFlagRegionBytes,
        0,
        kKimiFlagRegionBytes);
    if (ret != ACL_SUCCESS) {
        return false;
    }
    ret = aclrtMalloc(&ctx.meta_dev, sizeof(KimiMMReduceScatterComm), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS || ctx.meta_dev == nullptr) {
        return false;
    }

    std::memset(&ctx.meta_host, 0, sizeof(KimiMMReduceScatterComm));
    ctx.meta_host.peerPtrs[ctx.rank] = reinterpret_cast<uint64_t>(ctx.local_sym);
    ret = aclrtMemcpy(ctx.meta_dev, sizeof(KimiMMReduceScatterComm), &ctx.meta_host, sizeof(KimiMMReduceScatterComm),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        return false;
    }

    std::memset(ctx.export_key, 0, kIpcKeyBytes);
    ret = aclrtIpcMemGetExportKey(
        ctx.local_sym,
        ctx.sym_total_bytes,
        ctx.export_key,
        kIpcKeyBytes,
        ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION);
    if (ret != ACL_SUCCESS) {
        ctx.need_pid_whitelist = true;
        ret = aclrtIpcMemGetExportKey(
            ctx.local_sym,
            ctx.sym_total_bytes,
            ctx.export_key,
            kIpcKeyBytes,
            0ULL);
        if (ret != ACL_SUCCESS) {
            return false;
        }
    }
    if (aclrtDeviceGetBareTgid(&ctx.pid) != ACL_SUCCESS) {
        return false;
    }

    return aclrtIpcMemSetAttr(ctx.export_key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK, kUbMultiPortPathAttrVal) == ACL_SUCCESS;
}

constexpr int64_t kNDFormat = 2;
constexpr int64_t kNZFormat = 29;

struct DecodePlan {
    KimiMixRoute route;
    KimiCubePolicy policy;
    uint32_t left_columns;
};

// Small and large shapes share the full-width GEMM followed by one reduction.
constexpr DecodePlan decodePlan(uint64_t m)
{
    if (m <= 128 || m > 512) {
        return {KimiMixRoute::FullDirectUb, KimiCubePolicy::Compact, kKimiHiddenSize};
    }
    if (m <= 384) {
        return {KimiMixRoute::Pipe2, KimiCubePolicy::Compact, m == 248 ? kKimiHiddenSize / 2 : 3072U};
    }
    return {KimiMixRoute::Pipe2, KimiCubePolicy::SkewDeepRows, 3072};
}

Tensor formatCast(const Tensor& weight, int64_t format)
{
    using FormatCast = Tensor(const Tensor&, int64_t, std::optional<int64_t>, std::optional<int64_t>);
    static auto cast = c10::Dispatcher::singleton().findSchemaOrThrow("npu::npu_format_cast", "").typed<FormatCast>();
    return cast.call(weight, format, std::nullopt, std::nullopt);
}

#endif

struct ContextKey {
    std::string group;
    const c10::TensorImpl* weight;

    bool operator==(const ContextKey& other) const
    {
        return group == other.group && weight == other.weight;
    }
};

struct ContextKeyHash {
    size_t operator()(const ContextKey& key) const
    {
        return std::hash<std::string>{}(key.group) ^ (std::hash<const c10::TensorImpl*>{}(key.weight) << 1);
    }
};

struct PreparedProjection {
    explicit PreparedProjection(const Tensor& weight) : source_weight(weight) {}

    Tensor source_weight;
    std::mutex mutex;
    bool prepared = false;
    std::optional<uint32_t> weight_version;
    std::shared_ptr<KimiMMReduceScatterContext> context;
};

std::mutex g_projection_mutex;
std::unordered_map<ContextKey, std::shared_ptr<PreparedProjection>, ContextKeyHash> g_projections;

std::optional<uint32_t> weightVersion(const Tensor& weight)
{
    if (weight.is_inference()) {
        return std::nullopt;
    }
    return weight.unsafeGetTensorImpl()->version_counter().current_version();
}

struct ProjectionEligibility {
    std::array<char, 36> node{};
    uint32_t input_size = 0;
};

ProjectionEligibility eligibleProjection(const Tensor& weight, c10::Device device, uint32_t rankCount)
{
    ProjectionEligibility eligible;
#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
    if (weight.device() != device || weight.scalar_type() != at::kBFloat16 || weight.dim() != 2 ||
        weight.size(0) != kKimiHiddenSize ||
        (weight.size(1) != kKimiLocalInputSize && weight.size(1) != kKimiFullInputSize / rankCount)) {
        return eligible;
    }
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    if (boot.read(eligible.node.data(), eligible.node.size())) {
        eligible.input_size = static_cast<uint32_t>(weight.size(1));
    }
#else
    // Participate in the same rendezvous even when this build lacks Direct-UB.
    (void)weight;
    (void)device;
    (void)rankCount;
#endif
    return eligible;
}

#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
bool connectPeers(KimiMMReduceScatterContext& ctx, const HcclBootstrap& bootstrap)
{
    PeerExport local{};
    if (exportContext(ctx, bootstrap)) {
        std::copy_n(ctx.export_key, kIpcKeyBytes, local.key.begin());
        local.pid = ctx.pid;
    }
    const auto peers = bootstrap.gather(local);
    if (std::any_of(peers.begin(), peers.end(), [](const PeerExport& peer) { return peer.pid <= 0; })) {
        return false;
    }

    bool ready = true;
    if (ctx.need_pid_whitelist) {
        std::array<int32_t, kKimiMaxRankCount - 1> pids{};
        size_t count = 0;
        for (uint32_t peer = 0; peer < peers.size(); ++peer) {
            if (peer != ctx.rank) {
                pids[count++] = peers[peer].pid;
            }
        }
        ready = aclrtIpcMemSetImportPid(ctx.export_key, pids.data(), count) == ACL_SUCCESS;
    }
    if (!bootstrap.allReady(ready)) {
        return false;
    }

    ctx.imported_keys.reserve(bootstrap.rank_count - 1);
    for (uint32_t peer = 0; peer < peers.size(); ++peer) {
        if (peer == ctx.rank) {
            continue;
        }
        auto key = peers[peer].key;
        void* address = nullptr;
        if (aclrtIpcMemImportByKey(&address, key.data(), ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS) != ACL_SUCCESS ||
            address == nullptr) {
            ready = false;
            break;
        }
        ctx.imported_keys.push_back(key);
        ctx.meta_host.peerPtrs[peer] = reinterpret_cast<uint64_t>(address);
    }
    if (ready) {
        ready = aclrtMemcpy(ctx.meta_dev, sizeof(KimiMMReduceScatterComm), &ctx.meta_host, sizeof(KimiMMReduceScatterComm),
                            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    }
    return bootstrap.allReady(ready);
}

#endif

std::shared_ptr<KimiMMReduceScatterContext> prepareContext(
    const Tensor& weight, const std::string& hcom, const c10_npu::NPUStream& stream)
{
    HcclComm comm = nullptr;
    const auto status = HcclCommGetHandleWithName(hcom.c_str(), &comm);
    TORCH_CHECK(status == HCCL_SUCCESS && comm != nullptr,
                "Could not resolve the Kimi O-projection HCCL communicator, HCCL error ", status);
    uint32_t rankSize = 0;
    uint32_t rank = 0;
    TORCH_CHECK(HcclGetRankSize(comm, &rankSize) == HCCL_SUCCESS &&
                    HcclGetRankId(comm, &rank) == HCCL_SUCCESS && rank < rankSize,
                "Could not query the Kimi O-projection HCCL communicator");
    if (rankSize != 2 && rankSize != 4 && rankSize != kKimiMaxRankCount) {
        return nullptr;
    }

    // Use the worker's current NPU even if its weight is ineligible. Such a rank
    // still has to advertise its rejection to the rest of the HCCL group.
    const auto device = stream.device();
    constexpr auto recordBytes = static_cast<int64_t>(sizeof(PeerExport));
    const auto options = at::TensorOptions().device(device).dtype(at::kByte);
    const HcclBootstrap bootstrap{comm, stream.stream(), rank, rankSize, at::empty({recordBytes}, options),
                                  at::empty({rankSize * recordBytes}, options)};
    const auto eligible = eligibleProjection(weight, device, rankSize);
    const auto peers = bootstrap.gather(eligible);
    if (eligible.input_size == 0 || std::any_of(peers.begin(), peers.end(), [&](const auto& peer) {
            return peer.node != eligible.node || peer.input_size != eligible.input_size;
        })) {
        return nullptr;
    }

#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
    c10_npu::NPUGuard guard(device);
    auto ctx = std::make_shared<KimiMMReduceScatterContext>();
    ctx->input_size = eligible.input_size;
    bool ready = connectPeers(*ctx, bootstrap);
    if (ready) {
        try {
            ctx->full_weight = formatCast(formatCast(weight, kNDFormat).t().contiguous(), kNZFormat);
            ready = aclrtSynchronizeStream(stream.stream()) == ACL_SUCCESS;
        } catch (const c10::Error& error) {
            TORCH_WARN("Kimi O projection could not pack its weight: ", error.what_without_backtrace());
            ready = false;
        }
        ready = bootstrap.allReady(ready);
    }
    if (!ready) {
        // All imports are closed before any peer releases its export.
        ctx->closeImports();
        (void)bootstrap.allReady(true);
        return nullptr;
    }
    return ctx;
#else
    return nullptr;
#endif
}

std::shared_ptr<KimiMMReduceScatterContext> contextFor(const Tensor& weight, const std::string& hcom)
{
    ContextKey key{hcom, weight.unsafeGetTensorImpl()};
    std::shared_ptr<PreparedProjection> projection;
    {
        std::lock_guard<std::mutex> lock(g_projection_mutex);
        auto found = g_projections.find(key);
        if (found != g_projections.end()) {
            projection = found->second;
        } else {
            projection = std::make_shared<PreparedProjection>(weight);
            g_projections.emplace(std::move(key), projection);
        }
    }
    std::lock_guard<std::mutex> lock(projection->mutex);
    if (!projection->prepared) {
        aclmdlRICaptureStatus status{};
        aclmdlRI graph{};
        const auto stream = c10_npu::getCurrentNPUStream();
        if (aclmdlRICaptureGetInfo(stream.stream(false), &status, &graph) != ACL_SUCCESS ||
            status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
            return nullptr;
        }
        projection->context = prepareContext(projection->source_weight, hcom, stream);
        projection->weight_version = weightVersion(projection->source_weight);
        projection->prepared = true;
    }
    // Queued graphs retain the packed weight and IPC addresses until worker shutdown.
    return projection->weight_version == weightVersion(weight) ? projection->context : nullptr;
}

}  // namespace

std::optional<at::Tensor> kimi_mm_reducescatter(
    const at::Tensor& weight, const std::string& hcom,
    const std::optional<at::Tensor>& activation, std::optional<at::Tensor> output)
{
#ifndef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
    (void)activation;
    (void)output;
    (void)contextFor(weight, hcom);
    return std::nullopt;
#else
    auto ctx = contextFor(weight, hcom);
    if (!ctx || !activation) {
        return std::nullopt;
    }
    const auto& input = *activation;
    if (input.dim() != 2 || input.size(1) != ctx->input_size || input.scalar_type() != at::kBFloat16 ||
        input.device() != ctx->full_weight.device() || !input.is_contiguous() || input.size(0) <= 0 ||
        input.size(0) % ctx->rank_count != 0) {
        return std::nullopt;
    }
    const auto m = static_cast<uint64_t>(input.size(0));
    const auto plan = decodePlan(m);
    const bool fullWidth = plan.route == KimiMixRoute::FullDirectUb;
    const bool usesPanelPipeline = ctx->rank_count != kKimiMaxRankCount || m > kKimiTileRows;
    const uint64_t columns = usesPanelPipeline ? kKimiPipelinePanelWidth
        : (fullWidth ? kKimiHiddenSize : kKimiHiddenSize - plan.left_columns);
    const uint64_t tileRows = usesPanelPipeline
        ? ctx->rank_count * kKimiPipelinePanelRowsPerRank
        : m;
    TORCH_CHECK(tileRows * columns * sizeof(at::BFloat16) <= ctx->slot_data_bytes,
                "The projection tile exceeds its Direct-UB slot");

    const int64_t rows = m / ctx->rank_count;
    using GetFormat = int64_t(const Tensor&);
    static auto getFormat = c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "").typed<GetFormat>();
    if (getFormat.call(input) != kNDFormat || reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 != 0) {
        return std::nullopt;
    }
    auto out = output ? *output : at::empty({rows, kKimiHiddenSize}, input.options());
    if (out.dim() != 2 || out.size(0) > rows || out.size(1) != kKimiHiddenSize || out.device() != input.device() ||
        out.scalar_type() != input.scalar_type() || !out.is_contiguous() || getFormat.call(out) != kNDFormat ||
        reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 != 0 || out.is_alias_of(input) || out.is_alias_of(weight)) {
        return std::nullopt;
    }

    c10_npu::NPUGuard guard(input.device());
    const auto stream = c10_npu::getCurrentNPUStream();
    const Tensor destination = out;
    const auto outputRows = static_cast<uint64_t>(out.size(0));
    at_npu::native::OpCommand::RunOpApiV2(
        "kimi_mm_reducescatter", [stream, input, destination, ctx, m, outputRows, plan]() -> int {
            return launch_kimi_mm_reducescatter(
                stream.stream(false), input.data_ptr(), ctx->full_weight.data_ptr(), ctx->local_sym, ctx->meta_dev,
                destination.data_ptr(), m, outputRows, ctx->rank, ctx->rank_count, ctx->input_size,
                ctx->slot_data_bytes, ctx->ready_flag_off,
                ctx->done_flag_off, plan.route, plan.policy, plan.left_columns);
        });
    return out;
#endif
}

}  // namespace vllm_ascend
