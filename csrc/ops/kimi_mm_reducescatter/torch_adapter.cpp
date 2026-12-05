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
    Tensor send;
    Tensor receive;

    template <typename T>
    std::array<T, kKimiRankCount> gather(const T& value) const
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

        std::array<Record, kKimiRankCount> records{};
        TORCH_CHECK(aclrtMemcpy(records.data(), sizeof(records), receiveAddress, sizeof(records), ACL_MEMCPY_DEVICE_TO_HOST)
                        == ACL_SUCCESS,
                    "Could not download the Kimi Direct-UB setup records");
        std::array<T, kKimiRankCount> peers{};
        for (uint32_t peer = 0; peer < kKimiRankCount; ++peer) {
            std::memcpy(&peers[peer], records[peer].data(), sizeof(T));
        }
        return peers;
    }

    bool allReady(bool ready) const
    {
        const auto peers = gather(static_cast<uint8_t>(ready));
        return std::all_of(peers.begin(), peers.end(), [](uint8_t peer) { return peer != 0; });
    }
};

struct KimiMMReduceScatterContext;

#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
// CANN 9.3.0 ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_UB_MULTI_PORT_PATH = 3
constexpr uint64_t kUbMultiPortPathAttrVal = 3ULL;

struct KimiMMReduceScatterContext {
    int32_t device_id = 0;
    uint32_t rank = 0;
    uint32_t core_pairs = 0;
    uint64_t slot_data_bytes = 6ULL * 1024 * 1024;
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

bool exportContext(KimiMMReduceScatterContext& ctx, int rank)
{
    ctx.rank = static_cast<uint32_t>(rank);
    ctx.ready_flag_off = kKimiSlotCount * ctx.slot_data_bytes;
    ctx.done_flag_off = ctx.ready_flag_off + 4096ULL;
    ctx.sym_total_bytes = ctx.ready_flag_off + kKimiFlagRegionBytes;

    aclError ret = aclrtGetDevice(&ctx.device_id);
    if (ret != ACL_SUCCESS) {
        return false;
    }
    ctx.core_pairs = kimi_mm_reducescatter_core_pairs();
    if (ctx.core_pairs == 0) {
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

constexpr int64_t kMaxRows = 768;
constexpr int64_t kNDFormat = 2;
constexpr int64_t kNZFormat = 29;

struct DecodePlan {
    KimiMixRoute route;
    KimiCubePolicy policy;
    uint32_t left_columns;
    bool use_32_pairs = false;
};

constexpr DecodePlan full{KimiMixRoute::FullDirectUb, KimiCubePolicy::Compact, 3584};
constexpr DecodePlan evenPanels{KimiMixRoute::Pipe2, KimiCubePolicy::Compact, 3584};
constexpr DecodePlan compact{KimiMixRoute::Pipe2, KimiCubePolicy::Compact, 3072};
constexpr DecodePlan skewDeep{KimiMixRoute::Pipe2, KimiCubePolicy::SkewDeepRows, 3072};
constexpr DecodePlan skew32{KimiMixRoute::Pipe2, KimiCubePolicy::SkewDeepRows, 3072, true};
constexpr DecodePlan largeResident{KimiMixRoute::Pipe2, KimiCubePolicy::LargeL1Resident, 3072};
constexpr DecodePlan largeResident32{KimiMixRoute::Pipe2, KimiCubePolicy::LargeL1Resident, 3072, true};
constexpr DecodePlan largeDeep32{KimiMixRoute::Pipe2, KimiCubePolicy::LargeBothDeep, 3072, true};

// One plan per physical M. All eight ranks select the same plan from the
// input row count. The table is specific to A5, K=1536 and N=7168.
constexpr std::array<DecodePlan, kMaxRows / kKimiRankCount> kDecodePlans{
    full, full, full, full, full, full, full, full,  // M=8 to 64
    full, full, full, full, full, full, full, full,  // M=72 to 128
    skewDeep, skewDeep, compact, skewDeep, compact, skewDeep, skewDeep, skewDeep,  // M=136 to 192
    compact, skewDeep, compact, compact, skewDeep, compact, evenPanels, compact,  // M=200 to 256
    skewDeep, skewDeep, skewDeep, skewDeep, skewDeep, skewDeep, skewDeep, skewDeep,  // M=264 to 320
    skewDeep, skewDeep, skewDeep, skewDeep, skewDeep, skewDeep, skewDeep, skewDeep,  // M=328 to 384
    skew32, skew32, skewDeep, skew32, skew32, skewDeep, skew32, skew32,  // M=392 to 448
    skewDeep, skew32, skewDeep, skew32, skew32, skew32, skewDeep, skew32,  // M=456 to 512
    largeResident, largeResident, largeResident, largeResident32, largeResident, largeResident32, largeResident, largeResident,  // M=520 to 576
    largeResident32, largeResident32, largeResident32, largeResident32, largeResident32, largeResident32, largeResident32, largeResident32,  // M=584 to 640
    largeResident, largeResident32, largeResident32, largeResident32, largeResident32, largeResident32, largeResident32, largeResident32,  // M=648 to 704
    largeResident32, largeResident, largeDeep32, largeDeep32, largeDeep32, largeDeep32, largeDeep32, largeDeep32,  // M=712 to 768
};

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

std::array<char, 36> eligibleNode(const Tensor& weight, c10::Device device)
{
    std::array<char, 36> node{};
#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
    if (weight.device() != device || weight.scalar_type() != at::kBFloat16 ||
        weight.sizes() != at::IntArrayRef({kKimiHiddenSize, kKimiLocalInputSize})) {
        return node;
    }
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    if (!boot.read(node.data(), node.size())) {
        node.fill(0);
    }
#else
    // Participate in the same rendezvous even when this build lacks Direct-UB.
    (void)weight;
    (void)device;
#endif
    return node;
}

#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
bool connectPeers(KimiMMReduceScatterContext& ctx, const HcclBootstrap& bootstrap)
{
    PeerExport local{};
    if (exportContext(ctx, bootstrap.rank)) {
        std::copy_n(ctx.export_key, kIpcKeyBytes, local.key.begin());
        local.pid = ctx.pid;
    }
    const auto peers = bootstrap.gather(local);
    if (std::any_of(peers.begin(), peers.end(), [](const PeerExport& peer) { return peer.pid <= 0; })) {
        return false;
    }

    bool ready = true;
    if (ctx.need_pid_whitelist) {
        std::array<int32_t, kKimiRankCount - 1> pids{};
        size_t count = 0;
        for (uint32_t peer = 0; peer < peers.size(); ++peer) {
            if (peer != ctx.rank) {
                pids[count++] = peers[peer].pid;
            }
        }
        ready = aclrtIpcMemSetImportPid(ctx.export_key, pids.data(), pids.size()) == ACL_SUCCESS;
    }
    if (!bootstrap.allReady(ready)) {
        return false;
    }

    ctx.imported_keys.reserve(kKimiRankCount - 1);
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
    if (rankSize != kKimiRankCount) {
        return nullptr;
    }

    // Use the worker's current NPU even if its weight is ineligible. Such a rank
    // still has to advertise its rejection to the rest of the HCCL group.
    const auto device = stream.device();
    constexpr auto recordBytes = static_cast<int64_t>(sizeof(PeerExport));
    const auto options = at::TensorOptions().device(device).dtype(at::kByte);
    const HcclBootstrap bootstrap{comm, stream.stream(), rank, at::empty({recordBytes}, options),
                                  at::empty({kKimiRankCount * recordBytes}, options)};
    const auto node = eligibleNode(weight, device);
    const auto nodes = bootstrap.gather(node);
    if (node[0] == 0 || std::any_of(nodes.begin(), nodes.end(), [&](const auto& peer) { return peer != node; })) {
        return nullptr;
    }

#ifdef VLLM_ASCEND_ENABLE_KIMI_MM_REDUCESCATTER
    c10_npu::NPUGuard guard(device);
    auto ctx = std::make_shared<KimiMMReduceScatterContext>();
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
    if (input.dim() != 2 || input.size(1) != kKimiLocalInputSize || input.scalar_type() != at::kBFloat16 ||
        input.device() != ctx->full_weight.device() || !input.is_contiguous() || input.size(0) <= 0 ||
        input.size(0) > kMaxRows || input.size(0) % kKimiRankCount != 0) {
        return std::nullopt;
    }
    const auto m = static_cast<uint32_t>(input.size(0));
    const auto plan = kDecodePlans[m / kKimiRankCount - 1];
    const bool fullWidth = plan.route == KimiMixRoute::FullDirectUb;
    const uint32_t corePairs = plan.use_32_pairs && ctx->core_pairs >= 32 ? 32 : ctx->core_pairs;
    const uint64_t columns = fullWidth ? kKimiHiddenSize : kKimiHiddenSize - plan.left_columns;
    const uint64_t capacity = fullWidth ? kKimiSlotCount * ctx->slot_data_bytes : ctx->slot_data_bytes;
    TORCH_CHECK(m * columns * sizeof(at::BFloat16) <= capacity, "The projection exceeds its Direct-UB slot");

    const int64_t rows = m / kKimiRankCount;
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
    const auto outputRows = static_cast<uint32_t>(out.size(0));
    at_npu::native::OpCommand::RunOpApiV2(
        "kimi_mm_reducescatter", [stream, input, destination, ctx, corePairs, m, outputRows, plan]() -> int {
            return launch_kimi_mm_reducescatter(
                stream.stream(false), input.data_ptr(), ctx->full_weight.data_ptr(), ctx->local_sym, ctx->meta_dev,
                destination.data_ptr(), corePairs, m, outputRows, ctx->rank, ctx->slot_data_bytes, ctx->ready_flag_off,
                ctx->done_flag_off, plan.route, plan.policy, plan.left_columns);
        });
    return out;
#endif
}

}  // namespace vllm_ascend
