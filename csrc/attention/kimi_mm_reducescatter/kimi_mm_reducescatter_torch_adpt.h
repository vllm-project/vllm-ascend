// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <torch_npu/csrc/aten/common/from_blob.h>

#include "op_kernel/kimi_mm_reducescatter_tiling_data.h"
#include "runtime_api.h"

namespace vllm_ascend::kimi_mmrs {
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
        const auto status = runtimeApi().allGather(sendAddress, receiveAddress, wordCount, HCCL_DATA_TYPE_INT32, comm, stream);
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

    bool allRanksReady(bool ready) const
    {
        const auto peers = gather(static_cast<int32_t>(ready));
        return std::all_of(peers.begin(), peers.end(), [](int32_t peer) { return peer != 0; });
    }
};

// CANN 9.3.0 ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_UB_MULTI_PORT_PATH = 3
constexpr uint64_t kUbMultiPortPathAttrVal = 3ULL;

struct KimiMMReduceScatterWorkspace {
    int32_t device_id = 0;
    uint32_t rank = 0;
    uint32_t rank_count = 0;
    uint64_t slot_data_bytes = kKimiSlotBytes;
    uint64_t sym_total_bytes = 0;
    uint64_t ready_flag_off = 0;
    uint64_t done_flag_off = 0;

    void* local_sym = nullptr;
    void* meta_dev = nullptr;
    Tensor local_sym_tensor;
    Tensor meta_tensor;
    Tensor empty_shard;
    KimiMMReduceScatterComm meta_host{};

    char export_key[kIpcKeyBytes]{};
    int32_t pid = 0;
    bool need_pid_whitelist = false;
    std::vector<std::array<char, kIpcKeyBytes>> imported_keys;

    void closeImports()
    {
        for (auto& key : imported_keys) {
            runtimeApi().closeImport(key.data());
        }
        imported_keys.clear();
    }

    ~KimiMMReduceScatterWorkspace()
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

struct KimiMMReduceScatterContext {
    uint32_t input_size = 0;
    Tensor full_weight;
    std::shared_ptr<KimiMMReduceScatterWorkspace> workspace;
};

bool exportWorkspace(KimiMMReduceScatterWorkspace& ctx, const HcclBootstrap& bootstrap)
{
    ctx.rank = bootstrap.rank;
    ctx.rank_count = bootstrap.rank_count;
    ctx.slot_data_bytes = KimiSlotBytes(ctx.rank_count);
    ctx.ready_flag_off = kKimiSlotCount * ctx.slot_data_bytes;
    ctx.done_flag_off = ctx.ready_flag_off + kKimiFlagHalfBytes;
    ctx.sym_total_bytes = ctx.ready_flag_off + kKimiFlagRegionBytes;

    aclError ret = aclrtGetDevice(&ctx.device_id);
    int64_t cubeCores = 0;
    int64_t vectorCores = 0;
    if (ret != ACL_SUCCESS ||
        runtimeApi().getDeviceInfo(ctx.device_id, ACL_DEV_ATTR_AICORE_CORE_NUM, &cubeCores) != ACL_SUCCESS ||
        runtimeApi().getDeviceInfo(ctx.device_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vectorCores) != ACL_SUCCESS ||
        cubeCores < kKimiCubeCores || vectorCores < kKimiVectorCores) {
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
    ret = runtimeApi().getExportKey(
        ctx.local_sym,
        ctx.sym_total_bytes,
        ctx.export_key,
        kIpcKeyBytes,
        ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION);
    if (ret != ACL_SUCCESS) {
        ctx.need_pid_whitelist = true;
        ret = runtimeApi().getExportKey(
            ctx.local_sym,
            ctx.sym_total_bytes,
            ctx.export_key,
            kIpcKeyBytes,
            0ULL);
        if (ret != ACL_SUCCESS) {
            return false;
        }
    }
    if (runtimeApi().getBareTgid(&ctx.pid) != ACL_SUCCESS) {
        return false;
    }

    return runtimeApi().setAttribute(ctx.export_key, ACL_RT_IPC_MEM_ATTR_ACCESS_LINK, kUbMultiPortPathAttrVal) == ACL_SUCCESS;
}

constexpr int64_t kNDFormat = 2;
constexpr int64_t kNZFormat = 29;
constexpr int64_t kNzBlock = 16;

bool isPackedKimiWeight(const Tensor& weight)
{
    // Cube consumes a complete BF16 NZ matrix in logical [K, N] order.
    // Views can retain their parent's format tag and a different tile pitch.
    const auto& desc = NPUBridge::GetNpuStorageImplDesc(weight);
    const auto& dims = desc.storage_sizes_;
    return desc.npu_format_ == kNZFormat &&
        weight.is_contiguous() && weight.storage_offset() == 0 && desc.base_offset_ == 0 &&
        at::IntArrayRef(desc.base_sizes_) == weight.sizes() &&
        weight.size(0) % kNzBlock == 0 && weight.size(1) % kNzBlock == 0 &&
        dims.size() == 4 && dims[0] == weight.size(1) / kNzBlock && dims[1] == weight.size(0) / kNzBlock &&
        dims[2] == kNzBlock && dims[3] == kNzBlock &&
        reinterpret_cast<uintptr_t>(weight.data_ptr()) % (kNzBlock * sizeof(at::BFloat16)) == 0;
}

Tensor formatCast(const Tensor& weight, int64_t format)
{
    using FormatCast = Tensor(const Tensor&, int64_t, std::optional<int64_t>, std::optional<int64_t>);
    static auto cast = c10::Dispatcher::singleton().findSchemaOrThrow("npu::npu_format_cast", "").typed<FormatCast>();
    return cast.call(weight, format, std::nullopt, std::nullopt);
}

struct ContextKey {
    std::string group;
    const c10::TensorImpl* weight;
    int64_t workspace_id;

    bool operator==(const ContextKey& other) const
    {
        return group == other.group && weight == other.weight && workspace_id == other.workspace_id;
    }
};

struct ContextKeyHash {
    size_t operator()(const ContextKey& key) const
    {
        return std::hash<std::string>{}(key.group) ^ (std::hash<const c10::TensorImpl*>{}(key.weight) << 1) ^
            (std::hash<int64_t>{}(key.workspace_id) << 2);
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

struct PreparedWorkspace {
    std::mutex mutex;
    std::shared_ptr<KimiMMReduceScatterWorkspace> workspace;
};

// A nonzero id names a serial sequence of launches in one HCCL group.
// Keep exported addresses alive for all graphs which captured that sequence.
using WorkspaceKey = std::tuple<std::string, uintptr_t, c10::DeviceIndex, int64_t>;
std::map<WorkspaceKey, std::shared_ptr<PreparedWorkspace>> g_workspaces;

std::shared_ptr<PreparedWorkspace> workspaceFor(
    const std::string& hcom, HcclComm comm, c10::DeviceIndex device, int64_t id)
{
    std::lock_guard<std::mutex> lock(g_projection_mutex);
    auto& state = g_workspaces[{hcom, reinterpret_cast<uintptr_t>(comm), device, id}];
    if (!state) {
        state = std::make_shared<PreparedWorkspace>();
    }
    return state;
}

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
    int64_t workspace_id = 0;
    uint32_t workspace_ready = 0;
};

ProjectionEligibility eligibleProjection(const Tensor& weight, c10::Device device, uint32_t rankCount)
{
    ProjectionEligibility eligible;
    // Ranks without the IPC or operator API still participate in the bootstrap.
    if (!runtimeApi().canProject()) {
        return eligible;
    }
    if (weight.device() != device || weight.scalar_type() != at::kBFloat16 || weight.dim() != 2) {
        return eligible;
    }
    const bool packed = weight.size(1) == kKimiHiddenSize;
    const auto inputSize = weight.size(packed ? 0 : 1);
    if ((inputSize != kKimiLocalInputSize && inputSize != kKimiFullInputSize / rankCount) ||
        (packed ? !isPackedKimiWeight(weight) : weight.size(0) != kKimiHiddenSize)) {
        return eligible;
    }
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    if (boot.read(eligible.node.data(), eligible.node.size())) {
        eligible.input_size = static_cast<uint32_t>(inputSize);
    }
    return eligible;
}

bool connectPeers(KimiMMReduceScatterWorkspace& ctx, const HcclBootstrap& bootstrap)
{
    PeerExport local{};
    if (exportWorkspace(ctx, bootstrap)) {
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
        ready = runtimeApi().setImportPid(ctx.export_key, pids.data(), count) == ACL_SUCCESS;
    }
    if (!bootstrap.allRanksReady(ready)) {
        return false;
    }

    ctx.imported_keys.reserve(bootstrap.rank_count - 1);
    for (uint32_t peer = 0; peer < peers.size(); ++peer) {
        if (peer == ctx.rank) {
            continue;
        }
        auto key = peers[peer].key;
        void* address = nullptr;
        if (runtimeApi().importByKey(&address, key.data(), ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS) != ACL_SUCCESS ||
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
    return bootstrap.allRanksReady(ready);
}

std::shared_ptr<KimiMMReduceScatterContext> prepareContext(
    const Tensor& weight, const std::string& hcom, const c10_npu::NPUStream& stream, int64_t workspaceId)
{
    HcclComm comm = nullptr;
    const auto status = runtimeApi().getComm(hcom.c_str(), &comm);
    TORCH_CHECK(status == HCCL_SUCCESS && comm != nullptr,
                "Could not resolve the Kimi O-projection HCCL communicator, HCCL error ", status);
    uint32_t rankSize = 0;
    uint32_t rank = 0;
    TORCH_CHECK(runtimeApi().getRankCount(comm, &rankSize) == HCCL_SUCCESS &&
                    runtimeApi().getRank(comm, &rank) == HCCL_SUCCESS && rank < rankSize,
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
    // The allocator can reuse storage with earlier writes pending on this stream.
    // The blocking ACL upload is not ordered with those writes.
    TORCH_CHECK(aclrtSynchronizeStream(bootstrap.stream) == ACL_SUCCESS,
                "Kimi Direct-UB setup could not synchronize its bootstrap buffers");
    auto eligible = eligibleProjection(weight, device, rankSize);
    eligible.workspace_id = workspaceId;
    std::shared_ptr<PreparedWorkspace> shared;
    std::unique_lock<std::mutex> workspaceLock;
    if (workspaceId != 0) {
        shared = workspaceFor(hcom, comm, device.index(), workspaceId);
        workspaceLock = std::unique_lock<std::mutex>(shared->mutex);
        eligible.workspace_ready = shared->workspace != nullptr;
    }
    const auto peers = bootstrap.gather(eligible);
    if (eligible.input_size == 0 || std::any_of(peers.begin(), peers.end(), [&](const auto& peer) {
            return peer.node != eligible.node || peer.input_size != eligible.input_size ||
                peer.workspace_id != eligible.workspace_id || peer.workspace_ready != eligible.workspace_ready;
        })) {
        return nullptr;
    }

    c10_npu::NPUGuard guard(device);
    auto ctx = std::make_shared<KimiMMReduceScatterContext>();
    ctx->input_size = eligible.input_size;
    const bool existingWorkspace = eligible.workspace_ready != 0;
    ctx->workspace = existingWorkspace ? shared->workspace : std::make_shared<KimiMMReduceScatterWorkspace>();
    bool ready = existingWorkspace || connectPeers(*ctx->workspace, bootstrap);
    if (ready) {
        try {
            if (!existingWorkspace) {
                // The workspace owns the exported allocations through graph replay.
                // The Torch tensors only describe their existing device storage.
                auto& sharedWorkspace = *ctx->workspace;
                const auto wrap = [&](void* addr, int64_t bytes) {
                    return at_npu::native::from_blob(addr, {bytes}, {1}, 0, [](void*) {}, options, device);
                };
                sharedWorkspace.local_sym_tensor = wrap(sharedWorkspace.local_sym, sharedWorkspace.sym_total_bytes);
                sharedWorkspace.meta_tensor = wrap(sharedWorkspace.meta_dev, sizeof(KimiMMReduceScatterComm));
                sharedWorkspace.empty_shard = at::empty({1, kKimiHiddenSize}, weight.options());
            }
            if (weight.size(1) == kKimiHiddenSize) {
                // Retain the same storage with independent tensor metadata for captured graphs.
                ctx->full_weight = weight.detach();
            } else {
                ctx->full_weight = formatCast(formatCast(weight, kNDFormat).t().contiguous(), kNZFormat);
            }
            ready = aclrtSynchronizeStream(stream.stream()) == ACL_SUCCESS;
        } catch (const c10::Error& error) {
            TORCH_WARN("Kimi O projection could not pack its weight: ", error.what_without_backtrace());
            ready = false;
        }
        ready = bootstrap.allRanksReady(ready);
    }
    if (!ready) {
        if (!existingWorkspace) {
            // All imports are closed before any peer releases its export.
            ctx->workspace->closeImports();
            (void)bootstrap.allRanksReady(true);
        }
        return nullptr;
    }
    if (shared) {
        shared->workspace = ctx->workspace;
    }
    return ctx;
}

std::shared_ptr<KimiMMReduceScatterContext> contextFor(const Tensor& weight, const std::string& hcom, int64_t workspaceId)
{
    ContextKey key{hcom, weight.unsafeGetTensorImpl(), workspaceId};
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
        if (runtimeApi().getCaptureInfo(stream.stream(false), &status, &graph) != ACL_SUCCESS ||
            status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
            return nullptr;
        }
        projection->context = prepareContext(projection->source_weight, hcom, stream, workspaceId);
        projection->weight_version = weightVersion(projection->source_weight);
        projection->prepared = true;
    }
    // Queued graphs retain the packed weight and IPC addresses until worker shutdown.
    return projection->weight_version == weightVersion(weight) ? projection->context : nullptr;
}

}  // namespace

inline std::optional<at::Tensor> kimi_mm_reducescatter(
    const at::Tensor& weight, const std::string& hcom,
    const std::optional<at::Tensor>& activation, std::optional<at::Tensor> output, int64_t workspaceId, int64_t groupSize)
{
    // The existing Torch build includes this adapter only on A5.
    if (!runtimeApi().canBootstrap()) {
        return std::nullopt;
    }
    auto ctx = contextFor(weight, hcom, workspaceId);
    if (!ctx || !activation) {
        return std::nullopt;
    }
    const auto& workspace = *ctx->workspace;
    TORCH_CHECK(groupSize == 0 || groupSize == workspace.rank_count,
                "Kimi O projection group_size must match the HCCL communicator");
    const auto& input = *activation;
    if (input.dim() != 2 || input.size(1) != ctx->input_size || input.scalar_type() != at::kBFloat16 ||
        input.device() != ctx->full_weight.device() || !input.is_contiguous() || input.size(0) <= 0) {
        return std::nullopt;
    }
    const auto m = static_cast<uint64_t>(input.size(0));
    if (m % workspace.rank_count != 0 && (workspace.rank_count != kKimiMaxRankCount || m <= kKimiTileRows)) {
        return std::nullopt;
    }
    const int64_t rows = (m + workspace.rank_count - 1) / workspace.rank_count;
    using GetFormat = int64_t(const Tensor&);
    static auto getFormat = c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "").typed<GetFormat>();
    const auto inputFormat = getFormat.call(input);
    // A contiguous KDA matrix view can retain its 4D NCHW storage tag.
    // NCHW is a dense base format, so the kernel reads the same row-major bytes.
    if ((inputFormat != kNDFormat && inputFormat != ACL_FORMAT_NCHW) ||
        reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 != 0) {
        return std::nullopt;
    }
    auto out = output ? *output : at::empty({rows, kKimiHiddenSize}, input.options());
    if (out.dim() != 2 || out.size(0) > rows || out.size(1) != kKimiHiddenSize || out.device() != input.device() ||
        out.scalar_type() != input.scalar_type() || !out.is_contiguous() || getFormat.call(out) != kNDFormat ||
        reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 != 0 || out.is_alias_of(input) || out.is_alias_of(weight)) {
        return std::nullopt;
    }

    c10_npu::NPUGuard guard(input.device());
    const auto rank = static_cast<int64_t>(workspace.rank);
    const auto rankCount = static_cast<int64_t>(workspace.rank_count);
    const auto outputRows = out.size(0);
    const auto& result = outputRows == 0 ? workspace.empty_shard : out;
    EXEC_NPU_CMD(aclnnKimiMmReducescatter, input, ctx->full_weight, rank, rankCount, outputRows,
                 result, workspace.local_sym_tensor, workspace.meta_tensor);
    return out;
}

}  // namespace vllm_ascend::kimi_mmrs
