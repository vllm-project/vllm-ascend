// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/library.h>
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

#include "ub_reduce_scatter.h"

namespace {

using at::Tensor;

constexpr size_t kIpcKeyBytes = 256;
// CANN 9.3.0 ACL_RT_IPC_MEM_ATTR_ACCESS_LINK_UB_MULTI_PORT_PATH = 3
constexpr uint64_t kUbMultiPortPathAttrVal = 3ULL;

struct UbRsContext {
    int32_t device_id = 0;
    uint32_t rank = 0;
    uint32_t core_pairs = 0;
    uint64_t slot_data_bytes = 6ULL * 1024 * 1024;
    uint64_t sym_total_bytes = 0;
    uint64_t ready_flag_off = 0;
    uint64_t done_flag_off = 0;

    void* local_sym = nullptr;
    void* meta_dev = nullptr;
    UbRsCommMeta meta_host{};

    char export_key[kIpcKeyBytes]{};
    int32_t pid = 0;
    bool need_pid_whitelist = false;
    int32_t multi_port_ret = -1;
    std::vector<std::array<char, kIpcKeyBytes>> imported_keys;
    Tensor full_weight;

    void closeImports()
    {
        for (auto& key : imported_keys) {
            aclrtIpcMemClose(key.data());
        }
        imported_keys.clear();
    }

    ~UbRsContext()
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

bool exportContext(UbRsContext& ctx, int rank)
{
    ctx.rank = static_cast<uint32_t>(rank);
    ctx.ready_flag_off = UB_RS_NUM_SLOTS * ctx.slot_data_bytes;
    ctx.done_flag_off = ctx.ready_flag_off + 4096ULL;
    ctx.sym_total_bytes = ctx.ready_flag_off + UB_RS_FLAG_REGION_BYTES;

    aclError ret = aclrtGetDevice(&ctx.device_id);
    if (ret != ACL_SUCCESS) {
        return false;
    }
    ctx.core_pairs = kimi_mix_core_pairs();
    if (ctx.core_pairs == 0) {
        return false;
    }
    ret = aclrtMalloc(&ctx.local_sym, ctx.sym_total_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS || ctx.local_sym == nullptr) {
        return false;
    }
    ret = aclrtMemset(
        static_cast<uint8_t*>(ctx.local_sym) + ctx.ready_flag_off,
        UB_RS_FLAG_REGION_BYTES,
        0,
        UB_RS_FLAG_REGION_BYTES);
    if (ret != ACL_SUCCESS) {
        return false;
    }
    ret = aclrtMalloc(&ctx.meta_dev, sizeof(UbRsCommMeta), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS || ctx.meta_dev == nullptr) {
        return false;
    }

    std::memset(&ctx.meta_host, 0, sizeof(UbRsCommMeta));
    ctx.meta_host.peerPtrs[ctx.rank] = reinterpret_cast<uint64_t>(ctx.local_sym);
    ret = aclrtMemcpy(ctx.meta_dev, sizeof(UbRsCommMeta), &ctx.meta_host, sizeof(UbRsCommMeta),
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

    ctx.multi_port_ret = static_cast<int32_t>(aclrtIpcMemSetAttr(
        ctx.export_key,
        ACL_RT_IPC_MEM_ATTR_ACCESS_LINK,
        kUbMultiPortPathAttrVal));

    return ctx.multi_port_ret == ACL_SUCCESS;
}

constexpr int64_t kKimiLocalK = 1536;
constexpr int64_t kKimiHidden = 7168;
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
constexpr DecodePlan evenResident{KimiMixRoute::Pipe2, KimiCubePolicy::ResidentWeight, 3584};
constexpr DecodePlan compact{KimiMixRoute::Pipe2, KimiCubePolicy::Compact, 3072};
constexpr DecodePlan skewDeep{KimiMixRoute::Pipe2, KimiCubePolicy::SkewDeepRows, 3072};
constexpr DecodePlan skew32{KimiMixRoute::Pipe2, KimiCubePolicy::SkewDeepRows, 3072, true};
constexpr DecodePlan largeResident{KimiMixRoute::Pipe2, KimiCubePolicy::LargeL1Resident, 3072};
constexpr DecodePlan largeResident32{KimiMixRoute::Pipe2, KimiCubePolicy::LargeL1Resident, 3072, true};
constexpr DecodePlan largeDeep32{KimiMixRoute::Pipe2, KimiCubePolicy::LargeBothDeep, 3072, true};

// One plan per physical M. All eight ranks select the same plan from the
// input row count. The table is specific to A5, K=1536 and N=7168.
constexpr std::array<DecodePlan, kMaxRows / UB_RS_MAX_RANKS> kDecodePlans{
    full, full, full, full, full, full, full, full,  // M=8 to 64
    full, full, full, full, full, full, full, full,  // M=72 to 128
    skewDeep, skewDeep, compact, skewDeep, compact, skewDeep, skewDeep, skewDeep,  // M=136 to 192
    compact, skewDeep, compact, compact, skewDeep, compact, evenResident, compact,  // M=200 to 256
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
    std::shared_ptr<UbRsContext> context;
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

template <typename T>
std::array<T, UB_RS_MAX_RANKS> gather(c10d::ProcessGroup& group, const T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    auto buffer = at::empty({static_cast<int64_t>(sizeof(T))}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(buffer.data_ptr(), &value, sizeof(T));
    std::vector<Tensor> input{buffer};
    std::vector<std::vector<Tensor>> output(1);
    for (uint32_t rank = 0; rank < UB_RS_MAX_RANKS; ++rank) {
        output[0].push_back(at::empty_like(buffer));
    }
    TORCH_CHECK(group.allgather(output, input)->wait(), "Kimi Direct-UB setup timed out");
    std::array<T, UB_RS_MAX_RANKS> peers{};
    for (uint32_t rank = 0; rank < UB_RS_MAX_RANKS; ++rank) {
        std::memcpy(&peers[rank], output[0][rank].const_data_ptr(), sizeof(T));
    }
    return peers;
}

bool allReady(c10d::ProcessGroup& group, bool ready)
{
    const auto peers = gather(group, static_cast<uint8_t>(ready));
    return std::all_of(peers.begin(), peers.end(), [](uint8_t peer) { return peer != 0; });
}

std::array<char, 36> eligibleNode(const Tensor& weight)
{
    std::array<char, 36> node{};
    if (weight.device().type() != c10::DeviceType::PrivateUse1 || weight.scalar_type() != at::kBFloat16 ||
        weight.sizes() != at::IntArrayRef({kKimiHidden, kKimiLocalK})) {
        return node;
    }
    std::ifstream boot("/proc/sys/kernel/random/boot_id");
    if (!boot.read(node.data(), node.size())) {
        node.fill(0);
    }
    return node;
}

struct PeerExport {
    std::array<char, kIpcKeyBytes> key{};
    int32_t pid = 0;
};

bool connectPeers(UbRsContext& ctx, c10d::ProcessGroup& group)
{
    PeerExport local{};
    if (exportContext(ctx, group.getRank())) {
        std::copy_n(ctx.export_key, kIpcKeyBytes, local.key.begin());
        local.pid = ctx.pid;
    }
    const auto peers = gather(group, local);
    if (std::any_of(peers.begin(), peers.end(), [](const PeerExport& peer) { return peer.pid <= 0; })) {
        return false;
    }

    bool ready = true;
    if (ctx.need_pid_whitelist) {
        std::array<int32_t, UB_RS_MAX_RANKS - 1> pids{};
        size_t count = 0;
        for (uint32_t peer = 0; peer < peers.size(); ++peer) {
            if (peer != ctx.rank) {
                pids[count++] = peers[peer].pid;
            }
        }
        ready = aclrtIpcMemSetImportPid(ctx.export_key, pids.data(), pids.size()) == ACL_SUCCESS;
    }
    if (!allReady(group, ready)) {
        return false;
    }

    ctx.imported_keys.reserve(UB_RS_MAX_RANKS - 1);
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
        ready = aclrtMemcpy(ctx.meta_dev, sizeof(UbRsCommMeta), &ctx.meta_host, sizeof(UbRsCommMeta),
                            ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    }
    return allReady(group, ready);
}

std::shared_ptr<UbRsContext> prepareContext(const Tensor& weight, const std::string& group_name)
{
    auto group = c10d::resolve_process_group(group_name);
    if (group->getSize() != UB_RS_MAX_RANKS || group->getBackendName() != "gloo") {
        return nullptr;
    }
    const auto node = eligibleNode(weight);
    const auto nodes = gather(*group, node);
    if (node[0] == 0 || std::any_of(nodes.begin(), nodes.end(), [&](const auto& peer) { return peer != node; })) {
        return nullptr;
    }

    c10_npu::NPUGuard guard(weight.device());
    auto ctx = std::make_shared<UbRsContext>();
    bool ready = connectPeers(*ctx, *group);
    if (ready) {
        try {
            ctx->full_weight = formatCast(formatCast(weight, kNDFormat).t().contiguous(), kNZFormat);
            const auto stream = c10_npu::getCurrentNPUStream();
            ready = aclrtSynchronizeStream(stream.stream()) == ACL_SUCCESS;
        } catch (const c10::Error& error) {
            TORCH_WARN("Kimi O projection could not pack its weight: ", error.what_without_backtrace());
            ready = false;
        }
        ready = allReady(*group, ready);
    }
    if (!ready) {
        // Finish closing imports before any peer releases its export.
        ctx->closeImports();
        TORCH_CHECK(group->barrier()->wait(), "Kimi Direct-UB cleanup timed out");
        return nullptr;
    }
    return ctx;
}

std::shared_ptr<UbRsContext> contextFor(const Tensor& weight, const std::string& group_name)
{
    ContextKey key{group_name, weight.unsafeGetTensorImpl()};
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
        if (weight.device().type() == c10::DeviceType::PrivateUse1) {
            c10_npu::NPUGuard guard(weight.device());
            aclmdlRICaptureStatus status{};
            aclmdlRI graph{};
            const auto stream = c10_npu::getCurrentNPUStream();
            if (aclmdlRICaptureGetInfo(stream.stream(false), &status, &graph) != ACL_SUCCESS ||
                status != ACL_MODEL_RI_CAPTURE_STATUS_NONE) {
                return nullptr;
            }
        }
        projection->context = prepareContext(projection->source_weight, group_name);
        projection->weight_version = weightVersion(projection->source_weight);
        projection->prepared = true;
    }
    // Queued graphs retain the packed weight and IPC addresses until worker shutdown.
    return projection->weight_version == weightVersion(weight) ? projection->context : nullptr;
}

std::optional<Tensor> kimiMMReduceScatter(const Tensor& weight, const std::string& group_name,
                                         const std::optional<Tensor>& activation, std::optional<Tensor> output)
{
    auto ctx = contextFor(weight, group_name);
    if (!ctx || !activation) {
        return std::nullopt;
    }
    const auto& input = *activation;
    if (input.dim() != 2 || input.size(1) != kKimiLocalK || input.scalar_type() != at::kBFloat16 ||
        input.device() != ctx->full_weight.device() || !input.is_contiguous() || input.size(0) <= 0 ||
        input.size(0) > kMaxRows || input.size(0) % UB_RS_MAX_RANKS != 0) {
        return std::nullopt;
    }
    const auto m = static_cast<uint32_t>(input.size(0));
    const auto plan = kDecodePlans[m / UB_RS_MAX_RANKS - 1];
    const bool fullWidth = plan.route == KimiMixRoute::FullDirectUb;
    const uint32_t corePairs = plan.use_32_pairs && ctx->core_pairs >= 32 ? 32 : ctx->core_pairs;
    const uint64_t columns = fullWidth ? kKimiHidden : kKimiHidden - plan.left_columns;
    const uint64_t capacity = fullWidth ? UB_RS_NUM_SLOTS * ctx->slot_data_bytes : ctx->slot_data_bytes;
    TORCH_CHECK(m * columns * sizeof(at::BFloat16) <= capacity, "The projection exceeds its Direct-UB slot");

    const int64_t rows = m / UB_RS_MAX_RANKS;
    using GetFormat = int64_t(const Tensor&);
    static auto getFormat = c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "").typed<GetFormat>();
    if (getFormat.call(input) != kNDFormat || reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 != 0) {
        return std::nullopt;
    }
    auto out = output ? *output : at::empty({rows, kKimiHidden}, input.options());
    if (out.dim() != 2 || out.size(0) > rows || out.size(1) != kKimiHidden || out.device() != input.device() ||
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
            return launch_kimi_single_mix(stream.stream(false), input.data_ptr(), ctx->full_weight.data_ptr(),
                                          ctx->local_sym, ctx->meta_dev, destination.data_ptr(), corePairs, m, outputRows,
                                          ctx->rank, ctx->slot_data_bytes, ctx->ready_flag_off, ctx->done_flag_off,
                                          plan.route, plan.policy, plan.left_columns);
        });
    return out;
}

std::optional<Tensor> kimiMMReduceScatterMeta(const Tensor&, const std::string&,
                                             const std::optional<Tensor>&, std::optional<Tensor>)
{
    // Setup and IPC eligibility require the real rank and device at runtime.
    return std::nullopt;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend_kimi_mm_reducescatter, m)
{
    m.def("kimi_mm_reducescatter(Tensor weight, str group_name, Tensor? input=None, Tensor(a!)? out=None) -> Tensor(a!)?");
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, CatchAll, m)
{
    m.impl("kimi_mm_reducescatter", &kimiMMReduceScatter);
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, Meta, m)
{
    m.impl("kimi_mm_reducescatter", &kimiMMReduceScatterMeta);
}
