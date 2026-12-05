// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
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
    uint32_t world_size = 1;
    uint32_t core_pairs = 0;
    uint64_t slot_data_bytes = UB_RS_DEFAULT_SLOT_BYTES;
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
    std::vector<std::vector<char>> imported_keys;
    Tensor source_weight;
    Tensor full_weight;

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
        for (auto& k : imported_keys) {
            if (!k.empty()) {
                aclrtIpcMemClose(k.data());
            }
        }
        imported_keys.clear();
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

std::mutex g_ctx_mu;
std::atomic<int64_t> g_next_ctx_id{1};
std::unordered_map<int64_t, std::shared_ptr<UbRsContext>> g_ctx_map;

std::shared_ptr<UbRsContext> getCtx(int64_t ctx_id)
{
    std::lock_guard<std::mutex> lock(g_ctx_mu);
    auto it = g_ctx_map.find(ctx_id);
    return (it != g_ctx_map.end()) ? it->second : nullptr;
}

int64_t ubRsCreateCtx(int64_t rank, int64_t world_size, int64_t slot_data_bytes)
{
    TORCH_CHECK(world_size == UB_RS_MAX_RANKS, "Expected eight ranks, got ", world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "ub_rs_create_ctx: invalid rank ", rank);
    TORCH_CHECK(slot_data_bytes > 0 && slot_data_bytes <= static_cast<int64_t>(UB_RS_DEFAULT_SLOT_BYTES) &&
                    slot_data_bytes % 4096 == 0,
                "Expected a positive 4 KiB-aligned slot of at most 32 MiB");

    auto ctx = std::make_shared<UbRsContext>();
    ctx->rank = static_cast<uint32_t>(rank);
    ctx->world_size = static_cast<uint32_t>(world_size);
    ctx->slot_data_bytes = static_cast<uint64_t>(slot_data_bytes);
    ctx->ready_flag_off = UB_RS_NUM_SLOTS * ctx->slot_data_bytes;
    ctx->done_flag_off = ctx->ready_flag_off + 4096ULL;
    ctx->sym_total_bytes = ctx->ready_flag_off + UB_RS_FLAG_REGION_BYTES;

    aclError ret = aclrtGetDevice(&ctx->device_id);
    if (ret != ACL_SUCCESS) {
        return -1001;
    }
    ctx->core_pairs = kimi_mix_core_pairs();
    TORCH_CHECK(ctx->core_pairs > 0, "Could not determine the AIC/AIV core counts");
    ret = aclrtMalloc(&ctx->local_sym, ctx->sym_total_bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS || ctx->local_sym == nullptr) {
        return -1002;
    }
    ret = aclrtMemset(
        static_cast<uint8_t*>(ctx->local_sym) + ctx->ready_flag_off,
        UB_RS_FLAG_REGION_BYTES,
        0,
        UB_RS_FLAG_REGION_BYTES);
    if (ret != ACL_SUCCESS) {
        return -1003;
    }
    ret = aclrtMalloc(&ctx->meta_dev, sizeof(UbRsCommMeta), ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS || ctx->meta_dev == nullptr) {
        return -1004;
    }

    std::memset(&ctx->meta_host, 0, sizeof(UbRsCommMeta));
    ctx->meta_host.peerPtrs[ctx->rank] = reinterpret_cast<uint64_t>(ctx->local_sym);
    ret = aclrtMemcpy(ctx->meta_dev, sizeof(UbRsCommMeta), &ctx->meta_host, sizeof(UbRsCommMeta),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        return -1005;
    }

    std::memset(ctx->export_key, 0, kIpcKeyBytes);
    ret = aclrtIpcMemGetExportKey(
        ctx->local_sym,
        ctx->sym_total_bytes,
        ctx->export_key,
        kIpcKeyBytes,
        ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION);
    if (ret != ACL_SUCCESS) {
        ctx->need_pid_whitelist = true;
        ret = aclrtIpcMemGetExportKey(
            ctx->local_sym,
            ctx->sym_total_bytes,
            ctx->export_key,
            kIpcKeyBytes,
            0ULL);
        if (ret != ACL_SUCCESS) {
            return -1006;
        }
        ret = aclrtDeviceGetBareTgid(&ctx->pid);
        if (ret != ACL_SUCCESS) {
            return -1007;
        }
    }

    ctx->multi_port_ret = static_cast<int32_t>(aclrtIpcMemSetAttr(
        ctx->export_key,
        ACL_RT_IPC_MEM_ATTR_ACCESS_LINK,
        kUbMultiPortPathAttrVal));

    const int64_t ctx_id = g_next_ctx_id.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(g_ctx_mu);
        g_ctx_map.emplace(ctx_id, std::move(ctx));
    }
    return ctx_id;
}

std::tuple<Tensor, int64_t, int64_t, int64_t> ubRsGetExportInfo(int64_t ctx_id)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_rs_get_export_info: invalid ctx_id ", ctx_id);
    Tensor key_u8 = at::empty({static_cast<int64_t>(kIpcKeyBytes)}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(key_u8.data_ptr<uint8_t>(), ctx->export_key, kIpcKeyBytes);
    return std::make_tuple(
        key_u8,
        static_cast<int64_t>(ctx->pid),
        static_cast<int64_t>(ctx->need_pid_whitelist ? 1 : 0),
        static_cast<int64_t>(ctx->multi_port_ret));
}

int64_t ubRsSetImportPids(int64_t ctx_id, std::vector<int64_t> peer_pids)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_rs_set_import_pids: invalid ctx_id ", ctx_id);
    if (!ctx->need_pid_whitelist || peer_pids.empty()) {
        return 0;
    }
    std::vector<int32_t> pids32;
    pids32.reserve(peer_pids.size());
    for (int64_t p : peer_pids) {
        pids32.push_back(static_cast<int32_t>(p));
    }
    c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, ctx->device_id));
    aclError ret = aclrtIpcMemSetImportPid(ctx->export_key, pids32.data(), pids32.size());
    return static_cast<int64_t>(ret);
}

int64_t ubRsImportPeer(int64_t ctx_id, int64_t peer_rank, const Tensor& key_u8)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_rs_import_peer: invalid ctx_id ", ctx_id);
    TORCH_CHECK(peer_rank >= 0 && peer_rank < static_cast<int64_t>(ctx->world_size),
                "ub_rs_import_peer: invalid peer_rank ", peer_rank);
    if (static_cast<uint32_t>(peer_rank) == ctx->rank) {
        return 0;
    }
    Tensor key_c = key_u8.cpu().contiguous();
    TORCH_CHECK(key_c.scalar_type() == at::kByte && key_c.numel() == static_cast<int64_t>(kIpcKeyBytes),
                "ub_rs_import_peer: key_u8 must be uint8[256]");

    std::vector<char> key_buf(kIpcKeyBytes, 0);
    std::memcpy(key_buf.data(), key_c.data_ptr<uint8_t>(), kIpcKeyBytes);

    c10_npu::NPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, ctx->device_id));
    TORCH_CHECK(ctx->meta_host.peerPtrs[peer_rank] == 0, "The peer is already imported");
    void* peer_ptr = nullptr;
    aclError ret = aclrtIpcMemImportByKey(
        &peer_ptr,
        key_buf.data(),
        ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    if (ret != ACL_SUCCESS || peer_ptr == nullptr) {
        return (ret != ACL_SUCCESS) ? static_cast<int64_t>(ret) : -2001;
    }

    ctx->meta_host.peerPtrs[peer_rank] = reinterpret_cast<uint64_t>(peer_ptr);
    ret = aclrtMemcpy(ctx->meta_dev, sizeof(UbRsCommMeta), &ctx->meta_host, sizeof(UbRsCommMeta),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        ctx->meta_host.peerPtrs[peer_rank] = 0;
        aclrtIpcMemClose(key_buf.data());
        return static_cast<int64_t>(ret);
    }
    ctx->imported_keys.push_back(std::move(key_buf));
    return ACL_SUCCESS;
}

// The caller must finish queued work on all ranks before releasing their IPC contexts.
int64_t ubRsDestroyCtx(int64_t ctx_id)
{
    std::shared_ptr<UbRsContext> victim;
    {
        std::lock_guard<std::mutex> lock(g_ctx_mu);
        auto it = g_ctx_map.find(ctx_id);
        if (it != g_ctx_map.end()) {
            victim = std::move(it->second);
            g_ctx_map.erase(it);
        }
    }
    return victim ? 0 : 1;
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

void prepareWeight(const Tensor& weight, int64_t ctx_id)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr && !ctx->full_weight.defined(), "Invalid or already prepared Kimi projection context");
    TORCH_CHECK(weight.get_device() == ctx->device_id && weight.scalar_type() == at::kBFloat16 &&
                weight.sizes() == at::IntArrayRef({kKimiHidden, kKimiLocalK}),
                "Expected the complete BF16 [7168, 1536] rank-local Kimi weight");
    c10_npu::NPUGuard guard(weight.device());
    auto kn = formatCast(weight, kNDFormat).t().contiguous();
    ctx->full_weight = formatCast(kn, kNZFormat);
    ctx->source_weight = weight;
}


// Callers prepare and import a context once, then serialize its launches in the
// same order and with the same physical shape and route on every participating rank.
Tensor kimiMMReduceScatter(const Tensor& input, const Tensor& weight, Tensor& out, int64_t ctxId)
{
    const auto ctx = getCtx(ctxId);
    TORCH_CHECK(ctx != nullptr && ctx->full_weight.defined() && ctx->source_weight.is_same(weight),
                "Expected a prepared Kimi projection context and its original weight");
    TORCH_CHECK(ctx->multi_port_ret == ACL_SUCCESS &&
                    std::all_of(std::begin(ctx->meta_host.peerPtrs), std::end(ctx->meta_host.peerPtrs),
                                [](uint64_t ptr) { return ptr != 0; }),
                "All eight Direct-UB peers must be initialized");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == kKimiLocalK && input.scalar_type() == at::kBFloat16 &&
                    input.device() == ctx->full_weight.device() && input.is_contiguous() &&
                    input.size(0) > 0 && input.size(0) <= kMaxRows && input.size(0) % UB_RS_MAX_RANKS == 0,
                "Expected LocalTP8 BF16 input [M, 1536], with physical M in [8, 768] divisible by eight");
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
    TORCH_CHECK(out.dim() == 2 && out.size(0) <= rows && out.size(1) == kKimiHidden &&
                    out.device() == input.device() &&
                    out.scalar_type() == input.scalar_type() && out.is_contiguous() &&
                    getFormat.call(input) == kNDFormat && getFormat.call(out) == kNDFormat &&
                    reinterpret_cast<uintptr_t>(input.data_ptr()) % 32 == 0 &&
                    reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 == 0 &&
                    !out.is_alias_of(input) && !out.is_alias_of(weight),
                "Expected separate aligned ND input and output");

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

Tensor kimiMMReduceScatterMeta(const Tensor&, const Tensor&, Tensor& out, int64_t)
{
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend_kimi_mm_reducescatter, m)
{
    m.def("ub_rs_create_ctx(int rank, int world_size, int slot_data_bytes) -> int");
    m.def("ub_rs_get_export_info(int ctx_id) -> (Tensor, int, int, int)");
    m.def("ub_rs_set_import_pids(int ctx_id, int[] peer_pids) -> int");
    m.def("ub_rs_import_peer(int ctx_id, int peer_rank, Tensor key_u8) -> int");
    m.def("ub_rs_destroy_ctx(int ctx_id) -> int");
    m.def("prepare_weight(Tensor weight, int ctx_id) -> ()");
    m.def("kimi_mm_reducescatter(Tensor input, Tensor weight, Tensor(a!) out, int ctx_id) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, CatchAll, m)
{
    m.impl("ub_rs_create_ctx", &ubRsCreateCtx);
    m.impl("ub_rs_get_export_info", &ubRsGetExportInfo);
    m.impl("ub_rs_set_import_pids", &ubRsSetImportPids);
    m.impl("ub_rs_import_peer", &ubRsImportPeer);
    m.impl("ub_rs_destroy_ctx", &ubRsDestroyCtx);
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, PrivateUse1, m)
{
    m.impl("prepare_weight", &prepareWeight);
    m.impl("kimi_mm_reducescatter", &kimiMMReduceScatter);
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, Meta, m)
{
    m.impl("kimi_mm_reducescatter", &kimiMMReduceScatterMeta);
}
