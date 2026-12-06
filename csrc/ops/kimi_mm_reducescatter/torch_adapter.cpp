// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/record_function.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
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
    std::optional<c10_npu::NPUStream> comm_stream;
    Tensor source_weight;
    Tensor full_weight;
    Tensor left_weight;
    Tensor right_weight;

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
    TORCH_CHECK(world_size >= 2 && world_size <= static_cast<int64_t>(UB_RS_MAX_RANKS),
                "ub_rs_create_ctx: world_size must be in [2, 8], got ", world_size);
    TORCH_CHECK(rank >= 0 && rank < world_size, "ub_rs_create_ctx: invalid rank ", rank);
    TORCH_CHECK(slot_data_bytes > 0 && (slot_data_bytes % 4096) == 0,
                "ub_rs_create_ctx: slot_data_bytes must be positive multiple of 4096");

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
        aclrtDeviceGetBareTgid(&ctx->pid);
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

    void* peer_ptr = nullptr;
    aclError ret = aclrtIpcMemImportByKey(
        &peer_ptr,
        key_buf.data(),
        ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS);
    if (ret != ACL_SUCCESS || peer_ptr == nullptr) {
        return (ret != ACL_SUCCESS) ? static_cast<int64_t>(ret) : -2001;
    }

    ctx->imported_keys.push_back(std::move(key_buf));
    ctx->meta_host.peerPtrs[peer_rank] = reinterpret_cast<uint64_t>(peer_ptr);
    ret = aclrtMemcpy(ctx->meta_dev, sizeof(UbRsCommMeta), &ctx->meta_host, sizeof(UbRsCommMeta),
                      ACL_MEMCPY_HOST_TO_DEVICE);
    return static_cast<int64_t>(ret);
}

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

Tensor ubRsGetSlotTensor(int64_t ctx_id, int64_t slot, int64_t m, int64_t n)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_rs_get_slot_tensor: invalid ctx_id ", ctx_id);
    TORCH_CHECK(slot >= 0 && slot < static_cast<int64_t>(UB_RS_NUM_SLOTS),
                "ub_rs_get_slot_tensor: slot out of range ", slot);
    TORCH_CHECK(m > 0 && n > 0, "ub_rs_get_slot_tensor: invalid shape");
    const uint64_t need_bytes = static_cast<uint64_t>(m) * static_cast<uint64_t>(n) * 2ULL;
    TORCH_CHECK(need_bytes <= ctx->slot_data_bytes,
                "ub_rs_get_slot_tensor: requested ", need_bytes, "B exceeds slot_data_bytes ", ctx->slot_data_bytes);

    void* slot_ptr = static_cast<uint8_t*>(ctx->local_sym) +
                     static_cast<uint64_t>(slot) * ctx->slot_data_bytes;
    auto opts = at::TensorOptions()
                    .dtype(at::kBFloat16)
                    .device(at::Device(at::DeviceType::PrivateUse1, ctx->device_id));
    // Capture ctx shared_ptr in deleter so local_sym stays alive as long as the view exists.
    return at::from_blob(slot_ptr, {m, n}, [ctx](void*) {}, opts);
}

Tensor ubReduceScatterSlot(
    Tensor& out,
    int64_t ctx_id,
    int64_t slot,
    int64_t m_shard,
    int64_t n_chunk,
    int64_t out_col_off)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_reduce_scatter_slot: invalid ctx_id ", ctx_id);
    TORCH_CHECK(slot >= 0 && slot < static_cast<int64_t>(UB_RS_NUM_SLOTS),
                "ub_reduce_scatter_slot: slot out of range ", slot);
    TORCH_CHECK(out.dim() == 2 && out.is_contiguous() && out.scalar_type() == at::kBFloat16,
                "ub_reduce_scatter_slot: out must be contiguous 2D bfloat16");
    TORCH_CHECK(m_shard > 0 && out.size(0) == m_shard,
                "ub_reduce_scatter_slot: out.size(0) must equal m_shard");
    const int64_t out_row_stride = out.size(1);
    TORCH_CHECK(n_chunk > 0 && (n_chunk % 16) == 0 && (out_col_off % 16) == 0 && (out_row_stride % 16) == 0,
                "ub_reduce_scatter_slot: n_chunk/out_col_off/out_row_stride must be multiples of 16");
    TORCH_CHECK(out_col_off >= 0 && out_col_off + n_chunk <= out_row_stride,
                "ub_reduce_scatter_slot: column slice exceeds out width");
    const uint32_t W = ctx->world_size;
    const uint64_t slot_payload = static_cast<uint64_t>(W) * static_cast<uint64_t>(m_shard) *
                                  static_cast<uint64_t>(n_chunk) * 2ULL;
    TORCH_CHECK(slot_payload <= ctx->slot_data_bytes,
                "ub_reduce_scatter_slot: payload exceeds slot_data_bytes");

    c10_npu::NPUGuard guard(out.device());
    Tensor outCap = out;
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t m_shard_u32 = static_cast<uint32_t>(m_shard);
    const uint32_t n_chunk_u32 = static_cast<uint32_t>(n_chunk);
    const uint32_t stride_u32 = static_cast<uint32_t>(out_row_stride);
    const uint32_t col_off_u32 = static_cast<uint32_t>(out_col_off);
    const uint32_t rank_u32 = ctx->rank;
    const int32_t fixed_slot_i32 = static_cast<int32_t>(slot);
    const uint64_t slot_bytes = ctx->slot_data_bytes;
    const uint64_t ready_off = ctx->ready_flag_off;
    const uint64_t done_off = ctx->done_flag_off;

    at_npu::native::OpCommand::RunOpApiV2(
        "kimi_mm_reducescatter_direct_ub",
        [stream, outCap, ctx, m_shard_u32, n_chunk_u32, stride_u32, col_off_u32,
         rank_u32, W, fixed_slot_i32, slot_bytes, ready_off, done_off]() -> int {
            return launch_ub_reduce_scatter(
                stream.stream(false),
                64U,
                nullptr,
                ctx->meta_dev,
                outCap.data_ptr(),
                m_shard_u32,
                n_chunk_u32,
                stride_u32,
                col_off_u32,
                rank_u32,
                W,
                fixed_slot_i32,
                slot_bytes,
                ready_off,
                done_off);
        });
    return out;
}

constexpr int64_t kKimiLocalK = 1536;
constexpr int64_t kKimiHidden = 7168;
constexpr int64_t kMinPipeRows = 40;
constexpr int64_t kMinHybridRows = 264;
constexpr int64_t kMaxHybridRows = 768;
constexpr int64_t kNDFormat = 2;
constexpr int64_t kNZFormat = 29;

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
    ctx->left_weight = formatCast(kn.narrow(1, 0, kKimiHidden / 2).contiguous(), kNZFormat);
    ctx->right_weight = formatCast(kn.narrow(1, kKimiHidden / 2, kKimiHidden / 2).contiguous(), kNZFormat);
    ctx->source_weight = weight;
    ctx->comm_stream = c10_npu::getNPUStreamFromPool(ctx->device_id);
}

void reduceScatter(Tensor& out, Tensor& in, const c10::intrusive_ptr<c10d::ProcessGroup>& group)
{
    c10d::ReduceScatterOptions options;
    options.asyncOp = false;
    group->_reduce_scatter_base(out, in, options)->wait();
}

Tensor kimiMMReduceScatter(const Tensor& input, const Tensor& weight, Tensor& out, int64_t ctx_id,
                            const std::string& group_name)
{
    RECORD_FUNCTION("kimi_mm_reducescatter", std::vector<c10::IValue>({input, weight, out}));
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr && ctx->source_weight.is_same(weight),
                "Kimi MM ReduceScatter requires the prepared full weight");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == kKimiLocalK && input.scalar_type() == at::kBFloat16 &&
                input.get_device() == ctx->device_id && input.size(0) % ctx->world_size == 0,
                "Expected rank-aligned BF16 [M, 1536] Kimi activations");
    const auto m = input.size(0);
    const auto rows = m / ctx->world_size;
    const auto half = kKimiHidden / 2;
    using GetFormat = int64_t(const Tensor&);
    static auto get_format = c10::Dispatcher::singleton().findSchemaOrThrow("npu::get_npu_format", "").typed<GetFormat>();
    TORCH_CHECK(out.sizes() == at::IntArrayRef({rows, kKimiHidden}) && out.device() == input.device() &&
                out.scalar_type() == input.scalar_type() && out.is_contiguous() &&
                get_format.call(out) == kNDFormat && reinterpret_cast<uintptr_t>(out.data_ptr()) % 32 == 0,
                "Expected a contiguous aligned ND BF16 Kimi output shard");
    TORCH_CHECK(!out.is_alias_of(input) && !out.is_alias_of(weight),
                "Kimi output storage must be separate from the input and weight");
    if (m == 0) {
        return out;
    }
    c10_npu::NPUGuard device_guard(input.device());
    if (m < kMinPipeRows || m > kMaxHybridRows) {
        auto partial = at::mm(input, ctx->full_weight);
        reduceScatter(out, partial, c10d::resolve_process_group(group_name));
        return out;
    }

    auto main = c10_npu::getCurrentNPUStream();
    auto comm = *ctx->comm_stream;
    c10_npu::NPUEvent ready;
    c10_npu::NPUEvent done;
    if (m < kMinHybridRows) {
        auto left = ubRsGetSlotTensor(ctx_id, 0, m, half);
        auto right = ubRsGetSlotTensor(ctx_id, 1, m, half);
        at::mm_out(left, input, ctx->left_weight);
        ready.record(main);
        {
            c10::StreamGuard on_comm(comm.unwrap());
            ready.block(comm);
            ubReduceScatterSlot(out, ctx_id, 0, rows, half, 0);
            done.record(comm);
        }
        at::mm_out(right, input, ctx->right_weight);
        done.block(main);
        ubReduceScatterSlot(out, ctx_id, 1, rows, half, half);
        return out;
    }

    auto left = at::mm(input, ctx->left_weight);
    auto left_out = at::empty({rows, half}, input.options());
    auto group = c10d::resolve_process_group(group_name);
    ready.record(main);
    {
        c10::StreamGuard on_comm(comm.unwrap());
        ready.block(comm);
        reduceScatter(left_out, left, group);
        done.record(comm);
    }
    auto right = ubRsGetSlotTensor(ctx_id, 0, m, half);
    at::mm_out(right, input, ctx->right_weight);
    ubReduceScatterSlot(out, ctx_id, 0, rows, half, half);
    done.block(main);
    out.narrow(1, 0, half).copy_(left_out);
    return out;
}

Tensor kimiMMReduceScatterMeta(const Tensor&, const Tensor&, Tensor& out, int64_t, const std::string&)
{
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend_kimi_mm_reducescatter, m) {
    m.def("has_ccu_sched_only() -> bool", []() -> bool {
#ifdef HAVE_KIMI_HCCL_CCU_SCHED_ONLY
        return true;
#else
        return false;
#endif
    });
    m.def("ub_rs_create_ctx(int rank, int world_size, int slot_data_bytes) -> int");
    m.def("ub_rs_get_export_info(int ctx_id) -> (Tensor, int, int, int)");
    m.def("ub_rs_set_import_pids(int ctx_id, int[] peer_pids) -> int");
    m.def("ub_rs_import_peer(int ctx_id, int peer_rank, Tensor key_u8) -> int");
    m.def("ub_rs_destroy_ctx(int ctx_id) -> int");
    m.def("prepare_weight(Tensor weight, int ctx_id) -> ()");
    m.def("kimi_mm_reducescatter(Tensor input, Tensor weight, Tensor(a!) out, int ctx_id, str group_name) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, CatchAll, m) {
    m.impl("ub_rs_create_ctx", &ubRsCreateCtx);
    m.impl("ub_rs_get_export_info", &ubRsGetExportInfo);
    m.impl("ub_rs_set_import_pids", &ubRsSetImportPids);
    m.impl("ub_rs_import_peer", &ubRsImportPeer);
    m.impl("ub_rs_destroy_ctx", &ubRsDestroyCtx);
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, PrivateUse1, m) {
    m.impl("prepare_weight", &prepareWeight);
    m.impl("kimi_mm_reducescatter", &kimiMMReduceScatter);
}

TORCH_LIBRARY_IMPL(_C_ascend_kimi_mm_reducescatter, Meta, m) {
    m.impl("kimi_mm_reducescatter", &kimiMMReduceScatterMeta);
}
