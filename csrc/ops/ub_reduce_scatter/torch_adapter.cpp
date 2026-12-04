// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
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

    ~UbRsContext()
    {
        if (local_sym != nullptr || meta_dev != nullptr || !imported_keys.empty()) {
            aclrtSetDevice(device_id);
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

Tensor ubReduceScatter(const Tensor& input, int64_t ctx_id)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_reduce_scatter: invalid ctx_id ", ctx_id);
    TORCH_CHECK(input.dim() == 2 && input.scalar_type() == at::kBFloat16,
                "ub_reduce_scatter: input must be 2D bfloat16 [M, N]");
    const int64_t M = input.size(0);
    const int64_t N = input.size(1);
    const uint32_t W = ctx->world_size;
    TORCH_CHECK(M > 0 && (M % W) == 0,
                "ub_reduce_scatter: M=", M, " must be positive multiple of world_size=", W);
    const int64_t m_shard = M / W;
    TORCH_CHECK(((m_shard * N) % 16) == 0,
                "ub_reduce_scatter: m_shard * N must be a multiple of 16");
    TORCH_CHECK(static_cast<uint64_t>(input.nbytes()) <= ctx->slot_data_bytes,
                "ub_reduce_scatter: payload ", input.nbytes(), "B exceeds slot_data_bytes ", ctx->slot_data_bytes);

    c10_npu::NPUGuard guard(input.device());
    Tensor inputC = input.contiguous();
    Tensor output = at::empty({m_shard, N}, inputC.options());

    // TaskQueue & ACLGraph safety: capture inputC, output, and ctx by value inside RunOpApiV2.
    // Do NOT call NPUCachingAllocator::recordStream on the same stream (prevents ACLGraph block reuse).
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t m_shard_u32 = static_cast<uint32_t>(m_shard);
    const uint32_t n_u32 = static_cast<uint32_t>(N);
    const uint32_t rank_u32 = ctx->rank;
    const uint64_t slot_bytes = ctx->slot_data_bytes;
    const uint64_t ready_off = ctx->ready_flag_off;
    const uint64_t done_off = ctx->done_flag_off;

    at_npu::native::OpCommand::RunOpApiV2(
        "UbReduceScatter",
        [stream, inputC, output, ctx, m_shard_u32, n_u32, rank_u32, W, slot_bytes, ready_off, done_off]() -> int {
            return launch_ub_reduce_scatter(
                stream.stream(false),
                64U,
                inputC.data_ptr(),
                ctx->meta_dev,
                output.data_ptr(),
                m_shard_u32,
                n_u32,
                n_u32,
                0U,
                rank_u32,
                W,
                -1,
                slot_bytes,
                ready_off,
                done_off);
        });
    return output;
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
        "UbReduceScatterSlot",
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

Tensor ubReduceScatterInto(
    const Tensor& input,
    int64_t ctx_id,
    Tensor& out,
    int64_t out_col_off)
{
    auto ctx = getCtx(ctx_id);
    TORCH_CHECK(ctx != nullptr, "ub_reduce_scatter_into: invalid ctx_id ", ctx_id);
    TORCH_CHECK(input.dim() == 2 && input.scalar_type() == at::kBFloat16,
                "ub_reduce_scatter_into: input must be 2D bfloat16 [M, N_chunk]");
    TORCH_CHECK(out.dim() == 2 && out.is_contiguous() && out.scalar_type() == at::kBFloat16,
                "ub_reduce_scatter_into: out must be contiguous 2D bfloat16 [M/W, N_full]");
    const int64_t M = input.size(0);
    const int64_t n_chunk = input.size(1);
    const uint32_t W = ctx->world_size;
    TORCH_CHECK(M > 0 && (M % W) == 0,
                "ub_reduce_scatter_into: M=", M, " must be positive multiple of world_size=", W);
    const int64_t m_shard = M / W;
    const int64_t out_row_stride = out.size(1);
    TORCH_CHECK(out.size(0) == m_shard,
                "ub_reduce_scatter_into: out.size(0) must equal M/W");
    TORCH_CHECK(n_chunk > 0 && (n_chunk % 16) == 0 && (out_col_off % 16) == 0 && (out_row_stride % 16) == 0,
                "ub_reduce_scatter_into: n_chunk/out_col_off/out_row_stride must be multiples of 16");
    TORCH_CHECK(out_col_off >= 0 && out_col_off + n_chunk <= out_row_stride,
                "ub_reduce_scatter_into: column slice exceeds out width");
    TORCH_CHECK(static_cast<uint64_t>(input.nbytes()) <= ctx->slot_data_bytes,
                "ub_reduce_scatter_into: payload exceeds slot_data_bytes");

    c10_npu::NPUGuard guard(input.device());
    Tensor inputC = input.contiguous();
    Tensor outCap = out;
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t m_shard_u32 = static_cast<uint32_t>(m_shard);
    const uint32_t n_chunk_u32 = static_cast<uint32_t>(n_chunk);
    const uint32_t stride_u32 = static_cast<uint32_t>(out_row_stride);
    const uint32_t col_off_u32 = static_cast<uint32_t>(out_col_off);
    const uint32_t rank_u32 = ctx->rank;
    const uint64_t slot_bytes = ctx->slot_data_bytes;
    const uint64_t ready_off = ctx->ready_flag_off;
    const uint64_t done_off = ctx->done_flag_off;

    at_npu::native::OpCommand::RunOpApiV2(
        "UbReduceScatterInto",
        [stream, inputC, outCap, ctx, m_shard_u32, n_chunk_u32, stride_u32, col_off_u32,
         rank_u32, W, slot_bytes, ready_off, done_off]() -> int {
            return launch_ub_reduce_scatter(
                stream.stream(false),
                64U,
                inputC.data_ptr(),
                ctx->meta_dev,
                outCap.data_ptr(),
                m_shard_u32,
                n_chunk_u32,
                stride_u32,
                col_off_u32,
                rank_u32,
                W,
                -1,
                slot_bytes,
                ready_off,
                done_off);
        });
    return out;
}

Tensor ubReduceScatterMeta(const Tensor& input, int64_t ctx_id)
{
    auto ctx = getCtx(ctx_id);
    const int64_t W = (ctx != nullptr) ? static_cast<int64_t>(ctx->world_size) : 8;
    return at::empty({input.size(0) / W, input.size(1)}, input.options());
}

Tensor ubReduceScatterIntoMeta(
    const Tensor&,
    int64_t,
    Tensor& out,
    int64_t)
{
    return out;
}

Tensor ubReduceScatterSlotMeta(
    Tensor& out,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    int64_t)
{
    return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("ub_rs_create_ctx(int rank, int world_size, int slot_data_bytes) -> int");
    m.def("ub_rs_get_export_info(int ctx_id) -> (Tensor, int, int, int)");
    m.def("ub_rs_set_import_pids(int ctx_id, int[] peer_pids) -> int");
    m.def("ub_rs_import_peer(int ctx_id, int peer_rank, Tensor key_u8) -> int");
    m.def("ub_rs_destroy_ctx(int ctx_id) -> int");
    m.def("ub_rs_get_slot_tensor(int ctx_id, int slot, int m, int n) -> Tensor");
    m.def("ub_reduce_scatter(Tensor input, int ctx_id) -> Tensor");
    m.def("ub_reduce_scatter_into(Tensor input, int ctx_id, Tensor(a!) out, int out_col_off) -> Tensor(a!)");
    m.def("ub_reduce_scatter_slot(Tensor(a!) out, int ctx_id, int slot, int m_shard, int n_chunk, int out_col_off) -> Tensor(a!)");
}

TORCH_LIBRARY_IMPL(_C_ascend, CatchAll, m) {
    m.impl("ub_rs_create_ctx", &ubRsCreateCtx);
    m.impl("ub_rs_get_export_info", &ubRsGetExportInfo);
    m.impl("ub_rs_set_import_pids", &ubRsSetImportPids);
    m.impl("ub_rs_import_peer", &ubRsImportPeer);
    m.impl("ub_rs_destroy_ctx", &ubRsDestroyCtx);
    m.impl("ub_rs_get_slot_tensor", &ubRsGetSlotTensor);
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("ub_reduce_scatter", &ubReduceScatter);
    m.impl("ub_reduce_scatter_into", &ubReduceScatterInto);
    m.impl("ub_reduce_scatter_slot", &ubReduceScatterSlot);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("ub_reduce_scatter", &ubReduceScatterMeta);
    m.impl("ub_reduce_scatter_into", &ubReduceScatterIntoMeta);
    m.impl("ub_reduce_scatter_slot", &ubReduceScatterSlotMeta);
}
