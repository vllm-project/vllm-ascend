// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for Pure-AIV Decode Metadata Collapse
// (KeyPoolMeta, KeyPoolTail, GdnSpecMeta, SlotMappingGroups, PrepareInputsFused),
// registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"
#include "direct_meta_slot_mapping_args.h"

#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>

extern const vllm_ascend::glm5next::AscendKernelsBlob
    GLM5NEXT_KERNEL_BLOB_SYM(glm5next_direct_meta_aiv_kernels);

namespace vllm_ascend::glm5next {

namespace {

constexpr int32_t kMetaOpKeypoolMeta = 0;
constexpr int32_t kMetaOpKeypoolTail = 1;
constexpr int32_t kMetaOpGdnSpecMeta = 3;
constexpr int32_t kMetaOpSlotMappingGroups = 4;
constexpr int32_t kMetaOpPrepareInputsFused = 5;

constexpr int64_t kMetaMaxReqs = 64;
constexpr int64_t kMetaMaxTokens = 512;
constexpr int64_t kMetaMaxPrevCap = 512;
using glm5next_meta::SlotMappingGroup;
constexpr int64_t kMetaMaxGroups = glm5next_meta::kMaxSlotMappingGroups;
constexpr int64_t kMetaMaxGdnGroups = 4;
constexpr int64_t kMetaMaxStateWidth = 16;
constexpr int64_t kMetaMaxPool = 16;
constexpr int64_t kMetaMaxTailWidth = 32;
constexpr int64_t kMetaMaxFusedSlotMappingTokens = 32768;
constexpr int64_t kMetaInt32Min = -2147483648LL;
constexpr int64_t kMetaInt32Max = 2147483647LL;
constexpr int64_t kMetaMinOverflowFloats = 16;  // 64B
constexpr std::uintptr_t kMetaAlign64Mask = 63u;
constexpr uint32_t kMetaMaxBlockDim = 32u;

// Exact BiSheng ABI struct for glm5next_direct_meta_aiv_kernel (KERNEL_TYPE_MIX_AIV_1_0).
struct DirectMetaAivKernelArgs {
    alignas(((alignof(void*) + 3) >> 2) << 2) void* ffts_addr;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p0;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p1;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p2;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p3;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p4;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p5;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p6;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p7;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p8;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p9;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p10;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p11;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p12;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p13;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p14;
    alignas(((alignof(void*) + 3) >> 2) << 2) void* p15;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a0;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a1;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a2;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a3;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a4;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a5;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a6;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a7;
    alignas(((alignof(int64_t) + 3) >> 2) << 2) int64_t a8;
    alignas(((alignof(int32_t) + 3) >> 2) << 2) int32_t opMode;
    SlotMappingGroup slot_groups[kMetaMaxGroups];
    alignas(((alignof(void*) + 3) >> 2) << 2) void* ascendc_overflow;
};

static_assert(offsetof(DirectMetaAivKernelArgs, ffts_addr) == 0, "ffts_addr offset mismatch");
static_assert(offsetof(DirectMetaAivKernelArgs, p0) == 8, "p0 offset mismatch");
static_assert(offsetof(DirectMetaAivKernelArgs, a0) == 136, "a0 offset mismatch");
static_assert(offsetof(DirectMetaAivKernelArgs, opMode) == 208, "opMode offset mismatch");
static_assert(sizeof(SlotMappingGroup) == 32, "slot group size mismatch");
static_assert(offsetof(DirectMetaAivKernelArgs, slot_groups) == 216, "slot group offset mismatch");
static_assert(offsetof(DirectMetaAivKernelArgs, ascendc_overflow) == 472, "ascendc_overflow offset mismatch");
static_assert(sizeof(DirectMetaAivKernelArgs) == 480, "DirectMetaAivKernelArgs size mismatch");

constexpr size_t kMetaMaxFastDevices = 64;
std::mutex g_meta_kernel_init_mu;
std::array<std::atomic<aclrtFuncHandle>, kMetaMaxFastDevices> g_meta_kernel_funcs{};
std::array<aclrtBinHandle, kMetaMaxFastDevices> g_meta_kernel_bins{};

aclrtFuncHandle ensure_meta_kernel_func(c10::DeviceIndex dev_idx)
{
    if (dev_idx < 0 || static_cast<size_t>(dev_idx) >= kMetaMaxFastDevices) {
        return nullptr;
    }
    const size_t slot = static_cast<size_t>(dev_idx);
    aclrtFuncHandle cached = g_meta_kernel_funcs[slot].load(std::memory_order_acquire);
    if (cached != nullptr) {
        return cached;
    }
    std::lock_guard<std::mutex> lock(g_meta_kernel_init_mu);
    cached = g_meta_kernel_funcs[slot].load(std::memory_order_relaxed);
    if (cached != nullptr) {
        return cached;
    }

    if (is_stream_capturing_or_unknown(dev_idx)) {
        return nullptr;
    }
    if (!ensure_acl_runtime_device_context(dev_idx)) {
        return nullptr;
    }

    const auto& blob = GLM5NEXT_KERNEL_BLOB_SYM(glm5next_direct_meta_aiv_kernels);
    if (blob.aiv_file_len == 0 || blob.aiv_file_len > blob.aiv_len) {
        return nullptr;
    }

    aclrtBinaryLoadOption opt{};
    opt.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
    opt.value.magic = ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE;
    aclrtBinaryLoadOptions opts{};
    opts.options = &opt;
    opts.numOpt = 1;

    aclrtBinHandle bin_handle = nullptr;
    aclError load_err = aclrtBinaryLoadFromData(
        static_cast<const void*>(blob.aiv_buf),
        static_cast<size_t>(blob.aiv_file_len),
        &opts,
        &bin_handle);
    if (load_err != ACL_SUCCESS || bin_handle == nullptr) {
        return nullptr;
    }

    aclrtFuncHandle func_handle = nullptr;
    aclError fn_err = aclrtBinaryGetFunctionByEntry(bin_handle, 0, &func_handle);
    if (fn_err != ACL_SUCCESS || func_handle == nullptr) {
        (void)aclrtBinaryUnLoad(bin_handle);
        return nullptr;
    }

    g_meta_kernel_bins[slot] = bin_handle;
    g_meta_kernel_funcs[slot].store(func_handle, std::memory_order_release);
    return func_handle;
}

int launch_direct_meta_graph_safe(
    aclrtFuncHandle func_handle,
    aclrtStream stream,
    uint32_t block_dim,
    DirectMetaAivKernelArgs args)
{
    TORCH_CHECK(func_handle != nullptr, "direct_meta_aiv: null kernel function handle");
    TORCH_CHECK(block_dim >= 1u && block_dim <= kMetaMaxBlockDim,
                "direct_meta_aiv: invalid block_dim=", block_dim);

    void* ffts_addr = nullptr;
    aclError sync_err = aclrtGetHardwareSyncAddr(&ffts_addr);
    TORCH_CHECK(sync_err == ACL_SUCCESS && ffts_addr != nullptr,
                "direct_meta_aiv: aclrtGetHardwareSyncAddr failed, aclError=", static_cast<int>(sync_err));
    args.ffts_addr = ffts_addr;

    aclError ret = aclrtLaunchKernelWithHostArgs(
        func_handle,
        block_dim,
        stream,
        nullptr,
        static_cast<void*>(&args),
        sizeof(args),
        nullptr,
        0);
    TORCH_CHECK(ret == ACL_SUCCESS,
                "direct_meta_aiv: aclrtLaunchKernelWithHostArgs failed, aclError=", static_cast<int>(ret));
    return 0;
}

bool check_meta_npu_tensor(const at::Tensor& t, const c10::Device& expected_dev)
{
    return is_native_nd_npu_tensor(t, expected_dev) && t.data_ptr() != nullptr;
}

bool check_meta_overflow(const at::Tensor& overflow_buf, const c10::Device& dev)
{
    if (!check_meta_npu_tensor(overflow_buf, dev)) {
        return false;
    }
    if (overflow_buf.scalar_type() != at::kFloat || !overflow_buf.is_contiguous() ||
        overflow_buf.numel() < kMetaMinOverflowFloats) {
        return false;
    }
    return (reinterpret_cast<std::uintptr_t>(overflow_buf.data_ptr()) & kMetaAlign64Mask) == 0;
}

struct MetaByteSpan {
    std::uintptr_t lo = 0;
    std::uintptr_t hi = 0;
    const void* ptr = nullptr;
    int pair_id = -1;
};

inline bool make_contig_meta_span(const at::Tensor& t, int64_t count, int pair_id, MetaByteSpan& out)
{
    out.ptr = t.data_ptr();
    out.pair_id = pair_id;
    if (count <= 0) {
        out.lo = 0;
        out.hi = 0;
        return true;
    }
    if (out.ptr == nullptr) {
        return false;
    }
    const uint64_t esz = static_cast<uint64_t>(t.element_size());
    const uint64_t cnt = static_cast<uint64_t>(count);
    if (esz == 0 || cnt > std::numeric_limits<uint64_t>::max() / esz) {
        return false;
    }
    const uint64_t byte_len = cnt * esz;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(out.ptr);
    if (byte_len > static_cast<uint64_t>(std::numeric_limits<std::uintptr_t>::max() - lo)) {
        return false;
    }
    out.lo = lo;
    out.hi = lo + static_cast<std::uintptr_t>(byte_len);
    return true;
}

inline bool make_2d_meta_span(const at::Tensor& t, int64_t rows, int64_t cols, int pair_id, MetaByteSpan& out)
{
    out.ptr = t.data_ptr();
    out.pair_id = pair_id;
    if (rows <= 0 || cols <= 0) {
        out.lo = 0;
        out.hi = 0;
        return true;
    }
    if (out.ptr == nullptr) {
        return false;
    }
    const int64_t stride0 = t.stride(0);
    if (stride0 < 0) {
        return false;
    }
    const uint64_t esz = static_cast<uint64_t>(t.element_size());
    if (esz == 0) {
        return false;
    }
    const uint64_t r_minus_1 = static_cast<uint64_t>(rows - 1);
    const uint64_t st0 = static_cast<uint64_t>(stride0);
    if (r_minus_1 > 0 && st0 > std::numeric_limits<uint64_t>::max() / r_minus_1) {
        return false;
    }
    const uint64_t row_off = r_minus_1 * st0;
    const uint64_t cols_u = static_cast<uint64_t>(cols);
    if (row_off > std::numeric_limits<uint64_t>::max() - cols_u) {
        return false;
    }
    const uint64_t total_elems = row_off + cols_u;
    if (total_elems > std::numeric_limits<uint64_t>::max() / esz) {
        return false;
    }
    const uint64_t byte_len = total_elems * esz;
    const std::uintptr_t lo = reinterpret_cast<std::uintptr_t>(out.ptr);
    if (byte_len > static_cast<uint64_t>(std::numeric_limits<std::uintptr_t>::max() - lo)) {
        return false;
    }
    out.lo = lo;
    out.hi = lo + static_cast<std::uintptr_t>(byte_len);
    return true;
}

inline bool has_unsafe_overlap_spans(
    const MetaByteSpan* ins,
    size_t n_in,
    const MetaByteSpan* outs,
    size_t n_out)
{
    for (size_t i = 0; i < n_out; ++i) {
        const auto& a = outs[i];
        if (a.lo >= a.hi) {
            continue;
        }
        for (size_t j = i + 1; j < n_out; ++j) {
            const auto& b = outs[j];
            if (b.lo < b.hi && a.lo < b.hi && b.lo < a.hi) {
                return true;
            }
        }
    }
    for (size_t i = 0; i < n_in; ++i) {
        const auto& in = ins[i];
        if (in.lo >= in.hi) {
            continue;
        }
        for (size_t j = 0; j < n_out; ++j) {
            const auto& out = outs[j];
            if (out.lo < out.hi && in.lo < out.hi && out.lo < in.hi) {
                if (in.pair_id >= 0 && in.pair_id == out.pair_id && in.ptr == out.ptr) {
                    continue;
                }
                return true;
            }
        }
    }
    return false;
}

bool enqueue_meta_op(
    const c10::Device& dev,
    const char* op_name,
    uint32_t block_dim,
    const DirectMetaAivKernelArgs& args,
    const at::Tensor* const* record_tensors,
    size_t n_recs,
    const at::Tensor* const* mutated_outputs,
    size_t n_outs)
{
    const c10_npu::NPUGuard device_guard(dev);
    aclrtFuncHandle func_handle = ensure_meta_kernel_func(dev.index());
    if (func_handle == nullptr) {
        return false;
    }
    c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);
    for (size_t i = 0; i < n_recs; ++i) {
        record_native_stream(*record_tensors[i], npu_stream);
    }
    at_npu::native::PROC_FUNC cmd_fn = [func_handle, stream, block_dim, args]() -> int {
        return launch_direct_meta_graph_safe(func_handle, stream, block_dim, args);
    };
    at_npu::native::OpCommand::RunOpApiV2(op_name, cmd_fn, false);
    for (size_t i = 0; i < n_outs; ++i) {
        bump_version_if_needed(*mutated_outputs[i]);
    }
    return true;
}

// 1. OP 0: build_keypool_metadata
bool direct_keypool_meta(
    const at::Tensor& raw_query,
    const at::Tensor& raw_lengths,
    const at::Tensor& raw_positions,
    const at::Tensor& raw_slots,
    at::Tensor& pos_out,
    at::Tensor& slot_out,
    at::Tensor& seq_out,
    at::Tensor& raw_out,
    at::Tensor& query_out,
    at::Tensor& ends_out,
    at::Tensor& starts_out,
    at::Tensor& tails_out,
    at::Tensor& offsets_out,
    at::Tensor& compact_out,
    at::Tensor& overflow_buf,
    int64_t n,
    int64_t tokens,
    int64_t source,
    int64_t actual,
    int64_t pooled_rows,
    int64_t logical,
    int64_t ratio)
{
    if (!raw_query.is_privateuseone()) {
        return false;
    }
    const auto dev = raw_query.device();
    const c10_npu::NPUGuard device_guard(dev);
    if (!check_meta_overflow(overflow_buf, dev)) {
        return false;
    }
    if (n < 1 || n > kMetaMaxReqs || tokens < 0 || tokens > kMetaMaxTokens ||
        source < 0 || source > tokens || actual < 0 || actual > kMetaInt32Max ||
        pooled_rows < 0 || pooled_rows > kMetaMaxTokens ||
        logical <= 0 || ratio <= 0 || (logical % ratio) != 0) {
        return false;
    }

    std::array<const at::Tensor*, 15> recs = {
        &raw_query, &raw_lengths, &raw_positions, &raw_slots,
        &pos_out, &slot_out, &seq_out, &raw_out, &query_out,
        &ends_out, &starts_out, &tails_out, &offsets_out, &compact_out, &overflow_buf,
    };
    std::array<const at::Tensor*, 11> outs = {
        &pos_out, &slot_out, &seq_out, &raw_out, &query_out,
        &ends_out, &starts_out, &tails_out, &offsets_out, &compact_out, &overflow_buf,
    };
    for (const at::Tensor* t : recs) {
        if (!check_meta_npu_tensor(*t, dev)) {
            return false;
        }
    }
    if (raw_query.scalar_type() != at::kInt || !raw_query.is_contiguous() || raw_query.numel() < n + 1 ||
        raw_lengths.scalar_type() != at::kInt || !raw_lengths.is_contiguous() || raw_lengths.numel() < n ||
        (raw_positions.scalar_type() != at::kLong && raw_positions.scalar_type() != at::kInt) ||
        !raw_positions.is_contiguous() || raw_positions.numel() < source ||
        (raw_slots.scalar_type() != at::kLong && raw_slots.scalar_type() != at::kInt) ||
        !raw_slots.is_contiguous() || raw_slots.numel() < source ||
        pos_out.scalar_type() != at::kLong || !pos_out.is_contiguous() || pos_out.numel() < tokens ||
        slot_out.scalar_type() != at::kLong || !slot_out.is_contiguous() || slot_out.numel() < tokens ||
        seq_out.scalar_type() != at::kLong || !seq_out.is_contiguous() || seq_out.numel() < n ||
        raw_out.scalar_type() != at::kInt || !raw_out.is_contiguous() || raw_out.numel() < n ||
        query_out.scalar_type() != at::kInt || !query_out.is_contiguous() || query_out.numel() < n + 1 ||
        ends_out.scalar_type() != at::kLong || !ends_out.is_contiguous() || ends_out.numel() < n ||
        starts_out.scalar_type() != at::kInt || !starts_out.is_contiguous() || starts_out.numel() < n ||
        tails_out.scalar_type() != at::kLong || !tails_out.is_contiguous() || tails_out.numel() < n ||
        offsets_out.scalar_type() != at::kInt || !offsets_out.is_contiguous() || offsets_out.numel() < n ||
        compact_out.scalar_type() != at::kLong || !compact_out.is_contiguous() || compact_out.numel() < pooled_rows + 1) {
        return false;
    }

    std::array<MetaByteSpan, 4> in_spans{};
    std::array<MetaByteSpan, 11> out_spans{};
    if (!make_contig_meta_span(raw_query, n + 1, 1, in_spans[0]) ||
        !make_contig_meta_span(raw_lengths, n, 2, in_spans[1]) ||
        !make_contig_meta_span(raw_positions, source, -1, in_spans[2]) ||
        !make_contig_meta_span(raw_slots, source, -1, in_spans[3]) ||
        !make_contig_meta_span(pos_out, tokens, -1, out_spans[0]) ||
        !make_contig_meta_span(slot_out, tokens, -1, out_spans[1]) ||
        !make_contig_meta_span(seq_out, n, -1, out_spans[2]) ||
        !make_contig_meta_span(raw_out, n, 2, out_spans[3]) ||
        !make_contig_meta_span(query_out, n + 1, 1, out_spans[4]) ||
        !make_contig_meta_span(ends_out, n, -1, out_spans[5]) ||
        !make_contig_meta_span(starts_out, n, -1, out_spans[6]) ||
        !make_contig_meta_span(tails_out, n, -1, out_spans[7]) ||
        !make_contig_meta_span(offsets_out, n, -1, out_spans[8]) ||
        !make_contig_meta_span(compact_out, pooled_rows + 1, -1, out_spans[9]) ||
        !make_contig_meta_span(overflow_buf, kMetaMinOverflowFloats, -1, out_spans[10]) ||
        has_unsafe_overlap_spans(in_spans.data(), in_spans.size(), out_spans.data(), out_spans.size())) {
        return false;
    }

    int64_t flags = 0;
    if (raw_positions.scalar_type() == at::kLong) flags |= 1LL;
    if (raw_slots.scalar_type() == at::kLong) flags |= 2LL;

    DirectMetaAivKernelArgs args{};
    args.p0 = raw_query.data_ptr();
    args.p1 = raw_lengths.data_ptr();
    args.p2 = raw_positions.data_ptr();
    args.p3 = raw_slots.data_ptr();
    args.p4 = pos_out.data_ptr();
    args.p5 = slot_out.data_ptr();
    args.p6 = seq_out.data_ptr();
    args.p7 = raw_out.data_ptr();
    args.p8 = query_out.data_ptr();
    args.p9 = ends_out.data_ptr();
    args.p10 = starts_out.data_ptr();
    args.p11 = tails_out.data_ptr();
    args.p12 = offsets_out.data_ptr();
    args.p13 = compact_out.data_ptr();
    args.a0 = n;
    args.a1 = tokens;
    args.a2 = source;
    args.a3 = actual;
    args.a4 = pooled_rows;
    args.a5 = logical;
    args.a6 = ratio;
    args.a7 = flags;
    args.opMode = kMetaOpKeypoolMeta;
    args.ascendc_overflow = overflow_buf.data_ptr();

    return enqueue_meta_op(dev, "direct_keypool_meta_aiv", 1u, args,
                           recs.data(), recs.size(), outs.data(), outs.size());
}

// 2. OP 1: build_tail_inputs
bool direct_keypool_tail(
    const at::Tensor& raw_query,
    const at::Tensor& raw_lengths,
    const at::Tensor& raw_positions,
    const at::Tensor& raw_slots,
    const at::Tensor& pages,
    at::Tensor& history_out,
    at::Tensor& writes_out,
    at::Tensor& state_out,
    at::Tensor& retained_out,
    at::Tensor& overflow_buf,
    int64_t n,
    int64_t actual,
    int64_t pool,
    int64_t capacity,
    int64_t page_rows,
    int64_t width,
    bool speculative)
{
    if (!raw_query.is_privateuseone()) {
        return false;
    }
    const auto dev = raw_query.device();
    const c10_npu::NPUGuard device_guard(dev);
    if (!check_meta_overflow(overflow_buf, dev)) {
        return false;
    }
    if (n < 1 || n > kMetaMaxReqs || actual < 0 || actual > kMetaMaxTokens ||
        pool < 1 || pool > kMetaMaxPool || capacity < 1 || page_rows < 1 ||
        width < 1 || width > kMetaMaxTailWidth) {
        return false;
    }

    std::array<const at::Tensor*, 9> recs = {
        &raw_query, &raw_lengths, &raw_positions, &raw_slots, &pages,
        &history_out, &writes_out, &overflow_buf,
        speculative ? &retained_out : &state_out,
    };
    const at::Tensor& aux_out = speculative ? retained_out : state_out;
    std::array<const at::Tensor*, 4> outs = {&history_out, &writes_out, &aux_out, &overflow_buf};
    for (const at::Tensor* t : recs) {
        if (!check_meta_npu_tensor(*t, dev)) {
            return false;
        }
    }

    if (raw_query.scalar_type() != at::kInt || !raw_query.is_contiguous() || raw_query.numel() < n + 1 ||
        raw_lengths.scalar_type() != at::kInt || !raw_lengths.is_contiguous() || raw_lengths.numel() < n ||
        (raw_positions.scalar_type() != at::kLong && raw_positions.scalar_type() != at::kInt) ||
        !raw_positions.is_contiguous() || (speculative && raw_positions.numel() < actual) ||
        (raw_slots.scalar_type() != at::kLong && raw_slots.scalar_type() != at::kInt) ||
        !raw_slots.is_contiguous() || (speculative && raw_slots.numel() < actual) ||
        (pages.scalar_type() != at::kInt && pages.scalar_type() != at::kLong) ||
        pages.dim() < 1 || pages.size(0) < n || pages.numel() < n || pages.stride(0) < 1 ||
        history_out.scalar_type() != at::kLong || !history_out.is_contiguous() || history_out.numel() < n * pool ||
        (history_out.dim() == 2 && history_out.size(1) != pool) ||
        writes_out.scalar_type() != at::kLong || !writes_out.is_contiguous() || writes_out.numel() < n * width ||
        aux_out.scalar_type() != at::kLong || !aux_out.is_contiguous() || aux_out.numel() < n * width) {
        return false;
    }

    std::array<MetaByteSpan, 5> in_spans{};
    size_t n_in_spans = 0;
    std::array<MetaByteSpan, 4> out_spans{};
    if (!make_contig_meta_span(raw_query, n + 1, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(raw_lengths, n, -1, in_spans[n_in_spans++]) ||
        !make_2d_meta_span(pages, n, 1, -1, in_spans[n_in_spans++])) {
        return false;
    }
    if (speculative) {
        if (!make_contig_meta_span(raw_positions, actual, -1, in_spans[n_in_spans++]) ||
            !make_contig_meta_span(raw_slots, actual, -1, in_spans[n_in_spans++])) {
            return false;
        }
    }
    if (!make_contig_meta_span(history_out, n * pool, -1, out_spans[0]) ||
        !make_contig_meta_span(writes_out, n * width, -1, out_spans[1]) ||
        !make_contig_meta_span(aux_out, n * width, -1, out_spans[2]) ||
        !make_contig_meta_span(overflow_buf, kMetaMinOverflowFloats, -1, out_spans[3]) ||
        has_unsafe_overlap_spans(in_spans.data(), n_in_spans, out_spans.data(), out_spans.size())) {
        return false;
    }

    int64_t flags = 0;
    if (raw_positions.scalar_type() == at::kLong) flags |= 1LL;
    if (raw_slots.scalar_type() == at::kLong) flags |= 2LL;
    if (speculative) flags |= 4LL;
    if (pages.scalar_type() == at::kLong) flags |= 8LL;

    DirectMetaAivKernelArgs args{};
    args.p0 = raw_query.data_ptr();
    args.p1 = raw_lengths.data_ptr();
    args.p2 = raw_positions.data_ptr();
    args.p3 = raw_slots.data_ptr();
    args.p4 = pages.data_ptr();
    args.p5 = history_out.data_ptr();
    args.p6 = writes_out.data_ptr();
    args.p7 = speculative ? overflow_buf.data_ptr() : state_out.data_ptr();
    args.p8 = speculative ? retained_out.data_ptr() : overflow_buf.data_ptr();
    args.a0 = n;
    args.a1 = actual;
    args.a2 = pool;
    args.a3 = capacity;
    args.a4 = page_rows;
    args.a5 = width;
    args.a6 = pages.stride(0);
    args.a7 = flags;
    args.opMode = kMetaOpKeypoolTail;
    args.ascendc_overflow = overflow_buf.data_ptr();

    return enqueue_meta_op(dev, "direct_keypool_tail_aiv", 1u, args,
                           recs.data(), recs.size(), outs.data(), outs.size());
}

// 3. OP 3: fused 1..4 group GDN/KDA spec-decode metadata
bool direct_gdn_spec_meta(
    const at::Tensor& qsl_in,
    const at::Tensor& seq_lens,
    const at::Tensor& nat_in,
    const at::Tensor& bt0,
    const at::Tensor& bt1,
    const at::Tensor& bt2,
    const at::Tensor& bt3,
    at::Tensor& out_qsl,
    at::Tensor& out_asl,
    at::Tensor& out_nat,
    at::Tensor& out_mask,
    at::Tensor& out_tok_idx,
    at::Tensor& out_st0,
    at::Tensor& out_st1,
    at::Tensor& out_st2,
    at::Tensor& out_st3,
    at::Tensor& overflow_buf,
    int64_t num_groups,
    int64_t actual_reqs,
    int64_t graph_reqs,
    int64_t spec_token_size,
    int64_t state_width,
    int64_t block_size,
    bool broadcast_single_col,
    int64_t pad_slot_id,
    int64_t dummy_accepted)
{
    if (!qsl_in.is_privateuseone()) {
        return false;
    }
    const auto dev = qsl_in.device();
    const c10_npu::NPUGuard device_guard(dev);
    if (!check_meta_overflow(overflow_buf, dev)) {
        return false;
    }
    if (num_groups < 1 || num_groups > kMetaMaxGdnGroups ||
        actual_reqs < 1 || actual_reqs > graph_reqs || graph_reqs > kMetaMaxReqs ||
        spec_token_size < 0 || spec_token_size > kMetaMaxTokens ||
        state_width < 1 || state_width > kMetaMaxStateWidth ||
        block_size < 1 || block_size > kMetaInt32Max ||
        pad_slot_id < kMetaInt32Min || pad_slot_id > kMetaInt32Max ||
        dummy_accepted < kMetaInt32Min || dummy_accepted > kMetaInt32Max) {
        return false;
    }

    const std::array<const at::Tensor*, kMetaMaxGdnGroups> block_tables = {&bt0, &bt1, &bt2, &bt3};
    const std::array<const at::Tensor*, kMetaMaxGdnGroups> out_state_indices = {&out_st0, &out_st1, &out_st2, &out_st3};

    std::array<const at::Tensor*, 17> recs = {
        &qsl_in, &seq_lens, &nat_in, &out_qsl, &out_asl, &out_nat, &out_mask, &out_tok_idx, &overflow_buf,
    };
    size_t n_recs = 9;
    std::array<const at::Tensor*, 10> outs = {
        &out_qsl, &out_asl, &out_nat, &out_mask, &out_tok_idx, &overflow_buf,
    };
    size_t n_outs = 6;
    for (int64_t g = 0; g < num_groups; ++g) {
        recs[n_recs++] = block_tables[g];
        recs[n_recs++] = out_state_indices[g];
        outs[n_outs++] = out_state_indices[g];
    }
    for (size_t i = 0; i < n_recs; ++i) {
        if (!check_meta_npu_tensor(*recs[i], dev)) {
            return false;
        }
    }

    if (qsl_in.scalar_type() != at::kInt || !qsl_in.is_contiguous() || qsl_in.numel() < actual_reqs + 1 ||
        seq_lens.scalar_type() != at::kInt || !seq_lens.is_contiguous() || seq_lens.numel() < actual_reqs ||
        nat_in.scalar_type() != at::kInt || !nat_in.is_contiguous() || nat_in.numel() < actual_reqs ||
        out_qsl.scalar_type() != at::kInt || !out_qsl.is_contiguous() || out_qsl.numel() < graph_reqs + 1 ||
        out_asl.scalar_type() != at::kInt || !out_asl.is_contiguous() || out_asl.numel() < graph_reqs + 1 ||
        out_nat.scalar_type() != at::kInt || !out_nat.is_contiguous() || out_nat.numel() < graph_reqs ||
        out_mask.scalar_type() != at::kBool || !out_mask.is_contiguous() || out_mask.numel() < graph_reqs ||
        out_tok_idx.scalar_type() != at::kInt || !out_tok_idx.is_contiguous() ||
        out_tok_idx.numel() < spec_token_size) {
        return false;
    }

    const int64_t min_bt_cols = broadcast_single_col ? 1 : state_width;
    std::array<void*, kMetaMaxGdnGroups> bt_ptrs{};
    std::array<void*, kMetaMaxGdnGroups> out_ptrs{};
    std::array<uint64_t, kMetaMaxGdnGroups> cols_bt{};
    std::array<uint64_t, kMetaMaxGdnGroups> s_bt{};
    std::array<uint64_t, kMetaMaxGdnGroups> s_out{};
    for (int64_t g = 0; g < kMetaMaxGdnGroups; ++g) {
        const at::Tensor& bt = *block_tables[g < num_groups ? g : num_groups - 1];
        const at::Tensor& os = *out_state_indices[g < num_groups ? g : num_groups - 1];
        if (bt.dim() != 2 || bt.scalar_type() != at::kInt || bt.stride(1) != 1 || bt.size(0) < actual_reqs ||
            bt.size(1) < min_bt_cols || bt.stride(0) < bt.size(1) || bt.stride(0) > 0xFFFFFFFFLL ||
            os.dim() != 2 || os.scalar_type() != at::kInt || os.stride(1) != 1 || os.size(0) < graph_reqs ||
            os.size(1) < state_width || os.stride(0) < os.size(1) || os.stride(0) > 0xFFFFLL) {
            return false;
        }
        bt_ptrs[g] = bt.data_ptr();
        out_ptrs[g] = os.data_ptr();
        cols_bt[g] = static_cast<uint64_t>(bt.size(1));
        s_bt[g] = static_cast<uint64_t>(bt.stride(0));
        s_out[g] = static_cast<uint64_t>(os.stride(0));
    }

    std::array<MetaByteSpan, 3 + kMetaMaxGdnGroups> in_spans{};
    size_t n_in_spans = 0;
    std::array<MetaByteSpan, 6 + kMetaMaxGdnGroups> out_spans{};
    size_t n_out_spans = 0;
    if (!make_contig_meta_span(qsl_in, actual_reqs + 1, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(seq_lens, actual_reqs, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(nat_in, actual_reqs, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(out_qsl, graph_reqs + 1, -1, out_spans[n_out_spans++]) ||
        !make_contig_meta_span(out_asl, graph_reqs + 1, -1, out_spans[n_out_spans++]) ||
        !make_contig_meta_span(out_nat, graph_reqs, -1, out_spans[n_out_spans++]) ||
        !make_contig_meta_span(out_mask, graph_reqs, -1, out_spans[n_out_spans++]) ||
        !make_contig_meta_span(out_tok_idx, spec_token_size, -1, out_spans[n_out_spans++]) ||
        !make_contig_meta_span(overflow_buf, kMetaMinOverflowFloats, -1, out_spans[n_out_spans++])) {
        return false;
    }
    for (int64_t g = 0; g < num_groups; ++g) {
        const at::Tensor& bt = *block_tables[g];
        const at::Tensor& os = *out_state_indices[g];
        if (!make_2d_meta_span(bt, actual_reqs, bt.size(1), -1, in_spans[n_in_spans++]) ||
            !make_2d_meta_span(os, graph_reqs, state_width, -1, out_spans[n_out_spans++])) {
            return false;
        }
    }
    if (has_unsafe_overlap_spans(in_spans.data(), n_in_spans, out_spans.data(), n_out_spans)) {
        return false;
    }

    const uint64_t packed_dims =
        (static_cast<uint64_t>(actual_reqs) & 0xFFFFULL) |
        ((static_cast<uint64_t>(graph_reqs) & 0xFFFFULL) << 16) |
        ((static_cast<uint64_t>(spec_token_size) & 0xFFFFULL) << 32) |
        ((static_cast<uint64_t>(num_groups) & 0xFULL) << 48) |
        ((static_cast<uint64_t>(state_width) & 0xFFULL) << 52) |
        ((broadcast_single_col ? 1ULL : 0ULL) << 60);

    DirectMetaAivKernelArgs args{};
    args.p0 = qsl_in.data_ptr();
    args.p1 = seq_lens.data_ptr();
    args.p2 = nat_in.data_ptr();
    args.p3 = bt_ptrs[0];
    args.p4 = bt_ptrs[1];
    args.p5 = bt_ptrs[2];
    args.p6 = bt_ptrs[3];
    args.p7 = out_qsl.data_ptr();
    args.p8 = out_asl.data_ptr();
    args.p9 = out_nat.data_ptr();
    args.p10 = out_mask.data_ptr();
    args.p11 = out_tok_idx.data_ptr();
    args.p12 = out_ptrs[0];
    args.p13 = out_ptrs[1];
    args.p14 = out_ptrs[2];
    args.p15 = out_ptrs[3];
    args.a0 = static_cast<int64_t>(packed_dims);
    args.a1 = block_size;
    args.a2 = pad_slot_id;
    args.a3 = dummy_accepted;
    args.a4 = static_cast<int64_t>((cols_bt[0] << 32) | (cols_bt[1] & 0xFFFFFFFFULL));
    args.a5 = static_cast<int64_t>((cols_bt[2] << 32) | (cols_bt[3] & 0xFFFFFFFFULL));
    args.a6 = static_cast<int64_t>((s_bt[0] << 32) | (s_bt[1] & 0xFFFFFFFFULL));
    args.a7 = static_cast<int64_t>((s_bt[2] << 32) | (s_bt[3] & 0xFFFFFFFFULL));
    args.a8 = static_cast<int64_t>((s_out[0] << 48) | (s_out[1] << 32) | (s_out[2] << 16) | s_out[3]);
    args.opMode = kMetaOpGdnSpecMeta;
    args.ascendc_overflow = overflow_buf.data_ptr();

    return enqueue_meta_op(dev, "direct_gdn_spec_meta_aiv", 1u, args, recs.data(), n_recs, outs.data(), n_outs);
}

// Both metadata kernels use the same tensor ownership and bounds contract.
bool prepare_slot_mapping_groups(
    const c10::Device& dev,
    at::TensorList block_tables,
    at::TensorList slot_mappings,
    at::IntArrayRef block_sizes,
    at::IntArrayRef circular,
    int64_t num_reqs,
    int64_t max_num_tokens,
    DirectMetaAivKernelArgs& args,
    const at::Tensor** recs,
    size_t& n_recs,
    const at::Tensor** outs,
    size_t& n_outs,
    MetaByteSpan* in_spans,
    size_t& n_in_spans,
    MetaByteSpan* out_spans)
{
    const auto count = block_tables.size();
    if (slot_mappings.size() != count || block_sizes.size() != count || circular.size() != count) {
        return false;
    }
    for (size_t g = 0; g < count; ++g) {
        const auto& table = block_tables[g];
        const auto& slots = slot_mappings[g];
        const int64_t block_size = block_sizes[g];
        if (!check_meta_npu_tensor(table, dev) || !check_meta_npu_tensor(slots, dev) ||
            table.scalar_type() != at::kInt || table.dim() != 2 || table.size(0) < num_reqs ||
            table.size(1) < 1 || table.stride(1) != 1 || table.stride(0) < table.size(1) ||
            table.stride(0) > UINT32_MAX || slots.scalar_type() != at::kInt ||
            slots.dim() != 1 || !slots.is_contiguous() || slots.numel() < max_num_tokens ||
            block_size < 1 || block_size > kMetaInt32Max || (circular[g] != 0 && circular[g] != 1)) {
            return false;
        }
        if (!make_2d_meta_span(table, num_reqs, table.size(1), -1, in_spans[n_in_spans++]) ||
            !make_contig_meta_span(slots, max_num_tokens, -1, out_spans[n_outs])) {
            return false;
        }
        args.slot_groups[g] = {
            reinterpret_cast<uintptr_t>(table.data_ptr()),
            reinterpret_cast<uintptr_t>(slots.data_ptr()),
            (static_cast<uint64_t>(table.size(1)) << 32) | static_cast<uint64_t>(table.stride(0)),
            (static_cast<uint64_t>(circular[g]) << 32) | static_cast<uint64_t>(block_size),
        };
        recs[n_recs++] = &table;
        recs[n_recs++] = &slots;
        outs[n_outs++] = &slots;
    }
    return true;
}

// 4. OP 4: multi-group slot_mapping
bool direct_slot_mapping_groups(
    const at::Tensor& query_start_loc,
    const at::Tensor& positions,
    at::TensorList block_tables,
    at::TensorList slot_mappings,
    at::IntArrayRef block_sizes,
    at::IntArrayRef circular,
    at::Tensor& overflow_buf,
    int64_t num_reqs,
    int64_t num_tokens,
    int64_t max_num_tokens,
    int64_t pad_id)
{
    if (!query_start_loc.is_privateuseone()) {
        return false;
    }
    const auto dev = query_start_loc.device();
    const c10_npu::NPUGuard device_guard(dev);
    const auto group_count = static_cast<int64_t>(block_tables.size());
    if (group_count < 1 || group_count > kMetaMaxGroups ||
        num_reqs < 1 || num_reqs > kMetaMaxReqs ||
        num_tokens < 0 || num_tokens > kMetaMaxTokens ||
        num_tokens > max_num_tokens || max_num_tokens > kMetaMaxFusedSlotMappingTokens ||
        pad_id < kMetaInt32Min || pad_id > kMetaInt32Max ||
        !check_meta_overflow(overflow_buf, dev) ||
        !check_meta_npu_tensor(query_start_loc, dev) ||
        (num_tokens > 0 && !check_meta_npu_tensor(positions, dev)) ||
        query_start_loc.scalar_type() != at::kInt || !query_start_loc.is_contiguous() ||
        query_start_loc.numel() < num_reqs + 1 ||
        (positions.scalar_type() != at::kLong && positions.scalar_type() != at::kInt) ||
        !positions.is_contiguous() || positions.numel() < num_tokens) {
        return false;
    }

    std::array<const at::Tensor*, 3 + 2 * kMetaMaxGroups> recs = {&query_start_loc, &overflow_buf};
    std::array<const at::Tensor*, 1 + kMetaMaxGroups> outs = {&overflow_buf};
    std::array<MetaByteSpan, 2 + kMetaMaxGroups> in_spans{};
    std::array<MetaByteSpan, 1 + kMetaMaxGroups> out_spans{};
    size_t n_recs = 2, n_outs = 1, n_in_spans = 2;
    if (num_tokens > 0) {
        recs[n_recs++] = &positions;
    }
    DirectMetaAivKernelArgs args{};
    if (!make_contig_meta_span(query_start_loc, num_reqs + 1, -1, in_spans[0]) ||
        !make_contig_meta_span(positions, num_tokens, -1, in_spans[1]) ||
        !make_contig_meta_span(overflow_buf, kMetaMinOverflowFloats, -1, out_spans[0]) ||
        !prepare_slot_mapping_groups(dev, block_tables, slot_mappings, block_sizes, circular,
            num_reqs, max_num_tokens, args, recs.data(), n_recs, outs.data(), n_outs,
            in_spans.data(), n_in_spans, out_spans.data()) ||
        has_unsafe_overlap_spans(in_spans.data(), n_in_spans, out_spans.data(), n_outs)) {
        return false;
    }

    args.p0 = query_start_loc.data_ptr();
    args.p1 = num_tokens > 0 ? positions.data_ptr() : overflow_buf.data_ptr();
    args.a0 = group_count;
    args.a1 = num_reqs;
    args.a2 = num_tokens;
    args.a3 = max_num_tokens;
    args.a4 = pad_id;
    args.a5 = positions.scalar_type() == at::kLong;
    args.opMode = kMetaOpSlotMappingGroups;
    args.ascendc_overflow = overflow_buf.data_ptr();
    return enqueue_meta_op(dev, "direct_slot_mapping_groups_aiv",
        static_cast<uint32_t>(group_count), args, recs.data(), n_recs, outs.data(), n_outs);
}

// 6. OP 5: fused _prepare_inputs async-spec + deferred Mamba align + positions + seq_lens + slot_mapping
bool direct_prepare_inputs_fused(
    at::Tensor& num_computed_tokens,
    at::Tensor& num_accepted_tokens,
    const at::Tensor& prev_positions,
    const at::Tensor& valid_sampled_token_count,
    const at::Tensor& prev_num_draft_tokens,
    const at::Tensor& cpu_num_computed_tokens,
    const at::Tensor& mamba_post_out,
    const at::Tensor& req_indices,
    const at::Tensor& query_pos,
    const at::Tensor& num_scheduled_tokens,
    at::Tensor& positions_out,
    at::Tensor& seq_lens_out,
    const at::Tensor& query_start_loc,
    at::TensorList block_tables,
    at::TensorList slot_mappings,
    at::IntArrayRef block_sizes,
    at::IntArrayRef circular,
    at::Tensor& overflow_buf,
    int64_t num_reqs,
    int64_t num_tokens,
    int64_t max_num_tokens,
    int64_t pad_id,
    bool defer_mamba_align)
{
    const auto group_count = static_cast<int64_t>(block_tables.size());
    if (!num_computed_tokens.is_privateuseone()) {
        return false;
    }
    const auto dev = num_computed_tokens.device();
    const c10_npu::NPUGuard device_guard(dev);
    if (!check_meta_overflow(overflow_buf, dev)) {
        return false;
    }
    if (num_reqs < 1 || num_reqs > kMetaMaxReqs ||
        num_tokens < 0 || num_tokens > kMetaMaxTokens ||
        num_tokens > max_num_tokens || max_num_tokens > kMetaInt32Max ||
        (group_count > 0 && max_num_tokens > kMetaMaxFusedSlotMappingTokens) ||
        group_count > kMetaMaxGroups ||
        pad_id < kMetaInt32Min || pad_id > kMetaInt32Max) {
        return false;
    }

    int64_t prev_cap = std::min<int64_t>(
        {num_computed_tokens.numel(), valid_sampled_token_count.numel(), prev_num_draft_tokens.numel()});
    if (defer_mamba_align) {
        prev_cap = std::min<int64_t>(prev_cap, mamba_post_out.numel());
    }
    if (prev_cap < 1 || prev_cap > kMetaMaxPrevCap) {
        return false;
    }

    std::array<const at::Tensor*, 14 + 2 * kMetaMaxGroups> recs = {
        &num_computed_tokens, &num_accepted_tokens, &prev_positions, &valid_sampled_token_count,
        &prev_num_draft_tokens, &cpu_num_computed_tokens,
        &num_scheduled_tokens, &seq_lens_out, &overflow_buf,
    };
    size_t n_recs = 9;
    std::array<const at::Tensor*, 5 + kMetaMaxGroups> outs = {
        &num_computed_tokens, &num_accepted_tokens, &seq_lens_out, &overflow_buf,
    };
    size_t n_outs = 4;
    if (num_tokens > 0) {
        recs[n_recs++] = &req_indices;
        recs[n_recs++] = &query_pos;
        recs[n_recs++] = &positions_out;
        outs[n_outs++] = &positions_out;
    }
    if (defer_mamba_align) {
        recs[n_recs++] = &mamba_post_out;
    }
    if (group_count > 0) {
        recs[n_recs++] = &query_start_loc;
    }
    for (size_t i = 0; i < n_recs; ++i) {
        if (!check_meta_npu_tensor(*recs[i], dev)) {
            return false;
        }
    }

    if (num_computed_tokens.scalar_type() != at::kInt || !num_computed_tokens.is_contiguous() ||
        num_computed_tokens.numel() < num_reqs ||
        num_accepted_tokens.scalar_type() != at::kInt || !num_accepted_tokens.is_contiguous() ||
        num_accepted_tokens.numel() < num_reqs || num_accepted_tokens.numel() > kMetaInt32Max ||
        (prev_positions.scalar_type() != at::kInt && prev_positions.scalar_type() != at::kLong) ||
        !prev_positions.is_contiguous() || prev_positions.numel() < num_reqs ||
        (valid_sampled_token_count.scalar_type() != at::kLong &&
         valid_sampled_token_count.scalar_type() != at::kInt) ||
        !valid_sampled_token_count.is_contiguous() ||
        prev_num_draft_tokens.scalar_type() != at::kInt || !prev_num_draft_tokens.is_contiguous() ||
        cpu_num_computed_tokens.scalar_type() != at::kInt || !cpu_num_computed_tokens.is_contiguous() ||
        cpu_num_computed_tokens.numel() < num_reqs ||
        (req_indices.scalar_type() != at::kInt && req_indices.scalar_type() != at::kLong) ||
        !req_indices.is_contiguous() || req_indices.numel() < num_tokens ||
        (query_pos.scalar_type() != at::kLong && query_pos.scalar_type() != at::kInt) ||
        !query_pos.is_contiguous() || query_pos.numel() < num_tokens ||
        num_scheduled_tokens.scalar_type() != at::kInt || !num_scheduled_tokens.is_contiguous() ||
        num_scheduled_tokens.numel() < num_reqs ||
        positions_out.scalar_type() != at::kLong || !positions_out.is_contiguous() ||
        positions_out.numel() < num_tokens ||
        seq_lens_out.scalar_type() != at::kInt || !seq_lens_out.is_contiguous() ||
        seq_lens_out.numel() < num_reqs || seq_lens_out.numel() > kMetaInt32Max) {
        return false;
    }
    if (defer_mamba_align &&
        (mamba_post_out.scalar_type() != at::kInt || !mamba_post_out.is_contiguous())) {
        return false;
    }
    if (group_count > 0 &&
        (query_start_loc.scalar_type() != at::kInt || !query_start_loc.is_contiguous() ||
         query_start_loc.numel() < num_reqs + 1)) {
        return false;
    }

    std::array<MetaByteSpan, 5 + kMetaMaxGroups> out_spans{};
    std::array<MetaByteSpan, 9 + kMetaMaxGroups> in_spans{};
    size_t n_in_spans = 0;
    if (!make_contig_meta_span(num_computed_tokens, std::max(num_reqs, prev_cap), -1, out_spans[0]) ||
        !make_contig_meta_span(
            num_accepted_tokens,
            defer_mamba_align ? num_accepted_tokens.numel() : num_reqs,
            -1,
            out_spans[1]) ||
        !make_contig_meta_span(seq_lens_out, seq_lens_out.numel(), -1, out_spans[2]) ||
        !make_contig_meta_span(overflow_buf, kMetaMinOverflowFloats, -1, out_spans[3]) ||
        (num_tokens > 0 && !make_contig_meta_span(positions_out, num_tokens, -1, out_spans[4])) ||
        !make_contig_meta_span(prev_positions, num_reqs, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(valid_sampled_token_count, prev_cap, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(prev_num_draft_tokens, prev_cap, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(cpu_num_computed_tokens, num_reqs, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(req_indices, num_tokens, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(query_pos, num_tokens, -1, in_spans[n_in_spans++]) ||
        !make_contig_meta_span(num_scheduled_tokens, num_reqs, -1, in_spans[n_in_spans++])) {
        return false;
    }
    if (defer_mamba_align) {
        if (!make_contig_meta_span(mamba_post_out, prev_cap, -1, in_spans[n_in_spans++])) {
            return false;
        }
    }
    if (group_count > 0 &&
        !make_contig_meta_span(query_start_loc, num_reqs + 1, -1, in_spans[n_in_spans++])) {
        return false;
    }
    DirectMetaAivKernelArgs args{};
    if (!prepare_slot_mapping_groups(dev, block_tables, slot_mappings, block_sizes, circular,
            num_reqs, max_num_tokens, args, recs.data(), n_recs, outs.data(), n_outs,
            in_spans.data(), n_in_spans, out_spans.data()) ||
        has_unsafe_overlap_spans(in_spans.data(), n_in_spans, out_spans.data(), n_outs)) {
        return false;
    }

    int64_t flags = 0;
    if (valid_sampled_token_count.scalar_type() == at::kLong) flags |= 1LL;
    if (query_pos.scalar_type() == at::kLong) flags |= 2LL;
    if (defer_mamba_align) flags |= 4LL;
    if (prev_positions.scalar_type() == at::kLong) flags |= 16LL;
    if (req_indices.scalar_type() == at::kLong) flags |= 32LL;

    args.p0 = num_computed_tokens.data_ptr();
    args.p1 = num_accepted_tokens.data_ptr();
    args.p2 = prev_positions.data_ptr();
    args.p3 = valid_sampled_token_count.data_ptr();
    args.p4 = prev_num_draft_tokens.data_ptr();
    args.p5 = cpu_num_computed_tokens.data_ptr();
    args.p6 = defer_mamba_align ? mamba_post_out.data_ptr() : overflow_buf.data_ptr();
    args.p7 = req_indices.data_ptr();
    args.p8 = query_pos.data_ptr();
    args.p9 = num_scheduled_tokens.data_ptr();
    args.p10 = positions_out.data_ptr();
    args.p11 = seq_lens_out.data_ptr();
    args.p12 = (group_count > 0) ? query_start_loc.data_ptr() : overflow_buf.data_ptr();
    args.a0 = num_reqs;
    args.a1 = num_tokens;
    args.a2 = max_num_tokens;
    args.a3 = prev_cap;
    args.a4 = num_accepted_tokens.numel();
    args.a5 = seq_lens_out.numel();
    args.a6 = group_count;
    args.a7 = pad_id;
    args.a8 = flags;
    args.opMode = kMetaOpPrepareInputsFused;
    args.ascendc_overflow = overflow_buf.data_ptr();

    return enqueue_meta_op(dev, "direct_prepare_inputs_fused_aiv", 1u, args,
                           recs.data(), n_recs, outs.data(), n_outs);
}

bool direct_meta_ensure_device_ready(int64_t device_index)
{
    if (device_index < 0 || static_cast<size_t>(device_index) >= kMetaMaxFastDevices) {
        return false;
    }
    const auto idx = static_cast<c10::DeviceIndex>(device_index);
    const c10_npu::NPUGuard device_guard(idx);
    return ensure_meta_kernel_func(idx) != nullptr;
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "glm5next_direct_meta_keypool_meta("
        "Tensor raw_query, Tensor raw_lengths, Tensor raw_positions, Tensor raw_slots, "
        "Tensor(a!) pos_out, Tensor(b!) slot_out, Tensor(c!) seq_out, Tensor(d!) raw_out, "
        "Tensor(e!) query_out, Tensor(f!) ends_out, Tensor(g!) starts_out, Tensor(h!) tails_out, "
        "Tensor(i!) offsets_out, Tensor(j!) compact_out, Tensor(k!) overflow_buf, "
        "int n, int tokens, int source, int actual, int pooled_rows, "
        "int logical, int ratio) -> bool");
    ops.impl("glm5next_direct_meta_keypool_meta", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_keypool_meta);

    ops.def(
        "glm5next_direct_meta_keypool_tail("
        "Tensor raw_query, Tensor raw_lengths, Tensor raw_positions, Tensor raw_slots, Tensor pages, "
        "Tensor(a!) history_out, Tensor(b!) writes_out, Tensor(c!) state_out, "
        "Tensor(d!) retained_out, Tensor(e!) overflow_buf, "
        "int n, int actual, int pool, int capacity, int page_rows, int width, bool speculative) -> bool");
    ops.impl("glm5next_direct_meta_keypool_tail", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_keypool_tail);

    ops.def(
        "glm5next_direct_meta_gdn_spec_meta("
        "Tensor qsl_in, Tensor seq_lens, Tensor nat_in, "
        "Tensor bt0, Tensor bt1, Tensor bt2, Tensor bt3, "
        "Tensor(a!) out_qsl, Tensor(b!) out_asl, Tensor(c!) out_nat, Tensor(d!) out_mask, "
        "Tensor(e!) out_tok_idx, Tensor(f!) out_st0, Tensor(g!) out_st1, "
        "Tensor(h!) out_st2, Tensor(i!) out_st3, Tensor(j!) overflow_buf, "
        "int num_groups, int actual_reqs, int graph_reqs, int spec_token_size, "
        "int state_width, int block_size, bool broadcast_single_col, "
        "int pad_slot_id, int dummy_accepted) -> bool");
    ops.impl("glm5next_direct_meta_gdn_spec_meta", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_gdn_spec_meta);

    ops.def(
        "glm5next_direct_meta_slot_mapping_groups_v2("
        "Tensor query_start_loc, Tensor positions, Tensor[] block_tables, Tensor(a!)[] slot_mappings, "
        "int[] block_sizes, int[] circular, Tensor(b!) overflow_buf, "
        "int num_reqs, int num_tokens, int max_num_tokens, int pad_id) -> bool");
    ops.impl("glm5next_direct_meta_slot_mapping_groups_v2", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_slot_mapping_groups);

    ops.def(
        "glm5next_direct_meta_prepare_inputs_fused_v2("
        "Tensor(a!) num_computed_tokens, Tensor(b!) num_accepted_tokens, "
        "Tensor prev_positions, Tensor valid_sampled_token_count, Tensor prev_num_draft_tokens, "
        "Tensor cpu_num_computed_tokens, Tensor mamba_post_out, Tensor req_indices, "
        "Tensor query_pos, Tensor num_scheduled_tokens, "
        "Tensor(c!) positions_out, Tensor(d!) seq_lens_out, "
        "Tensor query_start_loc, Tensor[] block_tables, Tensor(f!)[] slot_mappings, "
        "int[] block_sizes, int[] circular, Tensor(e!) overflow_buf, "
        "int num_reqs, int num_tokens, int max_num_tokens, "
        "int pad_id, bool defer_mamba_align) -> bool");
    ops.impl("glm5next_direct_meta_prepare_inputs_fused_v2", c10::kPrivateUse1,
             &vllm_ascend::glm5next::direct_prepare_inputs_fused);

    ops.def("glm5next_direct_meta_ensure_device_ready(int device_index) -> bool",
            &vllm_ascend::glm5next::direct_meta_ensure_device_ready);
}
