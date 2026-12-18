// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
// TorchNPU OpCommand::RunOpApiV2 binding for GLM-5.3-Flash NoPE-512 Mixed-Core SFA.
// Registered into torch.ops._C_ascend via TORCH_LIBRARY_FRAGMENT.

#include "a3_binding_utils.h"

#include <acl/acl_base_rt.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <unordered_map>

extern "C" uint32_t aclrtlaunch_glm5next_sfa_nope512_main_kernel(
    uint32_t blockDim,
    void* stream,
    void* queryGm,
    void* kvGm,
    void* sparseIdxGm,
    void* blockTableGm,
    void* actSeqQGm,
    void* actSeqKvGm,
    void* outGm,
    void* partialGm,
    void* workspaceGm,
    int32_t T,
    int32_t B,
    int32_t kCols,
    int32_t numPages,
    int32_t tableCols,
    int32_t idxStride0,
    int32_t btStride0,
    int32_t qRowStride,
    int32_t outRowStride,
    int32_t sparseMode,
    int32_t useSplitKV,
    int32_t usedCoreNum,
    int32_t splitsPerRow,
    int32_t granulesPerRow,
    int32_t s2Tile,
    float scaleValue);

namespace vllm_ascend::glm5next {

namespace {

constexpr int32_t kSfaG = 16;
constexpr int32_t kSfaD = 512;
constexpr int32_t kSfaBlockSize = 128;
constexpr int32_t kSfaPackedKvDim = 528;
// Bound the BF16 output to 16 MiB (16 heads x 512 values x 2 bytes per row)
// and row work to ceil(1024 / groups) per group without split-KV.
constexpr int32_t kSfaMaxTokens = 1024;
// Bound an unsplit row to eight 512-column pipeline steps (128 split-KV granules).
// The INT32 indices span at most 16 KiB per row. Each tile reuses the same UB
// (164 KiB per AIV) and GM workspace as specified in WsLayout.
constexpr int32_t kSfaMaxCols = 4096;
constexpr int32_t kMaxSplits = 8;  // VecEngine::ReduceEnsureRowStats local array capacity.
constexpr int64_t kSfaPartialBytes = (32LL + kSfaG * kSfaD) * sizeof(float);

struct SfaDeviceState {
    int64_t groups;  // Each MIX_AIC_1_2 group uses one AIC and two AIVs.
    bool has_eager_launch = false;
};

std::mutex device_state_mutex;
std::unordered_map<c10::DeviceIndex, SfaDeviceState> device_states;

bool sfa_nope512_warmup_device(int64_t device_index)
{
    if (device_index < 0 || device_index > std::numeric_limits<c10::DeviceIndex>::max()) {
        return false;
    }
    const auto idx = static_cast<c10::DeviceIndex>(device_index);
    std::lock_guard<std::mutex> lock(device_state_mutex);
    if (device_states.count(idx) != 0) {
        return true;
    }
    const c10_npu::NPUGuard device_guard(c10::Device(c10::DeviceType::PrivateUse1, idx));
    // The A3 build gate and the Python runtime hardware check select this kernel.
    if (!ensure_acl_runtime_device_context(idx, /*require_a3=*/false)) {
        return false;
    }
    int64_t aic = 0;
    int64_t aiv = 0;
    if (aclrtGetDeviceInfo(idx, ACL_DEV_ATTR_CUBE_CORE_NUM, &aic) != ACL_SUCCESS ||
        aclrtGetDeviceInfo(idx, ACL_DEV_ATTR_VECTOR_CORE_NUM, &aiv) != ACL_SUCCESS) {
        return false;
    }
    const int64_t groups = std::min(aic, aiv / 2);
    if (groups < 1) {
        return false;
    }
    device_states.emplace(idx, SfaDeviceState{groups});
    return true;
}

int64_t sfa_ws_core_stride_for_tile(int32_t s2Tile)
{
    // Must match the device kernel's WsLayout.
    return 2LL * kSfaG * s2Tile * 4LL +
           2LL * kSfaG * s2Tile * 2LL +
           2LL * kSfaG * kSfaD * 4LL +
           4LL * s2Tile * kSfaD * 2LL +
           512LL;
}

struct SfaLaunchPlan {
    int32_t useSplitKV;
    int32_t usedCoreNum;
    int32_t granulesPerRow;
    int32_t splitsPerRow;
    int32_t s2Tile;
    int64_t wsBytes;
    int64_t totalScratchBytes;
};

SfaLaunchPlan sfa_compute_plan(int32_t T, int32_t kCols, int64_t groups)
{
    const int32_t granules = (kCols + 31) / 32;
    int32_t splits = std::min<int64_t>({kMaxSplits, groups / T, granules});
    // Prefer the previous even count for partitions of five or seven.
    if (splits == 5 || splits == 7) {
        --splits;
    }
    const bool splitKV = splits >= 2;
    if (!splitKV) {
        splits = 1;
    }
    const int32_t usedGroups = splitKV ? T * splits : std::min<int64_t>(groups, T);
    const int32_t segmentCols = (kCols + splits - 1) / splits;
    // Use the 256-column tile for up to five estimated tiles per segment.
    // It uses 1,163,776 bytes of GM scratch per group and 224 KiB of AIC L1,
    // versus 2,261,504 bytes and 240 KiB at tile 512. Longer segments use the
    // larger tile to reduce per-tile pipeline synchronization.
    constexpr int32_t kSmallTileCrossover = 5 * 256;  // 1,280 columns.
    const int32_t tile = segmentCols <= kSmallTileCrossover ? 256 : 512;
    const int64_t wsBytes = usedGroups * sfa_ws_core_stride_for_tile(tile);
    const int64_t partialBytes = splitKV ? usedGroups * kSfaPartialBytes : 0;
    return {splitKV, usedGroups, granules, splits, tile, wsBytes, wsBytes + partialBytes};
}

c10::optional<at::Tensor> sfa_nope512_forward(
    const at::Tensor& query,
    const at::Tensor& kv,
    const at::Tensor& sparse_indices,
    const at::Tensor& block_table,
    const at::Tensor& actual_seq_lengths_query,
    const at::Tensor& actual_seq_lengths_kv,
    double scale_value,
    int64_t sparse_mode)
{
    const auto dev = query.device();
    const at::Tensor* inputs[] = {
        &query, &kv, &sparse_indices, &block_table, &actual_seq_lengths_query, &actual_seq_lengths_kv
    };
    for (const auto* tensor : inputs) {
        if (!is_native_nd_npu_tensor(*tensor, dev)) {
            return c10::nullopt;
        }
    }

    if (query.dim() != 3 || query.size(1) != kSfaG || query.size(2) != kSfaD ||
        query.scalar_type() != at::kBFloat16 || query.stride(2) != 1 ||
        query.stride(1) != kSfaD || query.stride(0) < kSfaG * kSfaD ||
        query.stride(0) > INT32_MAX || query.stride(0) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(query.data_ptr()) % 32 != 0) {
        return c10::nullopt;
    }
    const int64_t T = query.size(0);
    if (T < 1 || T > kSfaMaxTokens) {
        return c10::nullopt;
    }

    if (kv.dim() != 4 || kv.size(1) != kSfaBlockSize || kv.size(2) != 1 ||
        kv.size(3) != kSfaPackedKvDim || kv.scalar_type() != at::kChar || !kv.is_contiguous()) {
        return c10::nullopt;
    }
    const int64_t num_pages = kv.size(0);
    // Packed rows start on 16-byte boundaries, including both interleaved gather lanes.
    if (num_pages < 1 || num_pages > INT32_MAX ||
        reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 != 0) {
        return c10::nullopt;
    }

    if (sparse_indices.dim() != 3 || sparse_indices.size(0) != T ||
        sparse_indices.size(1) != 1 || sparse_indices.scalar_type() != at::kInt) {
        return c10::nullopt;
    }
    const int64_t k_cols = sparse_indices.size(2);
    if (k_cols < 1 || k_cols > kSfaMaxCols || sparse_indices.stride(2) != 1 ||
        sparse_indices.stride(0) < k_cols || sparse_indices.stride(0) > INT32_MAX) {
        return c10::nullopt;
    }

    if (block_table.dim() != 2 || block_table.scalar_type() != at::kInt) {
        return c10::nullopt;
    }
    const int64_t B = block_table.size(0);
    const int64_t table_cols = block_table.size(1);
    if (B < 1 || B > INT32_MAX || table_cols < 1 || table_cols > INT32_MAX ||
        block_table.stride(1) != 1 || block_table.stride(0) < table_cols ||
        block_table.stride(0) > INT32_MAX) {
        return c10::nullopt;
    }
    for (const auto* lengths : {&actual_seq_lengths_query, &actual_seq_lengths_kv}) {
        if (lengths->dim() != 1 || lengths->scalar_type() != at::kInt ||
            !lengths->is_contiguous() || lengths->size(0) != B) {
            return c10::nullopt;
        }
    }

    if ((sparse_mode != 0 && sparse_mode != 3) ||
        !(std::abs(scale_value) <= std::numeric_limits<float>::max())) {
        return c10::nullopt;
    }
    const float fScale = static_cast<float>(scale_value);

    const auto dev_idx = dev.index();
    SfaDeviceState state;
    {
        std::lock_guard<std::mutex> lock(device_state_mutex);
        const auto entry = device_states.find(dev_idx);
        if (entry == device_states.end()) {
            return c10::nullopt;
        }
        state = entry->second;
    }
    const c10_npu::NPUGuard device_guard(dev);
    // The generated stub's first function lookup may upload the binary. Allow
    // it on an eager stream only, even if the device limits were preloaded.
    if (!state.has_eager_launch && is_stream_capturing_or_unknown(dev_idx)) {
        return c10::nullopt;
    }
    const SfaLaunchPlan plan = sfa_compute_plan(static_cast<int32_t>(T), static_cast<int32_t>(k_cols), state.groups);

    // Allocate on the active stream so ACLGraph owns its captured workspace.
    // The native allocator provides aligned, disjoint storage and reuses eager allocations.
    auto scratch = at::empty({plan.totalScratchBytes}, query.options().dtype(at::kByte));
    auto out = at::empty({T, kSfaG, kSfaD}, query.options());
    auto* ws_ptr = static_cast<uint8_t*>(scratch.data_ptr());

    const auto npu_stream = c10_npu::getCurrentNPUStream(dev.index());
    aclrtStream stream = npu_stream.stream(false);
    for (const auto* tensor : inputs) {
        record_native_stream(*tensor, npu_stream);
    }

    const int32_t iT = static_cast<int32_t>(T);
    const int32_t iB = static_cast<int32_t>(B);
    const int32_t iKCols = static_cast<int32_t>(k_cols);
    const int32_t iNumPages = static_cast<int32_t>(num_pages);
    const int32_t iTableCols = static_cast<int32_t>(table_cols);
    const int32_t iIdxStride0 = static_cast<int32_t>(sparse_indices.stride(0));
    const int32_t iBtStride0 = static_cast<int32_t>(block_table.stride(0));
    const int32_t iQRowStride = static_cast<int32_t>(query.stride(0));
    const int32_t iOutRowStride = static_cast<int32_t>(out.stride(0));
    const int32_t iSparseMode = static_cast<int32_t>(sparse_mode);

    void* q_ptr = query.data_ptr();
    void* kv_ptr = kv.data_ptr();
    void* idx_ptr = sparse_indices.data_ptr();
    void* bt_ptr = block_table.data_ptr();
    void* aq_ptr = actual_seq_lengths_query.data_ptr();
    void* akv_ptr = actual_seq_lengths_kv.data_ptr();
    void* out_ptr = out.data_ptr();
    uint8_t* part_ptr = ws_ptr + plan.wsBytes;

    at_npu::native::PROC_FUNC cmd_fn = [stream, plan, dev_idx, first_eager_launch = !state.has_eager_launch,
                                        q_ptr, kv_ptr, idx_ptr, bt_ptr, aq_ptr, akv_ptr, out_ptr, ws_ptr, part_ptr,
                                        iT, iB, iKCols, iNumPages, iTableCols,
                                        iIdxStride0, iBtStride0, iQRowStride, iOutRowStride,
                                        iSparseMode, fScale]() -> int {
        const uint32_t ret = aclrtlaunch_glm5next_sfa_nope512_main_kernel(
            static_cast<uint32_t>(plan.usedCoreNum),
            stream,
            q_ptr,
            kv_ptr,
            idx_ptr,
            bt_ptr,
            aq_ptr,
            akv_ptr,
            out_ptr,
            part_ptr,
            ws_ptr,
            iT,
            iB,
            iKCols,
            iNumPages,
            iTableCols,
            iIdxStride0,
            iBtStride0,
            iQRowStride,
            iOutRowStride,
            iSparseMode,
            plan.useSplitKV,
            plan.usedCoreNum,
            plan.splitsPerRow,
            plan.granulesPerRow,
            plan.s2Tile,
            fScale);
        TORCH_CHECK(ret == ACL_SUCCESS, "glm5next_sfa_nope512_forward: launch failed, ret=", ret);
        if (first_eager_launch) {
            // RunOpApiV2 can queue the command. Publish readiness only once the
            // stub has resolved the function and successfully enqueued the kernel.
            std::lock_guard<std::mutex> lock(device_state_mutex);
            device_states.at(dev_idx).has_eager_launch = true;
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("glm5next_sfa_nope512_forward", cmd_fn, false);

    return out;
}

}  // namespace

}  // namespace vllm_ascend::glm5next

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("glm5next_sfa_nope512_warmup_device(int device_index) -> bool",
            &vllm_ascend::glm5next::sfa_nope512_warmup_device);
    ops.def(
        "glm5next_sfa_nope512_forward("
        "Tensor query, Tensor kv, Tensor sparse_indices, Tensor block_table, "
        "Tensor actual_seq_lengths_query, Tensor actual_seq_lengths_kv, "
        "float scale_value, int sparse_mode) -> Tensor?");
    ops.impl("glm5next_sfa_nope512_forward", c10::kPrivateUse1,
             &vllm_ascend::glm5next::sfa_nope512_forward);
}
