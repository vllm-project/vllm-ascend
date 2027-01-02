/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <torch/extension.h>
#include <torch/library.h>
#include <torch/version.h>
#include <torch/torch.h>
#include <ATen/core/Formatting.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include <torch_npu/csrc/npu/Module.h>
#include "ops.h"
#include "utils.h"
#include "aclnn_torch_adapter/op_api_common.h"
#include "moe/add_rms_norm_bias/add_rms_norm_bias_torch_adpt.h"
#include "moe/hc_post_pre_norm/op_kernel/hc_post_pre_norm_config.h"
#include "moe/rms_norm_cast/rms_norm_cast_torch_adpt.h"
#include "attention/fast_concat_qkv_beta/fast_concat_qkv_beta_torch_adpt.h"
#include "attention/fused_transpose_gated_rmsnorm/fused_transpose_gated_rmsnorm_torch_adpt.h"
#include "attention/mega_post_sfa_gate/mega_post_sfa_gate_torch_adpt.h"
#include "mc2/dispatch_ffn_combine/dispatch_ffn_combine_torch_adpt.h"
#include "gmm/grouped_matmul_swiglu_quant_weight_nz_tensor_list/grouped_matmul_swiglu_quant_torch_adpt.h"
#include "gmm/grouped_matmul_swiglu_quant_v2/grouped_matmul_swiglu_quant_v2_torch_adpt.h"
#include "gmm/gmm_swiglu_oai_mx_quant/gmm_swiglu_oai_mx_quant_torch_adpt.h"
#include "attention/sparse_flash_attention_vllm/sparse_flash_attention_vllm_torch_adpt.h"
#include "attention/sparse_flash_mla_vllm/sparse_flash_mla_vllm_torch_adpt.h"
#include "attention/sparse_flash_mla_int8_kv/sparse_flash_mla_int8_kv_torch_adpt.h"
#include "attention/kv_compress_epilog_v2/kv_compress_epilog_v2_torch_adpt.h"
#include "attention/quant_lightning_indexer_v2/quant_lightning_indexer_v2_torch_adpt.h"
#include "attention/hy4_kv_quant_sparse_flash_attention/hy4_kv_quant_sparse_flash_attention_torch_adpt.h"
#include "attention/kv_quant_sparse_flash_attention_vllm/kv_quant_sparse_flash_attention_vllm_torch_adpt.h"
#include "attention/fused_sparse_attention_overlap/fused_sparse_attention_overlap_torch_adpt.h"
#include "attention/fused_lightning_indexer_manage/fused_lightning_indexer_manage_torch_adpt.h"
#include "attention/fused_scatter_copy_sparse_flash_attention/fused_scatter_copy_sparse_flash_attention_torch_adpt.h"
#include "attention/fused_quant_lightning_indexer_manage/fused_quant_lightning_indexer_manage_torch_adpt.h"
#include "attention/indexer_region_score/indexer_region_score_torch_adpt.h"
#include "moe/causal_conv1d_v310/causal_conv1d_310_torch_adpt.h"
#include "attention/attn_res_fwd/attn_res_fwd_torch_adpt.h"
#include "attention/causal_conv1d_update_packed_qkv_beta/causal_conv1d_update_packed_qkv_beta_torch_adpt.h"
#include "attention/attn_res_fwd_with_expert_add/attn_res_fwd_with_expert_add_torch_adpt.h"
#include "attention/recurrent_gated_delta_rule_v310/recurrent_gated_delta_rule_310_torch_adpt.h"
#include "attention/hisparse_resolve_residency/hisparse_resolve_residency_torch_adpt.h"
#include "moe/dequant_situ_quant/dequant_situ_quant_torch_adpt.h"
#include "moe/grouped_matmul_situ_quant/grouped_matmul_situ_quant_torch_adpt.h"
#include "moe/grouped_matmul_situ_quant_msd/grouped_matmul_situ_quant_msd_torch_adpt.h"
#include <c10/core/Device.h>
#include <c10/core/Scalar.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#ifdef VLLM_ASCEND_ENABLE_SPARSE_KV_OFFLOAD
#include <omp.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace vllm_ascend {

constexpr int64_t GBSA_METADATA_SIZE = 1024;
at::Tensor npu_generic_block_sparse_attention_metadata(
    const at::Tensor &sparse_block_idx, const at::Tensor &sparse_block_count,
    int64_t num_heads_q, int64_t num_heads_kv, int64_t head_dim,
    at::IntArrayRef block_shape,
    const c10::optional<at::Tensor> &cu_seqlens_q,
    const c10::optional<at::Tensor> &cu_seqlens_kv,
    const c10::optional<at::Tensor> &seqused_q,
    const c10::optional<at::Tensor> &seqused_kv,
    int64_t max_seqlen_q, int64_t max_seqlen_kv,
    c10::string_view layout_q, c10::string_view layout_kv,
    int64_t layout_sparse_pattern, int64_t mask_mode, int64_t quant_mode,
    int64_t softmax_precision, int64_t win_left, int64_t win_right,
    int64_t residual_block_mode, bool is_consistent_topk)
{
    auto output = at::empty(
        {GBSA_METADATA_SIZE}, sparse_block_idx.options().dtype(at::kInt));
    std::string layout_q_str(layout_q);
    std::string layout_kv_str(layout_kv);
    char *layout_q_ptr = const_cast<char *>(layout_q_str.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_str.c_str());

    EXEC_NPU_CMD(aclnnGenericBlockSparseAttentionMetadata,
                 sparse_block_idx, sparse_block_count, cu_seqlens_q,
                 cu_seqlens_kv, seqused_q, seqused_kv, max_seqlen_q,
                 max_seqlen_kv, num_heads_q, num_heads_kv, head_dim,
                 block_shape, layout_q_ptr, layout_kv_ptr,
                 layout_sparse_pattern, mask_mode, quant_mode,
                 softmax_precision, win_left, win_right,
                 residual_block_mode, is_consistent_topk, output);
    return output;
}

c10::optional<at::Tensor> get_npu_view_from_cpu_tensor(const at::Tensor& cpu_tensor)
{
    TORCH_CHECK(cpu_tensor.defined(), "UVA view requires a defined CPU tensor");
    TORCH_CHECK(cpu_tensor.device().is_cpu(), "UVA view requires a CPU tensor");
    TORCH_CHECK(cpu_tensor.layout() == at::kStrided, "UVA view requires strided layout");

    const c10::Device npu_device(c10::DeviceType::PrivateUse1, c10_npu::current_device());
    const auto options = at::TensorOptions().dtype(cpu_tensor.scalar_type()).device(npu_device);
    if (cpu_tensor.numel() == 0) {
        return at::empty_strided(cpu_tensor.sizes(), cpu_tensor.strides(), options);
    }

    if (!cpu_tensor.is_pinned()) {
        return c10::nullopt;
    }
    // Query the registered storage base, then apply the logical tensor offset.
    // torch_npu's host allocator remains the sole register/unregister owner.
    const auto* host_base = cpu_tensor.storage().data_ptr().get();
    if (host_base == nullptr) {
        return c10::nullopt;
    }
    c10_npu::NPUGuard guard(npu_device);
    void* mapped_base = nullptr;
    const aclError ret = aclrtHostGetDevicePointer(const_cast<void*>(host_base), &mapped_base, 0);
    if (ret != ACL_SUCCESS || mapped_base == nullptr) {
        return c10::nullopt;
    }
    auto* mapped_data = static_cast<char*>(mapped_base) +
                        cpu_tensor.storage_offset() * cpu_tensor.element_size();
    auto keep_cpu_alive = [base = cpu_tensor](void*) mutable {};
    return at_npu::native::from_blob(mapped_data, cpu_tensor.sizes(), cpu_tensor.strides(),
                                     0, keep_cpu_alive, options, npu_device);
}

at::Tensor hisparse_mapped_host_view(const at::Tensor& cpu_tensor, int64_t mapped_address)
{
    TORCH_CHECK(cpu_tensor.device().is_cpu() && cpu_tensor.is_contiguous() && cpu_tensor.numel() > 0 &&
                (cpu_tensor.scalar_type() == at::kChar || cpu_tensor.scalar_type() == at::kFloat8_e4m3fn) &&
                mapped_address > 0,
                "HiSparse requires a registered contiguous host cache and its mapped device address");
    const c10::Device device(c10::DeviceType::PrivateUse1, c10_npu::current_device());
    // This view retains the CPU allocation only. The caller owns the Host registration.
    // Before unregistering, synchronize outstanding NPU work and retire all views
    // and captured graphs. No access or graph replay is valid after unregistering.
    auto keep_cpu_alive = [owner = cpu_tensor](void*) {};
    auto* mapped = reinterpret_cast<void*>(static_cast<uintptr_t>(mapped_address));
    return at_npu::native::from_blob(mapped, cpu_tensor.sizes(), cpu_tensor.strides(),
                                     0, keep_cpu_alive, cpu_tensor.options().device(device), device);
}

// user_device_id is the ordinal passed to torch.npu.set_device/aclrtSetDevice,
// not a vLLM local rank or an ASCEND_RT_VISIBLE_DEVICES entry.
int64_t get_physical_device_id(int64_t user_device_id)
{
    TORCH_CHECK(user_device_id >= 0 && user_device_id <= std::numeric_limits<int32_t>::max(),
                "Invalid NPU user device ID: ", user_device_id);
#ifdef CANN_DEVICE_ID_MAPPING
    int32_t physical_device_id = -1;
    auto ret = aclrtGetPhyDevIdByUserDevId(static_cast<int32_t>(user_device_id), &physical_device_id);
    TORCH_CHECK(ret == ACL_SUCCESS, "aclrtGetPhyDevIdByUserDevId failed for user device ",
                user_device_id, ", error code: ", ret);
    TORCH_CHECK(physical_device_id >= 0, "CANN returned an invalid physical device ID: ", physical_device_id);
    return physical_device_id;
#else
    TORCH_CHECK(false, "NPU physical device lookup requires a vllm-ascend extension built with CANN "
                       "aclrtGetPhyDevIdByUserDevId support. "
                       "Upgrade CANN and rebuild vllm-ascend.");
#endif
}

// Required by EXEC_NPU_CMD hash helpers in aclnn_torch_adapter/op_api_common.h
thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;

namespace {

constexpr int64_t DSA_SLOT_MAPPING_FLAT = 1;
constexpr int64_t DSA_SLOT_MAPPING_BLOCK_OFFSET = 2;

struct DevicePrintPayload {
    std::string message;
    at::Tensor host_tensor_snapshot;
};

std::mutex& get_device_print_mutex()
{
    static std::mutex device_print_mutex;
    return device_print_mutex;
}

std::mutex& get_pinned_host_mmap_mutex()
{
    static std::mutex mutex;
    return mutex;
}

std::unordered_map<void*, uint64_t>& get_pinned_host_mmaps()
{
    static std::unordered_map<void*, uint64_t> regions;
    return regions;
}

void device_print_callback(void* args)
{
    // device_print is a debug-only helper. We intentionally do not reclaim the
    // callback payload here because aclgraph replay may re-execute the same host
    // callback payload multiple times. Freeing it on first execution would make
    // later replays dereference a dangling pointer.
    auto* payload = static_cast<DevicePrintPayload*>(args);
    if (payload == nullptr) {
        return;
    }

    std::lock_guard<std::mutex> guard(get_device_print_mutex());
    if (!payload->message.empty()) {
        std::cout << payload->message;
    }

    if (payload->host_tensor_snapshot.defined()) {
        if (!payload->message.empty()) {
            std::cout << std::endl;
        }
        at::print(std::cout, payload->host_tensor_snapshot.contiguous(), 120);
    }

    std::cout << std::endl;
    std::cout.flush();
}

void enqueue_device_print(std::unique_ptr<DevicePrintPayload> payload,
                          aclrtStream stream)
{
    auto* raw_payload = payload.release();
    const aclError ret = aclrtLaunchHostFunc(stream, device_print_callback,
                                             raw_payload);
    if (ret != ACL_SUCCESS) {
        delete raw_payload;
    }
    TORCH_CHECK(ret == ACL_SUCCESS, "aclrtLaunchHostFunc failed, error code: ", ret);
}

}

void swap_blocks_batch(const torch::Tensor& src_ptrs,
                       const torch::Tensor& dst_ptrs,
                       const torch::Tensor& sizes,
                       int64_t direction,
                       bool prefer_small_async) {

    TORCH_CHECK(src_ptrs.device().is_cpu(), "src_ptrs must be on CPU");
    TORCH_CHECK(dst_ptrs.device().is_cpu(), "dst_ptrs must be on CPU");
    TORCH_CHECK(sizes.device().is_cpu(), "sizes must be on CPU");
    TORCH_CHECK(src_ptrs.dtype() == torch::kInt64, "src_ptrs must be int64");
    TORCH_CHECK(dst_ptrs.dtype() == torch::kInt64, "dst_ptrs must be int64");
    TORCH_CHECK(sizes.dtype() == torch::kInt64, "sizes must be int64");

    const int64_t n = src_ptrs.size(0);
    TORCH_CHECK(dst_ptrs.size(0) == n, "dst_ptrs length must match src_ptrs");
    TORCH_CHECK(sizes.size(0) == n, "sizes length must match src_ptrs");

    if (n == 0) return;

    const int64_t* src_data = src_ptrs.data_ptr<int64_t>();
    const int64_t* dst_data = dst_ptrs.data_ptr<int64_t>();
    const int64_t* size_data = sizes.data_ptr<int64_t>();

    aclrtMemcpyKind memcpy_kind;
    switch (direction) {
        case 0:
            memcpy_kind = ACL_MEMCPY_HOST_TO_DEVICE;
            break;
        case 1:
            memcpy_kind = ACL_MEMCPY_DEVICE_TO_HOST;
            break;
        case 2:
            memcpy_kind = ACL_MEMCPY_DEVICE_TO_DEVICE;
            break;
        default:
            TORCH_CHECK(false,
                        "swap_blocks_batch: invalid direction ", direction,
                        " (expected 0=H2D, 1=D2H, 2=D2D)");
    }

    constexpr int64_t kSmallAsyncCopyLimit = 16;
    if (prefer_small_async && n <= kSmallAsyncCopyLimit &&
        memcpy_kind != ACL_MEMCPY_DEVICE_TO_DEVICE) {
        // Copy scalar descriptors into PTA's queued command, before the
        // caller's completion event. Core retains payload owners until that
        // event completes; no tensor/Python owners move to the queue thread.
        struct Copy {
            void* dst;
            const void* src;
            size_t size;
        };
        std::vector<Copy> copies;
        copies.reserve(n);
        for (int64_t i = 0; i < n; ++i) {
            copies.push_back({reinterpret_cast<void*>(dst_data[i]),
                              reinterpret_cast<const void*>(src_data[i]),
                              static_cast<size_t>(size_data[i])});
        }
        const auto task_stream = c10_npu::getCurrentNPUStream();
        auto submit = [copies = std::move(copies), task_stream, memcpy_kind]() -> int {
            // Only the ordered PTA consumer may bypass Host queue draining.
            const aclrtStream stream = task_stream.stream(false);
            for (size_t i = 0; i < copies.size(); ++i) {
                const auto& copy = copies[i];
                const aclError ret = aclrtMemcpyAsync(
                    copy.dst, copy.size, copy.src, copy.size, memcpy_kind, stream);
                // Throw on a partial submission; never retry these copies.
                TORCH_CHECK(ret == ACL_SUCCESS,
                            "Queued async memcpy failed at index ", i,
                            " with error code ", ret);
            }
            return 0;
        };
        at_npu::native::OpCommand::RunOpApiV2("HiSparseSmallHostMirror", submit);
        return;
    }

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    // =========================================================================
    // path 1: aclrtMemcpyBatchAsync (CANN 8.5+)
    // =========================================================================
#if defined(CANN_MEMCPY_BATCH_ASYNC)
    // Full-layer mirrors and callers that did not opt in keep the batch API.
    if (memcpy_kind != ACL_MEMCPY_DEVICE_TO_DEVICE) {
        static_assert(sizeof(void*) == sizeof(int64_t),
                      "void* and int64_t must be the same size");
        static_assert(sizeof(size_t) == sizeof(int64_t),
                      "size_t and int64_t must be the same size");

        void** dst_arr = reinterpret_cast<void**>(
            const_cast<int64_t*>(dst_data));
        void** src_arr = reinterpret_cast<void**>(
            const_cast<int64_t*>(src_data));
        size_t* size_arr = reinterpret_cast<size_t*>(
            const_cast<int64_t*>(size_data));
        size_t* dest_maxs = size_arr;

        // aclrtMemcpyBatchAttr uses srcLoc/dstLoc (aclrtMemLocation)
        // to specify memory locations, not aclrtMemcpyKind.
        int32_t device_id = 0;
        const aclError get_device_result = aclrtGetDevice(&device_id);
        TORCH_CHECK(get_device_result == ACL_SUCCESS,
                    "aclrtGetDevice failed with error code ",
                    get_device_result);

        aclrtMemLocation host_loc = {};
        host_loc.type = ACL_MEM_LOCATION_TYPE_HOST;
        host_loc.id = 0;

        aclrtMemLocation device_loc = {};
        device_loc.type = ACL_MEM_LOCATION_TYPE_DEVICE;
        device_loc.id = device_id;

        aclrtMemcpyBatchAttr attr = {};
        if (memcpy_kind == ACL_MEMCPY_HOST_TO_DEVICE) {
            attr.srcLoc = host_loc;
            attr.dstLoc = device_loc;
        } else {  // ACL_MEMCPY_DEVICE_TO_HOST
            attr.srcLoc = device_loc;
            attr.dstLoc = host_loc;
        }

        size_t attrs_index = 0;
        size_t fail_index = 0;

        aclError result = aclrtMemcpyBatchAsync(
            dst_arr, dest_maxs, src_arr, size_arr,
            static_cast<size_t>(n),
            &attr, &attrs_index, 1,
            &fail_index, stream);

        TORCH_CHECK(result == ACL_SUCCESS,
                    "aclrtMemcpyBatchAsync failed at index ", fail_index,
                    " with error code ", result);
        return;
    }
#endif

    // =========================================================================
    // path 2: aclrtMemcpyAsync
    // =========================================================================
    for (int64_t i = 0; i < n; i++) {
        void* dst = reinterpret_cast<void*>(dst_data[i]);
        const void* src = reinterpret_cast<const void*>(src_data[i]);
        size_t copy_size = static_cast<size_t>(size_data[i]);

        aclError ret = aclrtMemcpyAsync(
            dst,
            copy_size,
            src,
            copy_size,
            memcpy_kind,
            stream);

        TORCH_CHECK(ret == ACL_SUCCESS,
                    "aclrtMemcpyAsync failed at index ", i,
                    " with error code ", ret,
                    ", src=", src_data[i],
                    ", dst=", dst_data[i],
                    ", size=", size_data[i]);
    }
}

bool supports_eccpu_offload()
{
#if defined(CANN_MEMCPY_BATCH_ASYNC) && defined(CANN_HOST_REGISTER_V2_PINNED)
    return true;
#else
    return false;
#endif
}

void register_pinned_host_mmap(const torch::Tensor& host_tensor)
{
    // mmap is pageable by default; request page locking explicitly.
    TORCH_CHECK(host_tensor.device().is_cpu(),
                "register_pinned_host_mmap expects a CPU tensor");
    TORCH_CHECK(host_tensor.is_contiguous(),
                "register_pinned_host_mmap expects a contiguous tensor");

    void* ptr = host_tensor.data_ptr();
    const uint64_t size = static_cast<uint64_t>(
        host_tensor.numel() * host_tensor.element_size());
    TORCH_CHECK(size > 0, "register_pinned_host_mmap expects a non-empty tensor");
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(ptr) % 4096 == 0,
                "register_pinned_host_mmap requires a 4 KiB-aligned mmap address, got ",
                reinterpret_cast<std::uintptr_t>(ptr));

#if defined(CANN_HOST_REGISTER_V2_PINNED)
    std::lock_guard<std::mutex> lock(get_pinned_host_mmap_mutex());
    auto& regions = get_pinned_host_mmaps();
    // Track the address and size to reject duplicate or mismatched operations.
    TORCH_CHECK(regions.find(ptr) == regions.end(),
                "Host mmap address is already registered as pinned memory: ",
                reinterpret_cast<std::uintptr_t>(ptr));

    const aclError ret = aclrtHostRegisterV2(ptr, size, ACL_HOST_REG_PINNED);
    TORCH_CHECK(ret == ACL_SUCCESS,
                "aclrtHostRegisterV2(ACL_HOST_REG_PINNED) failed with error code ",
                ret, ", address=", reinterpret_cast<std::uintptr_t>(ptr),
                ", size=", size);
    regions.emplace(ptr, size);
#else
    TORCH_CHECK(false,
                "Pinned shared mmap requires aclrtHostRegisterV2 with "
                "ACL_HOST_REG_PINNED in the CANN headers/runtime");
#endif
}

void unregister_pinned_host_mmap(const torch::Tensor& host_tensor)
{
    TORCH_CHECK(host_tensor.device().is_cpu(),
                "unregister_pinned_host_mmap expects a CPU tensor");
    TORCH_CHECK(host_tensor.is_contiguous(),
                "unregister_pinned_host_mmap expects a contiguous tensor");

#if defined(CANN_HOST_REGISTER_V2_PINNED)
    void* ptr = host_tensor.data_ptr();
    std::lock_guard<std::mutex> lock(get_pinned_host_mmap_mutex());
    auto& regions = get_pinned_host_mmaps();
    const auto it = regions.find(ptr);
    TORCH_CHECK(it != regions.end(),
                "Host mmap address is not registered as pinned memory: ",
                reinterpret_cast<std::uintptr_t>(ptr));
    const uint64_t size = static_cast<uint64_t>(
        host_tensor.numel() * host_tensor.element_size());
    TORCH_CHECK(it->second == size,
                "Pinned host mmap size changed before unregister: registered=",
                it->second, ", current=", size);

    const aclError ret = aclrtHostUnregister(ptr);
    TORCH_CHECK(ret == ACL_SUCCESS,
                "aclrtHostUnregister failed with error code ", ret,
                ", address=", reinterpret_cast<std::uintptr_t>(ptr));
    regions.erase(it);
#else
    TORCH_CHECK(false,
                "Pinned shared mmap unregister is unavailable because this "
                "extension was built without aclrtHostRegisterV2 support");
#endif
}

#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
// Direct kernel wrappers depend on vllm_ascend_kernels, which is skipped on
// 310P and A5 builds. The LoRA wrappers below are guarded separately because
// their kernels are built on 310P as well.
void swap_blocks_impl(torch::Tensor& src, torch::Tensor& dst,
                 const torch::Tensor& block_mapping, aclrtStream stream)
{
    torch::Device src_device = src.device();
    torch::Device dst_device = dst.device();
    aclrtMemcpyKind memcpy_type;

    if ((!src_device.is_cpu()) && (!dst_device.is_cpu())) {
        TORCH_CHECK(src_device.index() == dst_device.index(),
                    "src and dst must be on the same npu");
        memcpy_type = ACL_MEMCPY_DEVICE_TO_DEVICE;
    } else if ((!src_device.is_cpu()) && dst_device.is_cpu()) {
        memcpy_type = ACL_MEMCPY_DEVICE_TO_HOST;
    } else if (src_device.is_cpu() && (!dst_device.is_cpu())) {
        memcpy_type = ACL_MEMCPY_HOST_TO_DEVICE;
    } else {
        TORCH_CHECK(false, "Invalid device combination, src tensor device: ", src_device, ", dst tensor device: ", dst_device);
    }

    TORCH_CHECK(block_mapping.device().is_cpu(), "block_mapping must be on CPU");

    char* src_ptr = static_cast<char*>(src.data_ptr());
    char* dst_ptr = static_cast<char*>(dst.data_ptr());

    const int64_t block_size_in_bytes = src.element_size() * src.stride(0);

    const int64_t num_blocks = block_mapping.size(0);
    const int64_t max_src_block = src.size(0);
    const int64_t max_dst_block = dst.size(0);
    for (size_t i = 0; i < num_blocks; i++) {
        int64_t src_block_number = block_mapping[i][0].item<int64_t>();
        int64_t dst_block_number = block_mapping[i][1].item<int64_t>();
        TORCH_CHECK(src_block_number >= 0 && src_block_number <= max_src_block,
                    "src block index ", src_block_number, " out of range (max: ", max_src_block, ")");
        TORCH_CHECK(dst_block_number >= 0 && dst_block_number <= max_dst_block,
                    "dst block index ", dst_block_number, " out of range (max: ", max_dst_block, ")");

        int64_t src_offset = src_block_number * block_size_in_bytes;
        int64_t dst_offset = dst_block_number * block_size_in_bytes;

        aclrtMemcpyAsync(dst_ptr + dst_offset, block_size_in_bytes,
                         src_ptr + src_offset, block_size_in_bytes,
                         memcpy_type, stream);
    }
}

void swap_blocks(torch::Tensor &x, torch::Tensor &y, const torch::Tensor &z)
{

    const c10_npu::OptionalNPUGuard npuGuard(
        (!x.device().is_cpu()) ? x.device() : y.device()
    );
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    swap_blocks_impl(x, y, z, stream);
    return;
}

#endif

// LoRA kernels are also built on 310P, where the remaining direct kernels are
// not available.
#if defined(VLLM_ENABLE_ATB_AND_DIRECT_KERNELS) || defined(VLLM_ENABLE_LORA_DIRECT_KERNELS)
AscendType get_dtype_from_torch(at::ScalarType scalarType)
{
    if (scalarType == at::ScalarType::Float) {
        return AscendType::FP32;
    } else if (scalarType == at::ScalarType::BFloat16) {
        return AscendType::BF16;
    } else {
        return AscendType::FP16;
    }
}

void bgmv_shrink(at::Tensor &x, at::Tensor &weight, at::Tensor &indices, at::Tensor &y, double scale)
{
    at::ScalarType scalar_type = x.scalar_type();
    TORCH_CHECK(scalar_type == torch::kHalf || scalar_type == torch::kBFloat16, "only support half and bf16");
    TORCH_CHECK(x.dim() == 2, "x should be [batch_size, hidden_in]");
    TORCH_CHECK(weight.dim() == 3 || weight.dim() == 4,
                "weight should be [num_loras, hidden_out, hidden_in] or [num_loras, 1, hidden_out, hidden_in]");
    TORCH_CHECK(y.dim() == 2, "y should be [batch_size, hidden_out]");
    TORCH_CHECK(indices.dim() == 1, "indices should be [batch_size]");
    TORCH_CHECK(x.size(0) == y.size(0) && x.size(0) == indices.size(0),
                "the first dimension of x, y, indices should be same");
    TORCH_CHECK(x.size(1) > y.size(1), "hidden in should be greater than hidden out");
    void* x_ptr = x.data_ptr();
    void* weight_ptr = weight.data_ptr();
    void* indices_ptr = indices.data_ptr();
    int indices_size = indices.size(0);
    void* y_ptr = y.data_ptr();
    int batch_size = x.size(0);
    int input_hidden_token = x.size(1);
    uint32_t lora_rank = y.size(1);
    float scale_f = static_cast<float>(scale);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("bgmv_shrink");
    cmd.SetCustomHandler([scalar_type, stream, x_ptr, weight_ptr, indices_ptr, indices_size, y_ptr, batch_size, input_hidden_token,
                          lora_rank, scale_f]() -> int {
        auto dtype = get_dtype_from_torch(scalar_type);
        int device_id = 0;
        int64_t aiv_num = 0;
        TORCH_CHECK(aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num) == ACL_SUCCESS);
        int num_tokens_per_core = (batch_size + aiv_num - 1) / aiv_num;
        TORCH_CHECK("num_tokens_per_core != 0", "num_tokens_per_core should not be 0");
        bgmv_shrink_impl(dtype, stream, x_ptr, weight_ptr, indices_ptr, indices_size, y_ptr, batch_size, num_tokens_per_core,
                         input_hidden_token, lora_rank, scale_f);
        return 0;
    });
    cmd.Run();
    return;
}

void bgmv_expand(at::Tensor &x, at::Tensor &weight, at::Tensor &indices, at::Tensor &y,
                 int64_t slice_offset, int64_t slice_size)
{
    at::ScalarType scalar_type = y.scalar_type();
    TORCH_CHECK(scalar_type == torch::kHalf || scalar_type == torch::kBFloat16, "only support half and bf16");
    TORCH_CHECK(x.dim() == 2, "x should be [batch_size, hidden_in]");
    TORCH_CHECK(weight.dim() == 3 || weight.dim() == 4,
                "weight should be [num_loras, hidden_out, hidden_in] or [num_loras, 1, hidden_out, hidden_in]");
    TORCH_CHECK(y.dim() == 2, "y should be [batch_size, hidden_out]");
    TORCH_CHECK(indices.dim() == 1, "indices should be [batch_size]");
    TORCH_CHECK(x.size(0) == y.size(0) && x.size(0) == indices.size(0),
                "the first dimension of x, y, indices should be same");
    TORCH_CHECK(x.size(1) <= slice_size, "hidden in should be smaller than hidden out");
    TORCH_CHECK(slice_offset >= 0, "slice offset should be no smaller than 0");
    TORCH_CHECK((slice_size + slice_offset) <= y.size(1),
                "slice_size + slice_offset should be smaller than the second dimension of y")

    void* x_ptr = x.data_ptr();
    void* weight_ptr = weight.data_ptr();
    void* indices_ptr = indices.data_ptr();
    int indices_size = indices.size(0);
    void* y_ptr = y.data_ptr();
    int batch_size = x.size(0);
    int lora_rank = x.size(1);
    int output_full_dim = y.size(1);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("bgmv_expand");
    cmd.SetCustomHandler([scalar_type, stream, x_ptr, weight_ptr, indices_ptr, indices_size, y_ptr, batch_size, lora_rank,
                          slice_offset, slice_size, output_full_dim]() -> int {
        auto dtype = get_dtype_from_torch(scalar_type);
        int device_id = 0;
        int64_t aiv_num = 0;
        TORCH_CHECK(aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num) == ACL_SUCCESS);
        int num_tokens_per_core = (batch_size + aiv_num - 1) / aiv_num;
        TORCH_CHECK("num_tokens_per_core != 0", "num_tokens_per_core should not be 0");
        bgmv_expand_impl(dtype, stream, x_ptr, weight_ptr, indices_ptr, indices_size, y_ptr, y_ptr, batch_size,
                         num_tokens_per_core, lora_rank, slice_size, slice_offset, output_full_dim);
        return 0;
    });
    cmd.Run();
}

void sgmv_shrink(at::Tensor &x, at::Tensor &weight, at::Tensor &lora_indices, at::Tensor &seq_len,
                 at::Tensor &y, double scale)
{
    at::ScalarType scalar_type = x.scalar_type();
    TORCH_CHECK(scalar_type == torch::kHalf || scalar_type == torch::kBFloat16, "only support half and bf16");
    TORCH_CHECK(x.dim() == 2, "x should be [batch_size, hidden_in]");
    TORCH_CHECK(weight.dim() == 3 || weight.dim() == 4,
                "weight should be [num_loras, hidden_out, hidden_in] or [num_loras, 1, hidden_out, hidden_in]");
    TORCH_CHECK(y.dim() == 2, "y should be [batch_size, hidden_out]");
    TORCH_CHECK(x.size(1) > y.size(1), "hidden in should be greater than hidden out");
    void* x_ptr = x.data_ptr();
    void* weight_ptr = weight.data_ptr();
    void* lora_indices_ptr = lora_indices.data_ptr();
    void* seq_len_ptr = seq_len.data_ptr();
    int lora_indices_size = lora_indices.size(0);
    int seq_len_size = seq_len.size(0);
    void* y_ptr = y.data_ptr();
    int batch_size = x.size(0);
    int input_hidden_token = x.size(1);
    uint32_t lora_rank = y.size(1);
    float scale_f = static_cast<float>(scale);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("sgmv_shrink");
    cmd.SetCustomHandler([scalar_type, stream, x_ptr, weight_ptr, lora_indices_ptr, lora_indices_size,
                          seq_len_ptr, seq_len_size, y_ptr,
                          batch_size, input_hidden_token, lora_rank, scale_f]() -> int {
        auto dtype = get_dtype_from_torch(scalar_type);
        int device_id = 0;
        int64_t aiv_num = 0;
        TORCH_CHECK(aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num) == ACL_SUCCESS);
        int num_tokens_per_core = (batch_size + aiv_num - 1) / aiv_num;
        TORCH_CHECK("num_tokens_per_core != 0", "num_tokens_per_core should not be 0");
        sgmv_shrink_impl(dtype, stream, x_ptr, weight_ptr, lora_indices_ptr, lora_indices_size, seq_len_ptr, seq_len_size,
                         y_ptr, batch_size,
                         num_tokens_per_core, input_hidden_token, lora_rank, scale_f);
        return 0;
    });
    cmd.Run();
    return;
}

void sgmv_expand(at::Tensor &x, at::Tensor &weight, at::Tensor &lora_indices, at::Tensor &seq_len,
                 at::Tensor &y, int64_t slice_offset, int64_t slice_size)
{
    at::ScalarType scalar_type = y.scalar_type();
    TORCH_CHECK(scalar_type == torch::kHalf || scalar_type == torch::kBFloat16, "only support half and bf16");
    TORCH_CHECK(x.dim() == 2, "x should be [batch_size, hidden_in]");
    TORCH_CHECK(weight.dim() == 3 || weight.dim() == 4,
                "weight should be [num_loras, hidden_out, hidden_in] or [num_loras, 1, hidden_out, hidden_in]");
    TORCH_CHECK(y.dim() == 2, "y should be [batch_size, hidden_out]");
    TORCH_CHECK(x.size(1) <= slice_size, "hidden in should be smaller than hidden out");
    TORCH_CHECK(slice_offset >= 0, "slice offset should be no smaller than 0");
    TORCH_CHECK((slice_size + slice_offset) <= y.size(1),
                "slice_size + slice_offset should be smaller than the second dimension of y")

    void* x_ptr = x.data_ptr();
    void* weight_ptr = weight.data_ptr();
    void* lora_indices_ptr = lora_indices.data_ptr();
    void* seq_len_ptr = seq_len.data_ptr();
    int lora_indices_size = lora_indices.size(0);
    int seq_len_size = seq_len.size(0);
    void* y_ptr = y.data_ptr();
    int batch_size = x.size(0);
    int lora_rank = x.size(1);
    int output_full_dim = y.size(1);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("sgmv_expand");
    cmd.SetCustomHandler([scalar_type, stream, x_ptr, weight_ptr, lora_indices_ptr, lora_indices_size, seq_len_ptr, seq_len_size, y_ptr,
                          batch_size, lora_rank, slice_offset, slice_size, output_full_dim]() -> int {
        auto dtype = get_dtype_from_torch(scalar_type);
        int device_id = 0;
        int64_t aiv_num = 0;
        TORCH_CHECK(aclGetDeviceCapability(device_id, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &aiv_num) == ACL_SUCCESS);
        int num_tokens_per_core = (batch_size + aiv_num - 1) / aiv_num;
        TORCH_CHECK("num_tokens_per_core != 0", "num_tokens_per_core should not be 0");
        sgmv_expand_impl(dtype, stream, x_ptr, weight_ptr, lora_indices_ptr, lora_indices_size, seq_len_ptr, seq_len_size, y_ptr, y_ptr,
                         batch_size, num_tokens_per_core, lora_rank, slice_size, slice_offset, output_full_dim);
        return 0;
    });
    cmd.Run();
}
#endif

#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
namespace {

uint32_t auto_select_ds_sample_splits(uint32_t batch_size, uint32_t vocab_size, uint32_t top_k) {
    // Match the standalone kernel's split policy: avoid split/merge overhead
    // for larger batches and short vocabularies, and bound Stage-2 workspace.
    if (batch_size >= 24 || vocab_size < 98304) {
        return 1;
    }
    const uint32_t max_splits_by_cores = 40u / batch_size;
    const uint32_t min_chunk = std::max(2u * top_k, 8192u);
    const uint32_t max_splits_by_len = vocab_size / min_chunk;
    const uint32_t max_splits_by_ws = std::max(1u, 16384u / top_k);
    uint32_t splits = std::min(max_splits_by_cores, max_splits_by_len);
    splits = std::min(splits, max_splits_by_ws);
    return std::clamp(splits, 1u, 16u);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> ds_sample(
    const at::Tensor& logits,
    int64_t top_k,
    const at::Tensor& temperatures,
    const at::Tensor& top_p,
    const c10::optional<at::Tensor>& uniform,
    int64_t filtered_cap,
    int64_t splits_override,
    const c10::optional<at::Tensor>& seeds,
    const c10::optional<at::Tensor>& positions,
    const c10::optional<at::Tensor>& expanded_idx_mapping,
    int64_t rng_draw_index,
    int64_t rng_stream_id,
    bool is_drafting,
    bool index_params_by_mapping,
    const c10::optional<at::Tensor>& top_k_per_row,
    bool out_int64) {
    TORCH_CHECK(logits.device().type() == c10::DeviceType::PrivateUse1, "logits must be an NPU tensor");
    TORCH_CHECK(logits.dim() == 2 && logits.is_contiguous(), "logits must be contiguous 2D [B, V]");
    TORCH_CHECK(logits.scalar_type() == at::kFloat || logits.scalar_type() == at::kBFloat16,
                "logits must be float32 or bfloat16");
    TORCH_CHECK(logits.size(0) > 0 && logits.size(1) > 0, "logits must have non-empty batch and vocabulary dimensions");
    TORCH_CHECK(logits.size(0) <= std::numeric_limits<int32_t>::max() &&
                    logits.size(1) <= std::numeric_limits<int32_t>::max(),
                "logits dimensions exceed the DS-Sample kernel's supported range");
    TORCH_CHECK(top_k >= 1 && top_k <= 512 && top_k <= logits.size(1),
                "top_k must be in [1, min(512, vocab_size)]");
    TORCH_CHECK(filtered_cap >= 1 && filtered_cap <= 4096, "filtered_cap must be in [1, 4096]");
    TORCH_CHECK(splits_override >= 0 && splits_override <= 16, "splits must be 0 (auto) or in [1, 16]");
    TORCH_CHECK(rng_draw_index >= 0 && rng_draw_index <= std::numeric_limits<uint32_t>::max(),
                "rng_draw_index must fit uint32");
    TORCH_CHECK(rng_stream_id >= 0 && rng_stream_id <= std::numeric_limits<uint32_t>::max(),
                "rng_stream_id must fit uint32");

    c10_npu::NPUGuard device_guard(logits.device());
    const int64_t batch_size_i64 = logits.size(0);
    const int64_t vocab_size_i64 = logits.size(1);
    const auto same_device = [&logits](const at::Tensor& tensor, const char* name) {
        TORCH_CHECK(tensor.device() == logits.device(), name, " must be on the same NPU as logits");
        TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    };

    TORCH_CHECK(temperatures.dim() == 1, "temperatures must be 1D");
    TORCH_CHECK(temperatures.scalar_type() == at::kFloat, "temperatures must be float32");
    same_device(temperatures, "temperatures");
    TORCH_CHECK(top_p.dim() == 1, "top_p must be 1D");
    TORCH_CHECK(top_p.scalar_type() == at::kFloat, "top_p must be float32");
    same_device(top_p, "top_p");

    const bool has_seeds = seeds.has_value() && seeds->defined();
    const bool has_positions = positions.has_value() && positions->defined();
    const bool has_uniform = uniform.has_value() && uniform->defined();
    const bool has_mapping = expanded_idx_mapping.has_value() && expanded_idx_mapping->defined();
    const bool has_per_row_topk = top_k_per_row.has_value() && top_k_per_row->defined();
    TORCH_CHECK(has_seeds == has_positions, "seeds and positions must either both be provided or both be None");
    const bool use_internal_rng = has_seeds && has_positions;
    TORCH_CHECK(use_internal_rng || has_uniform, "provide either (seeds, positions) or uniform for stochastic rows");
    TORCH_CHECK(!index_params_by_mapping || has_mapping,
                "index_params_by_mapping=True requires expanded_idx_mapping");
    const auto batch_or_request_count_ok = [batch_size_i64, index_params_by_mapping](const at::Tensor& tensor) {
        // Request-indexed arrays can be shorter than the expanded token batch;
        // device kernels validate each mapped request index against explicit lengths.
        return index_params_by_mapping ? tensor.numel() >= 1 : tensor.numel() == batch_size_i64;
    };
    TORCH_CHECK(batch_or_request_count_ok(temperatures),
                "temperatures must have B entries (or a non-empty request-indexed array when "
                "index_params_by_mapping=True; every non-negative mapping entry must be in range)");
    TORCH_CHECK(batch_or_request_count_ok(top_p),
                "top_p must have B entries (or a non-empty request-indexed array when "
                "index_params_by_mapping=True; every non-negative mapping entry must be in range)");

    const int32_t* mapping_ptr = nullptr;
    if (has_mapping) {
        same_device(*expanded_idx_mapping, "expanded_idx_mapping");
        TORCH_CHECK(expanded_idx_mapping->scalar_type() == at::kInt &&
                        expanded_idx_mapping->dim() == 1 && expanded_idx_mapping->numel() == batch_size_i64,
                    "expanded_idx_mapping must be [B] int32");
        mapping_ptr = expanded_idx_mapping->data_ptr<int32_t>();
    }

    const int32_t* topk_ptr = nullptr;
    if (has_per_row_topk) {
        same_device(*top_k_per_row, "top_k_per_row");
        TORCH_CHECK(top_k_per_row->scalar_type() == at::kInt && top_k_per_row->dim() == 1 &&
                        batch_or_request_count_ok(*top_k_per_row),
                    "top_k_per_row must be int32 with B entries (or a non-empty request-indexed array when "
                    "index_params_by_mapping=True; every non-negative mapping entry must be in range)");
        topk_ptr = top_k_per_row->data_ptr<int32_t>();
    }

    const float* uniform_ptr = nullptr;
    const int64_t* seeds_ptr = nullptr;
    const int64_t* positions_ptr = nullptr;
    if (use_internal_rng) {
        same_device(*seeds, "seeds");
        TORCH_CHECK(seeds->scalar_type() == at::kLong && seeds->dim() == 1 &&
                        (has_mapping ? seeds->numel() >= 1 : seeds->numel() == batch_size_i64),
                    "seeds must be int64 with B entries (or a non-empty request-indexed array when "
                    "expanded_idx_mapping is provided; every non-negative mapping entry must be in range)");
        same_device(*positions, "positions");
        TORCH_CHECK(positions->scalar_type() == at::kLong && positions->dim() == 1 &&
                        positions->numel() == batch_size_i64,
                    "positions must be [B] int64");
        seeds_ptr = seeds->data_ptr<int64_t>();
        positions_ptr = positions->data_ptr<int64_t>();
    } else {
        same_device(*uniform, "uniform");
        TORCH_CHECK(uniform->scalar_type() == at::kFloat && uniform->dim() == 1 &&
                        uniform->numel() == batch_size_i64,
                    "uniform must be [B] float32");
        uniform_ptr = uniform->data_ptr<float>();
    }

    uint32_t batch_size = static_cast<uint32_t>(batch_size_i64);
    uint32_t vocab_size = static_cast<uint32_t>(vocab_size_i64);
    uint32_t kernel_top_k = static_cast<uint32_t>(top_k);
    uint32_t splits = splits_override == 0
                          ? auto_select_ds_sample_splits(batch_size, vocab_size, kernel_top_k)
                          : static_cast<uint32_t>(splits_override);
    if (splits > 1 && vocab_size / splits < kernel_top_k) {
        splits = 1;
    }

    auto out_token_ids = at::empty(
        {batch_size_i64}, logits.options().dtype(out_int64 ? at::kLong : at::kInt));
    auto out_probs = at::empty({batch_size_i64}, logits.options().dtype(at::kFloat));
    at::Tensor ws_values;
    at::Tensor ws_indices;
    if (splits > 1) {
        const int64_t workspace_elements = batch_size_i64 * static_cast<int64_t>(splits) * top_k;
        ws_values = at::empty({workspace_elements}, logits.options().dtype(at::kFloat));
        ws_indices = at::empty({workspace_elements}, logits.options().dtype(at::kInt));
    }

    const void* logits_ptr = logits.data_ptr();
    const float* temperatures_ptr = temperatures.data_ptr<float>();
    const float* top_p_ptr = top_p.data_ptr<float>();
    void* out_token_ids_ptr = out_token_ids.data_ptr();
    float* out_probs_ptr = out_probs.data_ptr<float>();
    float* ws_values_ptr = splits > 1 ? ws_values.data_ptr<float>() : nullptr;
    int32_t* ws_indices_ptr = splits > 1 ? ws_indices.data_ptr<int32_t>() : nullptr;
    const AscendType dtype = logits.scalar_type() == at::kBFloat16 ? AscendType::BF16 : AscendType::FP32;
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();

    const uint64_t seed_count = use_internal_rng ? static_cast<uint64_t>(seeds->numel()) : 0ULL;
    const uint64_t temperature_count = static_cast<uint64_t>(temperatures.numel());
    const uint64_t top_p_count = static_cast<uint64_t>(top_p.numel());
    const uint64_t top_k_count = has_per_row_topk ? static_cast<uint64_t>(top_k_per_row->numel()) : 0ULL;

    at_npu::native::OpCommand cmd;
    cmd.Name("ds_sample");
    cmd.SetCustomHandler([=]() -> int {
        ds_sample_impl(
            dtype, stream, logits_ptr, temperatures_ptr, top_p_ptr, uniform_ptr, seeds_ptr, positions_ptr,
            mapping_ptr, topk_ptr, out_token_ids_ptr, out_probs_ptr, ws_values_ptr, ws_indices_ptr,
            batch_size, vocab_size, kernel_top_k, splits, static_cast<uint32_t>(filtered_cap),
            seed_count, temperature_count, top_p_count, top_k_count,
            static_cast<uint32_t>(rng_draw_index), static_cast<uint32_t>(rng_stream_id), is_drafting,
            use_internal_rng, index_params_by_mapping, out_int64);
        return 0;
    });
    cmd.Run();
    return {out_token_ids, out_probs};
}
#endif

std::tuple<at::Tensor, at::Tensor> npu_gemma_rms_norm(
    const at::Tensor& x,
    const at::Tensor& gamma,
    double epsilon)
{
    int64_t dim_x = x.dim();
    int64_t dim_gamma = gamma.dim();
    int64_t diff = dim_x - dim_gamma;
    std::vector<int64_t> new_shape;
    at::Tensor rstd;
    if (diff > 0) {
        new_shape.reserve(dim_x);
        auto x_sizes = x.sizes();
        for (int64_t i = 0; i < diff; ++i) {
            new_shape.push_back(x_sizes[i]);
        }
        for (int64_t i = 0; i < dim_gamma; ++i) {
            new_shape.push_back(1);
        }
    } else {
        new_shape.assign(dim_x, 1);
    }
    rstd = at::empty(new_shape, x.options().dtype(at::kFloat));
    at::Tensor y = at::empty(x.sizes(), x.options());
    EXEC_NPU_CMD(aclnnGemmaRmsNorm, x, gamma, epsilon, y, rstd);
    return std::tuple<at::Tensor, at::Tensor>(y, rstd);
}

void transpose_kv_cache_by_block(
    const at::TensorList &kCache,
    const at::TensorList &vCache,
    const at::Tensor &blockIDs,
    int64_t blockSize,
    int64_t headNum,
    int64_t headDim,
    int64_t splitNum,
    int64_t layerNum)
{
    TORCH_CHECK(layerNum >= 0 && kCache.size() == layerNum && vCache.size() == layerNum,
                "K/V cache lists must match layerNum");
    TORCH_CHECK(blockSize > 0 && headNum > 0 && headDim > 0 && splitNum > 0 && headNum % splitNum == 0,
                "Invalid KV block dimensions or splitNum");
    TORCH_CHECK(blockIDs.dim() == 1 && blockIDs.scalar_type() == at::kLong && blockIDs.is_contiguous(),
                "blockIDs must be a contiguous 1D int64 tensor");
    if (layerNum == 0) {
        return;
    }

    // Only the block axis may have gaps. The kernel still transposes a dense
    // [blockSize, headNum, headDim] payload inside each selected block.
    auto checkCache = [&](const at::Tensor &cache) {
        TORCH_CHECK(cache.dim() == 4 && cache.size(1) == blockSize &&
                    cache.size(2) == headNum && cache.size(3) == headDim,
                    "KV caches must have shape [blocks, blockSize, headNum, headDim]");
        TORCH_CHECK(cache.device() == blockIDs.device() && cache.scalar_type() == kCache[0].scalar_type(),
                    "KV caches must have the same dtype and be on the blockIDs device");
        int64_t denseStride = 1;
        for (int64_t dim = 3; dim > 0; --dim) {
            TORCH_CHECK(cache.size(dim) == 1 || cache.stride(dim) == denseStride,
                        "KV caches must be contiguous within each block");
            denseStride *= cache.size(dim);
        }
        TORCH_CHECK(cache.size(0) <= 1 || cache.stride(0) >= denseStride,
                    "KV cache blocks must not overlap");
        TORCH_CHECK(cache.size(0) > 0 || blockIDs.numel() == 0,
                    "Nonempty blockIDs require nonempty KV caches");
    };
    for (int64_t layer = 0; layer < layerNum; ++layer) {
        checkCache(kCache[layer]);
        checkCache(vCache[layer]);
        TORCH_CHECK(kCache[layer].size(0) == vCache[layer].size(0),
                    "K/V caches must have the same number of blocks");
    }
    if (blockIDs.numel() == 0) {
        return;
    }

    // ACLNN tiling does not reliably expose dynamic-input strides. Pass the
    // physical strides explicitly, without copying or replacing the caches.
    // Consecutive layers with the same K/V strides retain one fused launch.
    auto getBlockStride = [&](const at::Tensor &cache) -> int64_t {
        // A singleton block axis never advances, so its stride is arbitrary.
        // Normalize it for both layer grouping and the tiling overlap check.
        return cache.size(0) > 1 ? cache.stride(0) : blockSize * headNum * headDim;
    };
    for (int64_t begin = 0; begin < layerNum;) {
        int64_t kBlockStride = getBlockStride(kCache[begin]);
        int64_t vBlockStride = getBlockStride(vCache[begin]);
        int64_t end = begin + 1;
        while (end < layerNum && getBlockStride(kCache[end]) == kBlockStride &&
               getBlockStride(vCache[end]) == vBlockStride) {
            ++end;
        }
        int64_t groupLayers = end - begin;
        auto kGroup = kCache.slice(begin, groupLayers);
        auto vGroup = vCache.slice(begin, groupLayers);
        EXEC_NPU_CMD(aclnnTransposeKvCacheByBlock, kGroup, vGroup, blockIDs,
                     blockSize, headNum, headDim, splitNum, groupLayers, kBlockStride, vBlockStride);
        begin = end;
    }
}

void npu_scatter_pa_kv_cache(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& slot_mapping,
    c10::string_view cache_mode,
    c10::string_view scatter_mode)
{
    std::string cache_mode_str(cache_mode);
    std::string scatter_mode_str(scatter_mode);
    char* cache_mode_ptr = const_cast<char*>(cache_mode_str.c_str());
    char* scatter_mode_ptr = const_cast<char*>(scatter_mode_str.c_str());

    c10::optional<at::Tensor> optional_tensor = c10::nullopt;
    c10::optional<at::IntArrayRef> optional_int_array = c10::nullopt;

    // aclnnScatterPaKvCache uses a different argument order from the public
    // torch_npu wrapper. Call it directly so scatter_mode (for example,
    // NHSD) is forwarded instead of being fixed to None by op-plugin.
    EXEC_NPU_CMD(aclnnScatterPaKvCache,
                 key,
                 key_cache,
                 slot_mapping,
                 value,
                 value_cache,
                 optional_tensor,
                 optional_tensor,
                 optional_tensor,
                 cache_mode_ptr,
                 scatter_mode_ptr,
                 optional_int_array,
                 optional_int_array);
}

void device_print(c10::string_view msg)
{
    auto payload = std::make_unique<DevicePrintPayload>();
    payload->message = std::string(msg);
    enqueue_device_print(std::move(payload), c10_npu::getCurrentNPUStream().stream());
}

void device_print(const at::Tensor& tensor)
{
    TORCH_CHECK(tensor.defined(), "tensor must be defined");
    TORCH_CHECK(
        tensor.device().is_cpu() ||
            tensor.device().type() == c10::DeviceType::PrivateUse1,
        "device_print only supports CPU and NPU tensors, but got device ",
        tensor.device());

    auto payload = std::make_unique<DevicePrintPayload>();
    if (tensor.device().is_cpu()) {
        payload->host_tensor_snapshot = tensor.contiguous().clone();
        enqueue_device_print(std::move(payload),
                             c10_npu::getCurrentNPUStream().stream());
        return;
    }

    const c10_npu::OptionalNPUGuard npu_guard(tensor.device());
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    at::Tensor contiguous_tensor = tensor.contiguous();
    payload->host_tensor_snapshot = at::empty_like(
        contiguous_tensor,
        contiguous_tensor.options().device(at::kCPU).pinned_memory(true));

    const size_t num_bytes = contiguous_tensor.numel() *
                             contiguous_tensor.element_size();
    const aclError memcpy_ret = aclrtMemcpyAsync(
        payload->host_tensor_snapshot.data_ptr(), num_bytes,
        contiguous_tensor.data_ptr(), num_bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
    TORCH_CHECK(memcpy_ret == ACL_SUCCESS,
                "aclrtMemcpyAsync failed, error code: ", memcpy_ret);

    // The D2H copy and host callback are queued on the same stream so the
    // callback prints only after the host snapshot is ready.
    enqueue_device_print(std::move(payload), stream);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> moe_gating_top_k_hash(
    const at::Tensor& x,
    int64_t k,
    const c10::optional<at::Tensor>& bias_opt,
    const c10::optional<at::Tensor>& input_ids_opt,
    const c10::optional<at::Tensor>& tid2eid_opt,
    int64_t k_group,
    int64_t group_count,
    double routed_scaling_factor,
    double eps,
    int64_t group_select_mode,
    int64_t renorm,
    int64_t norm_type,
    bool out_flag,
    const c10::optional<at::Tensor>& bias_vl_opt,
    int64_t image_sentinel_lo,
    int64_t image_sentinel_count,
    const c10::optional<at::Tensor>& expert_replica_routing_table_opt)
{

    TORCH_CHECK(x.dim() == 2, "x must be 2D, but got dim=", x.dim());
    TORCH_CHECK(
        x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16,
        "x dtype must be float16/float32/bfloat16, but got ", x.scalar_type());

    TORCH_CHECK(k > 0, "k must be > 0, but got k=", k);
    TORCH_CHECK(k_group >= 1, "k_group must be >= 1, but got k_group=", k_group);
    TORCH_CHECK(group_count >= 1, "group_count must be >= 1, but got group_count=", group_count);

    TORCH_CHECK(group_select_mode == 0 || group_select_mode == 1,
                "group_select_mode must be 0 or 1, but got ", group_select_mode);
    TORCH_CHECK(renorm == 0 || (renorm == 1 && (norm_type == 0 || norm_type == 1)),
                "renorm must be 0, or 1 for softmax/sigmoid, but got ", renorm);
    TORCH_CHECK(norm_type == 0 || norm_type == 1 || norm_type ==2,
                "norm_type must be 0 (softmax) or 1 (sigmoid) or 2 (softplus), but got ", norm_type);

    const bool has_routing_table = expert_replica_routing_table_opt.has_value() &&
                                   expert_replica_routing_table_opt->defined();
    if ((norm_type == 0 || norm_type == 1) && (renorm == 1 || has_routing_table)) {
        TORCH_CHECK((!input_ids_opt.has_value() || !input_ids_opt->defined()) &&
                        (!tid2eid_opt.has_value() || !tid2eid_opt->defined()) &&
                        (!bias_vl_opt.has_value() || !bias_vl_opt->defined()),
                    "Softmax/sigmoid renorm=1 or fused mapping does not support hash/vision inputs");
    }

    if (has_routing_table) {
        const auto& table = *expert_replica_routing_table_opt;
        TORCH_CHECK(norm_type != 2 || group_count == 1,
                    "Fused EPLB mapping requires ungrouped sqrtsoftplus routing");
        TORCH_CHECK(table.dim() == 2 && table.size(0) > 0 && table.size(1) == x.size(1),
                    "EPLB table must have shape [period, logical_experts]");
        TORCH_CHECK(table.scalar_type() == at::kInt && table.is_contiguous(),
                    "EPLB table must be contiguous int32");
        TORCH_CHECK(table.device() == x.device(), "EPLB table must be on the logits device");
    }

    TORCH_CHECK(eps > 0.0, "eps must be > 0, but got ", eps);
    TORCH_CHECK(routed_scaling_factor > 0.0,
                "routed_scaling_factor must be > 0, but got ", routed_scaling_factor);

    const auto sizes = x.sizes();
    const int64_t rows = sizes[0];
    const int64_t expert_num = sizes[1];

    TORCH_CHECK(expert_num > 0, "expert_num must be > 0");
    TORCH_CHECK(expert_num <= 2048,
                "expert_num (E) must be <= 2048, but got ", expert_num);

    if (bias_opt.has_value() && bias_opt->defined()) {
        const auto& bias = *bias_opt;
        TORCH_CHECK(bias.dim() == 1, "bias must be 1D, but got dim=", bias.dim());
        TORCH_CHECK(bias.size(0) == expert_num,
                    "bias.size(0) must equal expert_num. bias.size(0)=",
                    bias.size(0), ", expert_num=", expert_num);
        TORCH_CHECK(bias.scalar_type() == x.scalar_type(),
                    "bias dtype must equal x dtype. x=", x.scalar_type(),
                    ", bias=", bias.scalar_type());
    }

    if (input_ids_opt.has_value() && input_ids_opt->defined()) {
        const auto& input_ids = *input_ids_opt;
        TORCH_CHECK(input_ids.scalar_type() == at::kInt || input_ids.scalar_type() == at::kLong,
                    "input_ids dtype must be int32 or int64, but got ", input_ids.scalar_type());
        TORCH_CHECK(input_ids.numel() == rows,
                    "input_ids.numel() must equal x.size(0). input_ids.numel()=",
                    input_ids.numel(), ", rows=", rows);
    }

    if (tid2eid_opt.has_value() && tid2eid_opt->defined()) {
        const auto& tid2eid = *tid2eid_opt;
        TORCH_CHECK(tid2eid.scalar_type() == at::kInt || tid2eid.scalar_type() == at::kLong,
                    "tid2eid dtype must be int32 or int64, but got ", tid2eid.scalar_type());
        TORCH_CHECK(tid2eid.dim() >= 1, "tid2eid must have dim>=1, but got dim=", tid2eid.dim());
    }

    if (bias_vl_opt.has_value() && bias_vl_opt->defined()) {
        const auto& bias_vl = *bias_vl_opt;
        TORCH_CHECK(input_ids_opt.has_value() && input_ids_opt->defined(),
                    "input_ids is required when bias_vl is present");
        TORCH_CHECK(bias_vl.dim() == 1, "bias_vl must be 1D, but got dim=", bias_vl.dim());
        TORCH_CHECK(bias_vl.size(0) == expert_num,
                    "bias_vl.size(0) must equal expert_num. bias_vl.size(0)=",
                    bias_vl.size(0), ", expert_num=", expert_num);
        TORCH_CHECK(bias_vl.scalar_type() == x.scalar_type(),
                    "bias_vl dtype must equal x dtype. x=", x.scalar_type(),
                    ", bias_vl=", bias_vl.scalar_type());
        TORCH_CHECK(image_sentinel_count > 0,
                    "image_sentinel_count must be > 0, but got ", image_sentinel_count);
    }

    const at::Tensor& bias = c10::value_or_else(bias_opt, [] { return at::Tensor(); });
    const at::Tensor& input_ids = c10::value_or_else(input_ids_opt, [] { return at::Tensor(); });
    const at::Tensor& tid2eid = c10::value_or_else(tid2eid_opt, [] { return at::Tensor(); });
    const at::Tensor& bias_vl = c10::value_or_else(bias_vl_opt, [] { return at::Tensor(); });

    at::Tensor y = at::empty({rows, k}, x.options());
    at::Tensor expert_idx = at::empty({rows, k}, x.options().dtype(at::kInt));
    at::Tensor out = at::empty({rows, expert_num}, x.options().dtype(at::kFloat));

    const at::Tensor& routing_table = c10::value_or_else(
        expert_replica_routing_table_opt, [] { return at::Tensor(); });

    EXEC_NPU_CMD(aclnnMoeGatingTopKHash,
                 x,
                 bias,
                 input_ids,
                 tid2eid,
                 bias_vl,
                 routing_table,
                 k,
                 k_group,
                 group_count,
                 group_select_mode,
                 renorm,
                 norm_type,
                 out_flag,
                 routed_scaling_factor,
                 eps,
                 image_sentinel_lo,
                 image_sentinel_count,
                 y,
                 expert_idx,
                 out);

    return {y, expert_idx, out};
}

std::vector<bool> is_contiguous_axes(const at::Tensor &tensor)
{
    auto sizes = tensor.sizes();
    auto strides = tensor.strides();
    int64_t ndim = sizes.size();

    if (ndim == 0) {
        return {};
    }
    std::vector<bool> result(ndim, false);

    std::vector<int64_t> contiguous_stride(ndim, 1);
    for (int64_t i = ndim - 2; i >= 0; i--) {
        contiguous_stride[i] = contiguous_stride[i + 1] * sizes[i + 1];
    }

    for (int64_t i = 0; i < ndim; i++) {
        result[i] = (strides[i] == contiguous_stride[i]);
    }
    return result;
}

std::tuple<at::Tensor> construct_compressor_output_tensor(const at::Tensor &x, const at::Tensor &norm_weight,
                                                          const at::Tensor &rope_sin, int64_t cmp_ratio, int64_t coff)
{
    constexpr int DIM_3 = 3;
    auto x_dim = x.dim();
    at::SmallVector<int64_t, 8> cmp_kv_size;
    at::Tensor cmp_kv;
    auto cmp_s = 0;
    if (x_dim == DIM_3) {
        cmp_s = (x.size(1) + cmp_ratio - 1) / cmp_ratio;
        cmp_kv_size = {x.size(0), cmp_s, norm_weight.size(0)};
    } else {
        cmp_s = rope_sin.size(0);
        cmp_kv_size = {cmp_s, norm_weight.size(0)};
    }

    cmp_kv = at::empty(cmp_kv_size, x.options().dtype(x.dtype()));

    return std::tuple<at::Tensor>(cmp_kv);
}

std::tuple<at::Tensor> compressor(const at::Tensor &x, const at::Tensor &wkv, const at::Tensor &wgate,
                                  at::Tensor &state_cache, const at::Tensor &ape, const at::Tensor &norm_weight,
                                  const at::Tensor &rope_sin, const at::Tensor &rope_cos,
                                  const c10::optional<at::Tensor> &state_block_table,
                                  const c10::optional<at::Tensor> &cu_seqlens, const c10::optional<at::Tensor> &seqused,
                                  const c10::optional<at::Tensor> &start_pos, int64_t rope_head_dim, int64_t cmp_ratio,
                                  int64_t coff, double norm_eps, int64_t rotary_mode, int64_t cache_mode)
{
    constexpr int CONTINUOUS = 1;
    constexpr int32_t DIM_1 = 1;
    constexpr int32_t DIM_2 = 2;
    constexpr int32_t DIM_3 = 3;
    constexpr int32_t VALUE_0 = 0;
    auto x_dim = x.dim();
    TORCH_CHECK(x_dim == DIM_2 || x_dim == DIM_3, "x dim num[", x_dim, "] should be 2 or 3");

    TORCH_CHECK(norm_weight.defined(), "Check norm_weight != nullptr failed");
    auto norm_weight_dim = norm_weight.dim();
    TORCH_CHECK(norm_weight_dim == DIM_1, "norm_weight dim num[", norm_weight_dim, "] should be 1");

    TORCH_CHECK(rope_sin.defined(), "Check rope_sin != nullptr failed");
    auto rope_sin_dim = rope_sin.dim();
    TORCH_CHECK(rope_sin_dim == x_dim, "rope_sin dim num[", rope_sin_dim, "] should be equal to x dim num[", x_dim,
                "]");

    TORCH_CHECK(cmp_ratio > VALUE_0, "cmp_ratio should be greater than 0");

    std::tuple<at::Tensor> output = construct_compressor_output_tensor(x, norm_weight, rope_sin, cmp_ratio, coff);
    at::Tensor cmp_kv = std::get<0>(output);

    auto state_cache_dim = state_cache.dim();
    TORCH_CHECK(state_cache_dim == DIM_3, "state_cache dim num[", state_cache_dim, "] should be 3");
    auto contiguous_axes_result = is_contiguous_axes(state_cache);
    // if (cache_mode == CONTINUOUS) {
    //     TORCH_CHECK(contiguous_axes_result[0] && contiguous_axes_result[1] && contiguous_axes_result[2],
    //                 "when cache_mode == ", cache_mode, ", state_cache must be contiguous on all axes");
    // }
    int64_t state_cache_stride_dim0 = state_cache.stride(0);

    EXEC_NPU_CMD(aclnnCompressor, x, wkv, wgate, state_cache, ape, norm_weight, rope_sin, rope_cos,
                    state_block_table, cu_seqlens, seqused, start_pos, rope_head_dim, cmp_ratio, coff, norm_eps,
                    rotary_mode, cache_mode, state_cache_stride_dim0, cmp_kv);

    return std::tuple<at::Tensor>(cmp_kv);
}

void check_compressor_metadata_common(
    const at::Tensor &rope_cos, const at::Tensor &rope_sin, const at::Tensor &cu_seqlens,
    const at::Tensor &start_pos, const at::Tensor &kv_block_table, int64_t kv_block_size,
    int64_t slot_mapping_format, int64_t compress_ratio, int64_t num_reqs_actual)
{
    constexpr int64_t DIM_2 = 2;
    constexpr int64_t VALUE_0 = 0;

    TORCH_CHECK(rope_cos.defined() && rope_sin.defined(), "rope_cos and rope_sin should be defined");
    TORCH_CHECK(rope_cos.dim() == DIM_2 && rope_sin.dim() == DIM_2,
                "rope_cos and rope_sin should be 2D tensors");
    TORCH_CHECK(rope_cos.scalar_type() == rope_sin.scalar_type(),
                "rope_cos and rope_sin should have same dtype");
    TORCH_CHECK(rope_cos.size(0) == rope_sin.size(0) && rope_cos.size(1) == rope_sin.size(1),
                "rope_cos and rope_sin should have same shape");
    TORCH_CHECK(rope_cos.size(0) > VALUE_0 && rope_cos.size(1) > VALUE_0,
                "rope_cos shape should be non-empty");
    TORCH_CHECK(cu_seqlens.defined() && cu_seqlens.dim() == 1, "cu_seqlens should be a 1D tensor");
    TORCH_CHECK(start_pos.defined() && start_pos.dim() == 1, "start_pos should be a 1D tensor");
    TORCH_CHECK(kv_block_table.defined() && kv_block_table.dim() == DIM_2, "kv_block_table should be a 2D tensor");
    TORCH_CHECK(kv_block_size > VALUE_0, "kv_block_size should be greater than 0");
    TORCH_CHECK(compress_ratio > VALUE_0, "compress_ratio should be greater than 0");
    TORCH_CHECK(slot_mapping_format == DSA_SLOT_MAPPING_BLOCK_OFFSET || slot_mapping_format == DSA_SLOT_MAPPING_FLAT,
                "slot_mapping_format should be 1(flat) or 2(block_offset), but got ", slot_mapping_format);
    TORCH_CHECK(num_reqs_actual > VALUE_0, "num_reqs_actual should be greater than 0");
    TORCH_CHECK(cu_seqlens.size(0) > num_reqs_actual,
                "cu_seqlens dim0 should be greater than num_reqs_actual");
    TORCH_CHECK(start_pos.size(0) >= num_reqs_actual,
                "start_pos dim0 should be greater than or equal to num_reqs_actual");
    TORCH_CHECK(kv_block_table.size(0) >= num_reqs_actual,
                "kv_block_table dim0 should be greater than or equal to num_reqs_actual");
}

void check_compressor_metadata_outputs(
    const at::Tensor &rope_cos, const at::Tensor &compress_cos, const at::Tensor &compress_sin,
    const at::Tensor &slot_mapping, int64_t slot_mapping_format)
{
    constexpr int64_t DIM_2 = 2;
    constexpr int64_t VALUE_0 = 0;

    TORCH_CHECK(compress_cos.defined() && compress_sin.defined() && slot_mapping.defined(),
                "compress_cos, compress_sin, and slot_mapping should be defined");
    TORCH_CHECK(compress_cos.dim() >= DIM_2, "compress_cos dim num should be at least 2");
    TORCH_CHECK(compress_sin.dim() == compress_cos.dim(), "compress_cos and compress_sin should have same dim num");
    TORCH_CHECK(compress_cos.size(0) > VALUE_0, "compress_cos dim0 should be greater than 0");
    TORCH_CHECK(compress_cos.size(compress_cos.dim() - 1) == rope_cos.size(1),
                "compress_cos last dim should match rope dim");
    for (int64_t dim_idx = 0; dim_idx < compress_cos.dim(); ++dim_idx) {
        TORCH_CHECK(compress_sin.size(dim_idx) == compress_cos.size(dim_idx),
                    "compress_cos and compress_sin should have same shape");
    }
    TORCH_CHECK(compress_cos.scalar_type() == rope_cos.scalar_type() &&
                    compress_sin.scalar_type() == rope_cos.scalar_type(),
                "compress outputs should have same dtype as rope_cos");
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt, "slot_mapping dtype should be int32");
    if (slot_mapping_format == DSA_SLOT_MAPPING_BLOCK_OFFSET) {
        TORCH_CHECK(slot_mapping.dim() == DIM_2 && slot_mapping.size(0) == compress_cos.size(0) &&
                        slot_mapping.size(1) == DIM_2,
                    "block_offset slot_mapping should have shape [num_rows, 2]");
    } else {
        TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.size(0) == compress_cos.size(0),
                    "flat slot_mapping should have shape [num_rows]");
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> compressor_metadata(
    const at::Tensor &rope_cos, const at::Tensor &rope_sin, const at::Tensor &cu_seqlens,
    const at::Tensor &start_pos, const at::Tensor &kv_block_table, int64_t kv_block_size,
    int64_t slot_mapping_format, int64_t compress_ratio, int64_t num_compressed_tokens, int64_t num_reqs_actual)
{
    constexpr int64_t VALUE_0 = 0;

    check_compressor_metadata_common(
        rope_cos, rope_sin, cu_seqlens, start_pos, kv_block_table, kv_block_size, slot_mapping_format, compress_ratio,
        num_reqs_actual);
    TORCH_CHECK(num_compressed_tokens > VALUE_0, "num_compressed_tokens should be greater than 0");

    at::SmallVector<int64_t, 4> rope_output_size = {num_compressed_tokens, 1, 1, rope_cos.size(1)};
    at::Tensor compress_cos = at::empty(rope_output_size, rope_cos.options());
    at::Tensor compress_sin = at::empty(rope_output_size, rope_sin.options());

    at::SmallVector<int64_t, 2> slot_mapping_size;
    if (slot_mapping_format == DSA_SLOT_MAPPING_BLOCK_OFFSET) {
        slot_mapping_size = {num_compressed_tokens, 2};
    } else {
        slot_mapping_size = {num_compressed_tokens};
    }
    at::Tensor slot_mapping = at::empty(slot_mapping_size, kv_block_table.options().dtype(at::kInt));

    EXEC_NPU_CMD(aclnnCompressorMetadata, rope_cos, rope_sin, cu_seqlens, start_pos, kv_block_table,
                 kv_block_size, slot_mapping_format, compress_ratio, num_reqs_actual, compress_cos, compress_sin,
                 slot_mapping);
    return std::make_tuple(compress_cos, compress_sin, slot_mapping);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> compressor_metadata_out(
    const at::Tensor &rope_cos, const at::Tensor &rope_sin, const at::Tensor &cu_seqlens,
    const at::Tensor &start_pos, const at::Tensor &kv_block_table, int64_t kv_block_size,
    int64_t slot_mapping_format, int64_t compress_ratio, int64_t num_reqs_actual, at::Tensor &compress_cos,
    at::Tensor &compress_sin, at::Tensor &slot_mapping)
{
    check_compressor_metadata_common(
        rope_cos, rope_sin, cu_seqlens, start_pos, kv_block_table, kv_block_size, slot_mapping_format, compress_ratio,
        num_reqs_actual);
    check_compressor_metadata_outputs(rope_cos, compress_cos, compress_sin, slot_mapping, slot_mapping_format);

    EXEC_NPU_CMD(aclnnCompressorMetadata, rope_cos, rope_sin, cu_seqlens, start_pos, kv_block_table,
                 kv_block_size, slot_mapping_format, compress_ratio, num_reqs_actual, compress_cos, compress_sin,
                 slot_mapping);
    return std::make_tuple(compress_cos, compress_sin, slot_mapping);
}

std::tuple<at::Tensor, at::Tensor> construct_quant_lightning_indexer_v2_output_tensor(const at::Tensor& query, const at::Tensor& key,
                                                           int64_t sparse_count, std::string query_layout_str,
                                                           std::string key_layout_str, int64_t return_value)
{
    constexpr int64_t SIZE = 8;
    constexpr int64_t DIM_0 = 0;
    constexpr int64_t DIM_1 = 1;
    constexpr int64_t DIM_2 = 2;
    at::SmallVector<int64_t, SIZE> output_size;
    for (size_t i = 0; i < query.sizes().size(); i++) {
        TORCH_CHECK(query.size(i) > 0, "All values within query's shape should be greater "
            "than 0, but shape[", i, "] is ", query.size(i));
    }
    for (size_t i = 0; i < key.sizes().size(); i++) {
        TORCH_CHECK(key.size(i) > 0, "All values within key's shape should be greater "
            "than 0, but shape[", i, "] is ", key.size(i));
    }
    TORCH_CHECK(sparse_count > 0, "sparse count should be greater than 0, but now is ", sparse_count);
    int64_t keyHeadNum = (key_layout_str == "TND") ? key.size(DIM_1) : key.size(DIM_2);
    if (query_layout_str == "BSND") {
        output_size = {query.size(DIM_0), query.size(DIM_1), keyHeadNum, sparse_count};
    } else {
        output_size = {query.size(DIM_0), keyHeadNum, sparse_count};
    }
    at::Tensor sparse_indices_out = at::empty(output_size, query.options().dtype(at::kInt));
    at::Tensor sparse_values_out;
    if (return_value) {
        sparse_values_out = at::empty(output_size, query.options().dtype(at::kBFloat16));
    } else {
        sparse_values_out = at::empty({0}, query.options().dtype(at::kBFloat16));
    }

    return std::tuple<at::Tensor, at::Tensor>(sparse_indices_out, sparse_values_out);
}

std::tuple<at::Tensor, at::Tensor> npu_quant_lightning_indexer_v2_npu(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &weights,
    const at::Tensor &query_dequant_scale, const at::Tensor &key_dequant_scale,
    int64_t topk, int64_t quant_mode,
    const c10::optional<at::Tensor> &cu_seqlens_q,
    const c10::optional<at::Tensor> &cu_seqlens_k,
    const c10::optional<at::Tensor> &seqused_q,
    const c10::optional<at::Tensor> &seqused_k,
    const c10::optional<at::Tensor> &cmp_residual_k,
    const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &output_idx_offset,
    const c10::optional<at::Tensor> &metadata,
    int64_t max_seqlen_q, c10::string_view layout_q, c10::string_view layout_k,
    int64_t mask_mode, int64_t cmp_ratio, int64_t return_value)
{
    TORCH_CHECK(query.numel() > 0, "Tensor query is empty.");
    TORCH_CHECK(key.numel() > 0, "Tensor key is empty.");
    std::string query_layout_str = std::string(layout_q);
    std::string key_layout_str = std::string(layout_k);

    std::tuple<at::Tensor, at::Tensor> quant_lightning_indexer_output = construct_quant_lightning_indexer_v2_output_tensor(
            query, key, topk, query_layout_str, key_layout_str, return_value);
    at::Tensor sparse_indices_out = std::get<0>(quant_lightning_indexer_output);
    at::Tensor sparse_values_out = std::get<1>(quant_lightning_indexer_output);
    char *query_layout_ptr = const_cast<char *>(query_layout_str.c_str());
    char *key_layout_ptr = const_cast<char *>(key_layout_str.c_str());

    if (key_layout_str == "PA_BSND" || key_layout_str == "PA_BBND") {
        auto contiguous_axes_result_key = is_contiguous_axes(key);
        TORCH_CHECK(contiguous_axes_result_key[1] && contiguous_axes_result_key[2],
                    "key must be contiguous on all axes except axis 0");
        auto contiguous_axes_result_key_scale = is_contiguous_axes(key_dequant_scale);
        TORCH_CHECK(contiguous_axes_result_key_scale[1] && contiguous_axes_result_key_scale[2],
                    "key_dequant_scale must be contiguous on all axes except axis 0");
    }

    EXEC_NPU_CMD(aclnnQuantLightningIndexerV2, query, key, weights, query_dequant_scale, key_dequant_scale,
        cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset, metadata,
        topk, quant_mode, max_seqlen_q, query_layout_ptr, key_layout_ptr, mask_mode, cmp_ratio, return_value,
        sparse_indices_out, sparse_values_out);

    return std::tuple<at::Tensor, at::Tensor>(sparse_indices_out, sparse_values_out);
}

std::tuple<at::Tensor, at::Tensor> npu_quant_lightning_indexer_v2_compat_npu(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &weights,
    const at::Tensor &query_dequant_scale, const at::Tensor &key_dequant_scale,
    int64_t topk, int64_t quant_mode,
    const c10::optional<at::Tensor> &cu_seqlens_q,
    const c10::optional<at::Tensor> &cu_seqlens_k,
    const c10::optional<at::Tensor> &seqused_q,
    const c10::optional<at::Tensor> &seqused_k,
    const c10::optional<at::Tensor> &cmp_residual_k,
    const c10::optional<at::Tensor> &block_table,
    const c10::optional<at::Tensor> &output_idx_offset,
    const c10::optional<at::Tensor> &metadata,
    int64_t max_seqlen_q, c10::string_view layout_q, c10::string_view layout_k,
    int64_t mask_mode, int64_t cmp_ratio, int64_t return_value,
    bool enable_dcp, int64_t cp_world, int64_t cp_rank, int64_t cp_interleave,
    const c10::optional<at::Tensor> &causal_seqlens_kv_global, bool initialize_outputs)
{
    TORCH_CHECK(query.numel() > 0, "Tensor query is empty.");
    TORCH_CHECK(key.numel() > 0, "Tensor key is empty.");

    std::string query_layout_str(layout_q);
    std::string key_layout_str(layout_k);
    auto [sparse_indices_out, sparse_values_out] = qli_v2::ConstructQuantLightningIndexerOutputTensor(
        query, key, topk, query_layout_str, key_layout_str, return_value);

    // When initialization is skipped, the consumer masks padding and rows with no local history.
    if (enable_dcp && initialize_outputs) {
        sparse_indices_out.fill_(-1);
        sparse_values_out.fill_(-std::numeric_limits<float>::infinity());
    }

    constexpr int64_t candidate_mode = 3;
    constexpr int64_t candidate_topk_blocks = 2048;
    constexpr int64_t candidate_block_size = 8;
    const c10::optional<at::Tensor> no_candidate_input = c10::nullopt;
    at::Tensor candidate_topk_index_out = at::empty({0}, query.options().dtype(at::kInt));
    at::Tensor candidate_block_length_out = at::empty({0}, query.options().dtype(at::kInt));
    char *query_layout_ptr = query_layout_str.data();
    char *key_layout_ptr = key_layout_str.data();
    int64_t key_stride0 = key.stride(0);
    int64_t key_scale_stride0 = key_dequant_scale.stride(0);

    EXEC_NPU_CMD(aclnnVllmAscendQuantLightningIndexerV2, query, key, weights, query_dequant_scale, key_dequant_scale,
        cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k, cmp_residual_k, block_table, output_idx_offset,
        metadata, no_candidate_input, no_candidate_input, causal_seqlens_kv_global, topk, quant_mode,
        max_seqlen_q, query_layout_ptr, key_layout_ptr, mask_mode, cmp_ratio, return_value, candidate_mode,
        candidate_topk_blocks, candidate_block_size, key_stride0, key_scale_stride0, enable_dcp, cp_world, cp_rank,
        cp_interleave, sparse_indices_out, sparse_values_out, candidate_topk_index_out, candidate_block_length_out);

    return {sparse_indices_out, sparse_values_out};
}

std::tuple<at::Tensor, at::Tensor> construct_output_tensor(const at::Tensor &q, std::string layout,
    bool return_softmax_lse)
{
    for (size_t i = 0; i < q.sizes().size(); i++) {
        TORCH_CHECK(q.size(i) > 0,
            "All values within query's shape should be greater "
            "than 0, but shape[",
            i,
            "] is ",
            q.size(i));
    }
    at::Tensor output = at::empty(q.sizes(), q.options().dtype(q.dtype()));
    at::Tensor softmax_lse;
    if (return_softmax_lse) {
        std::vector<int64_t> lse_sizes(q.sizes().begin(), q.sizes().end());
        lse_sizes.back() = 1;
        softmax_lse = at::empty(lse_sizes, q.options().dtype(c10::ScalarType::Float));
    } else {
        softmax_lse = at::empty({0}, q.options().dtype(c10::ScalarType::Float));
    }
    return std::tuple<at::Tensor, at::Tensor>(output, softmax_lse);
}

std::tuple<at::Tensor, at::Tensor> npu_sparse_attn_sharedkv_npu(const at::Tensor &q, const c10::optional<at::Tensor> &ori_kv,
    const c10::optional<at::Tensor> &cmp_kv, const c10::optional<at::Tensor> &ori_sparse_indices,
    const c10::optional<at::Tensor> &cmp_sparse_indices, const c10::optional<at::Tensor> &ori_block_table,
    const c10::optional<at::Tensor> &cmp_block_table, const c10::optional<at::Tensor> &cu_seqlens_q,
    const c10::optional<at::Tensor> &cu_seqlens_ori_kv, const c10::optional<at::Tensor> &cu_seqlens_cmp_kv,
    const c10::optional<at::Tensor> &seqused_q, const c10::optional<at::Tensor> &seqused_kv,
    const c10::optional<at::Tensor> &sinks, const c10::optional<at::Tensor> &metadata,
    double softmax_scale, int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode, int64_t ori_win_left,
    int64_t ori_win_right, c10::string_view layout_q, c10::string_view layout_kv, bool return_softmax_lse)
{
    std::string layout_q_str = std::string(layout_q);
    std::string layout_kv_str = std::string(layout_kv);
    std::tuple<at::Tensor, at::Tensor> output = construct_output_tensor(q, layout_q_str, return_softmax_lse);
    at::Tensor attn_out = std::get<0>(output);
    at::Tensor softmax_lse = std::get<1>(output);
    int64_t ori_kv_stride = 0;
    int64_t cmp_kv_stride = 0;
    if (ori_kv.has_value()){
        const at::Tensor& tmp_kv = *ori_kv;
        ori_kv_stride = tmp_kv.stride(0);
    }
    if (cmp_kv.has_value()){
        const at::Tensor& tmp_kv = *cmp_kv;
        cmp_kv_stride = tmp_kv.stride(0);
    }

    char *layout_q_ptr = const_cast<char *>(layout_q_str.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_str.c_str());
    EXEC_NPU_CMD(aclnnSparseAttnSharedkv, q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
        ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_kv, sinks,
        metadata, softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_kv_stride, cmp_kv_stride, ori_win_left, ori_win_right, layout_q_ptr,
        layout_kv_ptr, return_softmax_lse, attn_out, softmax_lse);
    return std::tuple<at::Tensor, at::Tensor>(attn_out, softmax_lse);
}

auto get_valid_tensor = [](const c10::optional<at::Tensor> &tensor_opt, at::Device device) {
    return tensor_opt.has_value() ? tensor_opt : torch::empty({0}, torch::dtype(torch::kInt32).device(device));
};

at::Tensor npu_sparse_attn_sharedkv_metadata_npu(
    int64_t num_heads_q,
    int64_t num_heads_kv,
    int64_t head_dim,
    const c10::optional<at::Tensor> &cu_seqlens_q,
    const c10::optional<at::Tensor> &cu_seqlens_ori_kv,
    const c10::optional<at::Tensor> &cu_seqlens_cmp_kv,
    const c10::optional<at::Tensor> &seqused_q,
    const c10::optional<at::Tensor> &seqused_kv,
    int64_t batch_size,
    int64_t max_seqlen_q,
    int64_t max_seqlen_kv,
    int64_t ori_topk,
    int64_t cmp_topk,
    int64_t cmp_ratio,
    int64_t ori_mask_mode,
    int64_t cmp_mask_mode,
    int64_t ori_win_left,
    int64_t ori_win_right,
    c10::string_view layout_q,
    c10::string_view layout_kv,
    bool has_ori_kv,
    bool has_cmp_kv,
    const c10::string_view device)
{
    constexpr int64_t OUTPUT_SIZE = 1024;
    at::Device output_device = at::Device(std::string(device));
    if (cu_seqlens_q.has_value()) {
        output_device = cu_seqlens_q.value().device();
    } else if (cu_seqlens_ori_kv.has_value()) {
        output_device = cu_seqlens_ori_kv.value().device();
    } else if (cu_seqlens_cmp_kv.has_value()) {
        output_device = cu_seqlens_cmp_kv.value().device();
    } else if (seqused_q.has_value()) {
        output_device = seqused_q.value().device();
    } else if (seqused_kv.has_value()) {
        output_device = seqused_kv.value().device();
    }
    at::Tensor output = torch::empty({OUTPUT_SIZE}, torch::dtype(torch::kInt32).device(output_device));

    auto cu_seqlens_q_val = get_valid_tensor(cu_seqlens_q, output_device);
    auto cu_seqlens_ori_kv_val = get_valid_tensor(cu_seqlens_ori_kv, output_device);
    auto cu_seqlens_cmp_kv_val = get_valid_tensor(cu_seqlens_cmp_kv, output_device);
    auto seqused_q_val = get_valid_tensor(seqused_q, output_device);
    auto seqused_kv_val = get_valid_tensor(seqused_kv, output_device);

    std::string layout_q_str = std::string(layout_q);
    std::string layout_kv_str = std::string(layout_kv);
    char *layout_q_ptr = const_cast<char *>(layout_q_str.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_str.c_str());

    EXEC_NPU_CMD(aclnnSparseAttnSharedkvMetadata, cu_seqlens_q_val, cu_seqlens_ori_kv_val, cu_seqlens_cmp_kv_val, seqused_q_val,
                    seqused_kv_val, num_heads_q, num_heads_kv, head_dim, batch_size, max_seqlen_q, max_seqlen_kv, ori_topk, cmp_topk,
                    cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right, layout_q_ptr,
                    layout_kv_ptr, has_ori_kv, has_cmp_kv, output);
    return output;
}

// QSLI metadata uses candidate-tile units; ordinary QLI metadata is not interchangeable.
at::Tensor npu_quant_sparse_lightning_indexer_metadata_npu(
    int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim, int64_t topk, int64_t quant_mode,
    const at::Tensor &candidate_block_length,
    const c10::optional<at::Tensor> &cu_seqlens_q, const c10::optional<at::Tensor> &cu_seqlens_k,
    const c10::optional<at::Tensor> &seqused_q, const c10::optional<at::Tensor> &seqused_k,
    const c10::optional<at::Tensor> &cmp_residual_k, int64_t batch_size,
    int64_t max_seqlen_q, int64_t max_seqlen_k,
    const c10::string_view layout_q, const c10::string_view layout_k, int64_t mask_mode, int64_t cmp_ratio)
{
    TORCH_CHECK(candidate_block_length.scalar_type() == at::kInt,
                "QSLI candidate_block_length must be int32");
    TORCH_CHECK(candidate_block_length.dim() == 2 && candidate_block_length.size(1) == 1,
                "QSLI candidate_block_length must have shape [T, 1]");
    TORCH_CHECK(candidate_block_length.is_contiguous(), "QSLI candidate lengths must be contiguous");
    at::Tensor output = torch::empty({1024}, candidate_block_length.options().dtype(torch::kInt32));
    const auto output_device = candidate_block_length.device();
    TORCH_CHECK(output_device.type() == c10::DeviceType::PrivateUse1, "QSLI lengths must be on NPU");
    for (const auto* tensor : {&cu_seqlens_q, &cu_seqlens_k, &seqused_q, &seqused_k, &cmp_residual_k}) {
        TORCH_CHECK(!tensor->has_value() || tensor->value().device() == output_device,
                    "QSLI metadata inputs must be on the same device");
    }
    const c10::OptionalDeviceGuard device_guard(output_device);
    auto cu_seqlens_q_val = get_valid_tensor(cu_seqlens_q, output_device);
    auto cu_seqlens_k_val = get_valid_tensor(cu_seqlens_k, output_device);
    auto seqused_q_val = get_valid_tensor(seqused_q, output_device);
    auto seqused_k_val = get_valid_tensor(seqused_k, output_device);
    auto cmp_residual_k_val = get_valid_tensor(cmp_residual_k, output_device);
    std::string layout_q_str(layout_q);
    std::string layout_k_str(layout_k);
    char *layout_q_ptr = const_cast<char *>(layout_q_str.c_str());
    char *layout_k_ptr = const_cast<char *>(layout_k_str.c_str());
    EXEC_NPU_CMD(aclnnVllmAscendQuantSparseLightningIndexerMetadata,
                 cu_seqlens_q_val, cu_seqlens_k_val, seqused_q_val, seqused_k_val,
                 cmp_residual_k_val, candidate_block_length, num_heads_q, num_heads_k, head_dim, topk, quant_mode,
                 batch_size, max_seqlen_q, max_seqlen_k, layout_q_ptr, layout_k_ptr, mask_mode, cmp_ratio, output);
    return output;
}

at::Tensor npu_quant_lightning_indexer_v2_metadata_npu(
    int64_t num_heads_q, int64_t num_heads_k, int64_t head_dim, int64_t topk, int64_t quant_mode,
    const c10::optional<at::Tensor> &cu_seqlens_q, const c10::optional<at::Tensor> &cu_seqlens_k,
    const c10::optional<at::Tensor> &seqused_q, const c10::optional<at::Tensor> &seqused_k,
    const c10::optional<at::Tensor> &cmp_residual_k, const c10::optional<at::Tensor> &causal_seqlens_kv_global,
    int64_t batch_size, int64_t max_seqlen_q, int64_t max_seqlen_k, const c10::string_view layout_q,
    c10::string_view layout_k, int64_t mask_mode, int64_t cmp_ratio, int64_t enable_dcp, int64_t cp_world,
    int64_t cp_rank, int64_t cp_kv_cache_interleave_size, const c10::string_view device)
{
    constexpr int64_t OUTPUT_SIZE = 1024;
    at::Device output_device = at::Device(std::string(device));
    if (cu_seqlens_q.has_value()) {
        output_device = cu_seqlens_q.value().device();
    } else if (seqused_k.has_value()) {
        output_device = seqused_k.value().device();
    } else if (cu_seqlens_k.has_value()) {
        output_device = cu_seqlens_k.value().device();
    } else if (seqused_q.has_value()) {
        output_device = seqused_q.value().device();
    } else if (cmp_residual_k.has_value()) {
        output_device = cmp_residual_k.value().device();
    } else if (causal_seqlens_kv_global.has_value()) {
        output_device = causal_seqlens_kv_global.value().device();
    }

    at::Tensor output = torch::empty({OUTPUT_SIZE}, torch::dtype(torch::kInt32).device(output_device));
    if (output_device.is_meta()) return output;
    auto cu_seqlens_q_val = get_valid_tensor(cu_seqlens_q, output_device);
    auto cu_seqlens_k_val = get_valid_tensor(cu_seqlens_k, output_device);
    auto seqused_q_val = get_valid_tensor(seqused_q, output_device);
    auto seqused_k_val = get_valid_tensor(seqused_k, output_device);
    auto cmp_residual_k_val = get_valid_tensor(cmp_residual_k, output_device);
    auto candidate_block_length_val = get_valid_tensor(c10::nullopt, output_device);
    auto causal_seqlens_kv_global_val = get_valid_tensor(causal_seqlens_kv_global, output_device);

    std::string layout_q_str = std::string(layout_q);
    char *layout_q_ptr = const_cast<char *>(layout_q_str.c_str());
    std::string layout_k_str = std::string(layout_k);
    char *layout_k_ptr = const_cast<char *>(layout_k_str.c_str());

    EXEC_NPU_CMD(aclnnVllmAscendQuantLightningIndexerV2Metadata,
                 cu_seqlens_q_val, cu_seqlens_k_val, seqused_q_val, seqused_k_val, cmp_residual_k_val,
                 candidate_block_length_val, causal_seqlens_kv_global_val, num_heads_q, num_heads_k, head_dim, topk,
                 quant_mode, batch_size,
                 max_seqlen_q, max_seqlen_k, layout_q_ptr, layout_k_ptr, mask_mode, cmp_ratio, enable_dcp, cp_world,
                 cp_rank, cp_kv_cache_interleave_size, output);

    return output;
}

at::Tensor construct_hc_post_output_tensor(const at::Tensor& residual)
{
    constexpr int64_t SIZE = 8;
    constexpr int64_t DIM_0 = 0;
    constexpr int64_t DIM_1 = 1;
    constexpr int64_t DIM_2 = 2;
    constexpr int64_t DIM_3 = 3;
    at::SmallVector<int64_t, SIZE> output_size = {residual.size(DIM_0), residual.size(DIM_1), residual.size(DIM_2), residual.size(DIM_3)};
    at::Tensor out = at::empty(output_size, residual.options().dtype(residual.dtype()));
    return out;
}

// step1，工具函数，检查输入shape
void check_hc_post_shape_and_dtype(const at::Tensor& x, const at::Tensor& residual, const at::Tensor& post, const at::Tensor& com) {
    // check x shape: [b, s, d]
    TORCH_CHECK(x.dim() == 3, "Input tensor x's dim num should be 3, actual ", x.dim(), ".");
    for (size_t i = 0; i < 3; i++) {
        TORCH_CHECK(x.size(i) > 0, "Input tensor x's shape should be positive, but x.shape[", i, "] is :", x.size(i), ".");
    }
    auto batch = x.size(0);
    auto sequence = x.size(1);
    auto d = x.size(2);
    // check residual: [b, s, hc, d]
    TORCH_CHECK(residual.dim() == 4, "Input tensor residual's dim num should be 4, actual ", residual.dim(), ".");
    auto hc = residual.size(2);
    TORCH_CHECK(hc > 0, "The hc of residual should be positive, actual ", hc, ".");
    TORCH_CHECK(residual.size(0) == batch, "The residual.shape[0] should be batch, actual residual.shape[0] is ", residual.size(0), ", batch is ", batch, ".");
    TORCH_CHECK(residual.size(1) == sequence, "The residual.shape[1] should be sequence, actual residual.shape[1] is ", residual.size(1), ", sequence is ", sequence, ".");
    TORCH_CHECK(residual.size(3) == d, "The residual.shape[3] should be d, actual residual.shape[3] is ", residual.size(3), ", d is ", d, ".");
    // check post [b, s, hc]
    TORCH_CHECK(post.dim() == 3, "Input tensor post's dim num should be 3, actual ", post.dim(), ".");
    TORCH_CHECK(post.size(0) == batch, "The post.shape[0] should be batch, actual post.shape[0] is ", post.size(0), ", batch is ", batch, ".");
    TORCH_CHECK(post.size(1) == sequence, "The post.shape[1] should be sequence, actual post.shape[1] is ", post.size(1), ", sequence is ", sequence, ".");
    TORCH_CHECK(post.size(2) == hc, "The post.shape[2] should be hc, actual post.shape[2] is ", post.size(2), ", hc is ", hc, ".");
    // check com: [b, s, hc, hc]
    TORCH_CHECK(com.dim() == 4, "Input tensor com's dim num should be 4, actual ", com.dim(), ".");
    TORCH_CHECK(com.size(0) == batch, "The com.shape[0] should be batch, actual com.shape[0] is ", com.size(0), ", batch is ", batch, ".");
    TORCH_CHECK(com.size(1) == sequence, "The com.shape[1] should be sequence, actual com.shape[1] is ", com.size(1), ", sequence is ", sequence, ".");
    TORCH_CHECK(com.size(2) == hc, "The com.shape[2] should be hc, actual com.shape[2] is ", com.size(2), ", hc is ", hc, ".");
    TORCH_CHECK(com.size(3) == hc, "The com.shape[3] should be hc, actual com.shape[3] is ", com.size(3), ", hc is ", hc, ".");
    // check dtype
    TORCH_CHECK(x.dtype() == at::kFloat || x.dtype() == at::kHalf || x.dtype() == at::kBFloat16,
                "x should be FLOAT16, BFLOAT16, or FLOAT32.");
    TORCH_CHECK(residual.dtype() == x.dtype(), "x's dtype should be equal to residual's dtype.");
    TORCH_CHECK(post.dtype() == at::kFloat || post.dtype() == at::kHalf || post.dtype() == at::kBFloat16,
                "post should be FLOAT16, BFLOAT16, or FLOAT32.");
    TORCH_CHECK(com.dtype() == post.dtype(), "com's dtype should be equal to post's dtype.");
}

at::Tensor npu_hc_post_npu(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& post,
    const at::Tensor& comb)
{
    check_hc_post_shape_and_dtype(x, residual, post, comb);
    // construct the output tensor
    at::Tensor out = construct_hc_post_output_tensor(residual);
    EXEC_NPU_CMD(aclnnHcPost, x, residual, post, comb, out);
    return out;
}

constexpr int64_t HC_PRE_HC_LIMIT = 4;
constexpr int64_t HC_PRE_MIX_HC_LIMIT = 24;

std::tuple<at::Tensor, at::Tensor, at::Tensor> construct_hc_pre_output_tensor(const at::Tensor& x, int64_t hc_mult)
{
    auto xDims = x.dim();
    at::SmallVector<int64_t, 8> y_size;
    at::SmallVector<int64_t, 8> post_size;
    at::SmallVector<int64_t, 8> comb_frag_size;
    if (xDims == 4) {
        auto batch = x.size(0);
        auto size = x.size(1);
        auto d = x.size(3);
        y_size = {batch, size, d};
        post_size = {batch, size, hc_mult};
        comb_frag_size = {batch, size, hc_mult, hc_mult};
    } else if (xDims == 3){
        auto bs = x.size(0);
        auto d = x.size(2);
        y_size = {bs, d};
        post_size = {bs, hc_mult};
        comb_frag_size = {bs, hc_mult, hc_mult};
    }

    at::Tensor y = at::empty(y_size, x.options().dtype(at::kBFloat16));
    at::Tensor post = at::empty(post_size, x.options().dtype(at::kFloat));
    at::Tensor comb_frag = at::empty(comb_frag_size, x.options().dtype(at::kFloat));

    return std::tuple<at::Tensor, at::Tensor, at::Tensor>(y, post, comb_frag);
}

at::Tensor construct_hc_pre_pre_output_tensor(const at::Tensor& x, int64_t hc_mult)
{
    at::SmallVector<int64_t, 8> pre_size;
    if (x.dim() == 4) {
        pre_size = {x.size(0), x.size(1), hc_mult};
    } else if (x.dim() == 3) {
        pre_size = {x.size(0), hc_mult};
    }
    return at::empty(pre_size, x.options().dtype(at::kFloat));
}

void check_hc_pre_shape_and_dtype(
    const at::Tensor& x,
    const at::Tensor& hc_fn,
    const at::Tensor& hc_scale,
    const at::Tensor& hc_base,
    const c10::optional<at::Tensor>& pre_mix,
    int64_t hc_mult)
{
    constexpr int64_t HC_SCALE_SIZE = 3;
    auto x_dims = x.dim();
    TORCH_CHECK(x_dims == 3 || x_dims == 4, "Input tensor x's dim num should be 3 or 4, actual ", x_dims, ".");
    for (auto i = 0; i < x_dims; i++) {
        TORCH_CHECK(x.size(i) > 0, "Input tensor x's shape should be positive, but x.shape[", i, "] is ",
                    x.size(i), ".");
    }

    auto hc = x_dims == 4 ? x.size(2) : x.size(1);
    auto d = x_dims == 4 ? x.size(3) : x.size(2);
    TORCH_CHECK(hc_mult == HC_PRE_HC_LIMIT, "hc_mult only supports ", HC_PRE_HC_LIMIT, ", actual ", hc_mult, ".");
    TORCH_CHECK(hc == HC_PRE_HC_LIMIT, "The hc of x only supports ", HC_PRE_HC_LIMIT, ", actual ", hc, ".");
    TORCH_CHECK(hc_fn.dim() == 2, "Input tensor hc_fn's dim num should be 2, actual ", hc_fn.dim(), ".");
    TORCH_CHECK(hc_fn.size(0) == HC_PRE_MIX_HC_LIMIT, "The hc_fn.shape[0] only supports ",
                HC_PRE_MIX_HC_LIMIT, ", actual ", hc_fn.size(0), ".");
    TORCH_CHECK(hc_fn.size(1) == hc * d, "The hc_fn.shape[1] should be hc * d, actual hc_fn.shape[1] is ",
                hc_fn.size(1), ", hc is ", hc, ", d is ", d, ".");
    TORCH_CHECK(hc_scale.dim() == 1, "Input tensor hc_scale's dim num should be 1, actual ", hc_scale.dim(), ".");
    TORCH_CHECK(hc_scale.size(0) == HC_SCALE_SIZE, "Input tensor hc_scale's shape should be [", HC_SCALE_SIZE,
                "], actual [", hc_scale.size(0), "].");
    TORCH_CHECK(hc_base.dim() == 1, "Input tensor hc_base's dim num should be 1, actual ", hc_base.dim(), ".");
    TORCH_CHECK(hc_base.size(0) == HC_PRE_MIX_HC_LIMIT, "The hc_base.shape[0] only supports ",
                HC_PRE_MIX_HC_LIMIT, ", actual ", hc_base.size(0), ".");

    TORCH_CHECK(x.dtype() == at::kBFloat16, "x's dtype should be BFLOAT16.");
    TORCH_CHECK(hc_fn.dtype() == at::kFloat, "hc_fn's dtype should be FLOAT32.");
    TORCH_CHECK(hc_scale.dtype() == at::kFloat, "hc_scale's dtype should be FLOAT32.");
    TORCH_CHECK(hc_base.dtype() == at::kFloat, "hc_base's dtype should be FLOAT32.");
    if (pre_mix.has_value() && pre_mix->defined()) {
        TORCH_CHECK(pre_mix->dtype() == at::kFloat, "pre_mix's dtype should be FLOAT32.");
        TORCH_CHECK(pre_mix->dim() == x_dims - 1, "pre_mix's dim num should be ", x_dims - 1, ", actual ",
                    pre_mix->dim(), ".");
        for (auto i = 0; i < x_dims - 1; i++) {
            TORCH_CHECK(pre_mix->size(i) == x.size(i), "pre_mix.shape[", i, "] should equal x.shape[", i,
                        "], actual ", pre_mix->size(i), " vs ", x.size(i), ".");
        }
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> run_hc_pre_fusion(
    const at::Tensor& x, const at::Tensor& hc_fn, const at::Tensor& hc_scale, const at::Tensor& hc_base,
    const c10::optional<at::Tensor>& pre_mix, int64_t hc_mult, int64_t hc_sinkhorn_iters, double norm_eps,
    double hc_eps)
{
    auto output_tensors = construct_hc_pre_output_tensor(x, hc_mult);
    at::Tensor y = std::get<0>(output_tensors);
    at::Tensor post = std::get<1>(output_tensors);
    at::Tensor comb_frag = std::get<2>(output_tensors);
    at::Tensor pre = construct_hc_pre_pre_output_tensor(x, hc_mult);
    EXEC_NPU_CMD(aclnnHcPre, x, hc_fn, hc_scale, hc_base, pre_mix, hc_mult, hc_sinkhorn_iters, hc_eps, norm_eps,
                 y, post, comb_frag, pre);

    return std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>(y, post, comb_frag, pre);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_hc_pre_v2_npu(
    const at::Tensor& x, const at::Tensor& hc_fn, const at::Tensor& hc_scale, const at::Tensor& hc_base,
    int64_t hc_mult, int64_t hc_sinkhorn_iters, double norm_eps, double hc_eps)
{
    const c10::optional<at::Tensor> pre_mix = c10::nullopt;
    check_hc_pre_shape_and_dtype(x, hc_fn, hc_scale, hc_base, pre_mix, hc_mult);
    auto outputs = run_hc_pre_fusion(x, hc_fn, hc_scale, hc_base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps,
                                     hc_eps);
    return {std::get<0>(outputs), std::get<1>(outputs), std::get<2>(outputs)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_hc_pre_v3_npu(
    const at::Tensor& x, const at::Tensor& hc_fn, const at::Tensor& hc_scale, const at::Tensor& hc_base,
    const c10::optional<at::Tensor>& pre_mix, int64_t hc_mult, int64_t hc_sinkhorn_iters, double norm_eps,
    double hc_eps)
{
    check_hc_pre_shape_and_dtype(x, hc_fn, hc_scale, hc_base, pre_mix, hc_mult);
    return run_hc_pre_fusion(x, hc_fn, hc_scale, hc_base, pre_mix, hc_mult, hc_sinkhorn_iters, norm_eps, hc_eps);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_hc_post_pre_norm_npu(
    const at::Tensor& attn_out, const at::Tensor& residual, const at::Tensor& attn_post,
    const at::Tensor& attn_comb, const at::Tensor& attn_pre, const at::Tensor& ffn_hc_fn,
    const at::Tensor& ffn_hc_scale, const at::Tensor& ffn_hc_base, const at::Tensor& ffn_norm_weight,
    int64_t hc_sinkhorn_iters, double hc_eps, double hc_norm_eps, double ffn_norm_eps, bool return_fp32)
{
    constexpr auto hidden = HcPostPreNorm::kHiddenSize;
    constexpr auto hc_mult = HcPostPreNorm::kHcMult;
    TORCH_CHECK(residual.dim() == 3 && residual.size(2) == hidden,
                "npu_hc_post_pre_norm requires residual [T, ", hc_mult, ", ", hidden, "]");
    check_hc_pre_shape_and_dtype(residual, ffn_hc_fn, ffn_hc_scale, ffn_hc_base, attn_pre, hc_mult);
    const auto tokens = residual.size(0);
    TORCH_CHECK(attn_out.sizes() == at::IntArrayRef({tokens, hidden}) && attn_out.dtype() == at::kBFloat16,
                "attn_out must be BF16 [T, ", hidden, "]");
    TORCH_CHECK(attn_post.sizes() == at::IntArrayRef({tokens, hc_mult}) && attn_post.dtype() == at::kFloat,
                "attn_post must be FP32 [T, ", hc_mult, "]");
    TORCH_CHECK(attn_comb.sizes() == at::IntArrayRef({tokens, hc_mult, hc_mult}) && attn_comb.dtype() == at::kFloat,
                "attn_comb must be FP32 [T, ", hc_mult, ", ", hc_mult, "]");
    TORCH_CHECK(ffn_norm_weight.sizes() == at::IntArrayRef({hidden}) && ffn_norm_weight.dtype() == at::kBFloat16,
                "ffn_norm_weight must be BF16 [", hidden, "]");
    for (const auto* input : {&attn_out, &attn_post, &attn_comb, &attn_pre, &ffn_hc_fn,
                              &ffn_hc_scale, &ffn_hc_base, &ffn_norm_weight}) {
        TORCH_CHECK(input->device() == residual.device(), "npu_hc_post_pre_norm requires all inputs on the same device");
    }

    auto [y, post, comb] = construct_hc_pre_output_tensor(residual, hc_mult);
    auto pre = construct_hc_pre_pre_output_tensor(residual, hc_mult);
    auto new_residual = at::empty(residual.sizes(), residual.options());
    const auto fp32_options = y.options().dtype(at::kFloat);
    // ACLNN keeps the output slot; the BF16-only variant needs no FP32 storage.
    auto fp32_output = return_fp32 ? at::empty(y.sizes(), fp32_options) : at::empty({0}, fp32_options);
    EXEC_NPU_CMD(aclnnHcPostPreNorm, residual, ffn_hc_fn, ffn_hc_scale, ffn_hc_base, attn_pre,
                 attn_out, attn_post, attn_comb, ffn_norm_weight, hc_mult, hc_sinkhorn_iters, hc_eps,
                 hc_norm_eps, ffn_norm_eps, return_fp32, y, post, comb, pre, new_residual, fp32_output);
    return {y, return_fp32 ? c10::optional<at::Tensor>(fp32_output) : c10::nullopt, new_residual, post, comb, pre};
}

void inplace_partial_rotary_mul_npu(at::Tensor & x, const at::Tensor &r1, const at::Tensor &r2, c10::string_view rotary_mode, at::IntArrayRef partial_slice, bool negate_sin)
{
    constexpr int BSND_DIM_NUM = 4;
    static const std::unordered_map<std::string, int> mode_map = {
        {"half", 0},
        {"interleave", 1},
        {"quarter", 2},
        {"interleave-half", 3}
    };
    std::string rotary_mode_str = std::string(rotary_mode);
    auto it = mode_map.find(rotary_mode_str);
    if (it == mode_map.end())
    {
        return;
    }
    auto origin_dim_num = x.dim();
    TORCH_CHECK(origin_dim_num == BSND_DIM_NUM, "Input tensor x's dim num should be 4, actual ", origin_dim_num, ".");
    EXEC_NPU_CMD(aclnnInplacePartialRotaryMul, x, r1, r2, it->second, partial_slice, negate_sin);
}

std::tuple<at::Tensor, at::Tensor> npu_rms_norm_dynamic_quant_npu(
    const at::Tensor& x,
    const at::Tensor& gamma,
    const c10::optional<at::Tensor>& smooth_scale,
    const c10::optional<at::Tensor>& beta,
    double epsilon)
{
    constexpr int32_t SIZE = 8;
    TORCH_CHECK(x.numel() > 0, "Input tensor x should not be empty.");
    TORCH_CHECK(gamma.numel() > 0, "Input tensor gamma should not be empty.");
    TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == x.size(-1), "gamma dim are not equal to last dim of x shape.");
    TORCH_CHECK(epsilon > 0, "epsilon should be greater than 0.");
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kBFloat16, "x should be FLOAT16, BFLOAT16.");

    at::Tensor smooth_scale2{nullptr};
    auto options = x.options();
    at::Tensor y_out = at::empty_like(x, options.dtype(at::kChar));
    at::Tensor y2_out = at::empty({1}, options.dtype(at::kChar));

    c10::SmallVector<int64_t, SIZE> scale_out_shape;
    for (size_t i = 0; i < x.sizes().size() - 1; i++) {
        scale_out_shape.push_back(x.sizes()[i]);
    }
    at::Tensor scale_out = at::empty(scale_out_shape, options.dtype(at::kFloat));
    at::Tensor scale2_out = at::empty_like(scale_out);
    std::array<bool, 2>* output_mask = nullptr;
    int64_t* dst_type = nullptr;

    EXEC_NPU_CMD(aclnnRmsNormDynamicQuant, x, gamma, smooth_scale, smooth_scale2, beta, epsilon, output_mask, dst_type,
                 y_out, y2_out, scale_out, scale2_out);

    return std::make_tuple(y_out, scale_out);
}

std::tuple<at::Tensor, at::Tensor> npu_kv_quant_sparse_attn_sharedkv_npu(
    const at::Tensor& q,
    int64_t kv_quant_mode,
    const c10::optional<at::Tensor>& ori_kv,
    const c10::optional<at::Tensor>& cmp_kv,
    const c10::optional<at::Tensor>& ori_sparse_indices,
    const c10::optional<at::Tensor>& cmp_sparse_indices,
    const c10::optional<at::Tensor>& ori_block_table,
    const c10::optional<at::Tensor>& cmp_block_table,
    const c10::optional<at::Tensor>& cu_seqlens_q,
    const c10::optional<at::Tensor>& cu_seqlens_ori_kv,
    const c10::optional<at::Tensor>& cu_seqlens_cmp_kv,
    const c10::optional<at::Tensor>& seqused_q,
    const c10::optional<at::Tensor>& seqused_kv,
    const c10::optional<at::Tensor>& sinks,
    const c10::optional<at::Tensor>& metadata,
    int64_t tile_size,
    int64_t rope_head_dim,
    double softmax_scale,
    int64_t cmp_ratio,
    int64_t ori_mask_mode,
    int64_t cmp_mask_mode,
    int64_t ori_win_left,
    int64_t ori_win_right,
    c10::string_view layout_q,
    c10::string_view layout_kv,
    bool return_softmax_lse)
{
    std::string layout_q_str = std::string(layout_q);
    std::string layout_kv_str = std::string(layout_kv);
    auto output = construct_output_tensor(q, layout_q_str, return_softmax_lse);
    at::Tensor attn_out = std::get<0>(output);
    at::Tensor softmax_lse = std::get<1>(output);

    char* layout_q_ptr = const_cast<char*>(layout_q_str.c_str());
    char* layout_kv_ptr = const_cast<char*>(layout_kv_str.c_str());
    int64_t ori_kv_stride0 = 0;
    int64_t cmp_kv_stride0 = 0;
    if (ori_kv.has_value() && ori_kv.value().defined()) {
        ori_kv_stride0 = ori_kv.value().stride(0);
    }
    if (cmp_kv.has_value() && cmp_kv.value().defined()) {
        cmp_kv_stride0 = cmp_kv.value().stride(0);
    }

    EXEC_NPU_CMD(aclnnKvQuantSparseAttnSharedkv, q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
                 ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv, cu_seqlens_cmp_kv,
                 seqused_q, seqused_kv, sinks, metadata, kv_quant_mode, tile_size, rope_head_dim,
                 softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left, ori_win_right,
                 layout_q_ptr, layout_kv_ptr, ori_kv_stride0, cmp_kv_stride0, return_softmax_lse,
                 attn_out, softmax_lse);
    return std::tuple<at::Tensor, at::Tensor>(attn_out, softmax_lse);
}

at::Tensor npu_kv_quant_sparse_attn_sharedkv_metadata_npu(
    int64_t num_heads_q,
    int64_t num_heads_kv,
    int64_t head_dim,
    int64_t kv_quant_mode,
    const c10::optional<at::Tensor>& cu_seqlens_q,
    const c10::optional<at::Tensor>& cu_seqlens_ori_kv,
    const c10::optional<at::Tensor>& cu_seqlens_cmp_kv,
    const c10::optional<at::Tensor>& seqused_q,
    const c10::optional<at::Tensor>& seqused_kv,
    int64_t batch_size,
    int64_t max_seqlen_q,
    int64_t max_seqlen_kv,
    int64_t ori_topk,
    int64_t cmp_topk,
    int64_t tile_size,
    int64_t rope_head_dim,
    int64_t cmp_ratio,
    int64_t ori_mask_mode,
    int64_t cmp_mask_mode,
    int64_t ori_win_left,
    int64_t ori_win_right,
    c10::string_view layout_q,
    c10::string_view layout_kv,
    bool has_ori_kv,
    bool has_cmp_kv,
    const c10::string_view device)
{
    constexpr int64_t OUTPUT_SIZE = 1024;
    at::Device output_device = at::Device(std::string(device));
    if (cu_seqlens_q.has_value()) {
        output_device = cu_seqlens_q.value().device();
    } else if (cu_seqlens_ori_kv.has_value()) {
        output_device = cu_seqlens_ori_kv.value().device();
    } else if (cu_seqlens_cmp_kv.has_value()) {
        output_device = cu_seqlens_cmp_kv.value().device();
    } else if (seqused_q.has_value()) {
        output_device = seqused_q.value().device();
    } else if (seqused_kv.has_value()) {
        output_device = seqused_kv.value().device();
    }
    at::Tensor output = torch::empty({OUTPUT_SIZE}, torch::dtype(torch::kInt32).device(output_device));

    auto cu_seqlens_q_val = get_valid_tensor(cu_seqlens_q, output_device);
    auto cu_seqlens_ori_kv_val = get_valid_tensor(cu_seqlens_ori_kv, output_device);
    auto cu_seqlens_cmp_kv_val = get_valid_tensor(cu_seqlens_cmp_kv, output_device);
    auto seqused_q_val = get_valid_tensor(seqused_q, output_device);
    auto seqused_kv_val = get_valid_tensor(seqused_kv, output_device);

    std::string layout_q_str = std::string(layout_q);
    std::string layout_kv_str = std::string(layout_kv);
    char* layout_q_ptr = const_cast<char*>(layout_q_str.c_str());
    char* layout_kv_ptr = const_cast<char*>(layout_kv_str.c_str());

    EXEC_NPU_CMD(aclnnKvQuantSparseAttnSharedkvMetadata, cu_seqlens_q_val, cu_seqlens_ori_kv_val,
                 cu_seqlens_cmp_kv_val, seqused_q_val, seqused_kv_val, num_heads_q, num_heads_kv,
                 head_dim, batch_size, max_seqlen_q, max_seqlen_kv, ori_topk, cmp_topk, kv_quant_mode,
                 tile_size, rope_head_dim, cmp_ratio, ori_mask_mode, cmp_mask_mode, ori_win_left,
                 ori_win_right, layout_q_ptr, layout_kv_ptr, has_ori_kv, has_cmp_kv, output);
    return output;
}

int64_t get_type_code(at::ScalarType dst_type)
{
    switch (dst_type) {
        case at::ScalarType::Float8_e5m2:
            return 35;
        case at::ScalarType::Float8_e4m3fn:
            return 36;
        case at::ScalarType::Float4_e2m1fn_x2:
            return 40;
        case at::ScalarType::Half:
            return 1;
        case at::ScalarType::BFloat16:
            return 27;
        default:
            TORCH_CHECK(false, "Unsupported dtype: ", dst_type);
    }
    return 0;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> construct_swiglu_group_quant_output_tensor(
    const at::Tensor& x,
    int64_t dst_type,
    int64_t quant_mode,
    bool ue8m0_scale)
{
    constexpr int64_t SIZE = 8;
    constexpr int64_t SWIGLU_FACTOR = 2;
    constexpr int64_t PER_BLOCK_FP16 = 128;
    constexpr int64_t PER_MX_FP16 = 32;
    constexpr int64_t MX_SCALE_ALIGN_FACTOR = 2;
    constexpr int64_t GROUP_QUANT = 1;
    constexpr int64_t MX_QUANT = 2;
    constexpr int64_t FP8_QUANT = 3;

    at::SmallVector<int64_t, SIZE> y_size(x.sizes().begin(), x.sizes().end());
    for (size_t i = 0; i < x.sizes().size(); i++) {
        TORCH_CHECK(x.size(i) >= 0, "All values within x's shape should be non-negative, but shape[",
                    i, "] is ", x.size(i));
    }
    TORCH_CHECK(x.dtype() == at::kHalf || x.dtype() == at::kBFloat16,
                "x should be FLOAT16 or BFLOAT16.");
    int64_t x_last_dim = x.sizes().back();
    TORCH_CHECK(quant_mode == GROUP_QUANT || quant_mode == MX_QUANT || quant_mode == FP8_QUANT,
                "Unsupported quant mode, only support ", GROUP_QUANT, " or ", MX_QUANT, " or ", FP8_QUANT, ".");
    if (quant_mode == GROUP_QUANT || quant_mode == FP8_QUANT) {
        TORCH_CHECK(x_last_dim % 256 == 0,
                    "In group quant, the last dim of x should be divisible by 256, actual ", x_last_dim, ".");
    } else {
        TORCH_CHECK(x_last_dim % 128 == 0,
                    "In mx quant, the last dim of x should be divisible by 128, actual ", x_last_dim, ".");
    }

    y_size.back() = y_size.back() / SWIGLU_FACTOR;
    int64_t y_last_dim = y_size.back();
    auto y_dtype = dst_type == 35 ? at::kFloat8_e5m2 : at::kFloat8_e4m3fn;
    at::Tensor y = at::empty(y_size, x.options().dtype(y_dtype));

    at::SmallVector<int64_t, SIZE> scale_size(y_size.begin(), y_size.end());
    if (quant_mode == GROUP_QUANT || quant_mode == FP8_QUANT) {
        scale_size.back() = (y_last_dim + PER_BLOCK_FP16 - 1) / PER_BLOCK_FP16;
    } else if (quant_mode == MX_QUANT) {
        int64_t scale_last_dim = (y_last_dim + PER_MX_FP16 - 1) / PER_MX_FP16;
        scale_last_dim = (scale_last_dim + MX_SCALE_ALIGN_FACTOR - 1) / MX_SCALE_ALIGN_FACTOR;
        scale_size.back() = scale_last_dim;
        scale_size.push_back(MX_SCALE_ALIGN_FACTOR);
    }

    auto scale_type = at::kFloat;
    if (quant_mode == MX_QUANT || (quant_mode == FP8_QUANT && ue8m0_scale)) {
        scale_type = at::kFloat8_e8m0fnu;
    }
    at::Tensor scale = at::empty(scale_size, x.options().dtype(scale_type));
    at::Tensor y_origin = at::empty(y_size, x.options().dtype(x.dtype()));

    return std::tuple<at::Tensor, at::Tensor, at::Tensor>(y, scale, y_origin);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_swiglu_group_quant_npu(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& topk_weight,
    const c10::optional<at::Tensor>& group_index,
    at::ScalarType dst_type = at::ScalarType::Float8_e4m3fn,
    int64_t quant_mode = 1,
    int64_t group_size = 128,
    bool round_scale = false,
    bool ue8m0_scale = false,
    bool output_origin = false,
    int64_t group_list_type = 0,
    double clamp_value = 0.0)
{
    int64_t dst_type_code = get_type_code(dst_type);
    auto output_tensors = construct_swiglu_group_quant_output_tensor(x, dst_type_code, quant_mode, ue8m0_scale);
    at::Tensor y = std::get<0>(output_tensors);
    at::Tensor scale = std::get<1>(output_tensors);
    at::Tensor y_origin = std::get<2>(output_tensors);

    EXEC_NPU_CMD(aclnnSwigluGroupQuant, x, topk_weight, group_index, dst_type_code, quant_mode, group_size,
                 round_scale, ue8m0_scale, output_origin, group_list_type, clamp_value, y, scale, y_origin);

    return std::tuple<at::Tensor, at::Tensor, at::Tensor>(y, scale, y_origin);
}

void indexer_compress_epilog_v2_npu(
    at::Tensor& indexer_compress_cache,
    const at::Tensor& x,
    const at::Tensor& slot_mapping,
    int64_t layout = 2)
{
    int64_t indexer_compress_cache_stride = indexer_compress_cache.stride(0);
    EXEC_NPU_CMD(aclnnIndexerCompressEpilogV2, indexer_compress_cache, x, slot_mapping, layout,
                 indexer_compress_cache_stride);
}

std::tuple<at::Tensor, at::Tensor> npu_dequant_swiglu_quant(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight_scale,
    const c10::optional<at::Tensor>& activation_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& quant_scale,
    const c10::optional<at::Tensor>& quant_offset,
    const c10::optional<at::Tensor>& group_index,
    bool activate_left,
    int64_t quant_mode,
    int64_t swiglu_mode,
    double clamp_limit,
    double glu_alpha,
    double glu_bias)
{
    TORCH_CHECK(x.dim() > 1, "x dim should larger than 1");
    TORCH_CHECK(quant_mode == 0 || quant_mode == 1, "quant_mode only support 0 or 1, but got ", quant_mode);
    TORCH_CHECK(swiglu_mode == 0 || swiglu_mode == 1, "swiglu_mode only support 0 or 1, but got ", swiglu_mode);
    TORCH_CHECK(std::isfinite(clamp_limit) && clamp_limit >= 0.0, "clamp_limit should be positive finite");
    TORCH_CHECK(std::isfinite(glu_alpha), "glu_alpha should be finite");
    TORCH_CHECK(std::isfinite(glu_bias), "glu_bias should be finite");
    TORCH_CHECK(x.size(x.dim() - 1) % 2 == 0, "x last dim should be even");

    c10::SmallVector<int64_t, 8> y_size;
    c10::SmallVector<int64_t, 8> scale_size;
    for (int64_t i = 0; i < x.dim() - 1; ++i) {
        y_size.push_back(x.size(i));
        scale_size.push_back(x.size(i));
    }
    y_size.push_back(x.size(x.dim() - 1) / 2);

    at::Tensor y = at::empty(y_size, x.options().dtype(c10::ScalarType::Char));
    at::Tensor scale = at::empty(scale_size, x.options().dtype(c10::ScalarType::Float));

    std::string quant_mode_str = quant_mode == 1 ? "dynamic" : "static";
    char* quant_mode_ptr = const_cast<char*>(quant_mode_str.c_str());

    const at::Tensor& weight_scale_value = c10::value_or_else(weight_scale, [] { return at::Tensor(); });
    const at::Tensor& activation_scale_opt = c10::value_or_else(activation_scale, [] { return at::Tensor(); });
    const at::Tensor& bias_opt = c10::value_or_else(bias, [] { return at::Tensor(); });
    const at::Tensor& quant_scale_opt = c10::value_or_else(quant_scale, [] { return at::Tensor(); });
    const at::Tensor& quant_offset_opt = c10::value_or_else(quant_offset, [] { return at::Tensor(); });
    const at::Tensor& group_index_opt = c10::value_or_else(group_index, [] { return at::Tensor(); });

    static const bool is_v2_available =
        GetOpApiFuncAddr("aclnnDequantSwigluQuantV2") != nullptr &&
        GetOpApiFuncAddr("aclnnDequantSwigluQuantV2GetWorkspaceSize") != nullptr;

    if (swiglu_mode == 0 && !is_v2_available) {
        EXEC_NPU_CMD(aclnnDequantSwigluQuant, x, weight_scale_value, activation_scale_opt, bias_opt, quant_scale_opt,
                     quant_offset_opt, group_index_opt, activate_left, quant_mode_ptr, y, scale);
    } else {
        int64_t dst_type = 2;
        char* round_mode = const_cast<char*>("rint");
        int64_t activate_dim = -1;
        EXEC_NPU_CMD(aclnnDequantSwigluQuantV2, x, weight_scale_value, activation_scale_opt, bias_opt, quant_scale_opt,
                     quant_offset_opt, group_index_opt, activate_left, quant_mode_ptr, dst_type, round_mode,
                     activate_dim, swiglu_mode, clamp_limit, glu_alpha, glu_bias, y, scale);
    }

    return std::make_tuple(y, scale);
}

void npu_scatter_nd_update_sk(
    at::Tensor& var,
    const at::Tensor& indices,
    const at::Tensor& update)
{
    // construct the output tensor
    at::IntArrayRef var_stride = var.strides();
    EXEC_NPU_CMD(aclnnScatterNdUpdateSk, var, indices, update, var_stride);
    return;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> chunk_gated_delta_rule_fwd_h_vllm(
    const at::Tensor & k,
    const at::Tensor & w,
    const at::Tensor & u,
    const c10::optional<at::Tensor> & g,
    const c10::optional<at::Tensor> & gk,
    const c10::optional<at::Tensor> & initial_state,
    c10::optional<bool> output_final_state,
    c10::optional<int64_t> chunk_size,
    c10::optional<bool> save_new_value,
    c10::optional<at::IntArrayRef> cu_seqlens,
    c10::optional<at::IntArrayRef> chunk_indices,
    c10::optional<bool> use_exp2,
    c10::optional<bool> transpose_state_layout)
{
    bool output_final_state_ = output_final_state.has_value() ? output_final_state.value() : false;
    const at::Tensor &initial_state_ = c10::value_or_else(initial_state, [] { return at::Tensor(); });
    int64_t chunk_size_ = chunk_size.has_value() ? chunk_size.value() : 64;
    const at::Tensor &g_ = c10::value_or_else(g, [] { return at::Tensor(); });
    const at::Tensor &gk_ = c10::value_or_else(gk, [] { return at::Tensor(); });

    auto k_sizes = k.sizes();
    auto u_sizes = u.sizes();
    int K = k_sizes[3];
    int B = k_sizes[0];
    int T = k_sizes[2];
    int HV = u_sizes[1];
    int V = u_sizes[3];

    int NT = 0;
    if (chunk_indices.has_value()) {
        auto chunk_indices_ref = chunk_indices.value();
        NT = chunk_indices_ref.size() / 2;
    } else {
        NT = (T + chunk_size_ - 1) / chunk_size_;
    }

    at::Tensor h_out = at::zeros({B, HV, NT, K, V}, k.options());
    at::Tensor v_new_out = at::zeros(u.sizes(), u.options());
    at::Tensor final_state_out;
    if (output_final_state_) {
        int N = cu_seqlens.has_value() ? cu_seqlens->size() - 1 : B;
        auto state_options = initial_state.has_value() ? initial_state->options() : h_out.options();
        final_state_out = at::empty({N, HV, K, V}, state_options);
    } else {
        final_state_out = at::empty({1}, k.options());
    }

#ifdef ASCEND_PLATFORM_310P
    // 310P NZ h contract: h slot 0 carries the zN(K,V) f16 image of
    // initial_state (zeros otherwise); the kernel seeds its L1-resident state
    // bank from it with one flat burst and never reads initial_state itself.
    if (initial_state_.defined() && K % 16 == 0 && V % 16 == 0) {
        auto nz = initial_state_.to(k.scalar_type())
                      .reshape({-1, HV, K / 16, 16, V / 16, 16})
                      .permute({0, 1, 4, 2, 3, 5})
                      .reshape({-1, HV, K, V});
        if (cu_seqlens.has_value()) {
            auto cs = cu_seqlens.value();
            int64_t off = 0;
            int64_t bi = 0;
            for (int64_t i = 0; i + 1 < (int64_t)cs.size(); ++i) {
                int64_t len = cs[i + 1] - cs[i];
                if (len <= 0) {
                    continue;
                }
                h_out.select(0, 0).select(1, off).copy_(nz.select(0, bi));
                bi++;
                off += (len + chunk_size_ - 1) / chunk_size_;
            }
        } else {
            h_out.select(2, 0).copy_(nz);
        }
    }

#endif
    bool save_new_value_ = save_new_value.value_or(true);
    bool use_exp2_ = use_exp2.value_or(false);
    bool transpose_state_layout_ = transpose_state_layout.value_or(false);

    EXEC_NPU_CMD(
        aclnnChunkGatedDeltaRuleFwdHVllm,
        k, w, u, g_,
        gk_, initial_state_, output_final_state_, chunk_size_, save_new_value_,
        cu_seqlens, chunk_indices, use_exp2_, transpose_state_layout_,
        h_out, v_new_out, final_state_out
    );

    if (output_final_state_) {
        return std::make_tuple(h_out, v_new_out, final_state_out);
    } else {
        return std::make_tuple(h_out, v_new_out, at::Tensor());
    }
}

at::Tensor chunk_fwd_o_vllm(
    const at::Tensor & q,
    const at::Tensor & k,
    const at::Tensor & v,
    const at::Tensor & h,
    double scale,
    const c10::optional<at::Tensor> & g,
    const c10::optional<at::Tensor> & g_gamma,
    c10::optional<at::IntArrayRef> cu_seqlens,
    c10::optional<at::IntArrayRef> chunk_indices,
    c10::optional<int64_t> chunk_size,
    c10::optional<bool> transpose_state_layout)
{
    at::Tensor o = at::zeros(v.sizes(), v.options());
    int64_t chunk_size_ = chunk_size.has_value() ? chunk_size.value() : 64;
    const at::Tensor &g_ = c10::value_or_else(g, [] { return at::Tensor(); });
    (void)g_gamma;
    (void)transpose_state_layout;

    EXEC_NPU_CMD(
        aclnnChunkFwdOVllm,
        q, k, v, h, g_,
        cu_seqlens, chunk_indices, scale, chunk_size_,
        o
    );
    return o;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> chunk_gated_delta_rule_compute_wy(
    const at::Tensor & q,
    const at::Tensor & k,
    const at::Tensor & v,
    const at::Tensor & g,
    const at::Tensor & beta,
    c10::optional<int64_t> chunk_size)
{
    TORCH_CHECK(q.dim() == 4, "q must be [B, T, Hk, K], got ", q.sizes());
    TORCH_CHECK(k.sizes() == q.sizes(), "k must have the same shape as q, got k=", k.sizes(), " q=", q.sizes());
    TORCH_CHECK(v.dim() == 4, "v must be [B, T, Hv, V], got ", v.sizes());
    TORCH_CHECK(g.dim() == 3, "g must be [B, T, Hv], got ", g.sizes());
    TORCH_CHECK(beta.sizes() == g.sizes(), "beta must have the same shape as g, got beta=", beta.sizes(), " g=", g.sizes());
    TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                v.scalar_type() == at::kHalf && beta.scalar_type() == at::kHalf,
                "q/k/v/beta must be float16 for 310P WY compute.");
    TORCH_CHECK(g.scalar_type() == at::kFloat, "g must be float32 for 310P WY compute.");

    int64_t chunk_size_ = chunk_size.value_or(64);
    TORCH_CHECK(chunk_size_ == 64, "chunk_gated_delta_rule_compute_wy only supports chunk_size=64.");

    const int64_t B = q.size(0);
    const int64_t T = q.size(1);
    const int64_t Hk = q.size(2);
    const int64_t K = q.size(3);
    const int64_t Hv = v.size(2);
    const int64_t V = v.size(3);
    TORCH_CHECK(v.size(0) == B && v.size(1) == T, "v must share B/T with q.");
    TORCH_CHECK(g.size(0) == B && g.size(1) == T && g.size(2) == Hv, "g must match [B, T, Hv].");
    TORCH_CHECK(Hk > 0 && Hv > 0, "Hk and Hv must be positive, got Hk=", Hk, " Hv=", Hv);
    TORCH_CHECK(Hv % Hk == 0, "Hv must be divisible by Hk, got Hv=", Hv, " Hk=", Hk);
    TORCH_CHECK(T % chunk_size_ == 0, "T must be padded to a multiple of chunk_size.");

    TORCH_CHECK(K == 64 || K == 128, "K must be 64 or 128, got ", K);
    TORCH_CHECK(V == 64 || V == 128, "V must be 64 or 128, got ", V);
    TORCH_CHECK(B <= 32, "Batch size B must be <= 32, got ", B);
    TORCH_CHECK(Hv <= 64, "Hv must be <= 64, got ", Hv);

    at::Tensor q_kernel = at::empty({B, Hk, T, K}, q.options());
    at::Tensor k_kernel = at::empty({B, Hk, T, K}, k.options());
    at::Tensor w_kernel = at::empty({B, Hv, T, K}, k.options());
    at::Tensor u_kernel = at::empty({B, Hv, T, V}, v.options());
    at::Tensor g_kernel = at::empty({B, Hv, T}, g.options().dtype(at::kFloat));

    EXEC_NPU_CMD(
        aclnnChunkGatedDeltaRuleComputeWy,
        q, k, v, g, beta, chunk_size_,
        q_kernel, k_kernel, w_kernel, u_kernel, g_kernel
    );

    return std::make_tuple(q_kernel, k_kernel, w_kernel, u_kernel, g_kernel);
}

#ifdef VLLM_ASCEND_ENABLE_SPARSE_KV_OFFLOAD
#if defined(__GNUC__) || defined(__clang__)
  #define HOT_FUNCTION __attribute__((hot))
  #define FORCE_INLINE inline __attribute__((always_inline))
  #define LIKELY(x) __builtin_expect(!!(x), 1)
  #define UNLIKELY(x) __builtin_expect(!!(x), 0)
  #define RESTRICT __restrict__
#else
  #define HOT_FUNCTION
  #define FORCE_INLINE inline
  #define LIKELY(x) (x)
  #define UNLIKELY(x) (x)
  #define RESTRICT
#endif

constexpr int32_t EPOCH_RESET_THRESHOLD = 1 << 30;
constexpr int16_t DIRECT_SELECTION_LAYOUT_MARKER = 0x5A44;

FORCE_INLINE int choose_lru_resident_threads(const int num_reqs, const int workspace_threads,
                                             const int requested_threads) {
  if (num_reqs <= 1) {
    return 1;
  }
  int active_threads = num_reqs;
  if (workspace_threads > 0) {
    active_threads = std::min(active_threads, workspace_threads);
  }
  if (requested_threads > 0) {
    active_threads = std::min(active_threads, requested_threads);
  }
  return std::max(active_threads, 1);
}

int64_t warmup_lru_resident_threads(const int64_t requested_threads) {
  const int active_threads = std::max(1, std::min(static_cast<int>(requested_threads), omp_get_max_threads()));
  if (active_threads == 1) {
    return 1;
  }
  int observed_threads = 0;
#pragma omp parallel num_threads(active_threads) reduction(+ : observed_threads)
  {
    observed_threads += 1;
  }
  TORCH_CHECK(observed_threads == active_threads,
              "OpenMP planner warmup created an unexpected thread count: expected=", active_threads,
              ", actual=", observed_threads);
  return observed_threads;
}

FORCE_INLINE bool is_valid_lru_resident_token(const int32_t token, const int32_t max_token) {
  return token >= 0 && token < max_token;
}

FORCE_INLINE void reset_lru_resident_row(int32_t* RESTRICT slot_to_token_row, int32_t* RESTRICT lru_slots_row,
                                         const int32_t capacity) {
  std::fill(slot_to_token_row, slot_to_token_row + capacity, -1);
  for (int32_t slot = 0; slot < capacity; ++slot) {
    lru_slots_row[slot] = slot;
  }
}

FORCE_INLINE int32_t next_lru_resident_epoch(int32_t* RESTRICT token_mark, int32_t* RESTRICT token_pos,
                                             int32_t* RESTRICT epoch, const int32_t max_token) {
  int32_t base = epoch[0] + 1;
  if (UNLIKELY(base >= EPOCH_RESET_THRESHOLD)) {
    std::fill(token_mark, token_mark + max_token, 0);
    std::fill(token_pos, token_pos + max_token, -1);
    base = 1;
  }
  epoch[0] = base;
  return base;
}

FORCE_INLINE void process_one_lru_resident_row(
    const int logical_row, const int physical_row, const int32_t topk, const int32_t capacity, const int32_t max_token,
    const int64_t* RESTRICT req_ids, int64_t* RESTRICT last_req_ids, const int32_t* RESTRICT topk_indices,
    const int32_t* RESTRICT stable_prefix_lens, int32_t* RESTRICT slot_to_token, int32_t* RESTRICT lru_slots,
    int32_t* RESTRICT current_slots, int32_t* RESTRICT miss_count, int32_t* RESTRICT miss_tokens_out,
    int32_t* RESTRICT miss_slots_out, int32_t* RESTRICT token_mark, int32_t* RESTRICT token_pos,
    int32_t* RESTRICT slot_workspace, int32_t* RESTRICT miss_positions, int32_t* RESTRICT epoch,
    int32_t* RESTRICT current_token_slots, int16_t* RESTRICT encoded_plan, const int32_t encoded_plan_stride,
    const bool encode_physical_row, const int32_t* RESTRICT visible_seq_lens) {
  int32_t* RESTRICT slot_to_token_row = slot_to_token + static_cast<int64_t>(physical_row) * capacity;
  int32_t* RESTRICT lru_slots_row = lru_slots + static_cast<int64_t>(physical_row) * capacity;
  int32_t* RESTRICT current_slots_row = current_slots + static_cast<int64_t>(logical_row) * topk;
  int32_t* RESTRICT miss_tokens_row = miss_tokens_out + static_cast<int64_t>(logical_row) * topk;
  int32_t* RESTRICT miss_slots_row = miss_slots_out + static_cast<int64_t>(logical_row) * topk;
  const int32_t* RESTRICT topk_row = topk_indices + static_cast<int64_t>(logical_row) * topk;
  int32_t* RESTRICT hit_slots = slot_workspace;
  int32_t* RESTRICT evictable_slots = slot_workspace + capacity;
  int32_t* RESTRICT assigned_miss_slots = slot_workspace + static_cast<int64_t>(capacity) * 2;
  int16_t* RESTRICT encoded_plan_row =
      encoded_plan == nullptr ? nullptr : encoded_plan + static_cast<int64_t>(logical_row) * encoded_plan_stride;
  const int32_t resident_capacity = current_token_slots == nullptr ? capacity : capacity - 1;
  if (UNLIKELY(resident_capacity <= 0)) {
    return;
  }

  std::fill(current_slots_row, current_slots_row + topk, -1);
  std::fill(miss_tokens_row, miss_tokens_row + topk, -1);
  std::fill(miss_slots_row, miss_slots_row + topk, -1);
  if (encoded_plan_row != nullptr) {
    std::fill(encoded_plan_row, encoded_plan_row + topk, static_cast<int16_t>(0));
    if (encode_physical_row) {
      encoded_plan_row[topk + 4] = static_cast<int16_t>(physical_row);
      encoded_plan_row[topk + 5] = DIRECT_SELECTION_LAYOUT_MARKER;
      encoded_plan_row[topk + 6] = static_cast<int16_t>(capacity);
    }
  }
  miss_count[logical_row] = 0;

  const int64_t req_id = req_ids[logical_row];
  if (UNLIKELY(last_req_ids[physical_row] != req_id)) {
    reset_lru_resident_row(slot_to_token_row, lru_slots_row, resident_capacity);
    last_req_ids[physical_row] = req_id;
  }
  const int32_t stable_prefix_len = std::clamp(stable_prefix_lens[logical_row], 0, max_token);
  const int32_t visible_seq_len =
      visible_seq_lens == nullptr ? max_token : std::clamp(visible_seq_lens[logical_row], 0, max_token);
  int32_t current_token_slot = resident_capacity;

  const int32_t base = next_lru_resident_epoch(token_mark, token_pos, epoch, max_token);
  for (int32_t pos = 0; pos < topk; ++pos) {
    const int32_t token = topk_row[pos];
    if (LIKELY(is_valid_lru_resident_token(token, max_token)) && token < visible_seq_len && token_mark[token] != base) {
      token_mark[token] = base;
      token_pos[token] = pos;
    }
  }

  int32_t hit_count = 0;
  int32_t evictable_count = 0;
  for (int32_t order = 0; order < resident_capacity; ++order) {
    const int32_t slot = lru_slots_row[order];
    if (UNLIKELY(slot < 0 || slot >= resident_capacity)) {
      continue;
    }
    int32_t token = slot_to_token_row[slot];
    // The speculative suffix may have been overwritten in the CPU KV pool.
    if (LIKELY(is_valid_lru_resident_token(token, max_token)) && UNLIKELY(token >= stable_prefix_len)) {
      slot_to_token_row[slot] = -1;
      token = -1;
    }
    if (LIKELY(is_valid_lru_resident_token(token, max_token)) && token_mark[token] == base) {
      const int32_t pos = token_pos[token];
      current_slots_row[pos] = slot;
      if (token == visible_seq_len - 1) {
        current_token_slot = slot;
      }
      if (encoded_plan_row != nullptr) {
        encoded_plan_row[pos] = static_cast<int16_t>(slot + 1);
      }
      hit_slots[hit_count] = slot;
      ++hit_count;
    } else {
      evictable_slots[evictable_count] = slot;
      ++evictable_count;
    }
  }

  int32_t local_miss_count = 0;
  for (int32_t pos = 0; pos < topk; ++pos) {
    const int32_t token = topk_row[pos];
    if (LIKELY(is_valid_lru_resident_token(token, max_token)) && token < visible_seq_len &&
        current_slots_row[pos] < 0) {
      miss_tokens_row[local_miss_count] = token;
      miss_positions[local_miss_count] = pos;
      ++local_miss_count;
    }
  }

  const int32_t assign_count = std::min(local_miss_count, evictable_count);
  for (int32_t miss_idx = 0; miss_idx < assign_count; ++miss_idx) {
    const int32_t slot = evictable_slots[miss_idx];
    const int32_t token = miss_tokens_row[miss_idx];
    const int32_t pos = miss_positions[miss_idx];
    slot_to_token_row[slot] = token;
    current_slots_row[pos] = slot;
    if (token == visible_seq_len - 1) {
      current_token_slot = slot;
    }
    if (encoded_plan_row != nullptr) {
      const bool is_current_token = visible_seq_lens != nullptr && token == visible_seq_len - 1;
      encoded_plan_row[pos] = static_cast<int16_t>(is_current_token ? slot + 1 : -(slot + 1));
    }
    miss_slots_row[miss_idx] = slot;
    assigned_miss_slots[miss_idx] = slot;
    miss_count[logical_row] = miss_idx + 1;
  }

  int32_t write_pos = 0;
  for (int32_t idx = assign_count; idx < evictable_count; ++idx) {
    lru_slots_row[write_pos] = evictable_slots[idx];
    ++write_pos;
  }
  for (int32_t idx = 0; idx < assign_count; ++idx) {
    lru_slots_row[write_pos] = assigned_miss_slots[idx];
    ++write_pos;
  }
  for (int32_t idx = 0; idx < hit_count; ++idx) {
    lru_slots_row[write_pos] = hit_slots[idx];
    ++write_pos;
  }
  if (current_token_slots != nullptr) {
    current_token_slots[logical_row] = physical_row * capacity + current_token_slot;
  }
}

HOT_FUNCTION void lru_resident_compact_impl(
    uintptr_t req_ids_ptr, uintptr_t last_req_ids_ptr, uintptr_t topk_indices_ptr, uintptr_t stable_prefix_lens_ptr,
    uintptr_t slot_to_token_ptr, uintptr_t lru_slots_ptr, uintptr_t current_slots_ptr, uintptr_t miss_count_ptr,
    uintptr_t miss_tokens_ptr, uintptr_t miss_slots_ptr, uintptr_t token_mark_workspace_ptr,
    uintptr_t token_pos_workspace_ptr, uintptr_t slot_workspace_ptr, uintptr_t miss_position_workspace_ptr,
    uintptr_t epochs_ptr, int64_t num_reqs, int64_t topk, int64_t capacity, int64_t max_token,
    int64_t workspace_threads, int64_t requested_threads, uintptr_t encoded_plan_ptr, int64_t encoded_plan_stride,
    uintptr_t physical_row_workspace_ptr, int64_t physical_row_capacity, uintptr_t visible_seq_lens_ptr) {
  if (num_reqs <= 0 || topk <= 0 || capacity <= 0 || max_token <= 0 || physical_row_capacity < num_reqs) {
    return;
  }

  auto* RESTRICT req_ids = reinterpret_cast<int64_t*>(req_ids_ptr);
  auto* RESTRICT last_req_ids = reinterpret_cast<int64_t*>(last_req_ids_ptr);
  auto* RESTRICT topk_indices = reinterpret_cast<int32_t*>(topk_indices_ptr);
  auto* RESTRICT stable_prefix_lens = reinterpret_cast<int32_t*>(stable_prefix_lens_ptr);
  auto* RESTRICT slot_to_token = reinterpret_cast<int32_t*>(slot_to_token_ptr);
  auto* RESTRICT lru_slots = reinterpret_cast<int32_t*>(lru_slots_ptr);
  auto* RESTRICT current_slots = reinterpret_cast<int32_t*>(current_slots_ptr);
  auto* RESTRICT miss_count = reinterpret_cast<int32_t*>(miss_count_ptr);
  auto* RESTRICT miss_tokens = reinterpret_cast<int32_t*>(miss_tokens_ptr);
  auto* RESTRICT miss_slots = reinterpret_cast<int32_t*>(miss_slots_ptr);
  auto* RESTRICT token_mark_workspace = reinterpret_cast<int32_t*>(token_mark_workspace_ptr);
  auto* RESTRICT token_pos_workspace = reinterpret_cast<int32_t*>(token_pos_workspace_ptr);
  auto* RESTRICT slot_workspace = reinterpret_cast<int32_t*>(slot_workspace_ptr);
  auto* RESTRICT miss_position_workspace = reinterpret_cast<int32_t*>(miss_position_workspace_ptr);
  auto* RESTRICT epochs = reinterpret_cast<int32_t*>(epochs_ptr);
  auto* RESTRICT encoded_plan = reinterpret_cast<int16_t*>(encoded_plan_ptr);
  auto* RESTRICT physical_row_workspace = reinterpret_cast<int32_t*>(physical_row_workspace_ptr);

  const int num_reqs_int = static_cast<int>(num_reqs);
  const int topk_int = static_cast<int>(topk);
  const int capacity_int = static_cast<int>(capacity);
  const int max_token_int = static_cast<int>(max_token);
  const int physical_row_capacity_int = static_cast<int>(physical_row_capacity);
  int32_t* RESTRICT logical_to_physical = physical_row_workspace;
  int32_t* RESTRICT physical_row_used =
      physical_row_workspace == nullptr ? nullptr : physical_row_workspace + physical_row_capacity_int;
  int32_t* RESTRICT current_token_slots =
      physical_row_workspace == nullptr ? nullptr
                                        : physical_row_workspace + static_cast<int64_t>(physical_row_capacity_int) * 2;
  const int32_t* RESTRICT visible_seq_lens = reinterpret_cast<int32_t*>(visible_seq_lens_ptr);
  if (logical_to_physical == nullptr) {
    physical_row_capacity = num_reqs;
  } else {
    std::fill(logical_to_physical, logical_to_physical + num_reqs_int, -1);
    std::fill(physical_row_used, physical_row_used + physical_row_capacity_int, 0);
    for (int logical_row = 0; logical_row < num_reqs_int; ++logical_row) {
      for (int physical_row = 0; physical_row < physical_row_capacity_int; ++physical_row) {
        if (physical_row_used[physical_row] == 0 && last_req_ids[physical_row] == req_ids[logical_row]) {
          logical_to_physical[logical_row] = physical_row;
          physical_row_used[physical_row] = 1;
          break;
        }
      }
    }
    for (int logical_row = 0; logical_row < num_reqs_int; ++logical_row) {
      if (logical_to_physical[logical_row] >= 0) {
        continue;
      }
      int physical_row = -1;
      for (int candidate = 0; candidate < physical_row_capacity_int; ++candidate) {
        if (physical_row_used[candidate] == 0 && last_req_ids[candidate] == -1) {
          physical_row = candidate;
          break;
        }
      }
      if (physical_row < 0) {
        for (int candidate = 0; candidate < physical_row_capacity_int; ++candidate) {
          if (physical_row_used[candidate] == 0) {
            physical_row = candidate;
            break;
          }
        }
      }
      if (physical_row < 0) {
        return;
      }
      logical_to_physical[logical_row] = physical_row;
      physical_row_used[physical_row] = 1;
    }
  }
  const int active_threads = choose_lru_resident_threads(num_reqs_int, static_cast<int>(workspace_threads),
                                                         static_cast<int>(requested_threads));

  if (active_threads == 1) {
    for (int row = 0; row < num_reqs_int; ++row) {
      const int physical_row = logical_to_physical == nullptr ? row : logical_to_physical[row];
      process_one_lru_resident_row(row, physical_row, topk_int, capacity_int, max_token_int, req_ids, last_req_ids,
                                   topk_indices, stable_prefix_lens, slot_to_token, lru_slots, current_slots,
                                   miss_count, miss_tokens, miss_slots, token_mark_workspace, token_pos_workspace,
                                   slot_workspace, miss_position_workspace, epochs, current_token_slots, encoded_plan,
                                   static_cast<int32_t>(encoded_plan_stride), logical_to_physical != nullptr,
                                   visible_seq_lens);
    }
    return;
  }

#pragma omp parallel num_threads(active_threads)
  {
    const int thread_id = omp_get_thread_num();
    int32_t* RESTRICT token_mark = token_mark_workspace + static_cast<int64_t>(thread_id) * max_token_int;
    int32_t* RESTRICT token_pos = token_pos_workspace + static_cast<int64_t>(thread_id) * max_token_int;
    int32_t* RESTRICT slots = slot_workspace + static_cast<int64_t>(thread_id) * capacity_int * 3;
    int32_t* RESTRICT miss_positions = miss_position_workspace + static_cast<int64_t>(thread_id) * topk_int;
    int32_t* RESTRICT epoch = epochs + thread_id;
    for (int row = thread_id; row < num_reqs_int; row += active_threads) {
      const int physical_row = logical_to_physical == nullptr ? row : logical_to_physical[row];
      process_one_lru_resident_row(row, physical_row, topk_int, capacity_int, max_token_int, req_ids, last_req_ids,
                                   topk_indices, stable_prefix_lens, slot_to_token, lru_slots, current_slots,
                                   miss_count, miss_tokens, miss_slots, token_mark, token_pos, slots, miss_positions,
                                   epoch, current_token_slots, encoded_plan, static_cast<int32_t>(encoded_plan_stride),
                                   logical_to_physical != nullptr, visible_seq_lens);
    }
  }
}

HOT_FUNCTION void lru_resident_compact_with_plan_stable_rows(
    int64_t req_ids_ptr, int64_t last_req_ids_ptr, int64_t topk_indices_ptr, int64_t stable_prefix_lens_ptr,
    int64_t slot_to_token_ptr, int64_t lru_slots_ptr, int64_t current_slots_ptr, int64_t miss_count_ptr,
    int64_t miss_tokens_ptr, int64_t miss_slots_ptr, int64_t token_mark_workspace_ptr,
    int64_t token_pos_workspace_ptr, int64_t slot_workspace_ptr, int64_t miss_position_workspace_ptr,
    int64_t epochs_ptr, int64_t physical_row_workspace_ptr, int64_t physical_row_capacity,
    int64_t encoded_plan_ptr, int64_t encoded_plan_stride, int64_t num_reqs, int64_t topk, int64_t capacity,
    int64_t max_token, int64_t workspace_threads, int64_t requested_threads, int64_t visible_seq_lens_ptr) {
  TORCH_CHECK(physical_row_workspace_ptr != 0, "stable-row planner requires physical_row_workspace_ptr");
  TORCH_CHECK(physical_row_capacity >= num_reqs, "stable-row planner capacity must cover all logical rows");
  TORCH_CHECK(physical_row_capacity <= std::numeric_limits<int16_t>::max(),
              "stable-row planner capacity exceeds int16 row encoding");
  TORCH_CHECK(encoded_plan_ptr != 0, "stable-row planner requires encoded_plan_ptr");
  TORCH_CHECK(encoded_plan_stride >= topk + 7, "stable-row encoded_plan_stride must include control row");
  TORCH_CHECK(capacity <= std::numeric_limits<int16_t>::max(), "resident capacity exceeds int16 plan encoding");
  TORCH_CHECK(visible_seq_lens_ptr != 0, "stable-row planner requires visible_seq_lens_ptr");
  lru_resident_compact_impl(req_ids_ptr, last_req_ids_ptr, topk_indices_ptr, stable_prefix_lens_ptr, slot_to_token_ptr,
                            lru_slots_ptr, current_slots_ptr, miss_count_ptr, miss_tokens_ptr, miss_slots_ptr,
                            token_mark_workspace_ptr, token_pos_workspace_ptr, slot_workspace_ptr,
                            miss_position_workspace_ptr, epochs_ptr, num_reqs, topk, capacity, max_token,
                            workspace_threads, requested_threads, encoded_plan_ptr, encoded_plan_stride,
                            physical_row_workspace_ptr, physical_row_capacity, visible_seq_lens_ptr);
}

namespace {

struct LruResidentCompactWithPlanPayload {
  uintptr_t req_ids_ptr;
  uintptr_t last_req_ids_ptr;
  uintptr_t topk_indices_ptr;
  uintptr_t stable_prefix_lens_ptr;
  uintptr_t slot_to_token_ptr;
  uintptr_t lru_slots_ptr;
  uintptr_t current_slots_ptr;
  uintptr_t miss_count_ptr;
  uintptr_t miss_tokens_ptr;
  uintptr_t miss_slots_ptr;
  uintptr_t token_mark_workspace_ptr;
  uintptr_t token_pos_workspace_ptr;
  uintptr_t slot_workspace_ptr;
  uintptr_t miss_position_workspace_ptr;
  uintptr_t epochs_ptr;
  uintptr_t encoded_plan_ptr;
  int64_t encoded_plan_stride;
  uintptr_t physical_row_workspace_ptr;
  int64_t physical_row_capacity;
  uintptr_t visible_seq_lens_ptr;
  int64_t num_reqs;
  int64_t topk;
  int64_t capacity;
  int64_t max_token;
  int64_t workspace_threads;
  int64_t requested_threads;
  bool delete_after_run;
};

struct LruResidentCompactGraphPayloadRegistry {
  aclmdlRI model_ri;
  std::vector<std::unique_ptr<LruResidentCompactWithPlanPayload>> payloads;
};

std::mutex& lru_resident_compact_graph_registry_mutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}

std::unordered_map<aclmdlRI, std::unique_ptr<LruResidentCompactGraphPayloadRegistry>>&
lru_resident_compact_graph_registries() {
  static auto* registries = new std::unordered_map<aclmdlRI, std::unique_ptr<LruResidentCompactGraphPayloadRegistry>>();
  return *registries;
}

void delete_lru_resident_compact_graph_payloads(void* args) noexcept {
  auto* registry = static_cast<LruResidentCompactGraphPayloadRegistry*>(args);
  std::unique_ptr<LruResidentCompactGraphPayloadRegistry> owned_registry;
  {
    std::lock_guard<std::mutex> lock(lru_resident_compact_graph_registry_mutex());
    auto& registries = lru_resident_compact_graph_registries();
    const auto it = registries.find(registry->model_ri);
    if (it != registries.end() && it->second.get() == registry) {
      owned_registry = std::move(it->second);
      registries.erase(it);
    }
  }
}

LruResidentCompactWithPlanPayload* retain_lru_resident_compact_graph_payload(
    aclmdlRI model_ri, std::unique_ptr<LruResidentCompactWithPlanPayload> payload) {
  auto* raw_payload = payload.get();
  std::lock_guard<std::mutex> lock(lru_resident_compact_graph_registry_mutex());
  auto& registries = lru_resident_compact_graph_registries();
  auto it = registries.find(model_ri);
  if (it == registries.end()) {
    auto registry = std::make_unique<LruResidentCompactGraphPayloadRegistry>();
    registry->model_ri = model_ri;
    auto* raw_registry = registry.get();
    it = registries.emplace(model_ri, std::move(registry)).first;
    const aclError register_ret =
        aclmdlRIDestroyRegisterCallback(model_ri, delete_lru_resident_compact_graph_payloads, raw_registry);
    if (register_ret != ACL_SUCCESS) {
      registries.erase(it);
    }
    TORCH_CHECK(
        register_ret == ACL_SUCCESS,
        "failed to bind stable-row external LRU payload registry to graph lifetime, error code: ", register_ret);
  }
  it->second->payloads.push_back(std::move(payload));
  return raw_payload;
}

void lru_resident_compact_with_plan_callback(void* args) noexcept {
  auto* payload = static_cast<LruResidentCompactWithPlanPayload*>(args);
  lru_resident_compact_impl(
      payload->req_ids_ptr, payload->last_req_ids_ptr, payload->topk_indices_ptr, payload->stable_prefix_lens_ptr,
      payload->slot_to_token_ptr, payload->lru_slots_ptr, payload->current_slots_ptr, payload->miss_count_ptr,
      payload->miss_tokens_ptr, payload->miss_slots_ptr, payload->token_mark_workspace_ptr,
      payload->token_pos_workspace_ptr, payload->slot_workspace_ptr, payload->miss_position_workspace_ptr,
      payload->epochs_ptr, payload->num_reqs, payload->topk, payload->capacity, payload->max_token,
      payload->workspace_threads, payload->requested_threads, payload->encoded_plan_ptr, payload->encoded_plan_stride,
      payload->physical_row_workspace_ptr, payload->physical_row_capacity, payload->visible_seq_lens_ptr);
  if (payload->delete_after_run) {
    delete payload;
  }
}

}  // namespace

void enqueue_lru_resident_compact_with_plan_stable_rows(
    int64_t req_ids_ptr, int64_t last_req_ids_ptr, int64_t topk_indices_ptr, int64_t stable_prefix_lens_ptr,
    int64_t slot_to_token_ptr, int64_t lru_slots_ptr, int64_t current_slots_ptr, int64_t miss_count_ptr,
    int64_t miss_tokens_ptr, int64_t miss_slots_ptr, int64_t token_mark_workspace_ptr,
    int64_t token_pos_workspace_ptr, int64_t slot_workspace_ptr, int64_t miss_position_workspace_ptr,
    int64_t epochs_ptr, int64_t physical_row_workspace_ptr, int64_t physical_row_capacity,
    int64_t encoded_plan_ptr, int64_t encoded_plan_stride, int64_t num_reqs, int64_t topk, int64_t capacity,
    int64_t max_token, int64_t workspace_threads, int64_t requested_threads, int64_t visible_seq_lens_ptr) {
  TORCH_CHECK(physical_row_workspace_ptr != 0, "stable-row planner requires physical_row_workspace_ptr");
  TORCH_CHECK(physical_row_capacity >= num_reqs, "stable-row planner capacity must cover all logical rows");
  TORCH_CHECK(physical_row_capacity <= std::numeric_limits<int16_t>::max(),
              "stable-row planner capacity exceeds int16 row encoding");
  TORCH_CHECK(encoded_plan_ptr != 0, "stable-row planner requires encoded_plan_ptr");
  TORCH_CHECK(encoded_plan_stride >= topk + 7, "stable-row encoded_plan_stride must include control row");
  TORCH_CHECK(capacity <= std::numeric_limits<int16_t>::max(), "resident capacity exceeds int16 plan encoding");
  TORCH_CHECK(visible_seq_lens_ptr != 0, "stable-row planner requires visible_seq_lens_ptr");

  const auto stream = c10_npu::getCurrentNPUStream().stream();
  aclmdlRICaptureStatus capture_status = ACL_MODEL_RI_CAPTURE_STATUS_NONE;
  aclmdlRI model_ri = nullptr;
  const aclError capture_ret = aclmdlRICaptureGetInfo(stream, &capture_status, &model_ri);
  TORCH_CHECK(capture_ret == ACL_SUCCESS,
              "aclmdlRICaptureGetInfo for stable-row external LRU plan failed, error code: ", capture_ret);
  TORCH_CHECK(capture_status != ACL_MODEL_RI_CAPTURE_STATUS_INVALIDATED,
              "stable-row external LRU plan cannot enqueue on an invalidated graph capture");
  const bool graph_lifetime = capture_status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
  TORCH_CHECK(!graph_lifetime || model_ri != nullptr, "active graph capture returned a null model runtime instance");

  auto payload =
      std::make_unique<LruResidentCompactWithPlanPayload>(LruResidentCompactWithPlanPayload{
          static_cast<uintptr_t>(req_ids_ptr),
          static_cast<uintptr_t>(last_req_ids_ptr),
          static_cast<uintptr_t>(topk_indices_ptr),
          static_cast<uintptr_t>(stable_prefix_lens_ptr),
          static_cast<uintptr_t>(slot_to_token_ptr),
          static_cast<uintptr_t>(lru_slots_ptr),
          static_cast<uintptr_t>(current_slots_ptr),
          static_cast<uintptr_t>(miss_count_ptr),
          static_cast<uintptr_t>(miss_tokens_ptr),
          static_cast<uintptr_t>(miss_slots_ptr),
          static_cast<uintptr_t>(token_mark_workspace_ptr),
          static_cast<uintptr_t>(token_pos_workspace_ptr),
          static_cast<uintptr_t>(slot_workspace_ptr),
          static_cast<uintptr_t>(miss_position_workspace_ptr),
          static_cast<uintptr_t>(epochs_ptr),
          static_cast<uintptr_t>(encoded_plan_ptr),
          encoded_plan_stride,
          static_cast<uintptr_t>(physical_row_workspace_ptr),
          physical_row_capacity,
          static_cast<uintptr_t>(visible_seq_lens_ptr),
          num_reqs,
          topk,
          capacity,
          max_token,
          workspace_threads,
          requested_threads,
          !graph_lifetime});
  auto* raw_payload = payload.get();
  if (graph_lifetime) {
    raw_payload = retain_lru_resident_compact_graph_payload(model_ri, std::move(payload));
  }
  const aclError ret = aclrtLaunchHostFunc(stream, lru_resident_compact_with_plan_callback, raw_payload);
  if (ret == ACL_SUCCESS && !graph_lifetime) {
    payload.release();
  }
  TORCH_CHECK(ret == ACL_SUCCESS, "aclrtLaunchHostFunc for stable-row external LRU plan failed, error code: ", ret);
}

at::Tensor restore_tensor(uintptr_t ptr_val, const std::vector<int64_t>& shape,
                          torch::ScalarType dtype = torch::kBFloat16) {
  if (ptr_val == 0) {
    return at::Tensor();
  }
  auto options = torch::TensorOptions().dtype(dtype).device(torch::kCPU);
  return torch::from_blob(reinterpret_cast<void*>(ptr_val), shape, options);
}

#endif

} // namespace vllm_ascend

#ifdef ASCEND_PLATFORM_310P
// Pybind on Ascend 310P
TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops)
{
    ops.def("get_npu_view_from_cpu_tensor(Tensor cpu_tensor) -> Tensor?");
    ops.impl("get_npu_view_from_cpu_tensor", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::get_npu_view_from_cpu_tensor);
    ops.def("get_physical_device_id(int user_device_id) -> int");
    ops.impl("get_physical_device_id", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::get_physical_device_id);
    ops.def(
        "npu_causal_conv1d_310(Tensor x, "
        "                         Tensor weight, "
        "                         Tensor? bias, "
        "                         Tensor conv_states, "
        "                         Tensor? query_start_loc, "
        "                         Tensor? cache_indices, "
        "                         Tensor? initial_state_mode, "
        "                         Tensor? num_accepted_tokens, "
        "                         int activation_mode, "
        "                         int pad_slot_id, "
        "                         int run_mode) -> (Tensor output)");
    ops.impl("npu_causal_conv1d_310", torch::kPrivateUse1, &vllm_ascend::npu_causal_conv1d_310);

    ops.def(
        "npu_recurrent_gated_delta_rule_310(Tensor query, "
        "                                   Tensor key, "
        "                                   Tensor value, "
        "                                   Tensor beta, "
        "                                   Tensor state, "
        "                                   Tensor actual_seq_lengths, "
        "                                   Tensor ssm_state_indices, "
        "                                   Tensor? g, "
        "                                   Tensor? gk, "
        "                                   Tensor? num_accepted_tokens, "
        "                                   float scale_value=1.0) -> (Tensor output)");
    ops.impl("npu_recurrent_gated_delta_rule_310", torch::kPrivateUse1, &vllm_ascend::npu_recurrent_gated_delta_rule_310);

    ops.def(
        "chunk_gated_delta_rule_fwd_h_vllm(Tensor k, Tensor w, Tensor u, Tensor? g=None, *, Tensor? gk=None, Tensor? initial_state=None, bool? output_final_state=False, int? chunk_size=None, bool? save_new_value=True, int[]? cu_seqlens=None, int[]? chunk_indices=None, bool? use_exp2=False, bool? transpose_state_layout=False) -> (Tensor h_out, Tensor v_new_out, Tensor final_state_out)"
    );
    ops.impl("chunk_gated_delta_rule_fwd_h_vllm", torch::kPrivateUse1, &vllm_ascend::chunk_gated_delta_rule_fwd_h_vllm);

    ops.def(
        "chunk_fwd_o_vllm(Tensor q, Tensor k, Tensor v, Tensor h, float scale, *, Tensor? g=None, Tensor? g_gamma=None, int[]? cu_seqlens=None, int[]? chunk_indices=None, int? chunk_size=None, bool? transpose_state_layout=False) -> Tensor"
    );
    ops.impl("chunk_fwd_o_vllm", torch::kPrivateUse1, &vllm_ascend::chunk_fwd_o_vllm);


    ops.def(
        "chunk_gated_delta_rule_compute_wy(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, int? chunk_size=None) -> (Tensor q_kernel, Tensor k_kernel, Tensor w_kernel, Tensor u_kernel, Tensor g_kernel)"
    );
    ops.impl("chunk_gated_delta_rule_compute_wy", torch::kPrivateUse1, &vllm_ascend::chunk_gated_delta_rule_compute_wy);

#ifdef VLLM_ENABLE_LORA_DIRECT_KERNELS
    // LoRA custom ops: the AscendC LoRA kernels are built on 310P as well.
    // LoRA kernels update y in place. A void return lets AOTAutograd functionalize the write.
    ops.def("bgmv_shrink(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y, float scale) -> ()");
    ops.impl("bgmv_shrink", torch::kPrivateUse1, &vllm_ascend::bgmv_shrink);

    ops.def(
        "bgmv_expand(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y,"
        "            int slice_offset, int slice_size) -> ()");
    ops.impl("bgmv_expand", torch::kPrivateUse1, &vllm_ascend::bgmv_expand);

    ops.def("sgmv_shrink(Tensor x, Tensor weight, Tensor lora_indices, Tensor seq_len, Tensor(a!) y, float scale) -> ()");
    ops.impl("sgmv_shrink", torch::kPrivateUse1, &vllm_ascend::sgmv_shrink);

    ops.def(
        "sgmv_expand(Tensor x, Tensor weight, Tensor lora_indices, Tensor seq_len, Tensor(a!) y,"
        "            int slice_offset, int slice_size) -> ()");
    ops.impl("sgmv_expand", torch::kPrivateUse1, &vllm_ascend::sgmv_expand);
#endif
}
#else
// Pybind on other platform
TORCH_LIBRARY_EXPAND(CONCAT(_C, _ascend), ops)
{
    const std::string resolver_schema =
            "(Tensor logical, Tensor hot_table, Tensor? requests, Tensor? states, Tensor? source, "
            "Tensor? resident, Tensor? valid_rows, Tensor(a!) dgi, Tensor(a!) lru, Tensor(a!) output, "
            "Tensor(a!) resolved, Tensor(a!) errors, Tensor(a!)? attention, Tensor(a!)? counts, "
            "Tensor(a!)? swap_host, Tensor(a!)? swap_device, Tensor(a!)? swap_counts, Tensor(a!)? miss_mask, "
            "Tensor(a!)? stats, int host_rows, int hot_block_size, int source_block_size, int resident_block_size, "
            "int resident_null_block, int attention_block_stride, int union_rows, int attention_capacity=0, "
            "Tensor(a!)? cached_tokens=None, Tensor? query_start_loc=None, Tensor? seq_lens=None, "
            "Tensor? slot_mapping=None, int num_requests=0, int hot_rows=0) -> ()";
    ops.def(("hisparse_resolve_residency" + resolver_schema).c_str());
    ops.impl("hisparse_resolve_residency", torch::kPrivateUse1, &vllm_ascend::hisparse::resolve_residency<false>);
    ops.def(("hisparse_resolve_residency.c8" + resolver_schema).c_str());
    ops.impl("hisparse_resolve_residency.c8", torch::kPrivateUse1, &vllm_ascend::hisparse::resolve_residency<true>);
    ops.def("hisparse_mapped_host_view(Tensor cpu_tensor, int mapped_address) -> Tensor");
    ops.impl("hisparse_mapped_host_view", torch::kCPU, &vllm_ascend::hisparse_mapped_host_view);
    ops.def("hisparse_resolver_validate_scratch(int hot, int union_rows) -> ()",
            [](int64_t hot, int64_t union_rows) {
                vllm_ascend::hisparse::validate_resolver_scratch(hot, union_rows);
            });
    ops.def("get_npu_view_from_cpu_tensor(Tensor cpu_tensor) -> Tensor?");
    ops.impl("get_npu_view_from_cpu_tensor", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::get_npu_view_from_cpu_tensor);
    ops.def("get_physical_device_id(int user_device_id) -> int");
    ops.impl("get_physical_device_id", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::get_physical_device_id);

    // vLLM-Ascend custom ops
    // Gemma RmsNorm
    ops.def(
        "npu_gemma_rms_norm(Tensor x, "
                            "Tensor gamma, "
                            "float epsilon=1e-6)"
        "-> (Tensor y ,Tensor rstd)"
        );
    ops.impl("npu_gemma_rms_norm", torch::kPrivateUse1, &vllm_ascend::npu_gemma_rms_norm);

    ops.def(
        "attn_res_fwd(Tensor(b) prefix_sum, Tensor? addend, Tensor(a!) block_residual, "
        "Tensor proj_weight, Tensor norm_weight, float norm_eps, int num_valid_blocks, "
        "Tensor? output_norm_weight=None, float output_norm_eps=1e-5, int block_write_idx=-1, "
        "bool return_materialized=False, bool mix=True, bool optimize_prefill=False) -> (Tensor(c), Tensor(b), Tensor(c))");
    ops.impl("attn_res_fwd", torch::kPrivateUse1, &vllm_ascend::attn_res_fwd);
    ops.def(
        "causal_conv1d_update_packed_qkv_beta(Tensor received, Tensor(a!) conv_state, Tensor weight, "
        "Tensor query_start_loc, Tensor conv_state_indices, Tensor num_accepted_tokens, "
        "int max_query_len) -> (Tensor, Tensor)");
    ops.impl("causal_conv1d_update_packed_qkv_beta", torch::kPrivateUse1,
             &vllm_ascend::causal_conv1d_update_packed_qkv_beta);
    ops.def(
        "attn_res_fwd_with_expert_add(Tensor prefix_sum, Tensor shared, Tensor routed, Tensor(a!) block_residual, "
        "Tensor proj_weight, Tensor norm_weight, float norm_eps, int num_valid_blocks, "
        "Tensor? output_norm_weight=None, float output_norm_eps=1e-5, int block_write_idx=-1, "
        "bool optimize_prefill=False) -> (Tensor, Tensor)");
    ops.impl("attn_res_fwd_with_expert_add", torch::kPrivateUse1, &vllm_ascend::attn_res_fwd_with_expert_add);

    ops.def(
        "dequant_situ_quant(Tensor x, "
        "                   *, Tensor? weight_scale=None, "
        "                   Tensor? activation_scale=None, "
        "                   Tensor? bias=None, "
        "                   Tensor? quant_scale=None, "
        "                   Tensor? quant_offset=None, "
        "                   Tensor? group_index=None, "
        "                   float beta=4.0, "
        "                   float linear_beta=25.0, "
        "                   bool activate_left=True, "
        "                   str quant_mode=\"dynamic\") -> (Tensor y, Tensor scale)");
    ops.impl("dequant_situ_quant", torch::kPrivateUse1, &vllm_ascend::dequant_situ_quant);

    ops.def(
        "gmm_swiglu_oai_mx_quant(Tensor x, Tensor[] weight, Tensor[] weight_scale, Tensor x_scale, "
        "Tensor group_list, int? group_list_type=None, float? clamp_limit=None, float? glu_alpha=None, "
        "float? glu_bias=None, float? dst_type_max=None) -> (Tensor output, Tensor output_scale)");
    ops.impl("gmm_swiglu_oai_mx_quant", torch::kPrivateUse1, &vllm_ascend::gmm_swiglu_oai_mx_quant);

    ops.def(
        "grouped_matmul_situ_quant(Tensor x, Tensor weight, Tensor weight_scale, Tensor? weight_assist_matrix, "
        "Tensor? bias, Tensor x_scale, Tensor? smooth_scale, Tensor group_list, int dequant_mode, "
        "int dequant_dtype, int quant_mode, int group_list_type, int[]? tuning_config, float beta, "
        "float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("grouped_matmul_situ_quant", torch::kPrivateUse1,
             &ascend_kernel::gmm_situ_quant_v2_nd);
    ops.def(
        "grouped_matmul_situ_quant.list(Tensor x, Tensor[] weight, Tensor[] weight_scale, "
        "Tensor[]? weight_assist_matrix, Tensor? bias, Tensor x_scale, Tensor? smooth_scale, "
        "Tensor group_list, int dequant_mode, int dequant_dtype, int quant_mode, int group_list_type, "
        "int[]? tuning_config, float beta, float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("grouped_matmul_situ_quant.list", torch::kPrivateUse1,
             &ascend_kernel::gmm_situ_quant_v2_nd_list);
    ops.def(
        "grouped_matmul_situ_quant_weight_nz(Tensor x, Tensor weight, Tensor weight_scale, "
        "Tensor? weight_assist_matrix, Tensor? bias, Tensor x_scale, Tensor? smooth_scale, "
        "Tensor group_list, int dequant_mode, int dequant_dtype, int quant_mode, int group_list_type, "
        "int[]? tuning_config, float beta, float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("grouped_matmul_situ_quant_weight_nz", torch::kPrivateUse1,
             &ascend_kernel::gmm_situ_quant_v2_nz);
    ops.def(
        "grouped_matmul_situ_quant_weight_nz.list(Tensor x, Tensor[] weight, Tensor[] weight_scale, "
        "Tensor[]? weight_assist_matrix, Tensor? bias, Tensor x_scale, Tensor? smooth_scale, "
        "Tensor group_list, int dequant_mode, int dequant_dtype, int quant_mode, int group_list_type, "
        "int[]? tuning_config, float beta, float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("grouped_matmul_situ_quant_weight_nz.list", torch::kPrivateUse1,
             &ascend_kernel::gmm_situ_quant_v2_nz_list);

    ops.def(
        "gmm1_situ_quant(Tensor x, Tensor weight, Tensor weight_scale, Tensor? weight_assist_matrix, "
        "Tensor? bias, Tensor x_scale, Tensor? smooth_scale, Tensor group_list, int dequant_mode, "
        "int dequant_dtype, int quant_mode, int group_list_type, int[]? tuning_config, float beta, "
        "float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("gmm1_situ_quant", torch::kPrivateUse1,
             &ascend_kernel::gmm1_situ::gmm_situ_quant_v2_nd);
    ops.def(
        "gmm1_situ_quant.list(Tensor x, Tensor[] weight, Tensor[] weight_scale, "
        "Tensor[]? weight_assist_matrix, Tensor? bias, Tensor x_scale, Tensor? smooth_scale, "
        "Tensor group_list, int dequant_mode, int dequant_dtype, int quant_mode, int group_list_type, "
        "int[]? tuning_config, float beta, float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("gmm1_situ_quant.list", torch::kPrivateUse1,
             &ascend_kernel::gmm1_situ::gmm_situ_quant_v2_nd_list);
    ops.def(
        "gmm1_situ_quant_weight_nz(Tensor x, Tensor weight, Tensor weight_scale, "
        "Tensor? weight_assist_matrix, Tensor? bias, Tensor x_scale, Tensor? smooth_scale, "
        "Tensor group_list, int dequant_mode, int dequant_dtype, int quant_mode, int group_list_type, "
        "int[]? tuning_config, float beta, float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("gmm1_situ_quant_weight_nz", torch::kPrivateUse1,
             &ascend_kernel::gmm1_situ::gmm_situ_quant_v2_nz);
    ops.def(
        "gmm1_situ_quant_weight_nz.list(Tensor x, Tensor[] weight, Tensor[] weight_scale, "
        "Tensor[]? weight_assist_matrix, Tensor? bias, Tensor x_scale, Tensor? smooth_scale, "
        "Tensor group_list, int dequant_mode, int dequant_dtype, int quant_mode, int group_list_type, "
        "int[]? tuning_config, float beta, float linear_beta) -> (Tensor output, Tensor output_scale)");
    ops.impl("gmm1_situ_quant_weight_nz.list", torch::kPrivateUse1,
             &ascend_kernel::gmm1_situ::gmm_situ_quant_v2_nz_list);

#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
    ops.def(
        "ds_sample(Tensor logits, int top_k, Tensor temperatures, Tensor top_p, "
        "Tensor? uniform=None, int filtered_cap=1024, int splits=0, Tensor? seeds=None, "
        "Tensor? positions=None, Tensor? expanded_idx_mapping=None, int rng_draw_index=0, "
        "int rng_stream_id=0, bool is_drafting=False, bool index_params_by_mapping=False, "
        "Tensor? top_k_per_row=None, bool out_int64=True) -> (Tensor sampled, Tensor probs)");
    ops.impl("ds_sample", torch::kPrivateUse1, &vllm_ascend::ds_sample);

    // LoRA kernels update y in place. A void return lets AOTAutograd functionalize the write.
    ops.def("bgmv_shrink(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y, float scale) -> ()");
    ops.impl("bgmv_shrink", torch::kPrivateUse1, &vllm_ascend::bgmv_shrink);

    ops.def(
        "bgmv_expand(Tensor x, Tensor weight, Tensor indices, Tensor(a!) y,"
        "            int slice_offset, int slice_size) -> ()");
    ops.impl("bgmv_expand", torch::kPrivateUse1, &vllm_ascend::bgmv_expand);

    ops.def("sgmv_shrink(Tensor x, Tensor weight, Tensor lora_indices, Tensor seq_len, Tensor(a!) y, float scale) -> ()");
    ops.impl("sgmv_shrink", torch::kPrivateUse1, &vllm_ascend::sgmv_shrink);

    ops.def(
        "sgmv_expand(Tensor x, Tensor weight, Tensor lora_indices, Tensor seq_len, Tensor(a!) y,"
        "            int slice_offset, int slice_size) -> ()");
    ops.impl("sgmv_expand", torch::kPrivateUse1, &vllm_ascend::sgmv_expand);

    ops.def("swap_blocks(Tensor! x, Tensor! y, Tensor z) -> ()");
    ops.impl("swap_blocks", torch::kPrivateUse1, &vllm_ascend::swap_blocks);
#endif

    // swap_blocks_batch takes CPU tensors (int64 pointer/size arrays), not NPU
    // tensors, so dispatch must be registered on the CPU backend. The function
    // internally submits async memcpy on the current NPU stream.
    ops.def("swap_blocks_batch(Tensor x, Tensor y, Tensor z, int direction, bool prefer_small_async=False) -> ()");
    ops.impl("swap_blocks_batch", torch::kCPU, &vllm_ascend::swap_blocks_batch);

#ifdef VLLM_ASCEND_ENABLE_SPARSE_KV_OFFLOAD
    ops.def("sparse_kv_warmup_lru_resident_threads(int requested_threads) -> int");
    ops.impl("sparse_kv_warmup_lru_resident_threads", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::warmup_lru_resident_threads);

    ops.def("sparse_kv_lru_resident_compact_with_plan_stable_rows(int req_ids_ptr, int last_req_ids_ptr, "
            "int topk_indices_ptr, int stable_prefix_lens_ptr, int slot_to_token_ptr, int lru_slots_ptr, "
            "int current_slots_ptr, int miss_count_ptr, int miss_tokens_ptr, int miss_slots_ptr, "
            "int token_mark_workspace_ptr, int token_pos_workspace_ptr, int slot_workspace_ptr, "
            "int miss_position_workspace_ptr, int epochs_ptr, int physical_row_workspace_ptr, "
            "int physical_row_capacity, int encoded_plan_ptr, int encoded_plan_stride, int num_reqs, "
            "int topk, int capacity, int max_token, int workspace_threads, int requested_threads, "
            "int visible_seq_lens_ptr) -> ()");
    ops.impl("sparse_kv_lru_resident_compact_with_plan_stable_rows", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::lru_resident_compact_with_plan_stable_rows);

    ops.def("sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows(int req_ids_ptr, int last_req_ids_ptr, "
            "int topk_indices_ptr, int stable_prefix_lens_ptr, int slot_to_token_ptr, int lru_slots_ptr, "
            "int current_slots_ptr, int miss_count_ptr, int miss_tokens_ptr, int miss_slots_ptr, "
            "int token_mark_workspace_ptr, int token_pos_workspace_ptr, int slot_workspace_ptr, "
            "int miss_position_workspace_ptr, int epochs_ptr, int physical_row_workspace_ptr, "
            "int physical_row_capacity, int encoded_plan_ptr, int encoded_plan_stride, int num_reqs, "
            "int topk, int capacity, int max_token, int workspace_threads, int requested_threads, "
            "int visible_seq_lens_ptr) -> ()");
    ops.impl("sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows",
             c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::enqueue_lru_resident_compact_with_plan_stable_rows);

    ops.def("sparse_kv_restore_bfloat16_tensor(int ptr_val, int[] shape) -> Tensor");
    ops.impl("sparse_kv_restore_bfloat16_tensor", c10::DispatchKey::CompositeExplicitAutograd,
             [](int64_t ptr_val, const std::vector<int64_t>& shape) {
                 TORCH_CHECK(ptr_val != 0, "restore_bfloat16_tensor requires a non-zero pointer");
                 auto options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU);
                 return at::from_blob(reinterpret_cast<void*>(ptr_val), shape, options);
             });

    ops.def("sparse_kv_restore_int16_tensor(int ptr_val, int[] shape) -> Tensor");
    ops.impl("sparse_kv_restore_int16_tensor", c10::DispatchKey::CompositeExplicitAutograd,
             [](int64_t ptr_val, const std::vector<int64_t>& shape) {
                 TORCH_CHECK(ptr_val != 0, "restore_int16_tensor requires a non-zero pointer");
                 auto options = torch::TensorOptions().dtype(torch::kInt16).device(torch::kCPU);
                 return at::from_blob(reinterpret_cast<void*>(ptr_val), shape, options);
             });
#endif

    ops.def("supports_eccpu_offload() -> bool");
    ops.impl("supports_eccpu_offload", c10::DispatchKey::CompositeExplicitAutograd,
             &vllm_ascend::supports_eccpu_offload);
    ops.def("register_pinned_host_mmap(Tensor x) -> ()");
    ops.impl("register_pinned_host_mmap", torch::kCPU,
             &vllm_ascend::register_pinned_host_mmap);
    ops.def("unregister_pinned_host_mmap(Tensor x) -> ()");
    ops.impl("unregister_pinned_host_mmap", torch::kCPU,
             &vllm_ascend::unregister_pinned_host_mmap);
    ops.def("device_print(str msg) -> ()");
    ops.impl("device_print", c10::DispatchKey::CompositeExplicitAutograd,
             static_cast<void (*)(c10::string_view)>(&vllm_ascend::device_print));

    ops.def("device_print_tensor(Tensor tensor) -> ()");
    ops.impl("device_print_tensor", c10::DispatchKey::CompositeExplicitAutograd,
             static_cast<void (*)(const at::Tensor&)>(&vllm_ascend::device_print));


    ops.def(
        "grouped_matmul_swiglu_quant(Tensor x, Tensor weight, Tensor weight_scale, Tensor x_scale,"
        "                            Tensor group_list, *, Tensor? bias=None,"
        "                            Tensor? offset=None, float swiglu_limit=0.0) ->"
        "                            (Tensor output, Tensor output_scale, Tensor output_offset)");
    ops.impl("grouped_matmul_swiglu_quant", torch::kPrivateUse1, &vllm_ascend::grouped_matmul_swiglu_quant);

    ops.def(
        "grouped_matmul_swiglu_quant_weight_nz(Tensor x, Tensor weight, Tensor weight_scale, Tensor x_scale,"
        "                                      Tensor group_list, *, Tensor? bias=None,"
        "                                      Tensor? offset=None, float swiglu_limit=0.0) -> "
        "                                      (Tensor output, Tensor output_scale, Tensor output_offset)");
    ops.impl("grouped_matmul_swiglu_quant_weight_nz", torch::kPrivateUse1, &vllm_ascend::grouped_matmul_swiglu_quant_weight_nz);

    ops.def(
        "grouped_matmul_swiglu_quant_weight_nz_tensor_list(Tensor x, Tensor[] weight, Tensor[] weight_scale, Tensor x_scale,"
        "                                                  Tensor group_list, *,"
        "                                                  Tensor? bias=None, Tensor? offset=None, float swiglu_limit=0.0) ->"
        "                                                  (Tensor output, Tensor output_scale, Tensor output_offset)"
    );
    ops.impl("grouped_matmul_swiglu_quant_weight_nz_tensor_list", torch::kPrivateUse1, &vllm_ascend::grouped_matmul_swiglu_quant_weight_nz_tensor_list);

    ops.def(
        "grouped_matmul_swiglu_quant_v2(Tensor x, Tensor[] weight, Tensor[] weight_scale, Tensor x_scale,  Tensor group_list,  Tensor? smooth_scale=None,"
        "                                                   Tensor[]? weight_assist_matrix=None, Tensor? bias=None, int? dequant_mode=0, int? dequant_dtype=0, int? quant_mode=0,"
        "                                                 int? quant_dtype=0, bool transpose_weight=False, int group_list_type=0, int[2] tuning_config=[],float swiglu_limit=0.0) ->"
        "                                                  (Tensor output, Tensor output_scale)"
    );
    ops.impl("grouped_matmul_swiglu_quant_v2", torch::kPrivateUse1, &vllm_ascend::grouped_matmul_swiglu_quant_v2);

    // fused_quant_lightning_indexer_manage (nanovllm fused_li_manage_mtp port, quantized C8 variant)
    ops.def(
        "npu_fused_quant_lightning_indexer_manage(Tensor index_weights, Tensor query_dequant_scale, "
        "Tensor query, Tensor index_key_dequant_scale, Tensor index_key_cache, "
        "Tensor index_block_table, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_key, Tensor offload_seq_lengths_key, "
        "Tensor num_cache_tokens, Tensor request_state, Tensor req_pool_entries, "
        "Tensor(a!) cache_slots_pool, Tensor(b!) topk_src_ids, "
        "Tensor(c!) topk_dst_slots, Tensor(d!) topk_miss_counts, "
        "Tensor(e!) miss_src_ids, Tensor(f!) miss_dst_slots, "
        "Tensor(g!) miss_counts) -> ()"
    );
    ops.impl("npu_fused_quant_lightning_indexer_manage", torch::kPrivateUse1,
             &vllm_ascend::npu_fused_quant_lightning_indexer_manage);

    ops.def(
        "npu_sparse_flash_attention(Tensor query, Tensor key, Tensor value,"
        "                           Tensor sparse_indices, float scale_value, *,"
        "                           Tensor? block_table=None, Tensor? actual_seq_lengths_query=None,"
        "                           Tensor? actual_seq_lengths_kv=None, Tensor? query_rope=None,"
        "                           Tensor? key_rope=None, int sparse_block_size=1,"
        "                           str layout_query='BSND', str layout_kv='BSND',"
        "                           int sparse_mode=3, int pre_tokens=9223372036854775807,"
        "                           int next_tokens=9223372036854775807, int attention_mode=2,"
        "                           bool return_softmax_lse=False) -> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)"
    );
    ops.impl("npu_sparse_flash_attention", torch::kPrivateUse1, &vllm_ascend::npu_sparse_flash_attention);

    ops.def(
        "npu_generic_block_sparse_attention_metadata(Tensor sparse_block_idx, Tensor sparse_block_count, "
        "int num_heads_q, int num_heads_kv, int head_dim, int[] block_shape, *, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_kv=None, Tensor? seqused_q=None, "
        "Tensor? seqused_kv=None, int max_seqlen_q=-1, int max_seqlen_kv=-1, "
        "str layout_q='TND', str layout_kv='PA_BBND', int layout_sparse_pattern=4, "
        "int mask_mode=1, int quant_mode=0, int softmax_precision=1, int win_left=-1, "
        "int win_right=-1, int residual_block_mode=0, bool is_consistent_topk=False) -> Tensor"
    );
    ops.impl("npu_generic_block_sparse_attention_metadata", torch::kPrivateUse1,
             &vllm_ascend::npu_generic_block_sparse_attention_metadata);

    ops.def(
        "npu_quant_sparse_lightning_indexer_metadata(int num_heads_q, int num_heads_k, int head_dim, int topk, "
        "int quant_mode, *, Tensor candidate_block_length, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, "
        "Tensor? seqused_q=None, Tensor? seqused_k=None, Tensor? cmp_residual_k=None, int batch_size=0, "
        "int max_seqlen_q=0, int max_seqlen_k=0, str layout_q='TND', str layout_k='PA_BBND', "
        "int mask_mode=3, int cmp_ratio=1) -> Tensor"
    );
    ops.impl("npu_quant_sparse_lightning_indexer_metadata", torch::kPrivateUse1,
             &vllm_ascend::npu_quant_sparse_lightning_indexer_metadata_npu);

    ops.def(
        "npu_quant_lightning_indexer_v2_metadata(int num_heads_q, int num_heads_k, int head_dim, int topk, "
        "int quant_mode, *, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, "
        "Tensor? seqused_k=None, Tensor? cmp_residual_k=None, Tensor? causal_seqlens_kv_global=None, "
        "int batch_size=0, int max_seqlen_q=0, int max_seqlen_k=0, str layout_q='TND', str layout_k='PA_BBND', "
        "int mask_mode=3, int cmp_ratio=1, int enable_dcp=0, int cp_world=1, int cp_rank=0, "
        "int cp_kv_cache_interleave_size=1, str device='npu') -> Tensor"
    );
    ops.impl("npu_quant_lightning_indexer_v2_metadata", torch::kPrivateUse1,
             &vllm_ascend::npu_quant_lightning_indexer_v2_metadata_npu);
    ops.def(
        "npu_quant_lightning_indexer_local_candidates(Tensor query, Tensor key, Tensor weights, "
        "Tensor query_dequant_scale, Tensor key_dequant_scale, Tensor cu_seqlens_q, Tensor seqused_k, "
        "Tensor block_table, Tensor local_visible_lengths, Tensor metadata, int topk=2048) -> (Tensor, Tensor)"
    );
    ops.impl("npu_quant_lightning_indexer_local_candidates", torch::kPrivateUse1,
             &vllm_ascend::qli_v2::QuantLightningIndexerLocalCandidates);
    ops.impl("npu_quant_lightning_indexer_local_candidates", torch::kMeta,
             &vllm_ascend::qli_v2::QuantLightningIndexerLocalCandidates);

    ops.def(
        "npu_quant_lightning_indexer_v3(Tensor query, Tensor key, Tensor weights, "
        "Tensor query_dequant_scale, Tensor key_dequant_scale, int topk, int quant_mode, *, "
        "Tensor? candidate_topk_index=None, Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, "
        "Tensor? seqused_q=None, Tensor? seqused_k=None, Tensor? cmp_residual_k=None, "
        "Tensor? block_table=None, Tensor? output_idx_offset=None, Tensor? metadata=None, "
        "int max_seqlen_q=-1, str layout_q='TND', str layout_k='PA_BBND', int mask_mode=3, "
        "int cmp_ratio=1, int candidate_mode=3, int candidate_topk_blocks=2048, "
        "int candidate_block_size=8, bool enable_dcp=False, int cp_world=1, int cp_rank=0, "
        "int cp_kv_cache_interleave_size=1, Tensor? causal_seqlens_kv_global=None, "
        "Tensor? candidate_block_length=None, int return_value=0)"
        " -> (Tensor, Tensor, Tensor, Tensor)"
    );
    ops.impl("npu_quant_lightning_indexer_v3", torch::kPrivateUse1,
             &vllm_ascend::qli_v2::QuantLightningIndexerCandidate);
    ops.impl("npu_quant_lightning_indexer_v3", torch::kMeta,
             &vllm_ascend::qli_v2::QuantLightningIndexerCandidate);

    ops.def(
        "npu_sparse_flash_mla_metadata(int num_heads_q, int num_heads_kv, int head_dim, *, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
        "Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
        "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
        "int batch_size=0, int max_seqlen_q=0, int max_seqlen_ori_kv=0, int max_seqlen_cmp_kv=0, "
        "int ori_topk=0, int cmp_topk=0, int cmp_ratio=0, int ori_mask_mode=0, int cmp_mask_mode=0, "
        "int ori_win_left=-1, int ori_win_right=-1, str layout_q='BSND', str layout_kv='BSND', "
        "bool has_ori_kv=True, bool has_cmp_kv=True) -> Tensor"
    );
    ops.impl("npu_sparse_flash_mla_metadata", torch::kPrivateUse1,
             &vllm_ascend::npu_sparse_flash_mla_metadata);

    ops.def(
        "npu_sparse_flash_mla(Tensor q, *, Tensor? ori_kv=None, Tensor? cmp_kv=None, "
        "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
        "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
        "Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
        "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
        "Tensor? sinks=None, Tensor? metadata=None, float softmax_scale=1.0, int cmp_ratio=0, "
        "int ori_mask_mode=0, int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1, "
        "str layout_q='BSND', str layout_kv='BSND', int topk_value_mode=1, "
        "bool return_softmax_lse=False) -> (Tensor, Tensor)"
    );
    ops.impl("npu_sparse_flash_mla", torch::kPrivateUse1,
             &vllm_ascend::npu_sparse_flash_mla);

    ops.def("npu_hy4_kv_quant_sparse_flash_attention(Tensor query, Tensor kv, Tensor indices, Tensor sinks, "
            "float scale, Tensor? actual_seq_lengths_kv=None, Tensor? dfly_kv=None, *, Tensor? block_table=None) -> Tensor");
    ops.impl("npu_hy4_kv_quant_sparse_flash_attention", torch::kPrivateUse1, &vllm_ascend::npu_hy4_kv_quant_sparse_flash_attention);

    ops.def(
        "npu_sparse_flash_mla_int8_kv(Tensor q, *, Tensor? ori_kv=None, Tensor? cmp_kv=None, "
        "Tensor? ori_sparse_indices=None, Tensor? cmp_sparse_indices=None, "
        "Tensor? ori_block_table=None, Tensor? cmp_block_table=None, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_ori_kv=None, Tensor? cu_seqlens_cmp_kv=None, "
        "Tensor? seqused_q=None, Tensor? seqused_ori_kv=None, Tensor? seqused_cmp_kv=None, "
        "Tensor? cmp_residual_kv=None, Tensor? ori_topk_length=None, Tensor? cmp_topk_length=None, "
        "Tensor? sinks=None, Tensor? metadata=None, float softmax_scale=1.0, int cmp_ratio=0, "
        "int ori_mask_mode=0, int cmp_mask_mode=0, int ori_win_left=-1, int ori_win_right=-1, "
        "str layout_q='TND', str layout_kv='PA_BBND', int topk_value_mode=1, "
        "bool return_softmax_lse=False) -> (Tensor, Tensor)"
    );
    ops.impl("npu_sparse_flash_mla_int8_kv", torch::kPrivateUse1,
             &vllm_ascend::npu_sparse_flash_mla_int8_kv);

    ops.def(
        "npu_kv_quant_sparse_flash_attention_vllm(Tensor query, Tensor key, Tensor value,"
        "                                    Tensor sparse_indices, float scale_value, *,"
        "                                    int key_quant_mode=1, int value_quant_mode=1,"
        "                                    Tensor? key_dequant_scale=None,"
        "                                    Tensor? value_dequant_scale=None,"
        "                                    Tensor? block_table=None,"
        "                                    Tensor? actual_seq_lengths_query=None,"
        "                                    Tensor? actual_seq_lengths_kv=None,"
        "                                    int sparse_block_size=1,"
        "                                    str layout_query='BSND', str layout_kv='BSND',"
        "                                    int sparse_mode=3,"
        "                                    int pre_tokens=9223372036854775807,"
        "                                    int next_tokens=9223372036854775807,"
        "                                    int attention_mode=2,"
        "                                    int quant_scale_repo_mode=1,"
        "                                    int tile_size=128,"
        "                                    int rope_head_dim=64,"
        "                                    bool return_softmax_lse=False)"
        " -> (Tensor attention_out, Tensor softmax_max, Tensor softmax_sum)"
    );
    ops.impl("npu_kv_quant_sparse_flash_attention_vllm", torch::kPrivateUse1,
             &vllm_ascend::npu_kv_quant_sparse_flash_attention_vllm);

    ops.def("npu_fused_sparse_attention_overlap.c8(Tensor query, Tensor(a!) key, Tensor sparse_indices, "
            "Tensor hisparse_host_cache, Tensor hisparse_plan, Tensor actual_seq_lengths_query, "
            "Tensor actual_seq_lengths_kv, float scale_value) -> (Tensor, Tensor, Tensor)");
    ops.impl("npu_fused_sparse_attention_overlap.c8", torch::kPrivateUse1,
             &vllm_ascend::npu_fused_sparse_attention_overlap_c8);

    // Callers consume out and expert_token_nums directly. Register only the writes for AOTAutograd.
    ops.def(
        "dispatch_ffn_combine(Tensor x, Tensor[] weight1, Tensor[] weight2, Tensor expert_idx,"
        "                     Tensor[] scale1, Tensor[] scale2, Tensor[] bias1, Tensor[] bias2, Tensor probs, str group,"
        "                     int max_output_size, Tensor(a!) out, Tensor(b!) expert_token_nums,"
        "                     Tensor? x_active_mask=None, float swiglu_limit=1000000.0, int world_size=0) -> ()"
    );
    ops.impl("dispatch_ffn_combine", torch::kPrivateUse1, &vllm_ascend::dispatch_ffn_combine);

    ops.def(
        "npu_add_rms_norm_bias(Tensor x1, "
                            "Tensor x2, "
                            "Tensor gamma, "
                            "Tensor? beta=None, "
                            "float epsilon=1e-6)"
        "-> (Tensor y ,Tensor rstd, Tensor x)"
        );
    ops.impl("npu_add_rms_norm_bias", torch::kPrivateUse1, &vllm_ascend::npu_add_rms_norm_bias);

    ops.def(
        "npu_rms_norm_cast(Tensor x, Tensor gamma, float epsilon=1e-6)"
        " -> (Tensor y, Tensor y_fp32)"
    );
    ops.impl("npu_rms_norm_cast", torch::kPrivateUse1, &vllm_ascend::npu_rms_norm_cast);

    ops.def("fast_concat_qkv_beta(Tensor qkv, Tensor beta) -> Tensor");
    ops.impl("fast_concat_qkv_beta", torch::kPrivateUse1, &vllm_ascend::fastConcatQkvBeta);
    ops.def("fused_transpose_gated_rmsnorm(Tensor x, Tensor received_gate, Tensor weight, "
            "int num_actual_tokens, float eps, bool is_silu=False) -> Tensor");
    ops.def("fused_transpose_gated_rmsnorm.out(Tensor(a) x, Tensor received_gate, Tensor weight, "
            "int num_actual_tokens, float eps, bool is_silu, Tensor(a!) out) -> Tensor(a!)");
    ops.impl("fused_transpose_gated_rmsnorm.out", torch::kPrivateUse1, &vllm_ascend::fusedTransposeGatedRmsnormImpl);
    ops.impl("fused_transpose_gated_rmsnorm", torch::kPrivateUse1, &vllm_ascend::fusedTransposeGatedRmsnorm);
    ops.def("mega_post_sfa_gate(Tensor attn_out, Tensor gate_raw, int t_local, int tp_size, int chunk_size, int gate_cap, int o_cap) -> Tensor");
    ops.impl("mega_post_sfa_gate", torch::kPrivateUse1, &vllm_ascend::megaPostSfaGate);

    ops.def(
        "transpose_kv_cache_by_block(Tensor[] kCache, Tensor[] vCache, Tensor blockIDs, int blockSize, int headNum, int headDim, int splitNum, int layerNum) -> ()"
    );
    ops.impl("transpose_kv_cache_by_block", torch::kPrivateUse1, &vllm_ascend::transpose_kv_cache_by_block);

    ops.def(
        "npu_scatter_pa_kv_cache(Tensor key, Tensor value, "
        "Tensor(a!) key_cache, Tensor(b!) value_cache, Tensor slot_mapping, *, "
        "str cache_mode='Norm', str scatter_mode='None') -> ()"
    );
    ops.impl("npu_scatter_pa_kv_cache", torch::kPrivateUse1,
             &vllm_ascend::npu_scatter_pa_kv_cache);

    ops.def(
        "moe_gating_top_k_hash("
        "Tensor x, "
        "int k, "
        "Tensor? bias=None, "
        "Tensor? input_ids=None, "
        "Tensor? tid2eid=None, "
        "int k_group=1, "
        "int group_count=1, "
        "float routed_scaling_factor=1.0, "
        "float eps=1e-20, "
        "int group_select_mode=0, "
        "int renorm=0, "
        "int norm_type=0, "
        "bool out_flag=False, "
        "Tensor? bias_vl=None, "
        "int image_sentinel_lo=129257, "
        "int image_sentinel_count=5, "
        "Tensor? expert_replica_routing_table=None"
        ") -> (Tensor y, Tensor expert_idx, Tensor out)"
        );
    ops.impl("moe_gating_top_k_hash", torch::kPrivateUse1,&vllm_ascend::moe_gating_top_k_hash);

    ops.def(
        "compressor("
            "Tensor x, Tensor wkv, Tensor wgate, "
            "Tensor(a!) state_cache, Tensor ape, Tensor norm_weight, "
            "Tensor rope_sin, Tensor rope_cos, "
            "Tensor? state_block_table, Tensor? cu_seqlens, "
            "Tensor? seqused, Tensor? start_pos, "
            "int rope_head_dim, int cmp_ratio, int coff, "
            "float norm_eps, int rotary_mode, int cache_mode"
        ") -> Tensor"
        );
    ops.impl("compressor", torch::kPrivateUse1, &vllm_ascend::compressor);

    ops.def(
        "compressor_metadata("
            "Tensor rope_cos, Tensor rope_sin, "
            "Tensor cu_seqlens, Tensor start_pos, Tensor kv_block_table, "
            "int kv_block_size, int slot_mapping_format, int compress_ratio, int num_compressed_tokens, "
            "int num_reqs_actual"
        ") -> (Tensor, Tensor, Tensor)"
        );
    ops.impl("compressor_metadata", torch::kPrivateUse1, &vllm_ascend::compressor_metadata);

    ops.def(
        "compressor_metadata_out("
            "Tensor rope_cos, Tensor rope_sin, "
            "Tensor cu_seqlens, Tensor start_pos, Tensor kv_block_table, "
            "int kv_block_size, int slot_mapping_format, int compress_ratio, int num_reqs_actual, "
            "Tensor(a!) compress_cos, Tensor(b!) compress_sin, Tensor(c!) slot_mapping"
        ") -> (Tensor(a!), Tensor(b!), Tensor(c!))"
        );
    ops.impl("compressor_metadata_out", torch::kPrivateUse1, &vllm_ascend::compressor_metadata_out);

    ops.def(
        "npu_quant_lightning_indexer_v2("
            "Tensor query, Tensor key, Tensor weights, "
            "Tensor query_dequant_scale, Tensor key_dequant_scale, "
            "int topk, int quant_mode, *, "
            "Tensor? cu_seqlens_q=None, "
            "Tensor? cu_seqlens_k=None, "
            "Tensor? seqused_q=None, "
            "Tensor? seqused_k=None, "
            "Tensor? cmp_residual_k=None, "
            "Tensor? block_table=None, "
            "Tensor? output_idx_offset=None, "
            "Tensor? metadata=None, "
            "int max_seqlen_q=-1, "
            "str layout_q=\"TND\", str layout_k=\"PA_BBND\", "
            "int mask_mode=3, int cmp_ratio=4, int return_value=0, "
            "bool enable_dcp=False, int cp_world=1, int cp_rank=0, int cp_kv_cache_interleave_size=1, "
            "Tensor? causal_seqlens_kv_global=None, bool initialize_outputs=True"
        ") -> (Tensor sparse_indices, Tensor sparse_values)"
        );
    ops.impl("npu_quant_lightning_indexer_v2", torch::kPrivateUse1,
             &vllm_ascend::npu_quant_lightning_indexer_v2_compat_npu);

    ops.def(
        "npu_sparse_attn_sharedkv("
            "Tensor q, *, "
            "Tensor? ori_kv=None, "
            "Tensor? cmp_kv=None, "
            "Tensor? ori_sparse_indices=None, "
            "Tensor? cmp_sparse_indices=None, "
            "Tensor? ori_block_table=None, "
            "Tensor? cmp_block_table=None, "
            "Tensor? cu_seqlens_q=None, "
            "Tensor? cu_seqlens_ori_kv=None, "
            "Tensor? cu_seqlens_cmp_kv=None, "
            "Tensor? seqused_q=None, "
            "Tensor? seqused_kv=None, "
            "Tensor? sinks=None, "
            "Tensor? metadata=None, "
            "float softmax_scale=0, "
            "int cmp_ratio=0, "
            "int ori_mask_mode=4, "
            "int cmp_mask_mode=3, "
            "int ori_win_left=128, "
            "int ori_win_right=0, "
            "str layout_q=\"BSND\", "
            "str layout_kv=\"PA_ND\", "
            "bool return_softmax_lse=False"
        ") -> (Tensor out, Tensor softmax_lse)"
        );
    ops.impl("npu_sparse_attn_sharedkv", torch::kPrivateUse1, &vllm_ascend::npu_sparse_attn_sharedkv_npu);

    ops.def(
        "npu_sparse_attn_sharedkv_metadata("
            "int num_heads_q, "
            "int num_heads_kv, "
            "int head_dim, "
            "Tensor? cu_seqlens_q=None, "
            "Tensor? cu_seqlens_ori_kv=None, "
            "Tensor? cu_seqlens_cmp_kv=None, "
            "Tensor? seqused_q=None, "
            "Tensor? seqused_kv=None, "
            "int batch_size=0, "
            "int max_seqlen_q=0, "
            "int max_seqlen_kv=0, "
            "int ori_topk=0, "
            "int cmp_topk=0, "
            "int cmp_ratio=4, "
            "int ori_mask_mode=4, "
            "int cmp_mask_mode=3, "
            "int ori_win_left=128, "
            "int ori_win_right=0, "
            "str layout_q=\"BSND\", "
            "str layout_kv=\"PA_ND\", "
            "bool has_ori_kv=True, "
            "bool has_cmp_kv=True, "
            "str device=\"npu\""
        ") -> (Tensor metadata)"
        );
    ops.impl("npu_sparse_attn_sharedkv_metadata", torch::kPrivateUse1, &vllm_ascend::npu_sparse_attn_sharedkv_metadata_npu);

    ops.def(
          "npu_hc_post("
            "Tensor x, "
            "Tensor residual, "
            "Tensor post, "
            "Tensor comb"
        ") -> (Tensor out)"
        );
    ops.impl("npu_hc_post", torch::kPrivateUse1, &vllm_ascend::npu_hc_post_npu);

    ops.def(
        "npu_hc_pre_v2("
            "Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, "
            "int hc_mult, int hc_sinkhorn_iters, "
            "float norm_eps, float hc_eps"
        ") -> (Tensor y, Tensor post, Tensor comb_frag)"
        );
    ops.impl("npu_hc_pre_v2", torch::kPrivateUse1, &vllm_ascend::npu_hc_pre_v2_npu);

    ops.def(
        "npu_hc_pre_v3("
            "Tensor x, Tensor hc_fn, Tensor hc_scale, Tensor hc_base, Tensor? pre_mix=None, *, "
            "int hc_mult=4, int hc_sinkhorn_iters=20, "
            "float norm_eps=1e-6, float hc_eps=1e-6"
        ") -> (Tensor y, Tensor post, Tensor comb_frag, Tensor pre)"
        );
    ops.impl("npu_hc_pre_v3", torch::kPrivateUse1, &vllm_ascend::npu_hc_pre_v3_npu);

    ops.def(
        "npu_hc_post_pre_norm(Tensor attn_out, Tensor residual, Tensor attn_post, Tensor attn_comb, Tensor attn_pre, "
        "Tensor ffn_hc_fn, Tensor ffn_hc_scale, Tensor ffn_hc_base, Tensor ffn_norm_weight, *, "
        "int hc_sinkhorn_iters=20, float hc_eps=1e-6, float hc_norm_eps=1e-6, float ffn_norm_eps=1e-6, "
        "bool return_fp32=True) "
        "-> (Tensor y, Tensor? y_fp32, Tensor new_residual, Tensor ffn_post, Tensor ffn_comb, Tensor ffn_pre)");
    ops.impl("npu_hc_post_pre_norm", torch::kPrivateUse1, &vllm_ascend::npu_hc_post_pre_norm_npu);

    ops.def(
        "inplace_partial_rotary_mul("
            "Tensor(a!) x, Tensor r1, Tensor r2, str rotary_mode, int[] partial_slice, bool negate_sin=False"
        ") -> ()"
    );
    ops.impl("inplace_partial_rotary_mul", torch::kPrivateUse1, &vllm_ascend::inplace_partial_rotary_mul_npu);

    ops.def(
        "npu_rms_norm_dynamic_quant("
            "Tensor x, "
            "Tensor gamma, "
            "Tensor? smooth_scale=None, "
            "Tensor? beta=None, "
            "float epsilon=1e-6"
        ") -> (Tensor y_out, Tensor scale_out)"
        );
    ops.impl("npu_rms_norm_dynamic_quant", torch::kPrivateUse1, &vllm_ascend::npu_rms_norm_dynamic_quant_npu);

    ops.def(
        "kv_compress_epilog_v2(Tensor(a!) cache, Tensor x, Tensor slot_mapping, *, "
        "int quant_group_size=32, str quant_mode='mxfp8_bf16', "
        "bool round_scale=True, float x_scale=1.0) -> ()"
    );
    ops.impl("kv_compress_epilog_v2", torch::kPrivateUse1,
             &vllm_ascend::kv_compress_v2::KvCompressEpilogV2Npu);

    ops.def(
        "npu_kv_quant_sparse_attn_sharedkv("
            "Tensor q, "
            "int kv_quant_mode, "
            "Tensor? ori_kv=None, "
            "Tensor? cmp_kv=None, "
            "Tensor? ori_sparse_indices=None, "
            "Tensor? cmp_sparse_indices=None, "
            "Tensor? ori_block_table=None, "
            "Tensor? cmp_block_table=None, "
            "Tensor? cu_seqlens_q=None, "
            "Tensor? cu_seqlens_ori_kv=None, "
            "Tensor? cu_seqlens_cmp_kv=None, "
            "Tensor? seqused_q=None, "
            "Tensor? seqused_kv=None, "
            "Tensor? sinks=None, "
            "Tensor? metadata=None, "
            "int tile_size=0, "
            "int rope_head_dim=0, "
            "float softmax_scale=0.0, "
            "int cmp_ratio=0, "
            "int ori_mask_mode=4, "
            "int cmp_mask_mode=3, "
            "int ori_win_left=127, "
            "int ori_win_right=0, "
            "str layout_q='BSND', "
            "str layout_kv='PA_ND', "
            "bool return_softmax_lse=False"
        ") -> (Tensor out, Tensor softmax_lse)"
    );
    ops.impl("npu_kv_quant_sparse_attn_sharedkv", torch::kPrivateUse1,
             &vllm_ascend::npu_kv_quant_sparse_attn_sharedkv_npu);

    ops.def(
        "npu_kv_quant_sparse_attn_sharedkv_metadata("
            "int num_heads_q, "
            "int num_heads_kv, "
            "int head_dim, "
            "int kv_quant_mode, "
            "Tensor? cu_seqlens_q=None, "
            "Tensor? cu_seqlens_ori_kv=None, "
            "Tensor? cu_seqlens_cmp_kv=None, "
            "Tensor? seqused_q=None, "
            "Tensor? seqused_kv=None, "
            "int batch_size=0, "
            "int max_seqlen_q=0, "
            "int max_seqlen_kv=0, "
            "int ori_topk=0, "
            "int cmp_topk=0, "
            "int tile_size=0, "
            "int rope_head_dim=0, "
            "int cmp_ratio=-1, "
            "int ori_mask_mode=4, "
            "int cmp_mask_mode=3, "
            "int ori_win_left=127, "
            "int ori_win_right=0, "
            "str layout_q='BSND', "
            "str layout_kv='PA_ND', "
            "bool has_ori_kv=True, "
            "bool has_cmp_kv=True, "
            "str device='npu'"
        ") -> Tensor"
    );
    ops.impl("npu_kv_quant_sparse_attn_sharedkv_metadata", torch::kPrivateUse1,
             &vllm_ascend::npu_kv_quant_sparse_attn_sharedkv_metadata_npu);

    ops.def(
        "npu_swiglu_group_quant(Tensor x, Tensor? topk_weight, Tensor? group_index, "
        "                       ScalarType dst_type=39, "
        "                       int quant_mode=1, int group_size=128, "
        "                       bool round_scale=False, bool ue8m0_scale=False, "
        "                       bool output_origin=False, int group_list_type=0, "
        "                       float clamp_value=0.0) "
        "-> (Tensor y, Tensor scale, Tensor y_origin)");
    ops.impl("npu_swiglu_group_quant", torch::kPrivateUse1, &vllm_ascend::npu_swiglu_group_quant_npu);

    ops.def(
        "indexer_compress_epilog_v2("
            "Tensor(a!) indexer_compress_cache, "
            "Tensor x, "
            "Tensor slot_mapping, "
            "int layout=2"
        ") -> ()"
    );
    ops.impl("indexer_compress_epilog_v2", torch::kPrivateUse1,
             &vllm_ascend::indexer_compress_epilog_v2_npu);

    ops.def(
        "npu_dequant_swiglu_quant("
            "Tensor x, *, "
            "Tensor? weight_scale=None, "
            "Tensor? activation_scale=None, "
            "Tensor? bias=None, "
            "Tensor? quant_scale=None, "
            "Tensor? quant_offset=None, "
            "Tensor? group_index=None, "
            "bool activate_left=True, "
            "int quant_mode=0, "
            "int swiglu_mode=0, "
            "float clamp_limit=0.0, "
            "float glu_alpha=1.0, "
            "float glu_bias=0.0"
        ") -> (Tensor y, Tensor scale)"
    );
    ops.impl("npu_dequant_swiglu_quant", torch::kPrivateUse1, &vllm_ascend::npu_dequant_swiglu_quant);

    ops.def(
        "npu_scatter_nd_update_sk("
                "Tensor(a!) var, Tensor indices, Tensor update"
            ") -> ()"
    );
    ops.impl("npu_scatter_nd_update_sk", torch::kPrivateUse1, &vllm_ascend::npu_scatter_nd_update_sk);

    ops.def(
        "chunk_gated_delta_rule_fwd_h_vllm(Tensor k, Tensor w, Tensor u, Tensor? g=None, *, Tensor? gk=None, Tensor? initial_state=None, bool? output_final_state=False, int? chunk_size=None, bool? save_new_value=True, int[]? cu_seqlens=None, int[]? chunk_indices=None, bool? use_exp2=False, bool? transpose_state_layout=False) -> (Tensor h_out, Tensor v_new_out, Tensor final_state_out)"
    );
    ops.impl("chunk_gated_delta_rule_fwd_h_vllm", torch::kPrivateUse1, &vllm_ascend::chunk_gated_delta_rule_fwd_h_vllm);

    ops.def(
        "chunk_fwd_o_vllm(Tensor q, Tensor k, Tensor v, Tensor h, float scale, *, Tensor? g=None, Tensor? g_gamma=None, int[]? cu_seqlens=None, int[]? chunk_indices=None, int? chunk_size=None, bool? transpose_state_layout=False) -> Tensor"
    );
    ops.impl("chunk_fwd_o_vllm", torch::kPrivateUse1, &vllm_ascend::chunk_fwd_o_vllm);



    ops.def(
        "npu_fused_lightning_indexer_manage("
        "Tensor index_weights, Tensor query_dequant_scale, Tensor query, "
        "Tensor index_key_dequant_scale, Tensor index_key_cache, "
        "Tensor index_block_table, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_key, Tensor offload_seq_lengths_key, "
        "Tensor num_cache_tokens, Tensor request_state, Tensor req_pool_entries, "
        "Tensor(a!) cache_slots_pool, Tensor(b!) topk_src_ids, "
        "Tensor(c!) topk_dst_slots, Tensor(d!) topk_miss_counts, "
        "Tensor(e!) miss_src_ids, Tensor(f!) miss_dst_slots, "
        "Tensor(g!) miss_counts) -> ()"
    );
    ops.impl("npu_fused_lightning_indexer_manage", torch::kPrivateUse1,
             &vllm_ascend::npu_fused_lightning_indexer_manage);

    ops.def(
        "npu_fused_scatter_copy_sparse_flash_attention("
        "Tensor query_rope, Tensor query, Tensor actual_seq_lengths_query, "
        "Tensor actual_seq_lengths_kv, Tensor num_cache_tokens, "
        "Tensor topk_dst_slots, Tensor topk_src_ids, Tensor topk_miss_counts, "
        "Tensor miss_src_ids, Tensor miss_dst_slots, Tensor miss_counts, "
        "Tensor hbm_block_table, Tensor dram_block_table, "
        "Tensor(a!) hbm_k_rope, Tensor(b!) hbm_kv_cache, "
        "Tensor dram_k_rope, Tensor dram_kv_cache, float scale_value, "
        "Tensor(c!) attention_out) -> ()"
    );
    ops.impl("npu_fused_scatter_copy_sparse_flash_attention", torch::kPrivateUse1,
             &vllm_ascend::npu_fused_scatter_copy_sparse_flash_attention);

    ops.def(
        "npu_fused_sparse_attention_overlap(Tensor query, Tensor(a!) selection_k_rope, "
        "Tensor(b!) selection_kv_cache, Tensor(c!) selection_kv_block_table, "
        "Tensor(d!) selection_kv_block_status, Tensor(e!) selection_membership_map, "
        "Tensor selection_topk_indices, "
        "Tensor full_k_rope, Tensor full_kv_cache, Tensor full_kv_block_table, "
        "Tensor full_kv_actual_seq, Tensor full_q_actual_seq, "
        "float scale_value, int sparse_block_size, int selection_topk_block_size, *, "
        "str layout_query='TND', str layout_kv='PA_BSND', int sparse_mode=3) -> Tensor"
    );
    ops.impl("npu_fused_sparse_attention_overlap", torch::kPrivateUse1,
             &vllm_ascend::npu_fused_sparse_attention_overlap);

    // Write logical region IDs into the caller-owned buffer without a dense score output.
    ops.def(
        "npu_indexer_region_score.ids_out(Tensor query, Tensor weights, Tensor key_summary, "
        "Tensor actual_kv_lengths, Tensor block_table, Tensor cu_seq_lens, "
        "int max_region_len, int top_k=512, int region_size=8, float head_scale=1.0, "
        "int cache_mode=1, int mask_mode=3, int sort_mode=1, *, Tensor(a!) selected_region_ids) -> ()"
    );
    ops.impl("npu_indexer_region_score.ids_out", torch::kPrivateUse1, &vllm_ascend::npu_indexer_region_score_ids_out);
}
#endif
