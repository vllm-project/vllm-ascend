// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <climits>
#include <map>
#include <mutex>
#include <torch/extension.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "../../aclnn_torch_adapter/op_api_common.h"
#include "api.h"
#include "contract.h"
#include "architecture.h"

namespace vllm_ascend::hisparse_copy_sfa {
#ifdef VLLM_HISPARSE_COPY_SFA_PIPELINE
inline constexpr int kArchitecture = 310;
#else
inline constexpr int kArchitecture = 220;
#endif
#define ARGS const at::Tensor& q, const at::Tensor& hbm, const at::Tensor& dram, int64_t nullValue, \
    const at::Tensor& source, const at::Tensor& resident, const at::Tensor& hot, \
    const at::Tensor& ends, const at::Tensor& lens, const at::Tensor& fill, \
    const at::Tensor& src, const at::Tensor& dst, const at::Tensor& qm, \
    const at::Tensor& cs, const at::Tensor& cd, const at::Tensor& cc, double scale, const at::Tensor& out
#define VALUES q, hbm, dram, nullValue, source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc, scale, out

inline bool FastLayout(const at::Tensor& q, const at::Tensor& hbm, const at::Tensor& ends,
                const at::Tensor& resident, const at::Tensor& hot, double scale) {
    return static_cast<float>(scale) > 0 && q.scalar_type() == at::kBFloat16 && q.size(1) == 64 &&
        ends.numel() <= 128 && q.size(0) <= 2048 && resident.size(1) <= 8192 && hot.size(1) <= 8192 &&
        hbm.size(0) * hbm.size(1) <= INT32_MAX;
}

inline void Check(ARGS, const at::Tensor* rope = nullptr) {
    TORCH_CHECK(q.dim() == 3 && q.size(0) > 0 && q.size(2) == (rope ? 512 : 576) && q.size(1) > 0 &&
        q.size(1) <= 128 && (q.size(1) & (q.size(1) - 1)) == 0,
        "query requires [T,H,576] packed or [T,H,512] with separate RoPE, H in {1,2,4,8,16,32,64,128}");
    TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16, "query requires BF16/FP16");
    TORCH_CHECK(q.is_meta() || q.device().is_privateuseone(), "HiSparse requires NPU/Meta");
    TORCH_CHECK(ends.dim() == 1 && ends.numel() > 0 && ends.numel() <= INT32_MAX / 16 &&
        q.size(0) <= 16 * ends.numel(), "query ends requires [B], 0<T<=16B including graph capacity");
    int64_t b = ends.numel(), t = q.size(0);
    TORCH_CHECK(nullValue >= INT32_MIN && nullValue <= INT32_MAX, "resident_block_null_value must fit int32");
    for (auto kv : {&hbm, &dram}) {
        TORCH_CHECK(kv->dim() == 4 && kv->size(0) > 0 && kv->size(0) <= UINT32_MAX &&
            copy_sfa_hisparse::IsPageSize(kv->size(1)) && kv->size(2) == 1 && kv->size(3) == 656 &&
            kv->scalar_type() == at::kChar && kv->stride(3) == 1 && kv->stride(1) == 656 &&
            kv->stride(0) >= kv->size(1) * 656 && kv->stride(0) <= INT64_MAX / kv->size(0),
            "packed KV requires int8 [blocks,P,1,656], P=power-of-two 1..4096, dense token rows");
    }
    TORCH_CHECK(hbm.size(1) == dram.size(1), "HBM/DRAM require the same block_size");
    for (auto table : {&source, &resident, &hot})
        TORCH_CHECK(table->dim() == 2 && table->size(0) == b && table->size(1) > 0 &&
            table->size(1) <= INT32_MAX && table->stride(1) == 1 && table->stride(0) >= table->size(1),
            "three block tables require [B,W] and dense columns; widths/row strides may differ");
    for (auto v : {&ends, &lens, &fill, &cc})
        TORCH_CHECK(v->sizes() == at::IntArrayRef({b}), "request metadata requires [B]");
    TORCH_CHECK(qm.sizes() == at::IntArrayRef({t}), "topk_miss_counts requires [T]");
    for (auto v : {&src, &dst})
        TORCH_CHECK(v->sizes() == at::IntArrayRef({t, 1, 2048}), "TopK metadata requires [T,1,2048]");
    for (auto v : {&cs, &cd})
        TORCH_CHECK(v->sizes() == at::IntArrayRef({b, 1, 32768}), "copy plans require [B,1,32768]");
    for (auto v : {&source, &resident, &hot, &ends, &lens, &fill, &src, &dst, &qm, &cs, &cd, &cc})
        TORCH_CHECK(v->scalar_type() == at::kInt, "HiSparse metadata requires int32");
    TORCH_CHECK(out.sizes() == at::IntArrayRef({t, q.size(1), 512}) && out.scalar_type() == q.scalar_type(),
        "attention_out requires caller-owned [T,H,512], query dtype");
    TORCH_CHECK(std::isfinite(static_cast<float>(scale)), "scale_value must be finite float32");
    for (auto v : {&q, &hbm, &dram, &source, &resident, &hot, &ends, &lens, &fill, &src, &dst, &qm, &cs, &cd, &cc, &out})
        TORCH_CHECK(v->device() == q.device(), "all tensors including mapped DRAM must use the query device");
    for (auto v : {&ends, &lens, &fill, &src, &dst, &qm, &cs, &cd, &cc, &out})
        TORCH_CHECK(v->is_contiguous(), "output/lengths/flags/plans must be contiguous");
    if (rope) {
        TORCH_CHECK(FastLayout(q, hbm, ends, resident, hot, scale), "split queries require the A5 BF16 H64 pipeline");
        TORCH_CHECK(rope->device() == q.device() && rope->scalar_type() == q.scalar_type() &&
            rope->sizes() == at::IntArrayRef({t, 64, 64}), "query_rope requires BF16 [T,64,64] on the query device");
        for (auto v : {&q, rope})
            TORCH_CHECK(v->stride(2) == 1 && v->stride(1) >= v->size(2) && v->stride(1) <= INT32_MAX / 2,
                "split queries require dense features and a head pitch in bytes that fits int32");
    } else {
        TORCH_CHECK(q.is_contiguous(), "packed query must be contiguous");
    }
}

inline void Reference(ARGS) {
    Check(VALUES);
    const c10_npu::OptionalNPUGuard guard(q.device());
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(copy_sfa_hisparse::Architecture(soc) == kArchitecture,
        "HiSparse build/device mismatch: built arch=", kArchitecture,
        ", device=", soc ? soc : "unknown", ". Rebuild for ascend910b, ascend910_93 or ascend950.");
    int64_t hbmStride = hbm.stride(0), dramStride = dram.stride(0);
    int64_t sourceStride = source.stride(0), residentStride = resident.stride(0), hotStride = hot.stride(0);
    EXEC_NPU_CMD(aclnnHisparseFusedScatterCopyQuantSparseFlashAttention,
        q, hbm, dram, source, resident, hot, ends, lens, fill, src, dst, qm, cs, cd, cc,
        scale, hbmStride, dramStride, sourceStride, residentStride, hotStride, nullValue, out);
}

#ifdef VLLM_HISPARSE_COPY_SFA_PIPELINE
inline void UseStreamResource(aclrtStream stream)
{
    using Function = aclError (*)(aclrtStream);
    static auto handle = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    static auto use_stream = handle
        ? reinterpret_cast<Function>(dlsym(handle, "aclrtUseStreamResInCurrentThread")) : nullptr;
    TORCH_CHECK(use_stream != nullptr, "aclrtUseStreamResInCurrentThread is unavailable");
    TORCH_CHECK(use_stream(stream) == ACL_SUCCESS, "aclrtUseStreamResInCurrentThread failed");
}

inline at::Tensor AllocatePipelineWorkspace(uint64_t bytes)
{
    auto options = at::TensorOptions(torch_npu::utils::get_npu_device_type()).dtype(at::kByte);
    return at::empty({static_cast<int64_t>(bytes)}, options);
}

// Use a separate fast-path workspace per device/stream. Capture allocation belongs
// to the graph pool; eager growth must never invalidate captured addresses.
inline at::Tensor PipelineWorkspace(uint64_t bytes, aclrtStream stream) {
    if (c10_npu::currentStreamCaptureStatusMayInitCtx() != c10_npu::CaptureStatus::None)
        return AllocatePipelineWorkspace(bytes);
    struct Cache { std::mutex mutex; std::map<std::pair<int, uintptr_t>, at::Tensor> buffers; };
    static auto* cache = new Cache;
    std::lock_guard<std::mutex> lock(cache->mutex);
    auto device = c10_npu::getCurrentNPUStream().device_index();
    auto& buffer = cache->buffers[{device, reinterpret_cast<uintptr_t>(stream)}];
    if (!buffer.defined() || static_cast<uint64_t>(buffer.numel()) < bytes)
        buffer = AllocatePipelineWorkspace(bytes);
    return buffer;
}

inline CopySfaPipelineTensor Describe(const at::Tensor& tensor) {
    CopySfaPipelineTensor result{};
    result.data = tensor.data_ptr();
    for (int i = 0; i < tensor.dim(); ++i) { result.shape[i] = tensor.size(i); result.stride[i] = tensor.stride(i); }
    return result;
}
inline void LaunchA5(ARGS, const at::Tensor* rope) {
    Check(VALUES, rope);
    // Shape/dtype-only dispatch is capture-safe. First-fill/miss/padding decisions
    // remain DEVICE-side and can change on every replay with the same graph.
    if (!rope && !FastLayout(q, hbm, ends, resident, hot, scale)) { Reference(VALUES); return; }
    const c10_npu::OptionalNPUGuard guard(q.device());
    const char* soc = aclrtGetSocName();
    TORCH_CHECK(copy_sfa_hisparse::Architecture(soc) == kArchitecture,
        "A5 HiSparse pipeline requires an Ascend950 build/device; got ", soc ? soc : "unknown");
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (c10_npu::check_enqueue_need_use(stream)) hisparse_copy_sfa::UseStreamResource(stream);
    auto workspace = PipelineWorkspace(CopySfaHisparseWorkspaceBytes(ends.numel(), q.size(0)), stream);
    std::array<at::Tensor, 18> keepalive{q, hbm, dram, source, resident, hot, ends, lens, fill,
                                      src, dst, qm, cs, cd, cc, out, workspace, rope ? *rope : at::Tensor()};
    std::array<CopySfaPipelineTensor, 17> tensors{};
    for (int i = 0; i < 17; ++i) tensors[i] = Describe(keepalive[i]);
    auto ropeDesc = rope ? Describe(*rope) : CopySfaPipelineTensor{};
    auto call = [tensors, ropeDesc, keepalive, stream, nullValue, scale]() -> int {
        if (c10_npu::check_dequeue_need_use(stream)) hisparse_copy_sfa::UseStreamResource(stream);
        int status;
        if (keepalive.back().defined()) {
            status = HisparseCopySfaSplitQueryLaunch(stream, tensors.data(), &ropeDesc, int32_t(nullValue), float(scale));
        } else {
            status = HisparseFusedScatterCopyQuantSparseFlashAttentionLaunch(stream, tensors.data(), int32_t(nullValue), float(scale));
        }
        TORCH_CHECK(status == 0, "HisparseFusedScatterCopyQuantSparseFlashAttentionLaunch failed: ", status);
        return status;
    };
    at_npu::native::OpCommand::RunOpApiV2("HisparseFusedScatterCopyQuantSparseFlashAttention", call);
}
inline void SplitNpu(ARGS, const at::Tensor& rope) { LaunchA5(VALUES, &rope); }
inline void SplitMeta(ARGS, const at::Tensor& rope) { Check(VALUES, &rope); }
#endif
inline void Npu(ARGS) {
#ifndef VLLM_HISPARSE_COPY_SFA_PIPELINE
    // Same caller-owned ABI/metadata contract; A3 decodes INT8 C8 in arch22.
    // No dav-3510 raw binary is linked into the A3 extension.
    Reference(VALUES);
#else
    LaunchA5(VALUES, nullptr);
#endif
}
inline void Meta(ARGS) { Check(VALUES); }
#undef ARGS
#undef VALUES
}  // namespace vllm_ascend::hisparse_copy_sfa
