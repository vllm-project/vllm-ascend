/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#ifndef MLA_PREPROCESS_TORCH_ADPT_H
#define MLA_PREPROCESS_TORCH_ADPT_H

namespace vllm_ascend {
namespace mla_preprocess_detail {

constexpr int64_t FULLY_SUPPORTED_KV_LORA_RANK = 512;
constexpr int64_t FULLY_SUPPORTED_QK_ROPE_HEAD_DIM = 64;

inline int64_t ParseCacheMode(c10::optional<c10::string_view> cacheMode)
{
    const c10::string_view mode = cacheMode.value_or("krope_ctkv");
    if (mode == "kvcache") {
        return 0;
    }
    if (mode == "krope_ctkv") {
        return 1;
    }
    if (mode == "int8_nzcache") {
        return 2;
    }
    if (mode == "nzcache") {
        return 3;
    }
    TORCH_CHECK(false, "Unsupported cache_mode value: '", mode, "'");
    return 0;
}

inline int64_t ParseQuantMode(c10::optional<c10::string_view> quantMode)
{
    const c10::string_view mode = quantMode.value_or("per_token_quant_symm");
    if (mode == "per_tensor_quant_asymm") {
        return 0;
    }
    if (mode == "per_token_quant_symm") {
        return 1;
    }
    if (mode == "per_token_quant_asymm") {
        return 2;
    }
    if (mode == "no_quant") {
        return 3;
    }
    TORCH_CHECK(false, "Unsupported quant_mode value: '", mode, "'");
    return 0;
}

inline void CheckRopePair(const c10::optional<at::Tensor> &cos,
                          const c10::optional<at::Tensor> &sin)
{
    TORCH_CHECK(cos.has_value() == sin.has_value(),
                "mla_preprocess requires cos and sin to both be tensors or both be None.");
}

inline void WarnUnsupportedDimensions(int64_t kvLoraRank, int64_t qkRopeHeadDim)
{
    if (kvLoraRank != FULLY_SUPPORTED_KV_LORA_RANK ||
        qkRopeHeadDim != FULLY_SUPPORTED_QK_ROPE_HEAD_DIM) {
        TORCH_WARN_ONCE(
            "mla_preprocess currently fully supports only kv_lora_rank=",
            FULLY_SUPPORTED_KV_LORA_RANK,
            " and qk_rope_head_dim=", FULLY_SUPPORTED_QK_ROPE_HEAD_DIM,
            ", but received kv_lora_rank=", kvLoraRank,
            " and qk_rope_head_dim=", qkRopeHeadDim,
            ". Inputs outside the fully supported configuration are allowed to continue, "
            "but may produce accuracy issues.");
    }
}

inline void CheckDirectOutputTensor(const at::Tensor &tensor, const char *name,
                                    at::IntArrayRef shape, at::ScalarType dtype,
                                    const at::Device &device)
{
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype &&
                tensor.sizes() == shape && tensor.is_contiguous(),
                "mla_preprocess_with_kv_offload: ", name,
                " must be contiguous on ", device, " with dtype ", dtype,
                " and shape ", shape, "; got ", tensor.device(), ", ", tensor.scalar_type(),
                ", ", tensor.sizes());
    const auto format = at_npu::native::custom_ops::get_npu_format(tensor);
    TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW,
                "mla_preprocess_with_kv_offload: ", name, " requires ND-compatible storage");
}

// The kernel supports an enlarged dim0 stride for paged cache blocks. Every
// inner axis must still use the compact layout expected by the selected mode.
inline void ValidateCacheNonFirstAxisContiguous(const at::Tensor &cache, const char *tensorName)
{
    if (cache.dim() <= 1) {
        return;
    }
    const auto sizes = cache.sizes();
    const auto strides = cache.strides();
    int64_t expectedStride = 1;
    for (int64_t dim = cache.dim() - 1; dim >= 1; --dim) {
        if (sizes[dim] == 1) {
            continue;
        }
        TORCH_CHECK(strides[dim] == expectedStride,
                    tensorName, " dim", dim, " is non-contiguous: actual stride=", strides[dim],
                    ", expected contiguous stride=", expectedStride,
                    ". Only dim0/blockNum may be non-contiguous.");
        expectedStride *= sizes[dim];
    }
}

inline int64_t GetStride0(const at::Tensor &cache, const char *tensorName)
{
    TORCH_CHECK(cache.dim() >= 1, tensorName, " must have at least one dimension.");
    TORCH_CHECK(cache.stride(0) > 0, tensorName, " dim0 stride must be positive.");
    return cache.stride(0);
}

inline bool IsPhysicalNzCache(const at::Tensor &cache, int64_t cacheMode)
{
    return (cacheMode == 2 || cacheMode == 3) && cache.dim() == 4 && cache.size(2) != 1;
}

inline int64_t GetRopeHeadDim(const at::Tensor &kvCacheRope, int64_t cacheMode)
{
    TORCH_CHECK(kvCacheRope.dim() >= 1, "kv_cache_rope must not be a scalar.");
    if (IsPhysicalNzCache(kvCacheRope, cacheMode)) {
        return kvCacheRope.size(1) * kvCacheRope.size(3);
    }
    return kvCacheRope.size(-1);
}

inline void ExecMlaPreprocess(
    const at::Tensor &hiddenState, const at::Tensor &wdqkv,
    const c10::optional<at::Tensor> &descale0, const at::Tensor &gamma1,
    const c10::optional<at::Tensor> &beta1, const at::Tensor &wuq,
    const c10::optional<at::Tensor> &descale1, const at::Tensor &gamma2,
    const c10::optional<at::Tensor> &cos, const c10::optional<at::Tensor> &sin,
    const at::Tensor &wuk, const at::Tensor &kvCache, const at::Tensor &slotMapping,
    const c10::optional<at::Tensor> &quant_scale0, const c10::optional<at::Tensor> &quant_offset0,
    const c10::optional<at::Tensor> &bias0, const c10::optional<at::Tensor> &quant_scale1,
    const c10::optional<at::Tensor> &quant_offset1, const c10::optional<at::Tensor> &bias1,
    const c10::optional<at::Tensor> &ctkv_scale, const c10::optional<at::Tensor> &q_nope_scale,
    int64_t cacheMode, int64_t quantMode, bool enableInnerOut, bool enableRope,
    int64_t kvCacheStride0, int64_t kvCacheRopeStride0, bool directOutput,
    int64_t writebackKBase, int64_t writebackRopeBase, int64_t writebackCapacity,
    at::Tensor &q_out0, at::Tensor &kv_cache_out0, at::Tensor &q_out1,
    at::Tensor &kv_cache_out1, at::Tensor &inner_out)
{
    EXEC_NPU_CMD(
        aclnnMlaPreprocess,
        hiddenState,
        quant_scale0,
        quant_offset0,
        wdqkv,
        bias0,
        gamma1,
        beta1,
        quant_scale1,
        quant_offset1,
        gamma2,
        sin,
        cos,
        sin,
        cos,
        kvCache,
        slotMapping,
        wuq,
        bias1,
        wuk,
        descale0,
        descale1,
        ctkv_scale,
        q_nope_scale,
        cacheMode,
        quantMode,
        enableInnerOut,
        enableRope,
        kvCacheStride0,
        kvCacheRopeStride0,
        directOutput,
        writebackKBase,
        writebackRopeBase,
        writebackCapacity,
        q_out0,
        kv_cache_out0,
        q_out1,
        kv_cache_out1,
        inner_out);
}

}  // namespace mla_preprocess_detail

std::tuple<at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &> mla_preprocess(
    const at::Tensor &hiddenState, const at::Tensor &wdqkv,
    const c10::optional<at::Tensor> &descale0, const at::Tensor &gamma1,
    const c10::optional<at::Tensor> &beta1, const at::Tensor &wuq,
    const c10::optional<at::Tensor> &descale1, const at::Tensor &gamma2,
    const c10::optional<at::Tensor> &cos, const c10::optional<at::Tensor> &sin,
    const at::Tensor &wuk, const at::Tensor &kv_cache, const at::Tensor &kv_cache_rope,
    const at::Tensor &slotmapping, const c10::optional<at::Tensor> &quant_scale0,
    const c10::optional<at::Tensor> &quant_offset0, const c10::optional<at::Tensor> &bias0,
    const c10::optional<at::Tensor> &quant_scale1, const c10::optional<at::Tensor> &quant_offset1,
    const c10::optional<at::Tensor> &bias1, const c10::optional<at::Tensor> &ctkv_scale,
    const c10::optional<at::Tensor> &q_nope_scale, c10::optional<c10::string_view> cache_mode,
    c10::optional<c10::string_view> quant_mode, c10::optional<bool> enable_inner_out,
    at::Tensor &q_out0, at::Tensor &kv_cache_out0, at::Tensor &q_out1,
    at::Tensor &kv_cache_out1, at::Tensor &inner_out)
{
    mla_preprocess_detail::CheckRopePair(cos, sin);

    const int64_t cacheMode = mla_preprocess_detail::ParseCacheMode(cache_mode);
    const int64_t quantMode = mla_preprocess_detail::ParseQuantMode(quant_mode);
    const bool enableInnerOut = enable_inner_out.value_or(false);
    const bool enableRope = cos.has_value();
    const at::Tensor slotMapping =
        slotmapping.scalar_type() == at::kLong ? slotmapping.to(at::kInt) : slotmapping;

    mla_preprocess_detail::ValidateCacheNonFirstAxisContiguous(kv_cache, "kv_cache");
    mla_preprocess_detail::ValidateCacheNonFirstAxisContiguous(kv_cache_rope, "kv_cache_rope");
    const int64_t kvCacheStride0 = mla_preprocess_detail::GetStride0(kv_cache, "kv_cache");
    const int64_t kvCacheRopeStride0 =
        mla_preprocess_detail::GetStride0(kv_cache_rope, "kv_cache_rope");

    const int64_t kvLoraRank = wuk.size(-1);
    const int64_t qkRopeHeadDim = mla_preprocess_detail::GetRopeHeadDim(kv_cache_rope, cacheMode);
    mla_preprocess_detail::WarnUnsupportedDimensions(kvLoraRank, qkRopeHeadDim);

    mla_preprocess_detail::ExecMlaPreprocess(
        hiddenState, wdqkv, descale0, gamma1, beta1, wuq, descale1, gamma2, cos, sin, wuk,
        kv_cache, slotMapping, quant_scale0, quant_offset0, bias0, quant_scale1, quant_offset1,
        bias1, ctkv_scale, q_nope_scale, cacheMode, quantMode, enableInnerOut, enableRope,
        kvCacheStride0, kvCacheRopeStride0, /*directOutput=*/false, 0, 0, 0,
        q_out0, kv_cache_out0, q_out1, kv_cache_out1, inner_out);

    return std::forward_as_tuple(q_out0, kv_cache_out0, q_out1, kv_cache_out1, inner_out);
}

std::tuple<at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &> mla_preprocess_with_kv_offload(
    const at::Tensor &hiddenState, const at::Tensor &wdqkv,
    const c10::optional<at::Tensor> &descale0, const at::Tensor &gamma1,
    const c10::optional<at::Tensor> &beta1, const at::Tensor &wuq,
    const c10::optional<at::Tensor> &descale1, const at::Tensor &gamma2,
    const c10::optional<at::Tensor> &cos, const c10::optional<at::Tensor> &sin,
    const at::Tensor &wuk, const c10::optional<at::Tensor> &quant_scale0,
    const c10::optional<at::Tensor> &quant_offset0, const c10::optional<at::Tensor> &bias0,
    const c10::optional<at::Tensor> &quant_scale1, const c10::optional<at::Tensor> &quant_offset1,
    const c10::optional<at::Tensor> &bias1, const c10::optional<at::Tensor> &ctkv_scale,
    const c10::optional<at::Tensor> &q_nope_scale, c10::optional<c10::string_view> quant_mode,
    at::Tensor &q_out0, at::Tensor &q_out1, at::Tensor &inner_out,
    at::Tensor &current_k, at::Tensor &current_rope,
    const c10::optional<at::Tensor> &writeback_slots,
    int64_t writeback_k_base, int64_t writeback_rope_base, int64_t writeback_capacity)
{
    mla_preprocess_detail::CheckRopePair(cos, sin);
    TORCH_CHECK(hiddenState.device().type() == c10::DeviceType::PrivateUse1,
                "mla_preprocess_with_kv_offload requires NPU tensors");
    TORCH_CHECK(hiddenState.dim() == 2,
                "mla_preprocess_with_kv_offload: hiddenState must be [N,D]");
    TORCH_CHECK(wuk.dim() == 3 && gamma1.dim() >= 1 && current_rope.dim() == 2,
                "mla_preprocess requires rank-3 wuk, non-scalar gamma1 and rank-2 current_rope");

    const auto device = hiddenState.device();
    const auto dtype = hiddenState.scalar_type();
    const int64_t numTokens = hiddenState.size(0);
    const int64_t numHeads = wuk.size(0);
    const int64_t kvLoraRank = wuk.size(2);
    const int64_t qLoraRank = gamma1.size(0);
    const int64_t qkRopeHeadDim = current_rope.size(1);
    TORCH_CHECK(numHeads > 0 && kvLoraRank > 0 && qLoraRank > 0 && qkRopeHeadDim > 0,
                "MLAPO output dimensions must be positive");
    const int64_t quantMode = mla_preprocess_detail::ParseQuantMode(quant_mode);
    mla_preprocess_detail::WarnUnsupportedDimensions(kvLoraRank, qkRopeHeadDim);

    // Direct outputs use contiguous rows. Compute inputs use the original format handling.
    mla_preprocess_detail::CheckDirectOutputTensor(
        q_out0, "q_out0", {numTokens, numHeads, kvLoraRank}, dtype, device);
    mla_preprocess_detail::CheckDirectOutputTensor(
        q_out1, "q_out1", {numTokens, numHeads, qkRopeHeadDim}, dtype, device);
    mla_preprocess_detail::CheckDirectOutputTensor(
        inner_out, "inner_out", {numTokens, qLoraRank}, dtype, device);
    mla_preprocess_detail::CheckDirectOutputTensor(
        current_k, "current_k", {numTokens, kvLoraRank}, dtype, device);
    mla_preprocess_detail::CheckDirectOutputTensor(
        current_rope, "current_rope", {numTokens, qkRopeHeadDim}, dtype, device);

    // Host tiling validates writeback addresses. Only enabled writeback uses writeback_slots.
    at::Tensor slotMapping;
    if (writeback_capacity > 0) {
        TORCH_CHECK(writeback_slots.has_value(),
                    "MLAPO writeback addresses/capacity require writeback_slots");
        mla_preprocess_detail::CheckDirectOutputTensor(
            writeback_slots.value(), "writeback_slots", {numTokens}, at::kInt, device);
        slotMapping = writeback_slots.value();
    } else {
        slotMapping = at::empty({numTokens}, hiddenState.options().dtype(at::kInt));
    }

    mla_preprocess_detail::ExecMlaPreprocess(
        hiddenState, wdqkv, descale0, gamma1, beta1, wuq, descale1, gamma2, cos, sin, wuk,
        current_k, slotMapping, quant_scale0, quant_offset0, bias0, quant_scale1, quant_offset1,
        bias1, ctkv_scale, q_nope_scale, /*cacheMode=*/1, quantMode, /*enableInnerOut=*/true,
        /*enableRope=*/cos.has_value(), current_k.stride(0), current_rope.stride(0),
        /*directOutput=*/true, writeback_k_base, writeback_rope_base, writeback_capacity,
        q_out0, current_k, q_out1, current_rope, inner_out);

    return std::forward_as_tuple(q_out0, q_out1, inner_out, current_k, current_rope);
}

}  // namespace vllm_ascend

#endif  // MLA_PREPROCESS_TORCH_ADPT_H
