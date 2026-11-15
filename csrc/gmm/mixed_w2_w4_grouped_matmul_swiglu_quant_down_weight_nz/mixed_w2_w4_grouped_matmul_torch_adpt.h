// SPDX-License-Identifier: Apache-2.0
#ifndef MIXED_W2_W4_GROUPED_MATMUL_TORCH_ADPT_H
#define MIXED_W2_W4_GROUPED_MATMUL_TORCH_ADPT_H

namespace vllm_ascend {
namespace mixed_w2_w4 {
struct NdScaleTensor {
    const at::Tensor& tensor;
};

// The shared adapter maps ordinary rank-3 tensors to NCL. This operator's
// E8M0 [M,K/64,2] descriptor is explicitly ND, with unchanged backing storage.
// ADL selects this overload inside the existing ConvertTypes template.
inline aclTensor* ConvertType(NdScaleTensor argument)
{
    const at::Tensor& scale = argument.tensor;
    static const auto createTensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(createTensor != nullptr, "aclCreateTensor is unavailable");
    TORCH_CHECK(scale.is_contiguous() && IsOpInputBaseFormat(scale), "x_scale must have dense base storage");
    TORCH_CHECK(scale.scalar_type() == at::ScalarType::Float8_e8m0fnu, "x_scale must be float8_e8m0fnu");
    const int64_t storageElements = scale.storage().nbytes() / scale.itemsize();
    auto* descriptor = createTensor(scale.sizes().data(), scale.dim(), ACL_FLOAT8_E8M0, scale.strides().data(),
                                    scale.storage_offset(), ACL_FORMAT_ND, &storageElements, 1,
                                    const_cast<void*>(scale.storage().data()));
    TORCH_CHECK(descriptor != nullptr, "failed to create ND x_scale descriptor");
    return descriptor;
}
} // namespace mixed_w2_w4

inline std::tuple<at::Tensor, at::Tensor> mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(
    const at::Tensor& x, const at::Tensor& gate_weight, const at::Tensor& gate_aux,
    const at::Tensor& gate_norm, const at::Tensor& down_weight, const at::Tensor& down_aux,
    const at::Tensor& down_norm, const at::Tensor& x_scale, const at::Tensor& counts,
    const at::Tensor& gate_bitmap, const at::Tensor& down_bitmap, int64_t swiglu_variant)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on NPU");
    c10_npu::NPUGuard deviceGuard(x.device());
    for (const auto* tensor : {&x, &gate_weight, &gate_aux, &gate_norm, &down_weight, &down_aux,
                               &down_norm, &x_scale, &counts, &gate_bitmap, &down_bitmap}) {
        TORCH_CHECK(tensor->device() == x.device(), "all mixed FFN tensors must be on the same NPU");
        TORCH_CHECK(tensor->is_contiguous(), "mixed FFN tensors must be contiguous");
    }
    TORCH_CHECK(x.dim() == 2 && gate_norm.dim() == 2 && down_norm.dim() == 2,
                "x and norm scales must be rank 2");
    at::Tensor output = at::empty({x.size(0), down_norm.size(1)}, x.options().dtype(at::kBFloat16));
    at::Tensor intermediate_scale = at::empty({x.size(0), gate_norm.size(1) / 64}, x.options().dtype(at::kByte));
    // ConvertTypes produces an aclTensor* owned by the same converted_params
    // tuple as all other descriptors, including when OpCommand queues launch.
    mixed_w2_w4::NdScaleTensor scaleArg{x_scale};
    EXEC_NPU_CMD(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz,
                 x, gate_weight, gate_aux, gate_norm, down_weight, down_aux, down_norm,
                 scaleArg, counts, gate_bitmap, down_bitmap, swiglu_variant, output, intermediate_scale);
    return {output, intermediate_scale};
}
} // namespace vllm_ascend
#endif
