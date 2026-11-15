// SPDX-License-Identifier: Apache-2.0
#ifndef MIXED_W2_W4_GROUPED_MATMUL_TORCH_ADPT_H
#define MIXED_W2_W4_GROUPED_MATMUL_TORCH_ADPT_H

#include <cstdint>

namespace vllm_ascend {
namespace mixed_w2_w4 {
struct DenseNdTensor {
    const at::Tensor& tensor;
};

// This operator sends descriptors directly to L0 inferShape and tiling. Unlike
// the shared adapter's flat backing-storage shape, both shapes must describe
// the dense logical tensor (including the rank-3 ND E8M0 scale).
// ADL selects this overload inside the existing ConvertTypes template; the
// converted_params tuple retains ownership of the resulting descriptors.
inline aclTensor* ConvertType(DenseNdTensor argument)
{
    const at::Tensor& tensor = argument.tensor;
    static const auto createTensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(createTensor != nullptr, "aclCreateTensor is unavailable");
    TORCH_CHECK(tensor.is_contiguous() && IsOpInputBaseFormat(tensor),
                "mixed FFN tensors must have dense base storage");
    const auto dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(tensor.scalar_type())];
    TORCH_CHECK(dtype != ACL_DT_UNDEFINED, "unsupported mixed FFN tensor dtype");
    // Rebase contiguous views so an offset or a larger backing allocation does
    // not leak into the operator's physical shape. No data is copied or cast.
    constexpr std::uintptr_t ACL_TENSOR_ALIGNMENT = 32;
    void* data = tensor.data_ptr();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(data) % ACL_TENSOR_ALIGNMENT == 0,
                "mixed FFN tensor data must be 32-byte aligned");
    auto* descriptor = createTensor(tensor.sizes().data(), tensor.dim(), dtype, tensor.strides().data(),
                                    0, ACL_FORMAT_ND, tensor.sizes().data(), tensor.dim(), data);
    TORCH_CHECK(descriptor != nullptr, "failed to create dense ND mixed FFN descriptor");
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
    using mixed_w2_w4::DenseNdTensor;
    DenseNdTensor xArg{x}, gateWeightArg{gate_weight}, gateAuxArg{gate_aux}, gateNormArg{gate_norm};
    DenseNdTensor downWeightArg{down_weight}, downAuxArg{down_aux}, downNormArg{down_norm};
    DenseNdTensor scaleArg{x_scale}, countsArg{counts}, gateBitmapArg{gate_bitmap}, downBitmapArg{down_bitmap};
    DenseNdTensor outputArg{output}, intermediateScaleArg{intermediate_scale};
    EXEC_NPU_CMD(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz,
                 xArg, gateWeightArg, gateAuxArg, gateNormArg, downWeightArg, downAuxArg, downNormArg,
                 scaleArg, countsArg, gateBitmapArg, downBitmapArg, swiglu_variant, outputArg, intermediateScaleArg);
    return {output, intermediate_scale};
}
} // namespace vllm_ascend
#endif
