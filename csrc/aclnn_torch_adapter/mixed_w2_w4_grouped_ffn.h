// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifndef VLLM_ASCEND_MIXED_W2_W4_GROUPED_FFN_H
#define VLLM_ASCEND_MIXED_W2_W4_GROUPED_FFN_H

#include <cstdint>

namespace vllm_ascend {
namespace mixed_w2_w4_grouped_ffn {

struct DenseNdTensor {
    const at::Tensor& tensor;
};

// The upstream ACLNN API requires dense ND descriptors, including the logical
// rank-three E8M0 scale shape. ADL lets EXEC_NPU_CMD own these descriptors just
// like its standard tensor arguments, without changing the shared converter.
inline aclTensor* ConvertType(DenseNdTensor argument)
{
    const at::Tensor& tensor = argument.tensor;
    TORCH_CHECK(tensor.is_contiguous() && IsOpInputBaseFormat(tensor),
                "mixed FFN tensors must have dense base storage");
    const auto dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(tensor.scalar_type())];
    TORCH_CHECK(dtype != ACL_DT_UNDEFINED, "unsupported mixed FFN tensor dtype");

    constexpr std::uintptr_t ACL_TENSOR_ALIGNMENT = 32;
    void* data = tensor.data_ptr();
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(data) % ACL_TENSOR_ALIGNMENT == 0,
                "mixed FFN tensor data must be 32-byte aligned");
    static const auto create_tensor = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(create_tensor != nullptr, "aclCreateTensor is unavailable");
    // Rebase contiguous views at data_ptr(): neither a nonzero view offset nor
    // a larger backing allocation changes the logical input shape seen by CANN.
    auto* descriptor = create_tensor(tensor.sizes().data(), tensor.dim(), dtype,
                                     tensor.strides().data(), 0, ACL_FORMAT_ND,
                                     tensor.sizes().data(), tensor.dim(), data);
    TORCH_CHECK(descriptor != nullptr, "failed to create dense ND mixed FFN descriptor");
    return descriptor;
}

} // namespace mixed_w2_w4_grouped_ffn

inline at::Tensor mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz(
    const at::Tensor& x, const at::Tensor& gate_weight, const at::Tensor& gate_aux,
    const at::Tensor& gate_norm, const at::Tensor& down_weight, const at::Tensor& down_aux,
    const at::Tensor& down_norm, const at::Tensor& x_scale, const at::Tensor& counts,
    const at::Tensor& gate_bitmap, const at::Tensor& down_bitmap, int64_t swiglu_variant)
{
    TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "x must be on NPU");
    c10_npu::NPUGuard device_guard(x.device());
    for (const auto* tensor : {&x, &gate_weight, &gate_aux, &gate_norm, &down_weight, &down_aux,
                               &down_norm, &x_scale, &counts, &gate_bitmap, &down_bitmap}) {
        TORCH_CHECK(tensor->device() == x.device(), "all mixed FFN tensors must be on the same NPU");
        TORCH_CHECK(tensor->is_contiguous(), "mixed FFN tensors must be contiguous");
    }
    TORCH_CHECK(x.dim() == 2 && gate_norm.dim() == 2 && down_norm.dim() == 2,
                "x and norm scales must be rank 2");

    at::Tensor output = at::empty({x.size(0), down_norm.size(1)}, x.options().dtype(at::kBFloat16));
    // The upstream operator requires M > 0; empty framework inputs need no launch.
    if (x.size(0) == 0) {
        return output;
    }

    using mixed_w2_w4_grouped_ffn::DenseNdTensor;
    DenseNdTensor x_arg{x}, gate_weight_arg{gate_weight}, gate_aux_arg{gate_aux}, gate_norm_arg{gate_norm};
    DenseNdTensor down_weight_arg{down_weight}, down_aux_arg{down_aux}, down_norm_arg{down_norm};
    DenseNdTensor x_scale_arg{x_scale}, counts_arg{counts}, gate_bitmap_arg{gate_bitmap}, down_bitmap_arg{down_bitmap};
    DenseNdTensor output_arg{output};
    EXEC_NPU_CMD(aclnnMixedW2W4GroupedMatmulSwigluQuantDownWeightNz,
                 x_arg, gate_weight_arg, gate_aux_arg, gate_norm_arg, down_weight_arg, down_aux_arg,
                 down_norm_arg, x_scale_arg, counts_arg, gate_bitmap_arg, down_bitmap_arg, swiglu_variant,
                 output_arg);
    return output;
}

} // namespace vllm_ascend
#endif
