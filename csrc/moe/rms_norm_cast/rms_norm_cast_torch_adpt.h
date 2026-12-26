/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef VLLM_ASCEND_RMS_NORM_CAST_TORCH_ADPT_H
#define VLLM_ASCEND_RMS_NORM_CAST_TORCH_ADPT_H

namespace vllm_ascend {
std::tuple<at::Tensor, at::Tensor> npu_rms_norm_cast(
    const at::Tensor& x, const at::Tensor& gamma, double epsilon,
    int64_t rsqrt_mode = 0, int64_t tiled = 0, int64_t write_y_fp32 = 1,
    int64_t compute_fp32 = 0)
{
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16 ||
                    x.scalar_type() == at::kFloat,
                "npu_rms_norm_cast supports float16, bfloat16 and float32 input");
    TORCH_CHECK(rsqrt_mode == 0 || rsqrt_mode == 1,
                "rsqrt_mode must be 0 (legacy) or 1 (correctly rounded); "
                "FP32 paths always use correctly-rounded rsqrt");
    TORCH_CHECK(tiled == 0 || tiled == 1,
                "tiled must be 0 (legacy) or 1 (explicit tiled)");
    TORCH_CHECK(write_y_fp32 == 0 || write_y_fp32 == 1,
                "write_y_fp32 must be 0 (one output) or 1 (two outputs)");
    TORCH_CHECK(compute_fp32 == 0 || compute_fp32 == 1,
                "compute_fp32 must be 0 (input-dtype arithmetic) or 1 (FP32 arithmetic)");
    TORCH_CHECK(compute_fp32 == 0 || x.scalar_type() != at::kFloat,
                "compute_fp32=1 is only meaningful for float16/bfloat16 input; "
                "float32 input already computes in FP32");
    TORCH_CHECK(x.scalar_type() == gamma.scalar_type(),
                "x and gamma must have the same dtype");
    TORCH_CHECK(gamma.dim() == 1 && x.dim() >= 1 &&
                    x.size(-1) == gamma.size(0),
                "gamma must be 1D and match the last dimension of x");
    at::Tensor y = at::empty(x.sizes(), x.options());
    at::Tensor y_fp32 = at::empty(x.sizes(), x.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnRmsNormCast, x, gamma, epsilon, rsqrt_mode, tiled,
                 write_y_fp32, compute_fp32, y, y_fp32);
    // The (y, y_fp32) pair is the public contract and callers may read both
    // tensors. With write_y_fp32=0 the kernel skips the fp32 store, so alias
    // y_fp32 to y instead of returning the uninitialized at::empty buffer.
    if (write_y_fp32 == 0) {
        return {y, y};
    }
    return {y, y_fp32};
}
}  // namespace vllm_ascend
#endif
