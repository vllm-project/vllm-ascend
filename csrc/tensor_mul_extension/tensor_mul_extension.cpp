#include <torch/extension.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "moe/custom_tensor_mul/custom_tensor_mul_torch_adpt.h"
thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("custom_tensor_mul(Tensor x, Tensor y) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
    ops.impl("custom_tensor_mul", &vllm_ascend::custom_tensor_mul);
}
TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("custom_tensor_mul", &vllm_ascend::custom_tensor_mul_meta);
}
