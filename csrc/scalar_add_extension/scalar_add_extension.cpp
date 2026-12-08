#include <torch/extension.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "moe/custom_scalar_add/custom_scalar_add_torch_adpt.h"
thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("custom_scalar_add(Tensor x, float value) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
    ops.impl("custom_scalar_add", &vllm_ascend::custom_scalar_add);
}
TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("custom_scalar_add", &vllm_ascend::custom_scalar_add_meta);
}
