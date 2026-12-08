#include <torch/extension.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "moe/custom_index_slice/custom_index_slice_torch_adpt.h"
thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("custom_index_slice(Tensor x) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
    ops.impl("custom_index_slice", &vllm_ascend::custom_index_slice);
}
TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("custom_index_slice", &vllm_ascend::custom_index_slice_meta);
}
