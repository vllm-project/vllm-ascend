#include <torch/extension.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "moe/custom_rope_cache_index/custom_rope_cache_index_torch_adpt.h"
thread_local char g_hashBuf[kHashBufSize];
thread_local int g_hashOffset = 0;
TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
    ops.def("custom_rope_cache_index(Tensor x, Tensor positions) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, ops) {
    ops.impl("custom_rope_cache_index", &vllm_ascend::custom_rope_cache_index);
}
TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops) {
    ops.impl("custom_rope_cache_index", &vllm_ascend::custom_rope_cache_index_meta);
}
