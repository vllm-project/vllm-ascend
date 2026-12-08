#include <torch/extension.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "quant_ops_extension/quant_ops_adpt.h"
thread_local char g_hashBuf[kHashBufSize];thread_local int g_hashOffset=0;
TORCH_LIBRARY_FRAGMENT(_C_ascend,ops){
ops.def("custom_a3_real_div(Tensor x, Tensor y) -> Tensor");
ops.def("custom_a3_round(Tensor x) -> Tensor");
ops.def("custom_a3_clip(Tensor x, float lower, float upper, int lower_i, int upper_i) -> Tensor");
ops.def("custom_a3_transpose(Tensor x) -> Tensor");
}
TORCH_LIBRARY_IMPL(_C_ascend,PrivateUse1,ops){
ops.impl("custom_a3_real_div",&vllm_ascend::custom_a3_real_div);
ops.impl("custom_a3_round",&vllm_ascend::custom_a3_round);
ops.impl("custom_a3_clip",&vllm_ascend::custom_a3_clip);
ops.impl("custom_a3_transpose",&vllm_ascend::custom_a3_transpose);
}
TORCH_LIBRARY_IMPL(_C_ascend,Meta,ops){
ops.impl("custom_a3_real_div",&vllm_ascend::custom_a3_real_div_meta);
ops.impl("custom_a3_round",&vllm_ascend::custom_a3_round_meta);
ops.impl("custom_a3_clip",&vllm_ascend::custom_a3_clip_meta);
ops.impl("custom_a3_transpose",&vllm_ascend::custom_a3_transpose_meta);
}
