// SPDX-License-Identifier: Apache-2.0
#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <torch/library.h>
#include <torch/torch.h>
#include <torch_npu/csrc/npu/Module.h>
#include "aclnn_torch_adapter/op_api_common.h"
#include "attention/kvtc_meta.h"
#include "attention/kvtc_prepare/kvtc_prepare_torch_adpt.h"
#include "attention/kvtc_prepare_rope/kvtc_prepare_rope_torch_adpt.h"
#include "attention/kvtc_restore/kvtc_restore_torch_adpt.h"
#include "attention/kvtc_restore_rope/kvtc_restore_rope_torch_adpt.h"

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("kvtc_prepare(Tensor[] caches, Tensor block_ids) -> Tensor");
    ops.impl("kvtc_prepare", torch::kPrivateUse1, &vllm_ascend::kvtc_prepare);

    ops.def(
        "kvtc_prepare_rope(Tensor[] caches, Tensor block_ids, "
        "Tensor token_starts, Tensor inv_cos_sin_cache) -> Tensor");
    ops.impl("kvtc_prepare_rope", torch::kPrivateUse1, &vllm_ascend::kvtc_prepare_rope);

    ops.def(
        "kvtc_restore(Tensor reconstructed, Tensor dst_block_ids, "
        "Tensor(a!)[] caches) -> Tensor");
    ops.impl("kvtc_restore", torch::kPrivateUse1, &vllm_ascend::kvtc_restore);

    ops.def(
        "kvtc_restore_rope(Tensor reconstructed, Tensor dst_block_ids, "
        "Tensor token_starts, Tensor cos_sin_cache, Tensor(a!)[] caches) -> Tensor");
    ops.impl("kvtc_restore_rope", torch::kPrivateUse1, &vllm_ascend::kvtc_restore_rope);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, ops)
{
    ops.impl("kvtc_prepare", &vllm_ascend::meta::kvtc_prepare_meta);
    ops.impl("kvtc_prepare_rope", &vllm_ascend::meta::kvtc_prepare_rope_meta);
    ops.impl("kvtc_restore", &vllm_ascend::meta::kvtc_restore_meta);
    ops.impl("kvtc_restore_rope", &vllm_ascend::meta::kvtc_restore_rope_meta);
}
#endif
