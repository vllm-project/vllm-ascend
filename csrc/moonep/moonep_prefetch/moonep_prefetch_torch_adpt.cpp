// SPDX-License-Identifier: Apache-2.0
#include "moonep_prefetch_torch_adpt.h"

#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"
#include "runtime/aclnn_buffer.h"
#include "runtime/ops/tensor_checks.h"
#include "runtime/runtime_state.h"

namespace ascend_moonep::ops {

torch::Tensor LaunchPrefetch(
    torch::Tensor remote_expert,
    torch::Tensor prefetch_buffers,
    torch::Tensor experts_to_copy,
    bool use_udma) {
    // remote_expert is a logical cross-PE view. Its data pointer is the local
    // SHMEM chunk base; the device kernel resolves peer bases with
    // aclshmem_ptr and therefore does not require a globally contiguous view.
    CheckNpu(remote_expert, "remote_expert");
    CheckNpuContiguous(prefetch_buffers, "prefetch_buffers");
    CheckNpuContiguous(experts_to_copy, "experts_to_copy");
    TORCH_CHECK(
        remote_expert.device() == prefetch_buffers.device() &&
            remote_expert.device() == experts_to_copy.device(),
        "remote_expert, prefetch_buffers and experts_to_copy must be on the same device");
    TORCH_CHECK(
        remote_expert.scalar_type() == torch::kBFloat16,
        "remote_expert must be bfloat16");
    TORCH_CHECK(
        prefetch_buffers.scalar_type() == torch::kBFloat16,
        "prefetch_buffers must be bfloat16");
    TORCH_CHECK(
        experts_to_copy.scalar_type() == torch::kInt32,
        "experts_to_copy must be int32");
    TORCH_CHECK(
        remote_expert.dim() == 3,
        "remote_expert must have shape [E, H, H']");
    TORCH_CHECK(
        prefetch_buffers.dim() == 3,
        "prefetch_buffers must have shape [B, H, H']");
    TORCH_CHECK(
        experts_to_copy.dim() == 1,
        "experts_to_copy must have shape [B]");
    TORCH_CHECK(
        remote_expert.size(1) == prefetch_buffers.size(1) &&
            remote_expert.size(2) == prefetch_buffers.size(2),
        "remote_expert and prefetch_buffers must have the same H and H'");
    TORCH_CHECK(
        experts_to_copy.numel() == prefetch_buffers.size(0),
        "experts_to_copy length must equal prefetch_buffers.shape[0]");

    const int64_t E = remote_expert.size(0);
    const int64_t H = remote_expert.size(1);
    const int64_t Hp = remote_expert.size(2);
    const int64_t B = prefetch_buffers.size(0);
    TORCH_CHECK(E > 0 && H > 0 && Hp > 0 && B > 0,
                "prefetch dimensions must be positive");

    // Each worker stays on one device. Cache its core count across all prefetch payloads.
    static const int64_t block_dim = []() {
        int32_t device_id = 0;
        int64_t aicore_count = 0;
        TORCH_CHECK(aclrtGetDevice(&device_id) == ACL_SUCCESS, "Cannot query the active NPU");
        TORCH_CHECK(aclrtGetDeviceInfo(
            device_id,
            ACL_DEV_ATTR_AICORE_CORE_NUM,
            &aicore_count) == ACL_SUCCESS, "Cannot query active NPU AI cores");
        TORCH_CHECK(aicore_count > 0, "current NPU has no available AICore");
        return aicore_count;
    }();

    const int64_t qp = use_udma ? ReadRuntimeState().prefetch_qp : -1;
    const auto plan = use_udma ? ByteView(experts_to_copy) : experts_to_copy;
    EXEC_NPU_CMD(aclnnMoonepPrefetch, remote_expert, plan, block_dim, qp, use_udma, prefetch_buffers);
    return prefetch_buffers;
}

}  // namespace ascend_moonep::ops
