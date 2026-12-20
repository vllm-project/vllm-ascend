// SPDX-License-Identifier: Apache-2.0
#include "moonep_combine_publish_torch_adpt.h"

#include <torch/extension.h>

#include "../../aclnn_torch_adapter/op_api_common.h"

namespace ascend_moonep::ops {
void CombinePublish(const at::Tensor& source, const std::optional<at::Tensor>& counts,
                    bool clear_tail, at::Tensor& destination)
{
    EXEC_NPU_CMD(aclnnMoonepCombinePublish, source, counts,
                 clear_tail, destination);
}
}  // namespace ascend_moonep::ops
