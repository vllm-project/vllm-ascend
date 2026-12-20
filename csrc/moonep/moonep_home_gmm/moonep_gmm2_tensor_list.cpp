// SPDX-License-Identifier: Apache-2.0
#include "moonep_gmm2_tensor_list.h"

#include "op_plugin/utils/op_api_common_base.h"

namespace ascend_moonep::ops::detail {

aclTensorList* ConvertType(const TypedTensorList& input)
{
    // Reuse torch_npu's descriptor conversion, including FP4 shape/stride expansion
    // and physical FRACTAL_NZ format mapping. The launch uses the repository's adapter.
    return ::ConvertType(TensorListWrapper{input.tensors, input.dtype});
}

}  // namespace ascend_moonep::ops::detail
