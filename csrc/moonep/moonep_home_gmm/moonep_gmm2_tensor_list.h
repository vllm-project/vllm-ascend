// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/Tensor.h>
#include <aclnn/acl_meta.h>

namespace ascend_moonep::ops::detail {

// ACLNN needs the logical dtype of packed MXFP4 and E8M0 byte tensors.
struct TypedTensorList {
    at::TensorList tensors;
    aclDataType dtype;
};

aclTensorList* ConvertType(const TypedTensorList& input);

}  // namespace ascend_moonep::ops::detail
