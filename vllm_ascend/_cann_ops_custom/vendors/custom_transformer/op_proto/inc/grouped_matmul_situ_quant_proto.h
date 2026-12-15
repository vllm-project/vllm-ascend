#ifndef GROUPED_MATMUL_SITU_QUANT_PROTO_H_
#define GROUPED_MATMUL_SITU_QUANT_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(GroupedMatmulSituQuant)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(x_scale, ge::TensorType::ALL())
    .DYNAMIC_INPUT(weight, ge::TensorType::ALL())
    .DYNAMIC_INPUT(weight_scale, ge::TensorType::ALL())
    .INPUT(group_list, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OUTPUT(y_scale, ge::TensorType::ALL())
    .ATTR(group_list_type, Int, 0)
    .ATTR(beta, Float, 1)
    .ATTR(linear_beta, Float, 1)
    .OP_END_FACTORY_REG(GroupedMatmulSituQuant);

}

#endif
