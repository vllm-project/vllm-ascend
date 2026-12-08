#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomScalarAdd)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(z, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .REQUIRED_ATTR(value, Float)
    .OP_END_FACTORY_REG(CustomScalarAdd)
}
