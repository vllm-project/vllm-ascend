#pragma once
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CustomInt32Abs)
    .INPUT(x, TensorType({DT_INT32}))
    .OUTPUT(z, TensorType({DT_INT32}))
    .OP_END_FACTORY_REG(CustomInt32Abs)
}
